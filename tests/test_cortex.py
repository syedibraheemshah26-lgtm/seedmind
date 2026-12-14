#!/usr/bin/env python3
"""Cortex / maturity-gate / developmental-speech test suite.

Drives the real server and the real C engine over HTTP. Covers:

1. Zero-template speech that changes with age (infant -> toddler -> child -> fluent).
2. Smooth curriculum blending (100% womb -> 80/20 -> complexity ramp).
3. Infantile amnesia: raw womb episodes dissolve on sleep, Mentalese survives.
4. Cortex dormancy below womb exit and clean awakening at 50B under 120 MB RAM.
5. Maturity-gated organs: forging blocked below Z, allowed at Z, value-gated runs.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-cortex"
PY = sys.executable
sys.path.insert(0, str(ROOT / "server"))
import pathway  # noqa: E402

FAILS: list[str] = []
PASSES = 0


def check(name: str, cond: bool, detail: str = "") -> bool:
    global PASSES
    if cond:
        PASSES += 1
        print(f"  \033[32mok\033[0m   {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAILS.append(name)
        print(f"  \033[31mFAIL\033[0m {name}" + (f"  ({detail})" if detail else ""))
    return cond


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    def __init__(self, base: str) -> None:
        self.base = base

    def req(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as res:
                return res.status, json.loads(res.read() or b"{}")
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            try:
                return exc.code, json.loads(payload or b"{}")
            except Exception:
                return exc.code, {"error": payload.decode("utf-8", "replace")}


def wait_health(client: Client, proc: subprocess.Popen, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            code, _ = client.req("GET", "/api/health")
            if code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def words(text: str) -> int:
    return len([w for w in re.split(r"\s+", text.strip()) if w])


def sentences(text: str) -> int:
    return len(re.findall(r"[.!?]+", text))


BANNED = [
    "say anything and i will compile",
    "i lean in",
    "what do you think?",
    "hello. i'm",
    "i was curious when you arrived",
    "i sit with that",
    "plainly:",
]


def main() -> int:
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    port = free_port()
    env = dict(os.environ)
    env.update(
        SEEDMIND_RUNTIME=str(RUNTIME),
        SEEDMIND_PORT=str(port),
        SEEDMIND_TEST_MODE="1",
        SEEDMIND_AUTOGROW="0",
    )
    server = subprocess.Popen(
        [PY, str(ROOT / "server" / "app.py")],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    client = Client(base)
    try:
        check("server boots", wait_health(client, server), base)

        print("\n\033[1m1. zero-template speech by developmental age\033[0m")
        _, made = client.req("POST", "/api/seeds", {"name": "Speech"})
        sid = made.get("id", "")
        client.req("POST", f"/api/seeds/{sid}/nurture", {"source": "auto", "docs": 24})
        _, st = client.req("GET", f"/api/seeds/{sid}/state")
        check("default arc is 50B -> 1T", st["x_params"] == 50_000_000_000
              and st["xy_params"] == 1_000_000_000_000, f"{st['x_params']} -> {st['xy_params']}")

        replies: dict[str, str] = {}
        for target, expect in [
            (5_000_000_000, "infant"),
            (30_000_000_000, "toddler"),
            (100_000_000_000, "child"),
            (300_000_000_000, "fluent"),
        ]:
            _, adv = client.req("POST", f"/api/seeds/{sid}/advance", {"params": target})
            check(f"advanced to {expect}", adv.get("age_name") == expect, adv.get("age_name"))
            if expect in ("child", "fluent"):
                client.req("POST", f"/api/seeds/{sid}/nurture", {"source": "auto", "docs": 8})
            _, chat = client.req(
                "POST", f"/api/seeds/{sid}/chat",
                {"text": "hello, why does curiosity matter to you?"},
            )
            r = chat.get("reply", "")
            replies[expect] = r
            check(f"{expect} reply generated", bool(r.strip()), r[:70])
            check(f"{expect} reply matches its age", chat.get("age_name") == expect)
            low = r.lower()
            check(f"{expect} reply is not a canned template",
                  not any(b in low for b in BANNED), r[:70])
            check(f"{expect} reply does not parrot the prompt",
                  "why does curiosity matter to you" not in low, r[:70])

        check("infant speaks in 2-8 words", 2 <= words(replies["infant"]) <= 8,
              f"{words(replies['infant'])} words: {replies['infant'][:60]}")
        check("toddler speaks one short sentence", words(replies["toddler"]) >= 2
              and sentences(replies["toddler"]) <= 2,
              f"{words(replies['toddler'])} words: {replies['toddler'][:60]}")
        check("child composes multiple sentences", sentences(replies["child"]) >= 2,
              f"{sentences(replies['child'])} marks: {replies['child'][:70]}")
        check("fluent composes at least three sentences", sentences(replies["fluent"]) >= 3,
              f"{sentences(replies['fluent'])} marks: {replies['fluent'][:70]}")
        check("fluent is longer than infant", words(replies["fluent"]) > words(replies["infant"]) * 2,
              f"{words(replies['fluent'])} vs {words(replies['infant'])}")
        check("all four ages differ", len(set(replies.values())) == 4)

        print("\n\033[1m2. smooth curriculum blending\033[0m")
        x, xy = 50_000_000_000, 1_000_000_000_000
        p0 = pathway.blend_plan(10_000_000, x, xy)
        p1 = pathway.blend_plan(25_000_000_000, x, xy)
        p2 = pathway.blend_plan(45_000_000_000, x, xy)
        p3 = pathway.blend_plan(60_000_000_000, x, xy)
        p4 = pathway.blend_plan(500_000_000_000, x, xy)
        p5 = pathway.blend_plan(1_000_000_000_000, x, xy)
        check("early womb is 100% womb", len(p0) == 1 and p0[0]["source"] == "womb"
              and p0[0]["weight"] == 1.0, str(p0))
        check("late womb blends 80/20", len(p2) == 2
              and abs(p2[0]["weight"] - 0.8) < 1e-9 and abs(p2[1]["weight"] - 0.2) < 1e-9,
              str(p2))
        check("pathway ramps complexity", p3[0]["complexity"] < p4[0]["complexity"]
              <= p5[0]["complexity"], f"{p3[0]['complexity']:.2f} -> {p4[0]['complexity']:.2f}")
        check("mid-pathway starts simple (<=0.35)", p3[0]["complexity"] <= 0.35,
              f"{p3[0]['complexity']:.2f}")
        check("graduation reaches full complexity", abs(p5[0]["complexity"] - 1.0) < 1e-9)
        check("blend weights sum to one", all(abs(sum(s["weight"] for s in p) - 1.0) < 1e-9
                                              for p in (p0, p1, p2, p3, p4, p5)))
        ranked = pathway.PATHWAY_RANKED
        check("pathway docs are ranked by complexity",
              pathway._complexity(ranked[0]) <= pathway._complexity(ranked[-1]))

        print("\n\033[1m3. infantile amnesia\033[0m")
        _, made2 = client.req("POST", "/api/seeds", {"name": "Amnesia"})
        sid2 = made2.get("id", "")
        client.req("POST", f"/api/seeds/{sid2}/nurture", {"source": "womb", "docs": 10})
        _, before = client.req("GET", f"/api/seeds/{sid2}/state")
        check("womb episodes accumulate", before["episode_count"] > 0, str(before["episode_count"]))
        check("womb has no cortex file", not (RUNTIME / "seeds" / sid2 / "cortex.mmap").exists())
        _, slept = client.req("POST", f"/api/seeds/{sid2}/sleep")
        check("sleep clears raw womb episodes", slept["episode_count"] == 0,
              str(slept["episode_count"]))
        check("amnesia cycle recorded", slept["amnesia_cycles"] >= 1)
        check("Mentalese survives amnesia", slept["lex_count"] > 10, str(slept["lex_count"]))
        check("coined glyphs survive amnesia", "✦" in slept.get("reply", "")
              or slept["coined_count"] > 0, slept.get("reply", "")[:60])
        client.req("POST", f"/api/seeds/{sid2}/advance", {"params": 60_000_000_000})
        client.req("POST", f"/api/seeds/{sid2}/chat",
                   {"text": "tell me about the garden and the morning light"})
        _, after = client.req("POST", f"/api/seeds/{sid2}/sleep")
        check("episodic memory persists after womb exit", after["episode_count"] > 0,
              str(after["episode_count"]))

        print("\n\033[1m4. cortex dormancy and awakening\033[0m")
        _, made3 = client.req("POST", "/api/seeds", {"name": "Cortex"})
        sid3 = made3.get("id", "")
        _, c0 = client.req("GET", f"/api/seeds/{sid3}/state")
        check("cortex dormant below 50B", c0["cortex"]["awake"] is False)
        check("cortex has no clusters while dormant", c0["cortex"]["clusters"] == 0)
        check("cortex.mmap absent in the womb",
              not (RUNTIME / "seeds" / sid3 / "cortex.mmap").exists())
        _, c1 = client.req("POST", f"/api/seeds/{sid3}/advance", {"params": 60_000_000_000})
        cx_file = RUNTIME / "seeds" / sid3 / "cortex.mmap"
        check("cortex.mmap appears at womb exit", cx_file.is_file(), str(cx_file))
        check("cortex awakens at 50B", c1["cortex"]["awake"] is True)
        check("cortex sprouts domain clusters", c1["cortex"]["clusters"] >= 6,
              str(c1["cortex"]["clusters"]))
        client.req("POST", f"/api/seeds/{sid3}/nurture", {"source": "auto", "docs": 12})
        client.req("POST", f"/api/seeds/{sid3}/chat",
                   {"text": "the function should compile a buffer in the code system"})
        _, c2 = client.req("GET", f"/api/seeds/{sid3}/state")
        check("cortex indexes nodes", c2["cortex"]["nodes"] > 0, str(c2["cortex"]["nodes"]))
        check("cortex reports a disk footprint", c2["cortex"]["disk_bytes"] >= 10 * 1024 * 1024,
              f"{c2['cortex']['disk_bytes'] / 1048576:.1f} MB")
        check("engine RSS under 120 MB", 0 < c2["rss_kb"] < 120 * 1024,
              f"{c2['rss_kb'] / 1024:.1f} MB")
        code, cap = client.req("POST", f"/api/seeds/{sid3}/cortexcap",
                               {"max_bytes": 64 * 1024 * 1024})
        check("cortex budget floors at 256 MB", code == 200
              and cap["cortex"]["max_bytes"] == 256 * 1024 * 1024,
              str(cap.get("cortex", {}).get("max_bytes")))
        code, cap = client.req("POST", f"/api/seeds/{sid3}/cortexcap",
                               {"max_bytes": 1024 ** 3})
        check("cortex budget adjustable upward", code == 200
              and cap["cortex"]["max_bytes"] == 1024 ** 3
              and cap["cortex"]["budget_bytes"] == 1024 ** 3,
              str(cap.get("cortex", {}).get("max_bytes")))
        _, slept3 = client.req("POST", f"/api/seeds/{sid3}/sleep")
        check("cortex consolidation runs on sleep",
              slept3["cortex"]["sleeps"] >= 1, str(slept3["cortex"]["sleeps"]))

        print("\n\033[1m5. maturity-gated organs\033[0m")
        _, o0 = client.req("GET", f"/api/seeds/{sid3}/state")
        check("stage-2 organs are sandbox tier", o0["organs"]["tier"] == "sandbox",
              o0["organs"]["tier"])
        check("forging disabled below Z", o0["organs"]["forging"] is False)
        code, blocked = client.req("POST", f"/api/seeds/{sid3}/organs/forge",
                                   {"purpose": "premature tool"})
        check("premature forge is refused", code >= 400 and blocked.get("locked") is True,
              str(blocked)[:90])
        _, run_locked = client.req("POST", f"/api/seeds/{sid3}/organs/run",
                                   {"name": "workspace_reader", "input": "womb/care.txt"})
        check("workspace reader usable in stage 2", run_locked.get("ok") is True,
              str(run_locked)[:70])
        _, sandbox_trust = client.req("POST", f"/api/seeds/{sid3}/organs/trust",
                                      {"external": True})
        check("external trust is forced off at sandbox tier",
              sandbox_trust["organs"]["trust"]["external"] is False,
              str(sandbox_trust["organs"]["trust"]))

        _, o1 = client.req("POST", f"/api/seeds/{sid3}/advance", {"params": 1_000_000_000_000})
        check("organs unlock at Z", o1["organs"]["tier"] == "open", o1["organs"]["tier"])
        check("forging enabled at Z", o1["organs"]["forging"] is True)
        code, forged = client.req("POST", f"/api/seeds/{sid3}/organs/forge",
                                  {"purpose": "glyph translator"})
        check("matured seed forges an organ", code == 200 and forged.get("ok") is True,
              str(forged)[:90])
        organ_file = RUNTIME / "seeds" / sid3 / "organs" / "glyph_translator.py"
        check("organ script exists in its sandbox", organ_file.is_file())
        check("organ passed automated tests", forged.get("tests", "").startswith("OK"))
        manifest = RUNTIME / "seeds" / sid3 / "organs" / "organs_manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
        check("organ registered in manifest",
              any(o["name"] == "glyph_translator" for o in data.get("organs", [])))
        code, ran = client.req("POST", f"/api/seeds/{sid3}/organs/run",
                               {"name": "glyph_translator", "input": "curiosity and honesty"})
        check("forged organ runs", ran.get("ok") is True and ran.get("output"),
              str(ran.get("output", ""))[:60])
        code, sandbox = client.req("POST", f"/api/seeds/{sid3}/organs/run",
                                   {"name": "code_sandbox", "input": "print(6*7)"})
        check("sandbox organ executes", sandbox.get("ok") is True and "42" in sandbox.get("output", ""),
              str(sandbox.get("output", ""))[:40])
        code, harmful = client.req("POST", f"/api/seeds/{sid3}/organs/run",
                                   {"name": "code_sandbox",
                                    "input": "import os; os.system('rm -rf /')"})
        check("harmful command refused by value/sandbox gate",
              harmful.get("refused") is True, str(harmful)[:90])
        code, escape = client.req("POST", f"/api/seeds/{sid3}/organs/run",
                                  {"name": "workspace_reader", "input": "../../seed_meta.json"})
        check("workspace reader cannot escape its root", escape.get("refused") is True,
              str(escape)[:90])
        _, trust = client.req("POST", f"/api/seeds/{sid3}/organs/trust",
                              {"external": True})
        check("trust scopes configurable once matured",
              trust["organs"]["trust"]["external"] is True,
              str(trust["organs"]["trust"]))
        _, final = client.req("GET", f"/api/seeds/{sid3}/state")
        check("organ decisions logged as autonomous choices",
              any(c.get("source", "").startswith("organ") for c in final.get("choices", [])),
              f"{len(final.get('choices', []))} choices")
        check("engine still under 120 MB after organs",
              0 < final["rss_kb"] < 120 * 1024, f"{final['rss_kb'] / 1024:.1f} MB")

    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()

    print("\n" + "-" * 62)
    if FAILS:
        print(f"\033[31m{len(FAILS)} check(s) failed\033[0m: {', '.join(FAILS)}")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
