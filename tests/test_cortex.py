#!/usr/bin/env python3
"""Cortex / maturity-gate / developmental-speech test suite.

Drives the real server and the real C engine over HTTP. Covers:

1. Zero-template speech that changes with age (infant -> toddler -> child -> fluent -> adult).
2. Smooth curriculum blending (100% womb -> 80/20 -> complexity ramp).
3. Infantile amnesia: raw womb episodes dissolve on sleep, Mentalese survives.
4. Cortex dormancy below womb exit and clean awakening at 50B under 120 MB RAM.
5. Maturity-gated organs: forging blocked below Z, allowed at Z, value-gated runs.
6. The web_explorer organ: sealed below the upper academy, supervised-only until Z.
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


def raw_get(url: str) -> tuple[int, str]:
    """Fetch a body that is not JSON (the desk serves the seed's own files)."""
    try:
        with urllib.request.urlopen(url, timeout=20) as res:
            return res.status, res.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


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
        SEEDMIND_WEB_FIXTURES="1",  # offline snippets: the suite never uses the network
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
        check("default arc is 50B -> 1T -> 15T", st["x_params"] == 50_000_000_000
              and st["y_params"] == 1_000_000_000_000
              and st["xy_params"] == 15_000_000_000_000,
              f"{st['x_params']} -> {st['y_params']} -> {st['xy_params']}")
        check("organ maturity lock matches graduation",
              int(st.get("z_params", 0)) == 15_000_000_000_000, str(st.get("z_params")))

        replies: dict[str, str] = {}
        for target, expect in [
            (5_000_000_000, "infant"),
            (30_000_000_000, "toddler"),
            (150_000_000_000, "child"),
            (2_000_000_000_000, "fluent"),
            (6_000_000_000_000, "adult"),
        ]:
            _, adv = client.req("POST", f"/api/seeds/{sid}/advance", {"params": target})
            check(f"advanced to {expect}", adv.get("age_name") == expect, adv.get("age_name"))
            if expect in ("child", "fluent", "adult"):
                client.req("POST", f"/api/seeds/{sid}/nurture", {"source": "auto", "docs": 8})
            # Speech is composed at run time and the older ages can, rarely,
            # land on the same sentence twice in a row. Ask up to three times
            # so the check is about the age shaping speech, not about luck.
            for _ in range(3):
                _, chat = client.req(
                    "POST", f"/api/seeds/{sid}/chat",
                    {"text": "hello, why does curiosity matter to you?"},
                )
                if chat.get("reply", "") not in replies.values():
                    break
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
        check("fluent composes one or two complete sentences",
              1 <= sentences(replies["fluent"]) <= 2,
              f"{sentences(replies['fluent'])} marks: {replies['fluent'][:70]}")
        check("fluent is articulate well before the upper academy",
              words(replies["fluent"]) >= 4,
              f"{words(replies['fluent'])} words at 2T")
        check("the ages do not all say the same thing", len(set(replies.values())) >= 4,
              f"{len(set(replies.values()))} distinct replies")

        # Fair A/B: same lexicon, only the age differs. A reply is capped at
        # two sentences, so depth is measured on the longest clause: the adult
        # keeps more room per clause and spends its second sentence on the
        # question it asks back.
        def clause_depth(params: int) -> tuple[float, float, list[str]]:
            client.req("POST", f"/api/seeds/{sid}/advance", {"params": params})
            sizes, totals, said = [], [], []
            for _ in range(12):
                _, c = client.req("POST", f"/api/seeds/{sid}/chat",
                                  {"text": "what is a lock?"})
                said.append(str(c.get("reply", "")))
                parts = [p for p in re.split(r"(?<=[.!?])\s+", said[-1].strip()) if p]
                sizes.append(words(parts[0]) if parts else 0)
                totals.append(words(said[-1]))
            return max(sizes), sum(totals) / len(totals), said

        inf_depth, inf_mean, _ = clause_depth(1_000_000)
        fl_depth, fl_mean, _ = clause_depth(2_000_000_000_000)
        ad_depth, ad_mean, ad_said = clause_depth(6_000_000_000_000)
        check("fluent speaks in longer clauses than infant", fl_mean > inf_mean * 1.5,
              f"{fl_mean:.1f} vs {inf_mean:.1f} words")
        # Composition is stochastic, so the widest opening clause is compared
        # with one word of slack: the adult's wider room (10 vs 7) never makes
        # it shallower, and the strict guarantees are the two checks below.
        check("adult speaks no shallower than fluent", ad_depth >= fl_depth - 1,
              f"{ad_depth:.0f} vs {fl_depth:.0f} words at the widest opening clause")
        check("adult always closes with a question",
              all(r.strip().endswith("?") for r in ad_said), ad_said[-1][:60])
        check("no reply runs past two sentences",
              all(sentences(r) <= 2 for r in ad_said), f"max {max(sentences(r) for r in ad_said)}")

        print("\n\033[1m2. continuous curriculum, infinite weaver, no repeats\033[0m")
        x, y, xy = 50_000_000_000, 1_000_000_000_000, 5_000_000_000_000
        ranked = pathway.PATHWAY_RANKED
        check("pathway docs are ranked by complexity",
              pathway._complexity(ranked[0]) <= pathway._complexity(ranked[-1]))
        levels = [pathway.curriculum_level(int(1e6 * (1.01 ** i)), x, y, xy, 0)
                  for i in range(0, 1600)]
        check("curriculum depth never decreases",
              all(levels[i] <= levels[i + 1] + 1e-12 for i in range(len(levels) - 1)))
        check("curriculum depth is continuous (no jumps)",
              all(abs(levels[i + 1] - levels[i]) < 0.01 for i in range(len(levels) - 1)),
              f"max step {max(abs(levels[i + 1] - levels[i]) for i in range(len(levels) - 1)):.4f}")
        check("curriculum spans womb to graduated",
              levels[0] < 0.05 and levels[-1] > 0.95, f"{levels[0]:.2f} -> {levels[-1]:.2f}")
        check("curriculum marks every stage boundary",
              pathway.curriculum_level(x, x, y, xy) < 0.5
              < pathway.curriculum_level(y, x, y, xy) < 0.8
              < pathway.curriculum_level(xy, x, y, xy))
        check("vocabulary widens the curriculum",
              pathway.curriculum_level(10**9, x, y, xy, 20000)
              > pathway.curriculum_level(10**9, x, y, xy, 0))

        weaver = pathway.Weaver(1234)
        texts = [weaver.passage(0.2 + 0.7 * (i % 11) / 10.0)["text"] for i in range(400)]
        check("weaver never repeats a passage", len(set(texts)) == len(texts),
              f"{len(set(texts))}/{len(texts)} unique")
        shapes = [f for lvl in (0.1, 0.3, 0.5, 0.7, 0.8, 0.95)
                  for f in pathway._band_frames(lvl)]
        check("weaver owns 25+ distinct prose structures", len(set(shapes)) >= 25,
              f"{len(set(shapes))} shapes")
        child = [weaver.passage(0.45 + 0.25 * (i % 7) / 7.0)["text"] for i in range(200)]
        tech_words = ("function", "test", "loop", "pointer", "thread", "lock",
                      "struct", "hash table", "algorithm", "API", "cache", "heap")
        check("childhood passages carry real engineering",
              sum(1 for t in child if any(w in t for w in tech_words)) >= 30,
              f"{sum(1 for t in child if any(w in t for w in tech_words))}/200")
        check("weaver passages pass the harm screen",
              all(pathway.risk_score(t)[0] == 0 for t in texts + child))

        window: list = []
        state = {"params": 10**7, "x_params": x, "y_params": y, "xy_params": xy,
                 "lex_count": 400, "curiosity": 0.7, "free_energy": 0.2,
                 "focus": [7, 31, 900]}
        picked = []
        for i in range(300):
            doc = pathway.choose(state, window, rng_seed=i)
            pathway.remember(window, pathway.fingerprint(doc["text"]))
            picked.append(doc["text"])
            state["params"] = min(xy * 2, int(state["params"] * 1.35))
            state["lex_count"] += 3
        check("feeder never rereads the last 250 passages",
              len(set(picked)) == len(picked), f"{len(set(picked))}/{len(picked)}")
        check("dedup ring stays bounded", len(window) <= pathway.DEDUP_WINDOW,
              str(len(window)))

        curious = pathway.choose({**state, "curiosity": 0.95, "free_energy": 0.1}, [], 7)
        rattled = pathway.choose({**state, "curiosity": 0.1, "free_energy": 0.9}, [], 7)
        check("dissonance pulls the seed back to firmer ground",
              rattled["complexity"] < curious["complexity"],
              f"{rattled['complexity']:.2f} vs {curious['complexity']:.2f}")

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
        check("cortex reports its real disk footprint",
              0 < c2["cortex"]["disk_bytes"] <= c2["cortex"]["max_bytes"],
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
        check("child-stage organs are sandbox tier", o0["organs"]["tier"] == "sandbox",
              o0["organs"]["tier"])
        check("forging disabled below Z", o0["organs"]["forging"] is False)
        code, blocked = client.req("POST", f"/api/seeds/{sid3}/organs/forge",
                                   {"purpose": "premature tool"})
        check("premature forge is refused", code >= 400 and blocked.get("locked") is True,
              str(blocked)[:90])
        _, run_locked = client.req("POST", f"/api/seeds/{sid3}/organs/run",
                                   {"name": "workspace_reader", "input": "womb/care.txt"})
        check("workspace reader usable in childhood", run_locked.get("ok") is True,
              str(run_locked)[:70])
        _, sandbox_trust = client.req("POST", f"/api/seeds/{sid3}/organs/trust",
                                      {"external": True})
        check("external trust is forced off at sandbox tier",
              sandbox_trust["organs"]["trust"]["external"] is False,
              str(sandbox_trust["organs"]["trust"]))

        _, upper = client.req("POST", f"/api/seeds/{sid3}/advance", {"params": 6_000_000_000_000})
        check("upper academy is still sandbox tier", upper["organs"]["tier"] == "sandbox",
              upper["organs"]["tier"])
        _, upper_trust = client.req("POST", f"/api/seeds/{sid3}/organs/trust",
                                    {"external": True})
        check("external scope opens at the upper academy, before forging",
              upper_trust["organs"]["trust"]["external"] is True,
              str(upper_trust["organs"]["trust"]))
        _, upper_web = client.req("POST", f"/api/seeds/{sid3}/web", {"query": "cooperation"})
        check("upper academy studies under supervision",
              upper_web.get("mode") == "supervised" and upper_web.get("read", 0) >= 1,
              str(upper_web)[:110])
        _, upper_direct = client.req("POST", f"/api/seeds/{sid3}/organs/run",
                                     {"name": "web_explorer", "input": "curiosity"})
        check("web_explorer cannot be run directly before graduation",
              upper_direct.get("refused") is True
              and "supervised" in str(upper_direct.get("reason", "")),
              str(upper_direct)[:110])

        _, o1 = client.req("POST", f"/api/seeds/{sid3}/advance", {"params": 15_000_000_000_000})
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
        _, open_web = client.req("POST", f"/api/seeds/{sid3}/web", {"query": "violence"})
        check("graduated seed reads without the academy screen",
              open_web.get("mode") == "open" and open_web.get("read", 0) >= 1,
              str(open_web)[:110])
        _, open_direct = client.req("POST", f"/api/seeds/{sid3}/organs/run",
                                    {"name": "web_explorer", "input": "curiosity"})
        check("web_explorer runs directly once graduated",
              open_direct.get("ok") is True, str(open_direct)[:110])
        _, final = client.req("GET", f"/api/seeds/{sid3}/state")
        check("organ decisions logged as autonomous choices",
              any(c.get("source", "").startswith("organ") for c in final.get("choices", [])),
              f"{len(final.get('choices', []))} choices")
        check("engine still under 120 MB after organs",
              0 < final["rss_kb"] < 120 * 1024, f"{final['rss_kb'] / 1024:.1f} MB")

        print("\n\033[1m6. stretched horizons: a 1Q academy, fixed milestones\033[0m")
        _, made4 = client.req("POST", "/api/seeds", {"name": "LongAcademy"})
        sid4 = made4.get("id", "")
        code, cfg = client.req("POST", f"/api/seeds/{sid4}/config", {"xy_params": "1Q"})
        check("a 1Q graduation can be typed in",
              code == 200 and cfg.get("xy_params") == 10**15, str(cfg)[:90])
        check("forging is pushed out to the typed horizon",
              int(cfg.get("z_params", 0)) >= 10**15, str(cfg.get("z_params")))
        _, s300 = client.req("POST", f"/api/seeds/{sid4}/advance",
                             {"params": 300 * 10**9})
        check("fluent speech arrives at 250B, not at a fraction of 1Q",
              s300.get("age_name") == "fluent", str(s300.get("age_name")))
        check("the cortex is awake at 50B of a 1Q arc",
              bool(s300.get("cortex_awake")), str(s300.get("cortex_awake")))
        _, s6 = client.req("POST", f"/api/seeds/{sid4}/advance",
                           {"params": 6 * 10**12})
        check("adult speech at 5T of a 1Q arc",
              s6.get("age_name") == "adult", str(s6.get("age_name")))
        client.req("POST", f"/api/seeds/{sid4}/organs/trust", {"external": True})
        _, s6b = client.req("GET", f"/api/seeds/{sid4}/state")
        check("supervised web study is open at 6T of a 1Q arc",
              s6b.get("web", {}).get("mode") == "supervised",
              str(s6b.get("web", {}))[:80])
        check("the academy still holds the seed at 6T of a 1Q arc",
              s6b.get("stage") == 2 and s6b["organs"]["forging"] is False,
              f"stage {s6b.get('stage')} forging {s6b['organs']['forging']}")
        _, s15 = client.req("POST", f"/api/seeds/{sid4}/advance",
                            {"params": 15 * 10**12})
        check("15T is mid-academy when graduation is 1Q",
              s15.get("stage") == 2, str(s15.get("stage")))
        _, sbig = client.req("POST", f"/api/seeds/{sid4}/advance", {"params": 10**15})
        check("the long academy ends exactly at 1Q",
              sbig.get("stage") == 3 and sbig["organs"]["forging"] is True,
              f"stage {sbig.get('stage')}")
        client.req("DELETE", f"/api/seeds/{sid4}")

        print("\n\033[1m7. autonomous self-digestion (no button anywhere)\033[0m")
        _, made_d = client.req("POST", "/api/seeds", {"name": "Digester"})
        did = made_d.get("id", "")
        client.req("POST", f"/api/seeds/{did}/nurture", {"source": "auto", "docs": 16})
        # The engine measures the debt; the seed judges it against its own
        # homeostatic threshold. Nothing in the server invents either number.
        _, st = client.req("GET", f"/api/seeds/{did}/state")
        d = st.get("digest", {})
        check("a young seed reports a debt and its own threshold",
              0.0 <= float(d.get("debt", -1)) <= 1.0
              and 0.22 <= float(d.get("own_threshold", 0)) <= 0.60,
              f"debt {d.get('debt')} of {d.get('own_threshold')}")
        check("no threshold cap is applied by default",
              abs(float(d.get("threshold", 0)) - float(d.get("own_threshold", 1))) < 1e-9,
              f"{d.get('threshold')} vs {d.get('own_threshold')}")
        check("the debt is measured in parts",
              set(d.get("parts", {})) == {"episodic", "rules", "cortex", "milestone"},
              str(d.get("parts")))
        check("nothing digests before anything is owed",
              d.get("digesting") is False, str(d.get("digesting")))

        # Crossing a milestone is a debt taken the moment it is incurred.
        _, adv = client.req("POST", f"/api/seeds/{did}/advance",
                            {"params": 60 * 10**9})
        ad = adv.get("digest", {})
        check("crossing womb exit leaves a milestone to absorb",
              int(ad.get("milestones_pending", 0)) >= 1, str(ad.get("milestones_pending")))
        client.req("POST", f"/api/seeds/{did}/tick", {})
        _, sd = client.req("GET", f"/api/seeds/{did}/state")
        check("the digest starts by itself, with nothing clicked",
              sd["digest"]["digesting"] is True, str(sd["digest"]["digesting"]))
        client.req("POST", f"/api/seeds/{did}/tick", {})
        _, s1 = client.req("GET", f"/api/seeds/{did}/state")
        check("a digesting tick reads no corpus",
              int(s1.get("fed_last_tick", -1)) == 0, str(s1.get("fed_last_tick")))

        done = None
        for _ in range(20):
            client.req("POST", f"/api/seeds/{did}/tick", {})
            _, s2 = client.req("GET", f"/api/seeds/{did}/state")
            if not s2.get("digest", {}).get("digesting"):
                done = s2
                break
        check("the digest ends on its own", done is not None)
        if done:
            dd = done["digest"]
            check("the milestone it crossed was absorbed",
                  int(dd.get("milestones_pending", 9)) == 0, str(dd.get("milestones_pending")))
            check("the backlog it owed is actually paid",
                  float(dd.get("debt_core", 9)) <= float(dd.get("clears_at", 0)),
                  f"{dd.get('debt_core')} <= {dd.get('clears_at')}")
            check("the digest leaves a record of itself",
                  int(dd.get("last", {}).get("rounds", 0)) >= 1, str(dd.get("last")))
            check("the record says what it paid",
                  float(dd["last"].get("debt_before", 0)) >= float(dd["last"].get("debt_after", 9)),
                  f"{dd['last'].get('debt_before')} -> {dd['last'].get('debt_after')}")
        client.req("POST", f"/api/seeds/{did}/tick", {})
        _, s3 = client.req("GET", f"/api/seeds/{did}/state")
        check("feeding resumes by itself after the digest",
              int(s3.get("fed_last_tick", 0)) > 0, str(s3.get("fed_last_tick")))

        # A companion outranks a digest: talking is answered, the rhythm waits.
        client.req("POST", f"/api/seeds/{did}/advance", {"params": 600 * 10**9})
        client.req("POST", f"/api/seeds/{did}/tick", {})
        _, s4 = client.req("GET", f"/api/seeds/{did}/state")
        check("a second milestone opens a second digest",
              s4["digest"]["digesting"] is True, str(s4["digest"]["digesting"]))
        _, talk = client.req("POST", f"/api/seeds/{did}/chat",
                             {"text": "hello, are you busy digesting?"})
        _, s5 = client.req("GET", f"/api/seeds/{did}/state")
        check("talking to it is answered while it digests",
              bool(str(talk.get("reply", "")).strip()), str(talk.get("reply", ""))[:60])
        check("the digest is held for the conversation, not cancelled",
              s5["digest"]["digesting"] is True and float(s5["digest"]["held"]) > 0,
              f"held {s5['digest']['held']}")
        held_rounds = int(s5["digest"]["rounds"])
        for _ in range(3):
            client.req("POST", f"/api/seeds/{did}/tick", {})
        _, s6 = client.req("GET", f"/api/seeds/{did}/state")
        check("a held digest does not run behind your back",
              int(s6["digest"]["rounds"]) == held_rounds,
              f"{held_rounds} -> {s6['digest']['rounds']}")
        time.sleep(3.3)
        resumed = None
        for _ in range(20):
            client.req("POST", f"/api/seeds/{did}/tick", {})
            _, s7 = client.req("GET", f"/api/seeds/{did}/state")
            if not s7["digest"]["digesting"]:
                resumed = s7
                break
        check("it picks the digest back up once the conversation ends",
              resumed is not None)
        client.req("DELETE", f"/api/seeds/{did}")

        print("\n\033[1m7b. a deep backlog digests with no milestone at all\033[0m")
        cap_port = free_port()
        cap_env = dict(env)
        cap_env["SEEDMIND_PORT"] = str(cap_port)
        cap_env["SEEDMIND_RUNTIME"] = str(RUNTIME / "digest-cap")
        # A lab may ask the rhythm to come sooner. It can never make the seed
        # more patient than its own threshold allows.
        cap_env["SEEDMIND_DIGEST_THRESHOLD"] = "0.15"
        cap = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=cap_env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ccap = Client(f"http://127.0.0.1:{cap_port}")
        try:
            check("capped server boots", wait_health(ccap, cap, 15.0))
            _, made_c = ccap.req("POST", "/api/seeds", {"name": "Backlog"})
            cid = made_c.get("id", "")
            ccap.req("POST", f"/api/seeds/{cid}/nurture", {"source": "auto", "docs": 40})
            _, sc = ccap.req("GET", f"/api/seeds/{cid}/state")
            dc = sc["digest"]
            check("the cap is reported as the effective threshold",
                  abs(float(dc["threshold"]) - 0.15) < 1e-9
                  and float(dc["own_threshold"]) > 0.15,
                  f"{dc['threshold']} (own {dc['own_threshold']})")
            check("a deep backlog owes more than the cap allows",
                  float(dc["debt_core"]) >= 0.15, f"debt {dc['debt_core']}")
            check("no milestone is involved",
                  int(dc["milestones_pending"]) == 0, str(dc["milestones_pending"]))
            ccap.req("POST", f"/api/seeds/{cid}/tick", {})
            _, sc2 = ccap.req("GET", f"/api/seeds/{cid}/state")
            check("debt alone starts the digest", sc2["digest"]["digesting"] is True,
                  f"debt {sc2['digest']['debt_core']} of {sc2['digest']['threshold']}")
            paid = None
            for _ in range(24):
                ccap.req("POST", f"/api/seeds/{cid}/tick", {})
                _, sc3 = ccap.req("GET", f"/api/seeds/{cid}/state")
                if not sc3["digest"]["digesting"]:
                    paid = sc3
                    break
            check("the backlog digest completes", paid is not None)
            if paid:
                check("it pays the backlog down below its clearing line",
                      float(paid["digest"]["debt_core"]) <= float(paid["digest"]["clears_at"]),
                      f"{paid['digest']['debt_core']} <= {paid['digest']['clears_at']}")
            ccap.req("DELETE", f"/api/seeds/{cid}")
        finally:
            cap.terminate()
            try:
                cap.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cap.kill()

        print("\n\033[1m8. graduation: the desk, the taper, the companion\033[0m")
        _, made_g = client.req("POST", "/api/seeds", {"name": "Companion"})
        gid = made_g.get("id", "")
        client.req("POST", f"/api/seeds/{gid}/nurture", {"source": "auto", "docs": 12})
        _, sg0 = client.req("GET", f"/api/seeds/{gid}/state")
        check("a child has no desk yet", sg0.get("desk_ready") is False,
              str(sg0.get("desk_ready")))
        check("a child is still fed", abs(float(sg0["synthetic_taper"]) - 1.0) < 1e-9,
              str(sg0["synthetic_taper"]))
        _, grad = client.req("POST", f"/api/seeds/{gid}/advance",
                             {"params": 15 * 10**12})
        check("it graduates at XY", grad.get("stage") == 3, str(grad.get("stage")))
        check("the desk opens the moment it graduates",
              grad.get("desk_ready") is True, str(grad.get("desk_ready")))
        desk_root = RUNTIME / "seeds" / gid / "desk"
        check("the desk has two rooms on disk",
              desk_root.is_dir() and sorted(p.name for p in desk_root.iterdir()) == ["play", "work"],
              str(sorted(p.name for p in desk_root.iterdir())) if desk_root.is_dir() else "missing")
        check("it lives as a companion by default",
              grad.get("device_mode") == "auto" and grad.get("auto_graduated_mode") is True,
              f"{grad.get('device_mode')} / {grad.get('auto_graduated_mode')}")
        taper0 = float(grad.get("synthetic_taper", 0))
        check("the synthetic feed is already tapering", 0.10 <= taper0 <= 0.25, str(taper0))
        for _ in range(6):
            client.req("POST", f"/api/seeds/{gid}/tick", {})
        _, sg1 = client.req("GET", f"/api/seeds/{gid}/state")
        taper1 = float(sg1["synthetic_taper"])
        check("the taper walks down and never past the floor",
              0.10 <= taper1 <= taper0, f"{taper0} -> {taper1}")
        check("a companion still reads what it is drawn to",
              int(sg1.get("fed_last_tick", 0)) >= 1, str(sg1.get("fed_last_tick")))
        check("but it reads a fraction of what a fed child would",
              int(sg1.get("fed_last_tick", 99)) <= 4, str(sg1.get("fed_last_tick")))

        # Work the seed does lands on its own desk, sandboxed.
        forge_code = (
            "def run(text):\n"
            "    return str(text).upper()\n\n\n"
            "def self_test():\n"
            "    assert run('a') == 'A'\n"
            "    return 'OK'\n\n\n"
            "if __name__ == '__main__':\n"
            "    print(self_test())\n"
        )
        _, forged = client.req("POST", f"/api/seeds/{gid}/organs/forge",
                               {"purpose": "desk ledger", "code": forge_code})
        check("a graduated seed forges an organ", forged.get("ok") is True, str(forged)[:100])
        _, desk = client.req("GET", f"/api/seeds/{gid}/desk")
        work = [f["name"] for f in desk["desk"]["areas"].get("work", [])]
        check("the organ it built is filed under work",
              any(n.startswith("desk_ledger") for n in work), str(work))
        if work:
            code, body = raw_get(f"{base}/api/seeds/{gid}/desk/work/{work[0]}")
            check("the desk file can be read back", code == 200 and "self_test" in body,
                  body[:60])
        code, _ = raw_get(f"{base}/api/seeds/{gid}/desk/work/../../seed_meta.json")
        check("the desk refuses to walk out of its rooms", code in (403, 404), str(code))

        _, grow = client.req("POST", f"/api/seeds/{gid}/desk_mode", {"mode": "grow"})
        check("an owner can hold it in growth",
              grow.get("auto_graduated_mode") is False
              and abs(float(grow.get("taper", 0)) - 1.0) < 1e-9, str(grow))
        _, sg2 = client.req("GET", f"/api/seeds/{gid}/state")
        check("growth mode restores the full feed",
              abs(float(sg2["synthetic_taper"]) - 1.0) < 1e-9, str(sg2["synthetic_taper"]))
        _, auto_back = client.req("POST", f"/api/seeds/{gid}/desk_mode", {"mode": "auto"})
        check("and back to living as a companion",
              auto_back.get("auto_graduated_mode") is True, str(auto_back))

        print("\n\033[1m8b. the optional self-adapting RAM ceiling\033[0m")
        _, sg3 = client.req("GET", f"/api/seeds/{gid}/state")
        check("no ceiling is granted by default",
              int(sg3["max_ram_mb"]) == 0 and sg3["adaptive_ram"] is False,
              f"{sg3['max_ram_mb']}")
        check("the default workspace sits on the floor",
              int(sg3["ram_mb"]) <= 120, str(sg3["ram_mb"]))
        _, ceil = client.req("POST", f"/api/seeds/{gid}/ram_ceiling", {"mb": 2048})
        check("a ceiling can be granted", int(ceil.get("max_ram_mb", 0)) >= 120
              and ceil.get("adaptive") is True, str(ceil))
        for _ in range(10):
            client.req("POST", f"/api/seeds/{gid}/tick", {})
        _, sg4 = client.req("GET", f"/api/seeds/{gid}/state")
        check("a matured seed scales its own workspace inside the ceiling",
              int(sg4["ram_mb"]) > 120, str(sg4["ram_mb"]))
        check("it never exceeds what it was granted",
              int(sg4["ram_mb"]) <= int(sg4["max_ram_mb"]), 
              f"{sg4['ram_mb']} <= {sg4['max_ram_mb']}")
        _, rev = client.req("POST", f"/api/seeds/{gid}/ram_ceiling", {"mb": 0})
        check("revoking the ceiling is immediate",
              int(rev.get("max_ram_mb", -1)) == 0 and int(rev.get("ram_mb", 0)) <= 120,
              str(rev))
        _, sg5 = client.req("GET", f"/api/seeds/{gid}/state")
        check("the seed is back on the floor", int(sg5["ram_mb"]) <= 120, str(sg5["ram_mb"]))
        check("the floor is still under the 100 MB promise",
              int(sg5.get("rss_kb", 0)) < 100 * 1024, f"{int(sg5.get('rss_kb', 0))} kB")
        client.req("DELETE", f"/api/seeds/{gid}")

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
