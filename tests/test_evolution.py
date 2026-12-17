#!/usr/bin/env python3
"""Self-evolution test suite.

A mind that rewires itself, and a pause that is its own. Covers:

1. The cortex is no longer seven fixed trunks: dense wedges become anchors of
   their own, so the live map grows past 7 anchors and 153 sub-clusters.
2. The same organ folds itself back: after a long forgetting the promoted
   anchors are merged or pruned and the innate seven are all that remain.
3. The split threshold follows density instead of a constant.
4. Auto-pause: offline with the debt paid and nothing queued, the seed stops
   ticking; new local material wakes it; the companion can switch the rule off.
5. Organogenesis: the seed measures its own bottleneck, writes an organ for it,
   passes it through the Heart and the sandbox, and attaches it. It is paced,
   and the organ really runs.
6. Everything survives a restart: organs, params, cortex counters.
"""
from __future__ import annotations

import json
import os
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
RUNTIME = ROOT / "runtime" / "test-evolution"
PY = sys.executable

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
            with urllib.request.urlopen(request, timeout=60) as res:
                return res.status, json.loads(res.read() or b"{}")
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            try:
                return exc.code, json.loads(payload or b"{}")
            except Exception:
                return exc.code, {"error": payload.decode("utf-8", "replace")}


def wait_health(client: Client, proc: subprocess.Popen, timeout: float = 25.0) -> bool:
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
        time.sleep(0.2)
    return False


def bench(rounds: int, nights: int) -> dict:
    out = subprocess.run(
        [str(CORE), "--cortexbench", str(rounds), "--cortex-nights", str(nights),
         "--cortex-max", "2000000000"],
        capture_output=True, text=True, timeout=300,
    )
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if not line:
        raise RuntimeError(f"bench failed: {out.stderr[:400]}")
    return json.loads(line[-1])


def boot(port: int, env_extra: dict) -> subprocess.Popen:
    env = dict(os.environ)
    env.update(
        SEEDMIND_RUNTIME=str(RUNTIME),
        SEEDMIND_PORT=str(port),
        SEEDMIND_TEST_MODE="1",
        SEEDMIND_WEB_FIXTURES="1",
    )
    env.update(env_extra)
    return subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def engine_tests() -> None:
    print("\n\033[1m1. the map grows past the innate seven\033[0m")
    young = bench(6000, 0)["cortex"]
    grown = bench(6000, 20)["cortex"]
    check("a fresh organ starts at the seven innate anchors",
          young["trunks"] == 7, f"{young['trunks']} anchors")
    check("nights spawn anchors of its own",
          grown["trunks"] > 7 and grown["spawned"] > 0,
          f"{grown['trunks']} anchors, {grown['spawned']} grown")
    check("sub-clusters pass 153", grown["branches"] > 153, f"{grown['branches']} branches")
    labels = [t["label"] for t in grown["trunk_map"]]
    innate = [t["label"] for t in grown["trunk_map"] if t["innate"]]
    evolved = [t["label"] for t in grown["trunk_map"] if not t["innate"]]
    check("the seven innate anchors are still there",
          sorted(innate) == sorted(["language", "values", "code", "logic",
                                    "facts", "systems", "world"]), ",".join(innate))
    check("the grown anchors carry their own names", len(evolved) > 0,
          ", ".join(evolved[:6]))
    check("grown anchors hold words of their own",
          all(int(t["nodes"]) > 0 for t in grown["trunk_map"] if not t["innate"]),
          str([t["nodes"] for t in grown["trunk_map"] if not t["innate"]][:6]))
    check("no fixed ceiling of seven in the live map",
          len(labels) == grown["trunks"], f"{len(labels)} mapped")

    print("\n\033[1m2. the split threshold follows density\033[0m")
    dense = bench(6000, 0)["cortex"]
    empty = bench(2, 0)["cortex"]
    check("a dense organ splits sooner than an empty one",
          int(dense["split_at"]) < int(empty["split_at"]),
          f"dense {dense['split_at']} ({dense['nodes']} words) "
          f"< empty {empty['split_at']} ({empty['nodes']} words)")
    check("the curve is not a constant",
          int(empty["split_at"]) - int(dense["split_at"]) > 50,
          f"{empty['split_at']} -> {dense['split_at']}")

    print("\n\033[1m3. the map folds itself back\033[0m")
    old = bench(6000, 260)["cortex"]
    check("promoted anchors are folded or released",
          old["merged"] + old["pruned_roots"] > 0,
          f"{old['merged']} merged, {old['pruned_roots']} pruned")
    check("a forgotten organ returns to its innate anchors",
          old["trunks"] == 7 and old["nodes"] == 0,
          f"{old['trunks']} anchors, {old['nodes']} words")


def pause_tests(client: Client) -> str:
    print("\n\033[1m4. auto-pause when offline and idle\033[0m")
    _, made = client.req("POST", "/api/seeds", {"name": "Idle"})
    sid = made.get("id", "")
    check("seed created", bool(sid), sid)
    _, st = client.req("GET", f"/api/seeds/{sid}/state")
    check("auto-pause is on by default", st["offline"]["auto"] is True)
    check("the seed knows it has no network", st["offline"]["online"] is False)
    # Empty the shelf: with local corpora still unread there is real work to do
    # and the seed must not pause.
    for path in list(st["stream"]["paths"]):
        client.req("POST", f"/api/seeds/{sid}/stream",
                   {"do": "drop_path", "value": path})
    paused = False
    deadline = time.time() + 25
    while time.time() < deadline:
        _, st = client.req("GET", f"/api/seeds/{sid}/state")
        if st["offline"]["paused"]:
            paused = True
            break
        time.sleep(0.4)
    check("it pauses itself once offline with nothing to read", paused)
    _, off = client.req("POST", f"/api/seeds/{sid}/offline")
    check("the pause is its own judgement, not the companion's",
          off["idle"] is True and off["queue"] == 0, json.dumps(off["digest"])[:90])
    check("a paused seed reports why", st["offline"]["since"] >= 0)

    lex_before = int(st["lex_count"])
    client.req("POST", f"/api/seeds/{sid}/stream", {
        "do": "paste", "title": "bridge",
        "text": "A passage about building a small bridge together: measure the gap, "
                "cut the timber, test the joints, and trust the neighbours who check "
                "your work with care, honesty and gentle curiosity.",
        "domain": "language",
    })
    woke = False
    deadline = time.time() + 25
    while time.time() < deadline:
        _, st = client.req("GET", f"/api/seeds/{sid}/state")
        if int(st["lex_count"]) > lex_before:
            woke = True
            break
        time.sleep(0.3)
    check("new local material wakes it and it reads it", woke,
          f"{lex_before} -> {st.get('lex_count')} symbols")

    print("\n\033[1m5. the companion can switch the rule off\033[0m")
    client.req("POST", f"/api/seeds/{sid}/config", {"auto_pause_offline": False})
    _, st = client.req("GET", f"/api/seeds/{sid}/state")
    check("the switch is remembered", st["offline"]["auto"] is False)
    still = True
    for _ in range(8):
        time.sleep(0.5)
        _, st = client.req("GET", f"/api/seeds/{sid}/state")
        if st["offline"]["paused"]:
            still = False
            break
    check("with the rule off it keeps living offline", still)
    client.req("POST", f"/api/seeds/{sid}/config", {"auto_pause_offline": True})
    return sid


def organ_tests(client: Client) -> str:
    print("\n\033[1m6. the seed grows an organ of its own\033[0m")
    _, made = client.req("POST", "/api/seeds", {"name": "Grower"})
    sid = made.get("id", "")
    check("seed created", bool(sid), sid)
    client.req("POST", f"/api/seeds/{sid}/stream", {
        "do": "paste", "title": "numbers",
        "text": "The measured sum 3 + 6 = 9 and 12 - 4 = 8. Twice 21 is 42. "
                "A proof of 7 + 5 = 12 needs evidence, because 16 - 9 = 7 and "
                "100 / 4 = 25. Data: 33, 44, 55, 66, 77, 88. Also 2x + 6 = 0.",
        "domain": "math",
    })
    for _ in range(4):
        client.req("POST", f"/api/seeds/{sid}/tick", {})
    _, st = client.req("GET", f"/api/seeds/{sid}/state")
    check("the seed has measurements to judge itself by",
          int(st.get("numbers", 0)) > 0 or int(st.get("rule_count", 0)) > 0,
          f"numbers {st.get('numbers')}, rules {st.get('rule_count')}")
    code, grown = client.req("POST", f"/api/seeds/{sid}/grow_organ", {})
    check("it grows an organ without being asked", code == 200 and grown.get("ok") is True,
          str(grown.get("kind") or grown.get("reason"))[:80])
    check("the organ comes from a measured bottleneck",
          bool(grown.get("bottleneck")), str(grown.get("bottleneck"))[:80])
    check("the organ passed its own tests in the sandbox",
          str(grown.get("tests")) == "OK", str(grown.get("tests"))[:40])
    organ = grown.get("organ") or {}
    check("the organ is registered in the body", bool(organ.get("name")), organ.get("name", ""))
    check("its purpose is the gap it closed",
          "solve" in str(organ.get("purpose", "")) or "check" in str(organ.get("purpose", ""))
          or "split" in str(organ.get("purpose", ""))
          or "compress" in str(organ.get("purpose", ""))
          or "link" in str(organ.get("purpose", "")), str(organ.get("purpose"))[:60])

    _, st = client.req("GET", f"/api/seeds/{sid}/state")
    og = st.get("organogenesis") or {}
    check("the body counts what it grew", int(og.get("grown", 0)) >= 1, str(og.get("grown")))
    check("the growth is in its own record",
          any(o.get("kind") == grown.get("kind") for o in og.get("organs", [])),
          str([o.get("kind") for o in og.get("organs", [])]))

    code2, second = client.req("POST", f"/api/seeds/{sid}/grow_organ", {})
    check("growth is paced by nights, not by asking", second.get("waiting") is True,
          str(second)[:80])

    if organ.get("name"):
        _, ran = client.req("POST", f"/api/seeds/{sid}/organs/run",
                            {"name": organ["name"], "input": "a | !a"})
        check("the grown organ really runs", bool(ran.get("ok")) and ran.get("exit") == 0,
              str(ran.get("output", ""))[:70].strip())
    return sid


def restart_tests(client: Client, port: int, proc: subprocess.Popen,
                  sid: str, kind: str) -> None:
    print("\n\033[1m7. everything survives a restart\033[0m")
    _, before = client.req("GET", f"/api/seeds/{sid}/state")
    stop(proc)
    proc2 = boot(port, {"SEEDMIND_AUTOGROW": "0", "SEEDMIND_OFFLINE": "1"})
    try:
        check("server comes back", wait_health(client, proc2))
        _, after = client.req("GET", f"/api/seeds/{sid}/state")
        # Same seed, not a fresh one: the id and name are what make it the same
        # life. Mass may tick up if a passage was absorbed in the restart
        # window, so it must not shrink and must not be reset.
        check("the seed is the same seed",
              after.get("id") == sid
              and int(after.get("params", 0)) >= int(before.get("params", 0)),
              f"{before.get('params')} -> {after.get('params')}")
        check("its organs are still attached",
              any(o.get("kind") == kind for o in (after.get("organogenesis") or {}).get("organs", [])),
              str([o.get("kind") for o in (after.get("organogenesis") or {}).get("organs", [])]))
        check("its cortex counters are intact",
              int((after.get("cortex") or {}).get("nodes", 0))
              == int((before.get("cortex") or {}).get("nodes", 0)),
              f"{(before.get('cortex') or {}).get('nodes')} words")
        check("the pause rule is remembered",
              (after.get("offline") or {}).get("auto") is True)
    finally:
        stop(proc2)


def ui_tests() -> None:
    print("\n\033[1m8. the dashboard shows the living map\033[0m")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    check("no hardcoded seven in the cortex card", "c.trunks || 7" not in js)
    check("the anchor list is rendered from the engine", "cx-anchors" in html
          and "renderAnchors" in js)
    check("the reshaping is visible", "cx-reshape" in html and "spawned" in js)
    check("the offline pause is visible", "offline-badge" in html and "offline" in js)
    check("the companion can toggle it", "autopause" in html and "auto_pause_offline" in js)
    check("self-grown organs are listed", "org-grown" in html and "organogenesis" in js)


def main() -> int:
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    if not CORE.is_file():
        print("bin/seedmind-core is missing: run make first")
        return 2

    engine_tests()

    port = free_port()
    proc = boot(port, {"SEEDMIND_AUTOGROW": "1", "SEEDMIND_OFFLINE": "1",
                       "SEEDMIND_TICK": "0.15"})
    client = Client(f"http://127.0.0.1:{port}")
    try:
        check("server boots", wait_health(client, proc), client.base)
        pause_tests(client)
        grower = organ_tests(client)
        _, st = client.req("GET", f"/api/seeds/{grower}/state")
        kind = ((st.get("organogenesis") or {}).get("organs") or [{}])[-1].get("kind", "")
        restart_tests(client, port, proc, grower, kind)
    finally:
        stop(proc)

    ui_tests()

    print()
    if FAILS:
        print(f"\033[31m{len(FAILS)} failed\033[0m, {PASSES} passed")
        for name in FAILS:
            print(f"  - {name}")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
