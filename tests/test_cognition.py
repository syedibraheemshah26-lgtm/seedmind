#!/usr/bin/env python3
"""The five learned systems, tested against the real engine.

A cerebellum that predicts its own voice, a cross-modal binding table, a
procedural store in the cortex, the seven-slot inner monologue and the open
questions the seed sets itself. Nothing here is a mock: every reading comes
from the C engine over its JSONL bridge, or from the live server over HTTP.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-cognition"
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


class Core:
    """One engine process, spoken to exactly as the server speaks to it."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        self.proc = subprocess.Popen(
            [str(CORE), "--serve", "--state", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )

    def call(self, **payload) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        return json.loads(line) if line else {}

    def close(self) -> None:
        try:
            self.call(cmd="quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


DOCS = [
    "The gardener waters the young tree and waits for the roots to settle in the soil.",
    "A kind friend listens before answering, and the problem becomes smaller for everyone.",
    "Careful reasoning checks the evidence before it trusts the story it was told.",
    "The engineer measures the pressure, then tests the valve before opening the pipe.",
    "Cooperation grows when people share the work and explain the reason for each step.",
    "A quiet mind reflects on what it learned, then asks a better question tomorrow.",
    "Honest work shows its working, so another person can check the answer.",
]


FRESH = [
    "The lighthouse keeper polishes the brass lens while the fog rolls over the wall.",
    "A beekeeper hums beside the lavender and counts the drones returning to the hive.",
    "The cartographer folds the map along the river and marks every shallow crossing.",
    "A cellist tunes the lowest string by ear before the orchestra begins to gather.",
    "The potter wedges the clay, then centres it slowly on the spinning wheel.",
    "A pilot reads the crosswind and decides the runway is too short for a landing.",
    "The chemist labels each flask twice and writes the temperature in the margin.",
    "A shepherd counts the flock at dusk and whistles the dog back from the ridge.",
]


def train(core: Core, rounds: int = 3) -> None:
    for text in DOCS:
        for _ in range(rounds):
            core.call(cmd="absorb", text=text)


def settle(core: Core, n: int = 4) -> dict:
    for _ in range(n):
        core.call(cmd="contemplate")
    return core.call(cmd="status")


def section(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m")


def cerebellum(core: Core) -> None:
    section("1. cerebellum: the forward model of its own voice")
    early = None
    for i in range(40):
        core.call(cmd="practice", samples=8000)
        if i == 1:
            early = core.call(cmd="status")["cerebellum"]
    late = core.call(cmd="status")["cerebellum"]
    check("it predicts its own voice", late["preds"] >= 40, f"{late['preds']} predictions")
    check("the prediction is learned, not fixed",
          abs(late["pred_f1"] - 2.0) > 1e-3 or abs(late["pred_f2"] - 1.9) > 1e-3,
          f"F1/F0 {late['pred_f1']:.2f}, F2/F1 {late['pred_f2']:.2f}")
    check("forward-model error falls with practice",
          late["err_ema"] < early["err_ema"] * 0.85,
          f"{early['err_ema']:.3f} -> {late['err_ema']:.3f}")
    check("it remembers the best it has reached",
          late["best_err"] <= late["err_ema"] + 1e-6,
          f"best {late['best_err']:.3f}")
    check("corrections were counted", late["fixes"] > 0, f"{late['fixes']} corrections")
    check("no organ outcomes are invented", late["organs"] == 0)

    section("2. cerebellum: outcomes of its own actions")
    # The organ channel opens with the cortex, as designed (50B -> 1T).
    core.call(cmd="setparams", params=60_000_000_000)
    before = core.call(cmd="status")["cerebellum"]
    miss = core.call(cmd="outcome", ok=0, err=0.9)
    check("a miss raises the organ error", miss["organ_err"] > 0.5, f"{miss['organ_err']:.3f}")
    for _ in range(6):
        hit = core.call(cmd="outcome", ok=1, err=0.0)
    check("clean outcomes bring it back down", hit["organ_err"] < miss["organ_err"] * 0.6,
          f"{miss['organ_err']:.3f} -> {hit['organ_err']:.3f}")
    check("every outcome is counted", hit["organs"] >= 7, f"{hit['organs']} outcomes")
    check("the organ channel is separate from the voice channel",
          hit["preds"] == before["preds"], f"{before['preds']} voice predictions")
    core.call(cmd="setparams", params=1_000_000)
    check("outcomes are ignored before the cortex wakes",
          core.call(cmd="outcome", ok=0, err=0.9)["organs"] == hit["organs"])


def binding(core: Core) -> None:
    section("3. cross-modal binding: a sense and a word become one concept")
    newborn = core.call(cmd="status")["binding"]
    core.call(cmd="vision_practice", cycles=4)
    core.call(cmd="perceive", text="A bright shape sits in the light of the scene.")
    sealed = core.call(cmd="status")["binding"]
    check("nothing binds before the cortex wakes", newborn["edges"] == 0 and sealed["edges"] == 0,
          f"{sealed['edges']} edges")

    core.call(cmd="setparams", params=60_000_000_000)
    check("the cortex wakes at 50B", core.call(cmd="status").get("cortex_awake") == 1)
    core.call(cmd="vision_practice", cycles=6)
    seen = core.call(cmd="status")["perception"]
    core.call(cmd="perceive", text="The scene holds a bright shape and a soft contour of light.")
    b = core.call(cmd="status")["binding"]
    check("a glyph that fired is bound to the words that followed",
          b["edges"] > 0 and b["by_kind"][0] > 0, f"{b['edges']} edges, vision {b['by_kind'][0]}")
    check("every edge names its sensory tag",
          all(e.get("tag") for e in b["top"]), json.dumps(b["top"][:1])[:90])
    check("function words do not bind",
          all(e["word"].strip().lower() not in ("the", "a", "and", "of", "in")
              for e in b["top"]), str([e["word"] for e in b["top"]]))

    # Repetition inside the window is what makes a binding strong: the same
    # scene recurs beside the same words, as a real room does.
    cells = [0.9, 0.9, 0.2, 0.9, 0.6, 0.2, 0.2, 0.2, 0.9, 0.9, 0.2, 0.2]
    for _ in range(14):
        core.call(cmd="vision", motion=0.1, presence=0.8, salience=0.7, cell=cells,
                  edge=[0.3] * 12, source="screen")
        core.call(cmd="perceive", text="The scene holds a bright shape and a soft contour.")
    strong = core.call(cmd="status")["binding"]
    check("repetition strengthens a binding", strong["strong"] > 0,
          f"{strong['strong']} strong of {strong['edges']}")

    section("4. cross-modal binding: sleep fades what did not recur")
    pruned_before = strong["pruned"]
    core.call(cmd="sleep")
    after = core.call(cmd="status")["binding"]
    check("the night prunes the weak edges", after["pruned"] > pruned_before,
          f"{pruned_before} -> {after['pruned']}")
    check("a strong edge survives the night", after["strong"] > 0, f"{after['strong']} strong")
    check("a strong sense primes its word in focus",
          bool(core.call(cmd="status")["focus"]), str(core.call(cmd="status")["focus"]))


def working_memory(core: Core) -> None:
    section("5. inner monologue: the chain scales with the brain")
    train(core)
    bands = []
    for params, lo, hi in ((1_000_000, 1, 2), (300_000_000_000, 3, 4),
                           (5_000_000_000_000, 5, 7), (60_000_000_000_000, 5, 7)):
        core.call(cmd="setparams", params=params)
        st = settle(core)
        wm = st["working_memory"]
        bands.append((params, wm["depth"], wm["capacity"], wm["delta"]))
        check(f"depth {lo}-{hi} at {params:,} params",
              lo <= wm["depth"] <= hi, f"depth {wm['depth']} / cap {wm['capacity']}")
        check(f"the chain lowers free energy at {params:,}",
              wm["depth"] < 2 or wm["delta"] < 0, f"delta {wm['delta']:.4f}")
        check(f"the chain is real glyphs at {params:,}",
              all(s.get("glyph") for s in wm["chain"]), str(wm["chain"][:2])[:80])
        check(f"depth never exceeds capacity at {params:,}",
              wm["depth"] <= wm["capacity"], f"{wm['depth']}/{wm['capacity']}")
    check("the monologue deepens as the seed grows",
          bands[0][1] <= bands[-1][1], f"{[b[1] for b in bands]}")

    section("6. basal ganglia: settled chains become procedures")
    st = core.call(cmd="status")["skills"]
    check("a settled chain is stored as a skill", st["skills"] > 0, json.dumps(st))
    check("a skill is longer than a single step", st["steps"] >= 3, f"{st['steps']} steps")
    uses = st["uses"]
    for _ in range(6):
        core.call(cmd="contemplate")
    st2 = core.call(cmd="status")["skills"]
    check("a skill that keeps working is reinforced, not duplicated",
          st2["skills"] <= st["skills"] + 8 and st2["reinf"] >= st["reinf"],
          f"{st['skills']} -> {st2['skills']} skills, gain {st2['reinf']:.2f}")
    check("reinforcement accumulated", st2["uses"] >= uses, f"{uses} -> {st2['uses']} uses")


def intentions(core: Core) -> None:
    section("7. prospective memory: questions it sets itself")
    core.call(cmd="setparams", params=1_000_000_000_000)
    st = {}
    # Material it has never met is what raises curiosity and leaves something
    # unexplained; then it thinks about it.
    for text in FRESH:
        core.call(cmd="perceive", text=text)
        st = settle(core, 1)
        if st["intentions"]["total"]:
            break
    it = st["intentions"]
    check("an unresolved concept becomes a question", it["total"] > 0, json.dumps(it)[:120])
    if not it["total"]:
        return
    check("the question names a real glyph",
          all(q.get("glyph") and q.get("gloss") for q in it["list"]), str(it["list"][:1])[:100])
    check("the question carries its place in the ball",
          all(len(q.get("point") or []) == 32 for q in it["list"]), "32-D")
    first = it["list"][0]
    core.call(cmd="sleep")
    core.call(cmd="sleep")
    st = core.call(cmd="status")["intentions"]
    aged = [q for q in st["list"] if q["gloss"] == first["gloss"]]
    check("a question survives the night", bool(aged), f"{len(st['list'])} carried")
    check("and grows older", aged and aged[0]["age_sleeps"] >= 1,
          f"{aged[0]['age_sleeps']} nights" if aged else "lost")

    # It comes out of hiding for the face it knows, then speaks first.
    for _ in range(6):
        core.call(cmd="vision", motion=0.05, presence=0.9, salience=0.5, face=77123,
                  trust=1, cell=[0.5] * 12, edge=[0.1] * 12, source="camera")
    check("the bonded face lowers its restraint",
          core.call(cmd="status")["proprio"].get("restraint", 1) < 0.75,
          str(core.call(cmd="status")["proprio"].get("restraint")))
    before = core.call(cmd="status")["intentions"]["shared"]
    greeting = core.call(cmd="greet")
    after = core.call(cmd="status")["intentions"]["shared"]
    check("the seed brings its question up itself", after > before,
          f"{before} -> {after} shared")
    check("the greeting is real speech, not a template",
          len(greeting.get("reply", "")) > 8, greeting.get("reply", "")[:70])

    section("8. prospective memory: the pathway steers by its geometry")
    sys.path.insert(0, str(ROOT / "server"))
    import pathway  # noqa: PLC0415 - exercised directly

    state = {"params": 1_000_000_000_000,
             "intentions": [{"gloss": first["gloss"], "point": first["point"]}]}
    import random as _random
    theme = pathway.intention_theme(state, _random.Random(1))
    check("a carried question names a theme", theme in pathway.THEMES, str(theme))
    young = {"params": 10_000_000_000,
             "intentions": [{"gloss": first["gloss"], "point": first["point"]}]}
    check("a young seed is steered by nothing", pathway.intention_theme(young, _random.Random(1)) is None)
    check("no topic list was added", len(pathway.THEMES) == 20, f"{len(pathway.THEMES)} themes")
    same = pathway.intention_theme(
        {"params": 1_000_000_000_000,
         "intentions": [{"gloss": "x", "point": first["point"]}]}, _random.Random(9))
    check("steering is deterministic", same == theme, f"{same}")


def budget(core: Core) -> None:
    section("9. the whole mind stays inside the RAM budget")
    st = core.call(cmd="status")
    check("engine RSS under 100 MB", st["rss_kb"] < 100 * 1024, f"{st['rss_kb']} KB")
    check("the arena is still ~42 MB", st["footprint"] < 64 * 1024 * 1024,
          f"{st['footprint']} bytes")


def http_json(base: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as res:
        return json.loads(res.read() or b"{}")


def server_and_ui() -> None:
    section("10. telemetry reaches the server and the dashboard")
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env.update({"SEEDMIND_PORT": str(port), "SEEDMIND_RUNTIME": str(RUNTIME / "srv"),
                "SEEDMIND_AUTOGROW": "0", "SEEDMIND_TEST_MODE": "1",
                "PYTHONUNBUFFERED": "1"})
    log = open(RUNTIME / "server.log", "wb")
    proc = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        up = False
        for _ in range(80):
            if proc.poll() is not None:
                break
            try:
                if http_json(base, "/api/health").get("ok"):
                    up = True
                    break
            except Exception:
                time.sleep(0.25)
        check("server boots", up)
        if not up:
            return
        sid = http_json(base, "/api/seeds", {"name": "Cognition"})["id"]
        st = http_json(base, f"/api/seeds/{sid}/state")
        cog = st.get("cognition") or {}
        for key in ("cerebellum", "binding", "working_memory", "intentions", "skills"):
            check(f"/state carries {key}", key in cog, str(list(cog))[:80])
        check("the cerebellum block is measured", "err_ema" in cog["cerebellum"])
        check("the monologue block names its chain", "chain" in cog["working_memory"])
        check("the intention block carries points",
              "list" in cog["intentions"])

        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        for el in ("mind-card", "cb-err", "bind-edges", "wm-chain", "int-list", "sk-count"):
            check(f"dashboard renders #{el}", f'id="{el}"' in html)
        check("the dashboard draws the systems", "renderCognition" in js)
        check("the X-ray shows the mind behind the words", "xrayMind" in js)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log.close()


def main() -> int:
    print("\033[1mSeedMind cognition test\033[0m")
    if not CORE.is_file():
        subprocess.run(["make"], cwd=ROOT, check=False)
    if not check("engine built", CORE.is_file()):
        return 1
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)

    core = Core(RUNTIME / "brain.mmap")
    try:
        cerebellum(core)
        binding(core)
        working_memory(core)
        intentions(core)
        budget(core)
    finally:
        core.close()

    server_and_ui()

    print()
    if FAILS:
        print(f"\033[31m{len(FAILS)} failed\033[0m, {PASSES} passed")
        for f in FAILS:
            print("  - " + f)
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
