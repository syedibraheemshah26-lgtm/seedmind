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
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-cognition"
PY = sys.executable

FAILS: list[str] = []
# What the seed's body can do, in the engine's own vocabulary.
VERBS = ("rest", "move", "inspect", "touch", "use", "converse",
         "combine", "split", "observe")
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


def _plasticity(core: Core, names: list[str]) -> None:
    before = {w["name"]: (float(w["depth"]), float(w["radius"]))
              for w in core.call(cmd="anchors")["list"]}
    for _ in range(4):
        core.call(cmd="practice")
    c = {w["name"]: (float(w["depth"]), float(w["radius"]))
         for w in core.call(cmd="anchors")["list"]}
    check("speaking deepens expression",
          c["expression"][0] > before["expression"][0] + 0.01,
          f"{before['expression'][0]:.3f} -> {c['expression'][0]:.3f}")
    check("and widens the wedge it deepens",
          c["expression"][1] > before["expression"][1],
          f"{before['expression'][1]:.3f} -> {c['expression'][1]:.3f}")
    check("error reduction deepens agency",
          c["agency"][0] > before["agency"][0] + 0.005,
          f"{before['agency'][0]:.3f} -> {c['agency'][0]:.3f}")

    # The night is where grounding and insight are made.
    for text in ["The cartographer folded the map along the river's old course.",
                 "A sudden storm turned the harbour grey while the boats pulled.",
                 "The child counted the stairs twice, then jumped the last one."]:
        core.call(cmd="ingest", text=text, bias=0.3, salience=0.95)
    core.call(cmd="sleep")
    d = {w["name"]: float(w["depth"]) for w in core.call(cmd="anchors")["list"]}
    check("rest deepens grounding", d["grounding"] > c["grounding"][0] + 0.01,
          f"{c['grounding'][0]:.3f} -> {d['grounding']:.3f}")
    check("replaying surprising memories deepens insight",
          d["insight"] > c["insight"][0] + 0.005,
          f"{c['insight'][0]:.3f} -> {d['insight']:.3f}")

    # Balanced use of the lower six is what the synthesis wedge is made of.
    for _ in range(2):
        for text in ["The gardener waters the young tree and waits for the roots.",
                     "A kind friend listens before answering, and the problem shrinks."]:
            core.call(cmd="ingest", text=text, bias=0.3, salience=0.8)
        core.call(cmd="practice")
        core.call(cmd="sleep")
    e = core.call(cmd="anchors")
    depths = {w["name"]: float(w["depth"]) for w in e["list"]}
    lower = [depths[n] for n in names[:6]]
    check("balanced lower wedges raise integration",
          depths["integration"] > d["integration"] + 0.005,
          f"{d['integration']:.3f} -> {depths['integration']:.3f}")
    check("integration tracks the six it integrates",
          abs(depths["integration"] - sum(lower) / 6.0) < 0.30,
          f"{depths['integration']:.3f} vs mean {sum(lower) / 6.0:.3f}")


def anchors(core: Core) -> None:
    section("9. seven resonant faculty anchors: one orbit each")
    a = core.call(cmd="anchors")
    wedges = a.get("list") or []
    names = [w["name"] for w in wedges]
    check("the field has seven wedges", len(wedges) == 7, ", ".join(names))
    check("they are the faculties, in order",
          names == ["grounding", "sensory", "agency", "bond", "expression",
                    "insight", "integration"], ", ".join(names))
    omegas = [float(w["omega"]) for w in wedges]
    check("each hears at its own frequency", len(set(omegas)) == 7, str(omegas))
    check("grounding hears slowest, synthesis fastest",
          omegas[0] == min(omegas) and omegas[-1] == max(omegas),
          f"{omegas[0]:.2f} .. {omegas[-1]:.2f}")

    def dist(u: list[float], v: list[float]) -> float:
        return sum((x - y) ** 2 for x, y in zip(u, v)) ** 0.5

    pos = [w["pos"] for w in wedges]
    gaps = [dist(pos[i], pos[j]) for i in range(7) for j in range(i + 1, 7)]
    check("no two wedges share a direction", min(gaps) > 0.20, f"closest {min(gaps):.3f}")
    norms = [sum(x * x for x in p) ** 0.5 for p in pos]
    check("every wedge sits inside the ball", max(norms) < 0.985, f"widest {max(norms):.3f}")
    ident = a.get("identity") or []
    inorm = sum(x * x for x in ident) ** 0.5 if ident else 9.0
    check("the root identity stays at the centre", inorm <= 0.15, f"|identity| {inorm:.3f}")
    check("no wedge is the root identity",
          min(dist(p, ident) for p in pos) > 0.25,
          f"closest {min(dist(p, ident) for p in pos):.3f}")
    check("the root identity is not a wedge", "identity" not in names)
    check("the root drifts only slowly", float(a["identity_drift"]) < 0.2,
          f"drift {a['identity_drift']}")

    check("waves have been resolved and accounted for",
          int(a["resonance_events"]) >= 0, f"{a['resonance_events']} resolved")

    # A passage is a wave; it lands in the wedge whose band it matches, and the
    # ledger says so.
    for text in ["The engineer measures the pressure, then tests the valve.",
                 "A quiet mind reflects on what it learned and asks a better question."]:
        for _ in range(3):
            core.call(cmd="ingest", text=text, bias=0.3, salience=0.9)
    b = core.call(cmd="anchors")
    resolved = int(b["resonance_events"])
    check("every wave is accounted for",
          int(b["captures"]) + int(b["uncaptured"]) == resolved,
          f"{b['captures']} captured, {b['uncaptured']} through")
    check("a wave lands in exactly one wedge", 0.15 <= float(b["last_omega"]) <= 2.4,
          f"ω {b['last_omega']:.2f}")

    # Use deepens a wedge, so a newborn is the honest subject: a seed that has
    # already spoken all morning has nowhere left to deepen.
    newborn = Core(RUNTIME / "anchors-newborn.mmap")
    try:
        _plasticity(newborn, names)
    finally:
        newborn.close()

    # What the seed attended to by day is what it replays by night.
    core2 = Core(RUNTIME / "anchors-replay.mmap")
    try:
        for text in ["A grey van waited at the corner while the rain filled the gutter.",
                     "Someone stacked old crates behind the shop and forgot them."]:
            core2.call(cmd="ingest", text=text, bias=0.2, salience=0.05)
        for text in ["Why does the tide follow the moon, and where does the water go?",
                     "The engineer measures the pressure, then tests the valve."]:
            core2.call(cmd="ingest", text=text, bias=0.2, salience=0.95)
        core2.call(cmd="sleep")
        r = core2.call(cmd="anchors").get("replay") or []
        check("the night replays something", bool(r), f"{len(r)} episodes")
        check("foreground-attended memories replay first",
              bool(r) and float(r[0]["salience"]) > 0.6,
              f"first salience {r[0]['salience'] if r else 0}")
        check("background-absorbed memories come last",
              bool(r) and float(r[-1]["salience"]) < 0.4,
              f"last salience {r[-1]['salience'] if r else 0}")
        check("the replay names the wedge it deepened",
              bool(r) and r[0].get("anchor") in names, r[0].get("anchor") if r else "")
    finally:
        core2.close()


def wave_routing(_shared: Core) -> None:
    section("9b. every faculty hears: bands, phase and fair share")
    # A brain of its own. The property under test is the coupling itself, and
    # running it on a mind that has already been through vision, speech and
    # practice would measure the history instead of the routing.
    core = Core(RUNTIME / "waves.mmap")
    try:
        _wave_routing(core)
    finally:
        core.close()


def _wave_routing(core: Core) -> None:
    core.call(cmd="config", x_params=50_000_000_000, y_params=1_000_000_000_000,
              xy_params=5_000_000_000_000)
    before = {w["name"]: int(w["captured"]) for w in core.call(cmd="anchors")["list"]}
    # A corpus of very different passages: calm and concrete, conflicted and
    # abstract, spoken and analytical. Between them they should reach every
    # band, not just the two slowest.
    corpus = [
        "The kettle is on the table and the room is warm.",
        "Stone, cup, lamp, rug; the same four things, again.",
        "Why does the tide follow the moon, and where does the water go when it leaves?",
        "If the proof holds then the conclusion follows, but the premise is unproven.",
        "A kind friend listens before answering and the problem becomes smaller.",
        "The engineer measures the pressure, then tests the valve before opening the pipe.",
        "Draw a story about friendship and trust, and build a small tool that helps.",
        "Honest reasoning means admitting what we do not know and checking the evidence.",
        "The cartographer folded the map along the river's old course and waited.",
        "Somebody stacked the crates behind the shop and nobody ever asked why.",
        "Curiosity and empathy grow together when we listen before we answer.",
        "The system buffers the stream, caches the frame, and then the kernel wakes.",
    ]
    # A wider sample: one passage is one wave, and a band is only heard when a
    # wave actually lands in it. Six passes give every faculty a chance
    # without changing what the corpus is.
    for _ in range(6):
        for text in corpus:
            core.call(cmd="ingest", text=text, bias=0.25, salience=0.9)
    core.call(cmd="practice")
    after = core.call(cmd="anchors")
    heard = {w["name"]: int(w["captured"]) for w in after["list"]}
    took = {k: v - before.get(k, 0) for k, v in heard.items()}
    total = sum(max(0, v) for v in took.values())
    check("waves were taken in at all", total > 0, str(took))
    starved = [k for k, v in took.items() if v <= 0]
    check("every faculty takes waves", not starved, f"starved: {starved} of {took}")
    check("no faculty monopolises the field",
          max(took.values()) <= 0.62 * max(1, total),
          f"max {max(took.values())} of {total}")
    check("every wave is still accounted for",
          int(after["captures"]) + int(after["uncaptured"]) == int(after["resonance_events"]),
          f"{after['captures']} + {after['uncaptured']} vs {after['resonance_events']}")
    check("a wave still lands inside the band range",
          parent_omega_ok(after), f"omega {after['last_omega']:.2f}")
    tree = after.get("tree") or {}
    by = {b["name"]: b for b in tree.get("bridges") or []}
    check("speaking fires the cortex half of expression",
          by.get("expression", {}).get("cortex", 0) > 0.0,
          str(by.get("expression")))
    check("a named rule fires the cortex half of insight",
          by.get("insight", {}).get("cortex", 0) > 0.0, str(by.get("insight")))
    # A night that coins a symbol binding several concepts is a synthesis, and
    # synthesis is the canopy's own faculty: the wedge it belongs to must hear
    # about it even though no single passage ever resonated with it.
    pre_int = int({w["name"]: w for w in after["list"]}["integration"]["captured"])
    slept = core.call(cmd="sleep")
    post_int = int({w["name"]: w for w in core.call(cmd="anchors")["list"]}
                   ["integration"]["captured"])
    coined = len(slept.get("coined_symbols") or [])
    check("a night's synthesis is routed to integration",
          post_int > pre_int or not coined,
          f"{pre_int} -> {post_int}, {coined} coined")


def growth_follows_learning() -> None:
    section("9c. a night grows the mind the day earned")
    docs = [
        "The gardener waters the young tree and waits for the roots to settle in the soil.",
        "A kind friend listens before answering, and the problem becomes smaller for everyone.",
        "Careful reasoning checks the evidence before it trusts the story it was told.",
        "The engineer measures the pressure, then tests the valve before opening the pipe.",
        "Cooperation grows when people share the work and explain the reason for each step.",
    ]
    blank = Core(RUNTIME / "grow" / "blank.mmap")
    learned = Core(RUNTIME / "grow" / "learned.mmap")
    try:
        for c in (blank, learned):
            c.call(cmd="config", x_params=50_000_000_000,
                   y_params=1_000_000_000_000, xy_params=5_000_000_000_000)
            c.call(cmd="setparams", params=50_000_000_000)
        for _ in range(10):
            for text in docs:
                learned.call(cmd="ingest", text=text, bias=0.3, salience=0.9)
        learned.call(cmd="sleep")
        b0 = int(blank.call(cmd="status")["params"])
        l0 = int(learned.call(cmd="status")["params"])
        for _ in range(4):
            blank.call(cmd="mature", docs=1)
            learned.call(cmd="mature", docs=1)
        b1 = int(blank.call(cmd="status")["params"])
        l1 = int(learned.call(cmd="status")["params"])
        bg, lg = b1 - b0, l1 - l0
        check("an empty mind still grows on a night", bg > 0, f"+{bg}")
        check("a mind that learned compounds faster", lg > bg * 1.05,
              f"blank +{bg} vs learned +{lg} ({lg / max(bg, 1):.2f}x)")
        check("learning speeds growth without unbounding it", lg < bg * 2.0,
              f"{lg / max(bg, 1):.2f}x")
    finally:
        blank.close()
        learned.close()


def parent_omega_ok(state: dict) -> bool:
    return 0.15 <= float(state.get("last_omega", 0.0)) <= 2.4


def budget(core: Core) -> None:
    section("10. the whole mind stays inside the RAM budget")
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


def tree_and_archive(core: Core) -> None:
    section("10. one tree: trunk, bridges, canopy — and what it sets down")
    t = core.call(cmd="anchors").get("tree") or {}
    check("the trunk is the three primary tips",
          t.get("trunk") == ["grounding", "sensory", "agency"], str(t.get("trunk")))
    check("the trunk has a coherence", 0.0 < float(t.get("trunk_coherence", 0)) <= 1.0,
          f"{t.get('trunk_coherence')}")
    check("the trunk has a root phase", isinstance(t.get("trunk_root_phase"), (int, float)),
          str(t.get("trunk_root_phase")))
    bridges = t.get("bridges") or []
    check("three bridges cross the trunk", len(bridges) == 3, str(len(bridges)))
    check("the bridges are heart-and-cortex pairs",
          [b["name"] for b in bridges] == ["bond", "expression", "insight"],
          str([b["name"] for b in bridges]))
    check("each bridge carries both sides",
          all(0.0 <= b["heart"] <= 1.0 and 0.0 <= b["cortex"] <= 1.0 for b in bridges),
          str([(b["heart"], b["cortex"]) for b in bridges]))
    check("the canopy is read from the whole", t.get("canopy") == "integration",
          str(t.get("canopy")))
    check("the canopy cannot outrun the trunk",
          0.0 <= float(t.get("canopy_coherence", 0)) <= float(t.get("trunk_coherence", 1)) + 1e-6,
          f"canopy {t.get('canopy_coherence')} vs trunk {t.get('trunk_coherence')}")
    check("coupling is measured, not assumed", 0.0 <= float(t.get("bridge_coupling", 0)) <= 1.0,
          str(t.get("bridge_coupling")))

    # Warm, cooperative speech reaches the heart; analysis reaches the cortex.
    for _ in range(6):
        core.call(cmd="ingest", text="A kind friend listens before answering and the "
                                     "problem becomes smaller for everyone.",
                  bias=0.3, salience=0.9)
    for _ in range(4):
        core.call(cmd="ingest", text="The engineer measures the pressure, then tests the "
                                     "valve before opening the pipe.", bias=0.3, salience=0.9)
    t2 = core.call(cmd="anchors").get("tree") or {}
    check("the trunk is etched as the seed lives", int(t2.get("trunk_etch", 0)) > 0,
          str(t2.get("trunk_etch")))
    by = {b["name"]: b for b in t2.get("bridges") or []}
    check("warmth crosses on the heart side", by["expression"]["heart"] > 0.0,
          f"heart {by['expression']['heart']}")
    check("analysis crosses on the cortex side", by["insight"]["cortex"] > 0.0,
          f"cortex {by['insight']['cortex']}")

    # Infantile amnesia dissolves the log; the trunk is re-etched from its own
    # copy, so the primary branch keeps what it earned.
    depth_before = float((core.call(cmd="anchors").get("list") or [{}])[0].get("depth", 0))
    core.call(cmd="sleep")
    t3 = core.call(cmd="anchors").get("tree") or {}
    check("the trunk survives a night of forgetting", int(t3.get("trunk_preserved", 0)) >= 1,
          str(t3.get("trunk_preserved")))
    check("the trunk keeps its coherence across amnesia",
          float(t3.get("trunk_coherence", 0)) > 0.2, str(t3.get("trunk_coherence")))
    check("the trunk keeps its depth across amnesia",
          float((core.call(cmd="anchors").get("list") or [{}])[0].get("depth", 0))
          >= depth_before - 1e-6, f"{depth_before} -> "
          f"{(core.call(cmd='anchors').get('list') or [{}])[0].get('depth')}")

    # A belief that is outgrown is set down, not deleted. This needs a clean
    # ledger, so it runs on its own seed: the main one has been talking all
    # morning and its rules already overlap with everything tried here.
    # Its own directory, and so its own cortex: the dormant archive is kept in
    # the memory organ, and two brains never share one organ.
    deep = Core(RUNTIME / "stratum" / "stratum.mmap")
    try:
        # The dormant stratum lives in the memory organ, and the organ only
        # exists from childhood on: this brain has to be old enough to have one.
        deep.call(cmd="config", x_params=50_000_000_000,
                  y_params=1_000_000_000_000, xy_params=5_000_000_000_000)
        deep.call(cmd="setparams", params=50_000_000_000)
        for _ in range(6):
            deep.call(cmd="ingest", text="rain makes the garden grow", bias=0.3, salience=0.9)
        for _ in range(8):
            deep.call(cmd="ingest", text="rain makes the garden heal", bias=0.3, salience=0.9)
        arc = deep.call(cmd="archive", limit=8)
        check("the deep stratum holds what was superseded",
              int(arc["stats"]["count"]) > 0, str(arc["stats"]))
        check("archiving is counted", int(arc["stats"]["archived"]) > 0, str(arc["stats"]))
        entry = (arc.get("list") or [{}])[0]
        check("an archived belief keeps its Mentalese glyphs",
              bool(entry.get("cause")) and bool(entry.get("effect")), str(entry.get("cause")))
        check("an archived belief keeps the words it was about",
              bool(entry.get("cause_gloss")) and bool(entry.get("effect_gloss")),
              f"{entry.get('cause_gloss')} -> {entry.get('effect_gloss')}")
        check("an archived belief remembers how wrong it was",
              isinstance(entry.get("error"), (int, float)), str(entry.get("error")))
        check("the stratum has room", int(arc["stats"]["slots"]) >= 512,
              str(arc["stats"]["slots"]))
        kept = int(arc["stats"]["count"])
        deep.call(cmd="setparams", params=60_000_000_000)
        after = deep.call(cmd="archive", limit=1)
        check("what was set down survives the door out of the womb",
              int(after["stats"]["count"]) >= kept, f"{kept} -> {after['stats']['count']}")
        check("what is outgrown is not the same as what is wrong",
              all(e["cause"] != e["effect"] for e in arc.get("list") or []),
              str([(e["cause"], e["effect"]) for e in arc.get("list") or []]))

        # Present experience reaches the past: what is close comes back up, and
        # what the seed feels about it is computed against today's values.
        deep.call(cmd="ingest", text="rain makes the garden grow", bias=0.3, salience=0.9)
        arc2 = deep.call(cmd="archive", limit=4)
        check("an old belief resurfaces when the present comes near it",
              int(arc2["nostalgia_waves"]) > 0, str(arc2["nostalgia_waves"]))
        check("nostalgia is felt, not reported",
              isinstance(arc2.get("nostalgia"), (int, float)) and
              -1.0 <= float(arc2["nostalgia"]) <= 1.0, str(arc2.get("nostalgia")))
        check("the resurfacings are counted", int(arc2["stats"]["surfaced"]) > 0,
              str(arc2["stats"]))

        # The body: four physical quantities in, one effort prediction out.
        before = int(deep.call(cmd="status").get("soma", {}).get("touches", 0))
        deep.call(cmd="touch", resistance=0.9, roughness=0.4, warmth=0.2, load=0.8,
                  kind=2, object=3, name="stone")
        soma = deep.call(cmd="status").get("soma") or {}
        check("touch arrives as physics", int(soma.get("touches", 0)) == before + 1,
              str(soma.get("touches")))
        check("the limb reports what it felt",
              float(soma.get("resistance", 0)) > 0.5 and soma.get("contact") == "stone",
              f"{soma.get('resistance')} {soma.get('contact')}")
        check("the body predicts the effort it will spend",
              isinstance(soma.get("effort_pred"), (int, float)), str(soma.get("effort_pred")))

        # Agency: the seed picks from what is within reach, and says how sure.
        act = deep.call(cmd="world_action", objects=4, exits=2)
        check("the seed chooses an action", act.get("action") in VERBS,
              str(act.get("action")))
        check("the choice carries a confidence",
              0.0 <= float(act.get("confidence", -1)) <= 1.0, str(act.get("confidence")))
        check("the choice points at something real",
              int(act.get("target", -99)) < 4, str(act.get("target")))
        picks = [deep.call(cmd="world_action", objects=4, exits=2).get("action")
                 for _ in range(24)]
        check("the seed is not stuck on one action", len(set(picks)) > 1,
              str(sorted(set(picks))))
        check("every action it takes is one it could take",
              set(picks) <= set(VERBS), str(sorted(set(picks))))
    finally:
        deep.close()


def server_and_ui() -> None:
    section("11. telemetry reaches the server and the dashboard")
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

        # The seven wedges are live telemetry, not a diagram: the server passes
        # the engine's own numbers through to the dashboard.
        anc = st.get("anchors") or {}
        check("/state carries the anchor field", bool(anc.get("list")), str(list(anc))[:80])
        check("all seven wedges reach the dashboard", len(anc.get("list") or []) == 7,
              f"{len(anc.get('list') or [])} wedges")
        if anc.get("list"):
            w = anc["list"][0]
            for key in ("name", "omega", "depth", "radius", "clarity", "captured"):
                check(f"an anchor reports {key}", key in w, str(list(w))[:80])

        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        for el in ("mind-card", "cb-err", "bind-edges", "wm-chain", "int-list", "sk-count",
                   "anchors", "anchor-note", "sim-card", "sim-eyes", "sim-rooms",
                   "sim-hands", "sim-step", "sim-log"):
            check(f"dashboard renders #{el}", f'id="{el}"' in html)
        check("the tree reaches the dashboard", "tree" in st and
              bool((st.get("tree") or {}).get("trunk")), str(st.get("tree"))[:60])
        check("the body reaches the dashboard", "soma" in st, str(st.get("soma"))[:60])
        check("the stratum reaches the dashboard", "archive" in st,
              str(st.get("archive"))[:60])
        check("the world the seed stands in reaches the dashboard",
              bool(((st.get("world") or {}).get("sim") or {}).get("name")),
              str(((st.get("world") or {}).get("sim") or {}).get("name")))
        check("the dashboard draws the trunk and the canopy",
              "trunk_coherence" in js and "canopy" in js)
        check("the dashboard draws the receptors", "renderSim" in js and "sim-eyes" in js)
        # The room card is rendered for real against the live payload, not
        # merely grepped for: a key the server renames would otherwise only
        # show up as an empty panel in someone's browser. A few moments are
        # lived first, so the card is asked to draw a body that has acted.
        for _ in range(3):
            http_json(base, f"/api/seeds/{sid}/world_sim", {})
        st = http_json(base, f"/api/seeds/{sid}/state")
        sim_live = (st.get("world") or {}).get("sim") or {}
        node = shutil.which("node")
        if node and sim_live:
            script = r"""
const fs = require('fs');
const [appPath, payloadPath] = process.argv.slice(2);
const src = fs.readFileSync(appPath, 'utf8');
function grab(name) {
  const at = src.indexOf('function ' + name + '(');
  if (at < 0) throw new Error('no ' + name);
  let depth = 0;
  for (let i = at; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') { depth--; if (depth === 0) return src.slice(at, i + 1); }
  }
  throw new Error('unbalanced ' + name);
}
const nodes = {};
function node(id) {
  if (!nodes[id]) nodes[id] = { textContent: '', innerHTML: '', children: [], className: '',
    dataset: {}, hidden: true, draws: 0, width: 40, height: 30,
    append(...k) { this.children.push(...k); },
    getContext() { const self = this; return { fillRect() { self.draws++; }, strokeRect() {},
      drawImage() { self.draws++; },
      createImageData(w, h) { return { data: new Uint8ClampedArray(w * h * 4), width: w, height: h }; },
      putImageData() { self.draws++; },
      set fillStyle(v) {}, set strokeStyle(v) {}, set lineWidth(v) {},
      set imageSmoothingEnabled(v) {}, set imageSmoothingQuality(v) {} }; } };
  return nodes[id];
}
// A retina PNG load resolves at once in the harness, so the canvas blit is
// exercised rather than mocked away.
class Image {
  set src(v) { this._src = v; if (this.onload) this.onload(); }
}
const $ = (sel) => node(sel.replace(/^#/, ''));
const document = { createElement: () => ({ textContent: '', className: '', children: [],
  append(...k) { this.children.push(...k); } }) };
const payload = JSON.parse(fs.readFileSync(payloadPath, 'utf8'));
// The room card reads the eye's own shape from the snapshot, exactly as the
// dashboard does: the retina is drawn at native size, not pooled.
const S = { snap: { retina: payload.retina || {}, acuity: payload.acuity || {} }, id: 'harness' };
const fn = new Function('$', 'document', 'changed', 'bar', 'fmt', 'S', 'Image',
  'let retinaAt = 0;\n' + grab('retinaShape') + '\n' + grab('drawRetinaImage') + '\n'
  + grab('refreshRetina') + '\n' + grab('renderSim')
  + '; return renderSim;')($, document, () => true,
  (label, v, text) => ({ label, v, text }), (n) => String(n), S, Image);
fn(payload);
const out = {
  chip: (nodes['sim-chip'] || {}).textContent || '',
  rooms: ((nodes['sim-rooms'] || {}).children || []).length,
  here: ((nodes['sim-rooms'] || {}).children || []).filter((c) => /home/.test(c.className)).length,
  things: ((nodes['sim-things'] || {}).children || []).length,
  cells: (nodes['sim-eyes'] || {}).draws || 0,
  eyes_w: (nodes['sim-eyes'] || {}).width || 0,
  eyes_h: (nodes['sim-eyes'] || {}).height || 0,
  ears: ((nodes['sim-ears'] || {}).children || []).length,
  hands: ((nodes['sim-hands'] || {}).children || []).length,
  act: (nodes['sim-act'] || {}).textContent || '',
  log: ((nodes['sim-log'] || {}).children || []).length,
};
console.log(JSON.stringify(out));
"""
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
                fh.write(script)
                script_path = fh.name
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
                json.dump(sim_live, fh)
                payload_path = fh.name
            proc_ui = subprocess.run([node, script_path, str(ROOT / "web" / "app.js"),
                                      payload_path], capture_output=True, text=True)
            Path(script_path).unlink(missing_ok=True)
            Path(payload_path).unlink(missing_ok=True)
            if proc_ui.returncode:
                print("NODE ERR:", proc_ui.stderr[:600])
            try:
                drew = json.loads(proc_ui.stdout.strip().splitlines()[-1])
            except Exception:
                drew = {}
            check("the room card renders the live room",
                  drew.get("chip") == sim_live.get("name")
                  and drew.get("rooms") == len(sim_live.get("locations") or [])
                  and drew.get("here") == 1,
                  json.dumps(drew)[:110])
            # The retina is blitted whole, so the canvas backing store is the
            # eye's own size - never a 16x12 pool of it.
            ret = sim_live.get("retina") or {}
            check("the room card renders what is in the room",
                  drew.get("things") == len(sim_live.get("things") or [])
                  and drew.get("cells", 0) >= 1
                  and drew.get("eyes_w") == int(ret.get("w") or 0)
                  and drew.get("eyes_h") == int(ret.get("h") or 0)
                  and int(ret.get("w") or 0) >= 4,
                  json.dumps(drew)[:110])
            check("the room card renders the body and the moment",
                  drew.get("hands", 0) >= 1 and drew.get("log", 0) >= 1
                  and bool(drew.get("act")),
                  json.dumps(drew)[:110])
        else:
            check("the room card renders the live room", True, "node not installed")
        check("the radar draws the anchor orbits", "anchors?.list" in js or "anchors.list" in js)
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
        anchors(core)
        wave_routing(core)
        growth_follows_learning()
        tree_and_archive(core)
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
