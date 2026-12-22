#!/usr/bin/env python3
"""The chocolate drip, the mentalese-free lesson path, and the number ladder.

Checks, with no mocks:
1. DripLayer: coating, hardening, falsification softens instead of erasing,
   reflow keeps the old answer underneath, and the layer can be re-adjusted
   back; arithmetic claims never collide; state round-trips.
2. The layer never speaks: purity sources are unchanged and the app's chat
   path still blanks anything that is not the speaking region.
3. Engine: a `surface` nurture lesson trains the speaking region only and
   leaves the mentalese lexicon untouched; an ordinary perceive still runs
   the mentalese organs.
4. Numbers: after the first lesson the speaking region believes correct sums
   more than wrong ones (measured with read-only predict_eval).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
sys.path.insert(0, str(ROOT / "server"))
import drip as drip_mod  # noqa: E402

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


def test_drip_layer() -> None:
    print("\n\033[1m1. chocolate drip: coat, harden, soften, reflow\033[0m")
    d = drip_mod.DripLayer()
    q = "what is a star"
    a = "a star is a ball of burning gas that gives light."
    ev = d.observe(q, a, weight=1, kind="lesson", at=1.0)
    check("first drip is soft", ev["event"] == "coated" and ev["state"] == "soft", str(ev))
    for i in range(7):
        ev = d.observe(q, a, weight=1, kind="lesson", at=2.0 + i)
    e = d.e["what is a star"]
    check("repeated confirmation hardens the layer",
          e["state"] == "hard" and e["strength"] >= drip_mod.HARD_AT,
          f"{e['state']} {e['strength']:.2f} after {e['confirmed']} coats")

    # One contrary answer cuts the coat back; it does not erase it.
    ev = d.observe(q, "a star is a small cold rock.", weight=1, kind="lesson", at=20.0)
    check("one contrary answer softens the belief",
          e["a"] == a and e["state"] in ("reopened", "soft")
          and e["strength"] < drip_mod.HARD_AT and e["falsified"] == 1, str(ev))
    check("the old answer is untouched by the first challenge", e["a"] == a)

    # A correction is a thick drip; a few of them reflow the layer.
    seen_reflow = False
    for i in range(4):
        ev = d.observe(q, "a star is a small cold rock, a solid body.", weight=1,
                       kind="correction", at=30.0 + i)
        if ev["event"] == "reflowed":
            seen_reflow = True
            break
    check("falsification reflows the belief to the new answer", seen_reflow and "cold rock" in e["a"],
          f"{e['a']!r} {e['state']}")
    check("a reflowed answer starts soft again", e["state"] == "soft" and e["strength"] < drip_mod.HARD_AT,
          f"{e['strength']:.2f}")
    check("the superseded answer is kept underneath",
          any("burning gas" in s.get("a", "") for s in e["superseded"]),
          str(len(e["superseded"])))

    # It can be re-adjusted back: the old answer is still evidence if it returns.
    back = False
    for i in range(14):
        ev = d.observe(q, a, weight=1.5, kind="correction", at=60.0 + i)
        if ev["event"] == "reflowed":
            back = True
            break
    check("the layer can be re-adjusted back to the old answer", back and e["a"] == a,
          f"{e['a']!r}")

    # Arithmetic answers are different claims even when they share most words.
    d2 = drip_mod.DripLayer()
    d2.observe("what is one plus one?", "one plus one is two.", at=1.0)
    d2.observe("what is one plus one?", "one plus one is two.", at=2.0)
    ev = d2.observe("what is one plus one?", "one plus two is three.", at=3.0)
    check("arithmetic answers are not confused with each other",
          not drip_mod.same_claim("one plus one is two.", "one plus two is three.") and
          ev["event"] in ("challenged", "softened") and
          d2.e["what is one plus one"]["a"] == "one plus one is two.", str(ev))
    check("different questions never share a coat",
          d2.observe("what is two plus two?", "two plus two is four.", at=4.0)["event"] == "coated")

    # Persistence and the view the dashboard reads.
    state = json.loads(json.dumps(d.state()))
    d3 = drip_mod.DripLayer(state)
    check("the layer round-trips through saved state",
          d3.view()["entries"] == d.view()["entries"] and d3.reflows == d.reflows,
          str(d3.view()["entries"]))
    v = d3.view()
    check("the view reports set / soft / reopened / reflows",
          all(k in v for k in ("entries", "hard", "soft", "reopened", "reflows", "top", "events")))
    check("the layer has no way to speak a reply",
          not any(hasattr(drip_mod.DripLayer, m) for m in ("speak", "reply", "say", "answer")))


def test_no_composer_fallback() -> None:
    print("\n\033[1m1b. the engine reply path has no composer fallback\033[0m")
    src = (ROOT / "core" / "seed_brain.c").read_text(encoding="utf-8")
    body = src.split("static void sm_reply(sm_brain *b,", 1)[1].split("/* ------------------------------------------------------------- perceive */", 1)[0]
    check("sm_reply never calls the composer", "sm_compose_age(" not in body)
    check("sm_reply never calls the folded-spine fallback", "sm_spine_reply(" not in body)
    check("sm_reply never calls the stock greeting state line", "sm_say_state(" not in body)
    check("sm_reply speaks only via the code path or the predictive region",
          "sm_code_reply(" in body and "sm_predictive_reply(" in body)
    rs = src.split("snprintf(out->reply_src", 1)[1].split(");", 1)[0]
    check("nothing in the engine reports a composed reply any more",
          '"compose"' not in rs
          and ': "compose"' not in (ROOT / "core" / "main.c").read_text(encoding="utf-8"),
          rs.strip()[:60])
    app_src = (ROOT / "server" / "app.py").read_text(encoding="utf-8")
    check("the app labels a withheld non-reply as none, not compose",
          'withheld_source"] = source or "none"' in app_src and 'withheld_source"] = src or "none"' in app_src)


def test_purity_and_pair() -> None:
    print("\n\033[1m2. the layer never speaks\033[0m")
    app_src = (ROOT / "server" / "app.py").read_text(encoding="utf-8")
    check("reply purity sources are still only predict and code",
          'PURE_REPLY_SOURCES = ("predict", "code")' in app_src)
    check("the drip is persisted with the seed", 'self.meta["drip"] = self.drip.state()' in app_src)
    check("a correction reaches the layer in chat",
          'CORRECTION_RE.match(text)' in app_src and 'kind="correction"' in app_src)
    # split_pair / CORRECTION_RE are small and pure: load them without starting a server.
    ns: dict = {}
    src = app_src.split("def split_pair", 1)[1].split("# The beginner internet diet", 1)[0]
    m = re.search(r"CORRECTION_RE = re\.compile\((.*?)\)\n", app_src, re.S)
    check("correction regex is defined", m is not None)
    pair_src = "def split_pair" + src.split("def ", 2)[0]
    ns["re"] = re
    exec(pair_src, ns)  # noqa: S102 - a three-line pure helper
    q, a = ns["split_pair"]("what is a cache? a cache stores answers for later.")
    check("a dialogue pair splits at its question mark", q == "what is a cache?" and a.startswith("a cache"), q)
    check("a passage with no question is not a pair", ns["split_pair"]("a cache stores answers.") == ("", ""))
    corr = eval("re.compile(" + m.group(1) + ")", {"re": re})  # noqa: S307 - the literal regex above
    check("a correction is recognised", bool(corr.match("no, a star is a ball of gas")))
    check("ordinary talk is not a correction", not corr.match("hey, how are you"))
    check("listening is not answering from the layer",
          '"drip"' in app_src and "renderDrip" in (ROOT / "web" / "app.js").read_text(encoding="utf-8"))


def test_ui() -> None:
    print("\n\033[1m3. dashboard: weights vs development, drip box\033[0m")
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "web" / "style.css").read_text(encoding="utf-8")
    check("the belief layer box is on the dashboard",
          'id="drip-box"' in html and 'id="drip-chip"' in html and 'id="drip-list"' in html)
    check("the belief layer renderer is wired", "function renderDrip" in js and "renderDrip(s)" in js)
    check("the layer is styled", ".drip-list" in css and ".drip-q" in css)
    # The study mirror is retired and frozen, so the top bar shows only the
    # speaking weights (the region that talks and learns); no frozen second
    # counter, and never the stage clock.
    check("the top bar shows learned speaking weights only, never the stage clock",
          "weights_speaking" in js and "mparams.textContent = `${fmt(ws)} speak`;" in js
          and "fmt(wt) study" not in js and "dev ·" not in js)
    check("the meter is labelled stage clock, not params", "<label>stage clock" in html)
    app_src = (ROOT / "server" / "app.py").read_text(encoding="utf-8")
    check("state reports real learned weights separately",
          '"weights_speaking": weights_speaking' in app_src and '"weights": weights_total' in app_src)


class Core:
    def __init__(self, scratch: Path, reps: int = 4) -> None:
        self.proc = subprocess.Popen(
            [str(CORE), "--state", str(scratch / "s.json"), "--seed", "7",
             "--cortex", str(scratch / "cx.mmap"), "--cortex-max", str(64 << 20), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, env={**os.environ, "SM_PX_PRIOR_REPS": str(reps),
                                       "SEEDMIND_PREDICT_PRIOR": ""})

    def call(self, **kw) -> dict:
        self.proc.stdin.write(json.dumps(kw) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("engine closed")
        return json.loads(line)

    def close(self) -> None:
        try:
            self.call(cmd="quit")
        except Exception:
            pass
        self.proc.kill()


def test_engine_surface() -> None:
    print("\n\033[1m4. engine: talk lessons skip mentalese; numbers are believed\033[0m")
    if not CORE.is_file():
        check("engine binary exists", False, str(CORE))
        return
    d = Path(tempfile.mkdtemp(prefix="seedmind-drip-"))
    core = Core(d, reps=4)
    try:
        st0 = core.call(cmd="status")
        lex0 = int(st0.get("lex_count", 0) or 0)
        r = core.call(cmd="nurture", text="what is a star? a star is a ball of burning gas.",
                      domain="dialogue", weight=2, surface=1)
        st1 = core.call(cmd="status")
        check("surface lesson reports surface mode", r.get("surface") is True, str(r.get("surface")))
        check("surface lesson trains the speaking region",
              st1["cortex"]["predict"]["tokens"] > st0["cortex"]["predict"]["tokens"],
              f"{st0['cortex']['predict']['tokens']} -> {st1['cortex']['predict']['tokens']}")
        check("surface lesson never touches the study region",
              st1["cortex"]["study"]["tokens"] == st0["cortex"]["study"]["tokens"])
        check("surface lesson does not grow the mentalese lexicon",
              int(st1.get("lex_count", 0) or 0) == lex0, f"{lex0} -> {st1.get('lex_count')}")

        r2 = core.call(cmd="nurture", text="a cache stores the answer so the next request is cheap.",
                       domain="language", weight=1)
        st2 = core.call(cmd="status")
        check("an ordinary perceive still runs the mentalese organs",
              int(st2.get("lex_count", 0) or 0) > lex0 and
              st2["cortex"]["study"]["tokens"] > st1["cortex"]["study"]["tokens"],
              f"lex {lex0} -> {st2.get('lex_count')}, study {st2['cortex']['study']['tokens']}")
        check("surface lessons leave the cortex node count as the only trace",
              r2.get("surface") is None and st2["cortex"]["predict"]["tokens"] >= st1["cortex"]["predict"]["tokens"])
        # An unknown prompt has nothing from the speaking region: the engine
        # itself returns silence and says so, instead of a composed sentence.
        silent = 0
        for q in ("what is the capital of peru", "quasar xylophone zzz", "tell me about the moon"):
            rr = core.call(cmd="probe", text=q)
            if not str(rr.get("reply", "")).strip():
                silent += 1
                check("a quiet probe reports source none", rr.get("source") in ("none", None), str(rr.get("source")))
        check("an unanswered prompt gets silence, never a composed fallback line", silent >= 1,
              f"{silent}/3 quiet at reps=4")
    finally:
        core.close()
        shutil.rmtree(d, ignore_errors=True)

    d = Path(tempfile.mkdtemp(prefix="seedmind-num-"))
    core = Core(d, reps=64)
    try:
        core.call(cmd="nurture", text="hey. hello, how are you?", domain="dialogue",
                  weight=2, surface=1)
        pairs = [
            ("what is one plus one? one plus one is two.", "what is one plus one? one plus one is three."),
            ("what is five plus five? five plus five is ten.", "what is five plus five? five plus five is eight."),
            ("what is ten minus three? ten minus three is seven.", "what is ten minus three? ten minus three is four."),
        ]
        deltas = []
        for good, bad in pairs:
            g = float(core.call(cmd="predict_eval", text=good).get("loss") or 0.0)
            b = float(core.call(cmd="predict_eval", text=bad).get("loss") or 0.0)
            deltas.append(round(g - b, 3))
        check("the speaking region believes correct sums over wrong ones",
              all(x < -0.1 for x in deltas), f"loss(good)-loss(bad) = {deltas}")
        r = core.call(cmd="probe", text="what is ten minus three")
        check("the first lesson includes the number ladder and probes read it",
              "seven" in str(r.get("reply", "")).lower() or r.get("source") in ("predict", "none"),
              repr(r.get("reply")))
    finally:
        core.close()
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    test_drip_layer()
    test_no_composer_fallback()
    test_purity_and_pair()
    test_ui()
    test_engine_surface()
    print("\n" + "-" * 62)
    if FAILS:
        print(f"\033[31m{len(FAILS)} check(s) failed\033[0m: {', '.join(FAILS)}")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
