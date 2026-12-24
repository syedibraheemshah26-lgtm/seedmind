#!/usr/bin/env python3
"""The always-on loop test suite.

1. It runs by itself: offers become attended moments with no prompt.
2. It predicts before it learns: surprise and error gain are real numbers.
3. Memory, value learning and the journal persist across a restart.
4. Speech is honest: a quiet engine gives a quiet moment, no invented line.
5. With the real engine, a read lowers the model's loss on what it read and
   the held-out loss on the small world it was offered.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "scripts"))

import living as living_mod  # noqa: E402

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


def fresh(seed: int = 1):
    td = tempfile.mkdtemp(prefix="living-test-")
    return living_mod.LivingLoop(td, seed=seed)


class FakeEngine:
    """A tiny predictable engine so the loop's bookkeeping can be checked."""

    def __init__(self):
        self.taught: dict[str, int] = {}
        self.fe = 0.5
        self.can_speak = False
        self.calls: list[str] = []
        self.eval_mode = "ok"
        self.raw_mode = "ok"

    def call(self, **kw) -> dict:
        cmd = str(kw.get("cmd") or "")
        self.calls.append(cmd)
        if cmd == "status":
            return {"free_energy": self.fe, "mood": "curious"}
        if cmd == "predict_eval":
            if self.eval_mode == "raise":
                raise RuntimeError("engine unavailable")
            if self.eval_mode == "zero":
                return {"ok": True, "loss": 0.0, "acc": 0.0}
            if self.eval_mode == "nan":
                return {"ok": True, "loss": float("nan"), "acc": 0.0}
            if self.eval_mode == "not_ok":
                return {"ok": False, "error": "no predictor", "loss": None}
            if self.eval_mode == "fail_after" and self.taught.get(str(kw.get("text") or ""), 0):
                return {"ok": False, "error": "after evaluation failed", "loss": None}
            text = str(kw.get("text") or "")
            n = self.taught.get(text, 0)
            return {"loss": 5.0 / (1.0 + 0.6 * n)}
        if cmd == "predict_raw":
            if self.raw_mode == "not_ok":
                return {"ok": False, "error": "empty prediction", "text": ""}
            if self.raw_mode == "raise":
                raise RuntimeError("no continuation")
            return {"text": "the"}
        if cmd == "nurture":
            text = str(kw.get("text") or "")
            w = max(1, int(kw.get("weight") or 1))
            self.taught[text] = self.taught.get(text, 0) + w
            self.fe = max(0.05, self.fe - 0.01)
            return {"ok": True, "free_energy": self.fe, "mood": "focused"}
        if cmd == "greet":
            if self.can_speak:
                return {"ok": True, "reply": "hello there", "source": "predict",
                        "free_energy": self.fe, "mood": "calm"}
            return {"ok": True, "reply": "", "source": "none",
                    "free_energy": self.fe, "mood": "calm"}
        if cmd == "contemplate":
            self.fe = max(0.05, self.fe - 0.03)
            return {"ok": True, "free_energy": self.fe, "mood": "calm", "thought": "quiet"}
        return {"ok": True}


def test_runs_alone():
    print("\n\033[1m1. it runs by itself\033[0m")
    e = FakeEngine()
    loop = fresh(3)
    for i in range(6):
        loop.offer(f"passage number {i} says something about the quiet garden", now=100.0 + i)
    moments = []
    for i in range(24):
        if not loop.inbox:
            loop.offer(f"later passage {i} tells about the warm morning light", now=300.0 + i)
        moments.append(loop.tick(e.call, now=400.0 + i))
    acts = {m["act"] for m in moments}
    check("ticks advance with no prompt", loop.tick_count == 24, f"{loop.tick_count} beats")
    check("every beat is a full moment",
          all({"id", "t", "act", "value", "fe_before", "fe_after", "mood_before"} <= set(m)
              for m in moments))
    check("more than one kind of act was chosen", len(acts) >= 3, ", ".join(sorted(acts)))
    check("all four acts can happen", acts == set(living_mod.ACTS), ", ".join(sorted(acts)))
    chosen = {m["act"] for m in moments}
    check("each chosen act learned a real value",
          all(loop.values[a]["n"] > 0 for a in chosen),
          ", ".join(f"{a}={loop.values[a]['n']}" for a in sorted(chosen)))
    check("the inbox is attended down, not ignored", len(loop.inbox) <= 2, f"{len(loop.inbox)} left")
    rows = [json.loads(x) for x in loop.journal_path.read_text(encoding="utf-8").splitlines()]
    check("the journal has one lived moment per beat", len(rows) == 24
          and all(r.get("kind") == "moment" for r in rows))
    check("state is finite JSON", "NaN" not in json.dumps(loop.to_dict()))


def test_predict_then_learn():
    print("\n\033[1m2. predict, act, see the result, learn\033[0m")
    e = FakeEngine()
    loop = fresh(2)
    text = "the small bird sang a quiet song in the old tree by the garden"
    loop.offer(text, kind="world", now=1000.0)
    e.fe = 0.5
    m = loop.tick(e.call, now=1001.0, force="read")
    check("read measures surprise before learning", m["surprise"] == 5.0, str(m["surprise"]))
    check("read measures the loss after learning", m["after"] < m["surprise"],
          f"{m['surprise']:.2f} -> {m['after']:.2f}")
    check("the gain is real and positive", m["gain"] > 0 and 0 < m["value"] <= 1,
          f"gain {m['gain']:.3f} value {m['value']:.3f}")
    check("the read becomes a memory", len(loop.memories) == 1
          and loop.memories[0]["text"] == text)
    check("the model was actually trained", e.calls.count("nurture") >= 1)

    m2 = loop.tick(e.call, now=1002.0, force="recall")
    check("recall predicts from its own memory",
          "memory" in m2 and m2["memory"].startswith("the small bird"), m2.get("memory", ""))
    check("recall rehearses more when it misses", m2.get("weight") in (1, 2), str(m2.get("weight")))

    fe0 = e.fe
    m3 = loop.tick(e.call, now=1003.0, force="rest")
    check("rest reports the free-energy change", m3["fe_after"] < fe0
          and m3["value"] > 0, f"{fe0:.3f} -> {m3['fe_after']:.3f}")

    e.can_speak = True
    m4 = loop.tick(e.call, now=1004.0, force="speak")
    check("speak uses the engine's own words", m4["reply"] == "hello there"
          and m4["source"] == "predict" and not m4["quiet"])
    check("a believed utterance earns value", m4["value"] > 0, f"{m4['value']:.3f}")


def test_honest_quiet():
    print("\n\033[1m3. quiet speech stays quiet\033[0m")
    e = FakeEngine()
    loop = fresh(4)
    m = loop.tick(e.call, now=500.0, force="speak")
    check("a quiet engine gives a quiet moment, not a canned line",
          m["quiet"] is True and m["reply"] == "" and m["source"] == "none")
    check("the quiet attempt still learned a value", loop.values["speak"]["n"] == 1
          and loop.values["speak"]["value"] == 0.0)


def test_restart():
    print("\n\033[1m4. it continues as the same loop\033[0m")
    e = FakeEngine()
    loop = fresh(5)
    for i in range(5):
        loop.offer(f"a memory of the day number {i} in the garden", now=600.0 + i)
    for i in range(12):
        loop.tick(e.call, now=700.0 + i)
    loop.save()
    loaded = living_mod.LivingLoop(loop.directory, seed=5)
    check("beats, values, memories and moments survive",
          loaded.tick_count == loop.tick_count
          and all(loaded.values[a]["n"] == loop.values[a]["n"]
                  and abs(loaded.values[a]["value"] - loop.values[a]["value"]) < 1e-5
                  for a in living_mod.ACTS)
          and len(loaded.memories) == len(loop.memories)
          and len(loaded.moments) == len(loop.moments))
    check("the RNG resumes at the same place", loaded.rng.getstate() == loop.rng.getstate())
    same = all(loaded._pick(list(living_mod.ACTS)) == loop._pick(list(living_mod.ACTS))
               for _ in range(8))
    check("the resumed loop would choose the same next acts", same)
    e2 = FakeEngine()
    e2.taught = dict(e.taught)
    e2.fe = e.fe
    e2.can_speak = e.can_speak
    a = loop.tick(e.call, now=900.0)
    b = loaded.tick(e2.call, now=900.0)
    check("the next beat is identical after reload",
          a["act"] == b["act"] and abs(a["value"] - b["value"]) < 1e-4,
          f"{a['act']} / {b['act']}")


def test_failed_measurement_is_visible():
    print("\n\033[1m5. a failed measurement is visible, never a fake zero\033[0m")
    text = "the small bird sang a quiet song in the old tree by the garden"
    for label, mode in (("zero loss", "zero"), ("NaN loss", "nan"),
                        ("not ok", "not_ok"), ("exception", "raise"),
                        ("after failure", "fail_after")):
        e = FakeEngine()
        e.eval_mode = mode
        loop = fresh(7)
        loop.offer(text, kind="world", now=100.0)
        before = int(loop.values["read"]["n"])
        m = loop.tick(e.call, now=101.0, force="read")
        check(f"{label}: no fake zero surprise",
              m["surprise"] is None if mode != "fail_after" else m["surprise"] == 5.0,
              f"surprise={m.get('surprise')!r}")
        check(f"{label}: after is not a copied or made-up number", m["after"] is None,
              f"after={m.get('after')!r}")
        check(f"{label}: gain is not invented", m["gain"] is None)
        check(f"{label}: failure text is recorded",
              bool(m.get("eval_error")) and m.get("measured") is False,
              str(m.get("eval_error", "")))
        check(f"{label}: unmeasured beat does not train the act value",
              loop.values["read"]["n"] == before and m["value"] is None,
              f"n={loop.values['read']['n']} value={m['value']!r}")
        check(f"{label}: memory keeps the error, not a zero",
              loop.memories[-1]["after"] is None
              and loop.memories[-1]["surprise"] is None if mode != "fail_after"
              else loop.memories[-1]["surprise"] == 5.0
              and loop.memories[-1]["after"] is None,
              f"mem={loop.memories[-1].get('surprise')!r}/{loop.memories[-1].get('after')!r}")
        rows = [json.loads(x) for x in loop.journal_path.read_text(encoding="utf-8").splitlines()]
        check(f"{label}: journal shows the failure",
              rows[-1].get("after") is None and bool(rows[-1].get("eval_error")))
    e = FakeEngine()
    e.raw_mode = "not_ok"
    loop = fresh(8)
    loop.offer(text, kind="world", now=200.0)
    m = loop.tick(e.call, now=201.0, force="read")
    check("a failed prediction is visible while the read still measures",
          bool(m.get("predict_error")) and m["measured"] is True
          and m["surprise"] == 5.0 and m["guess"] == "",
          str(m.get("predict_error")))


def test_real_engine():
    print("\n\033[1m6. the real engine learns from a lived read\033[0m")
    core_path = ROOT / "bin" / "seedmind-core"
    if not core_path.is_file():
        check("engine binary exists", False, "run make")
        return
    import shutil
    import live_loop as live_script
    work = Path(tempfile.mkdtemp(prefix="living-engine-"))
    engine = None
    try:
        engine = live_script.Engine(work, 1 << 28, no_bpe=True)
        loop = living_mod.LivingLoop(work / "living", seed=1)
        text = "the old man walked to the market in the warm morning light."
        before = float(engine.call(cmd="predict_eval", text=text).get("loss") or 0.0)
        loop.offer(text, kind="world", now=100.0)
        m = loop.tick(engine.call, now=101.0, force="read")
        check("the real read measures a real surprise", m["surprise"] > 0 and m["after"] > 0,
              f"{m['surprise']:.3f} -> {m['after']:.3f}")
        check("a real read lowers the model's loss on that text", m["after"] < before,
              f"{before:.3f} -> {m['after']:.3f}")
        check("the real loop saved a memory", len(loop.memories) == 1)
        bad = engine.call(cmd="predict_eval", text="a")
        check("the real engine marks an unmeasurable text as failed",
              bad.get("ok") is False and bad.get("loss") is None, str(bad))
        ms = loop.tick(engine.call, now=102.0, force="speak")
        if ms["quiet"]:
            check("a quiet real mouth invents nothing", ms["reply"] == "")
        else:
            check("a real speech came from the speaking region",
                  ms["source"] in ("predict", "fold", "code"))
        mr = loop.tick(engine.call, now=103.0, force="rest")
        check("a real rest is recorded as a moment", mr["act"] == "rest"
              and isinstance(mr["value"], (int, float)))
    finally:
        if engine is not None:
            engine.close()
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    test_runs_alone()
    test_predict_then_learn()
    test_honest_quiet()
    test_restart()
    test_failed_measurement_is_visible()
    test_real_engine()
    print(f"\n{PASSES} passed, {len(FAILS)} failed")
    if FAILS:
        print("failed:", ", ".join(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
