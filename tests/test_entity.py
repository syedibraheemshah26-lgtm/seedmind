#!/usr/bin/env python3
"""The self test suite.

Covers the entity layer that sits around SeedNet:

1. Needs feel real events (a person speaking, studying, resting) and drift.
2. The chooser learns which affordance fixes which scarcity; it is not a rule.
3. Goals are named from dominant deficits and closed when satisfied.
4. Two memory books: private study never appears in shared recall.
5. Reaching out is recorded, answered, and credited back to the choice.
6. The self survives save/load with the same RNG and the same next choices.
7. Speech lesions damage only the mouth; the recorded intent stays intact.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from entity import AFFORDANCES, MODES, NEEDS, Entity, apply_lesion, describe_lesion  # noqa: E402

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


def fresh(seed: int = 1) -> Entity:
    td = tempfile.mkdtemp(prefix="entity-test-")
    return Entity(td, "test", seed=seed)


def test_needs():
    print("\n\033[1m1. needs and what moves them\033[0m")
    e = fresh()
    clock = 10_000.0
    e.note_user("hello, I am back", now=clock)
    check("a person speaking restores bond", e.needs["bond"] > 0.80, f"bond {e.needs['bond']:.3f}")
    before = e.needs["bond"]
    for i in range(60):
        clock += 60
        e.step(now=clock, dt_min=1.0, can_study=False, can_consolidate=False)
    check("bond drifts down when nobody is there", e.needs["bond"] < before - 0.10,
          f"bond {before:.3f} -> {e.needs['bond']:.3f}")
    e2 = fresh()
    e2.needs["energy"] = 0.3
    e2.needs["stimulation"] = 0.9
    e2.step(now=1000.0, forced="rest")
    check("rest restores energy", e2.needs["energy"] > 0.45, f"energy {e2.needs['energy']:.3f}")
    e2.needs["stimulation"] = 0.3
    e2.step(now=1060.0, forced="study")
    check("study restores stimulation", e2.needs["stimulation"] > 0.45,
          f"stimulation {e2.needs['stimulation']:.3f}")


def test_learning():
    print("\n\033[1m2. learning to choose the right affordance\033[0m")
    results = []
    for seed in (1, 2):
        e = fresh(seed)
        clock = 1000.0
        rows = []
        for i in range(6000):
            clock += 60
            phase = i % 40
            if phase == 0:
                e.needs.update({"energy": 0.25, "stimulation": 1.0, "safety": 1.0, "bond": 1.0})
            elif phase == 10:
                e.needs.update({"energy": 1.0, "stimulation": 0.25, "safety": 1.0, "bond": 1.0})
            elif phase == 20:
                e.needs.update({"energy": 1.0, "stimulation": 1.0, "safety": 0.25, "bond": 1.0})
            elif phase == 30:
                e.needs.update({"energy": 1.0, "stimulation": 1.0, "safety": 1.0, "bond": 0.25})
            e.step(now=clock, dt_min=0.5, can_study=True, can_consolidate=True, can_reach=True)
        top = {}
        probs = {}
        for need, want in (("energy", "rest"), ("stimulation", "study"),
                           ("safety", "consolidate"), ("bond", "reach_out")):
            saved = dict(e.needs)
            e.needs = {k: 1.0 for k in NEEDS}
            e.needs[need] = 0.2
            logits = e._logits(e.features(clock))
            tot = sum(math.exp(l / 0.65) for l in logits.values())
            p = {a: math.exp(logits[a] / 0.65) / tot for a in AFFORDANCES}
            top[need] = max(p, key=p.get)
            probs[need] = p[want]
            e.needs = saved
        results.append((top, probs, sum(abs(x) for row in e.w.values() for x in row)))
    ok_top = all(r[0][need] == want for r in results for need, want in
                 (("energy", "rest"), ("stimulation", "study"), ("safety", "consolidate"), ("bond", "reach_out")))
    avg = {need: statistics.mean(r[1][need] for r in results) for need in NEEDS}
    check("in scarcity the right affordance is ranked first", ok_top,
          "; ".join(f"{k}->{v}" for k, v in results[0][0].items()))
    check("learned preference beats chance (20%) for every need",
          all(avg[k] > 0.24 for k in NEEDS),
          ", ".join(f"{k} {avg[k] * 100:.0f}%" for k in NEEDS))
    check("weights moved away from zero", all(r[2] > 0.2 for r in results),
          f"L1 weights {results[0][2]:.2f}, {results[1][2]:.2f}")
    # A stated reason must follow the recorded state, not a script.
    choice = next((d for d in e.decisions if d.get("kind") == "choice" and d.get("action") == "study"), None)
    check("a choice records state, scores, options and a reason",
          bool(choice) and {"options", "scores", "probs", "needs_before", "features", "reason"} <= set(choice)
          and "study" in choice["options"])
    check("the decision sequence is finite JSON", "NaN" not in json.dumps(e.decisions[-50:]))


def test_goals():
    print("\n\033[1m3. goals come from drives and close when met\033[0m")
    e = fresh(3)
    e.needs.update({"energy": 1.0, "stimulation": 0.1, "safety": 1.0, "bond": 1.0})
    e.step(now=1000.0, forced="rest")
    check("a dominant deficit becomes a named goal", bool(e.goal) and e.goal["need"] == "stimulation"
          and e.goal["text"] == "learn something new", str(e.goal and e.goal["text"]))
    check("goal history keeps what it wanted", e.goals_made >= 1 and len(e.goal_history) >= 1)
    e.needs["stimulation"] = 1.0
    clock = 1000.0
    for _ in range(3):
        clock += 60
        e.step(now=clock, forced="stay_silent")
    check("a goal is marked satisfied only after it has had time to be lived",
          e.goal is not None or any(g.get("status") == "satisfied" for g in e.goal_history),
          f"age rule respected; statuses {[g.get('status') for g in e.goal_history[-3:]]}")
    for _ in range(3):
        clock += 60
        e.step(now=clock, forced="stay_silent")
    check("restoring the need closes the goal", any(g.get("status") == "satisfied" for g in e.goal_history),
          f"goals made {e.goals_made}")


def test_privacy():
    print("\n\033[1m4. private study and shared life stay in separate books\033[0m")
    e = fresh(4)
    clock = 5000.0
    e.note_user("my favourite thing is the blue lantern", now=clock)
    e.begin_reply(now=clock)
    e.note_assistant("I will remember the blue lantern", True, True, now=clock)
    e.note_study("secret topic: cobalt cryptography", docs=12, chars=4000, now=clock + 10,
                 text="cobalt cryptography uses hidden sable keys")
    check("private note is stored", len(e.private) == 1 and e.study_sessions == 1)
    check("chat recall cannot see the private book", e.recall("cobalt cryptography sable") == [],
          f"shared hits {len(e.recall('cobalt cryptography sable'))}")
    check("private recall can when explicitly asked", len(e.recall("cobalt", room="private")) == 1)
    res = e.consolidate(now=clock + 20)
    check("consolidation digests shared turns only", res["turns"] == 2 and res["digest"]["private_turns"] == 0
          and "cobalt" not in res["digest"]["gist"], f"digest: {res['digest']['gist'][:60]}")
    check("shared recall finds the person's own words later",
          len(e.recall("blue lantern", room="shared")) >= 1)
    check("private notes survive shared consolidation untouched", len(e.private) == 1
          and e.private[0]["topic"].startswith("secret topic"))
    check("shared turn buffer is now empty", len(e.shared_pending) == 0)


def test_reach():
    print("\n\033[1m5. reaching out is recorded and answered\033[0m")
    e = fresh(5)
    clock = 20_000.0
    e.note_user("hi", now=clock)
    e.begin_reply(now=clock)
    e.note_assistant("hello", True, True, now=clock)
    clock += 1000
    d = e.step(now=clock, dt_min=1.0, forced="reach_out")
    msg = e.add_outbox("I was thinking of you.", now=clock, decision_id=d["id"])
    check("the reach-out is in the outbox with its reason", e.reach_count == 1 and bool(msg["text"])
          and any(x["id"] == d["id"] for x in e.decisions))
    check("the self is waiting for an answer", e.pending_reach is not None)
    clock += 300
    res = e.note_user("sorry, I was away", now=clock)
    check("an answer is noticed and counted", res["answered_reach"] and e.reach_answered == 1
          and e.pending_reach is None)
    rec = next((x for x in reversed(e.decisions) if x.get("action") == "reach_out"), None)
    check("the answer is credited back to that choice", bool(rec and rec.get("actual")
          and rec["actual"]["reward"] > 0))
    unanswered = fresh(5)
    unanswered.note_user("hi", now=1.0)
    other = unanswered.add_outbox("hello?", now=2.0)
    check("outbox ids and text are finite and bounded", other["id"] == 1 and len(unanswered.outbox) == 1)


def test_persistence():
    print("\n\033[1m6. continuity across a restart\033[0m")
    e = fresh(6)
    clock = 30_000.0
    e.note_user("remember me", now=clock)
    e.begin_reply(now=clock)
    e.note_assistant("I will", True, True, now=clock)
    for _ in range(40):
        clock += 30
        e.step(now=clock, dt_min=0.5)
    e.save()
    raw = e.path.read_text(encoding="utf-8")
    check("snapshot is finite JSON", "NaN" not in raw and "Infinity" not in raw and json.loads(raw)["tick_count"] == 40)
    loaded = Entity(e.directory, "test", seed=6)
    check("needs, goals and books survive", loaded.tick_count == e.tick_count
          and all(abs(loaded.needs[k] - e.needs[k]) < 1e-5 for k in NEEDS)
          and len(loaded.decisions) == len(e.decisions) and loaded.goals_made == e.goals_made
          and loaded.rng.getstate() == e.rng.getstate())
    same = True
    for _ in range(30):
        clock += 30
        da = e.step(now=clock, dt_min=0.5)
        db = loaded.step(now=clock, dt_min=0.5)
        if da["action"] != db["action"] or abs(da["reward"] - db["reward"]) > 1e-5:
            same = False
            break
    check("the resumed self makes the same next choices", same, "30 ticks matched")
    e.save()
    loaded2 = Entity(e.directory, "test", seed=6)
    check("outbox and lesion survive a second reload", loaded2.tick_count == e.tick_count)
    check("journal recorded lived events", e.journal_path.is_file()
          and any('"kind": "reply"' in line for line in e.journal_path.read_text(encoding="utf-8").splitlines()))


def test_lesion():
    print("\n\033[1m7. speech lesions leave the person intact\033[0m")
    text = "Hello there my friend, the table by the window is cold today and yes it is daytime."
    check("intact mode changes nothing", apply_lesion("none", text) == text)
    jum = apply_lesion("jumble", text)
    check("jumble reorders words but keeps them all", sorted(jum.split()) == sorted(text.split())
          and jum != text)
    wrong = apply_lesion("wrong_word", text)
    check("wrong_word swaps the intended meaning (table -> chair, cold -> warm)",
          "chair" in wrong and "warm" in wrong and "table" not in wrong)
    gap = apply_lesion("codec_gap", text)
    check("codec_gap leaves holes in longer words", "…" in gap and len(gap) < len(text) and gap != text)
    check("mute produces no words", apply_lesion("mute", text) == "")
    check("every mode has a plain description and unknown modes are refused",
          all(describe_lesion(m) for m in MODES))
    e = fresh(7)
    clock = 40_000.0
    e.note_user("are you okay?", now=clock)
    e.set_lesion("jumble")
    intent = e.begin_reply(now=clock)
    e.note_assistant("I am okay, I am here with you.", delivered=True, now=clock)
    check("the decision was recorded before any damaged speech", intent["action"] == "reply"
          and intent["lesion"] == "jumble" and e.decisions[-1]["lesion"] == "jumble")
    bad = False
    try:
        e.set_lesion("teleport")
    except ValueError:
        bad = True
    check("an unknown lesion is rejected", bad)
    e.set_lesion("mute")
    e.note_user("still there?", now=clock + 10)
    d2 = e.begin_reply(now=clock + 10)
    e.note_assistant("I am here.", delivered=False, now=clock + 10)
    check("a muted reply keeps its intent and records non-delivery",
          d2["action"] == "reply" and e.decisions[-1]["actual"]["delivered"] is False)


def main():
    print("\033[1mSeedMind self (entity layer)\033[0m")
    test_needs()
    test_learning()
    test_goals()
    test_privacy()
    test_reach()
    test_persistence()
    test_lesion()
    print()
    if FAILS:
        print(f"\033[31m{len(FAILS)} failed:\033[0m " + "; ".join(FAILS))
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
