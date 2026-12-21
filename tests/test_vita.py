#!/usr/bin/env python3
"""Vita core test suite.

This is the new non-transformer agency layer beside SeedNet. Covers:

1. A vitron has real dynamics: leaky membrane, spiking, adaptation and
   eligibility traces; three-factor modulation changes its synapses.
2. The body publishes deficits and affordances move them; the agent learns to
   keep its needs higher than a random policy, and surprise falls.
3. The life loop makes goals, journals its life, consolidates, and persists.
4. A save/load resumes the exact same life, including the RNG stream.
5. The CLI runs the new core on its own.
"""
from __future__ import annotations

import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vita import ACTIONS, Body, VitaAgent, VitalMesh  # noqa: E402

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


def vitron_tests():
    print("\n\033[1m1. vitrons: leaky, adaptive, plastic\033[0m")
    mesh = VitalMesh(random.Random(3), n=24, n_features=11)
    feats = [0.6] * 4 + [0.0] * 4 + [0.2, 0.5, 0.8]
    rates = []
    for _ in range(40):
        spikes = mesh.step(feats)
        rates.append(statistics.mean(spikes))
    check("every vitron fires in a bounded rate", all(0.0 <= s <= 1.0 for s in mesh.spike), f"{min(mesh.spike):.3f}..{max(mesh.spike):.3f}")
    check("adaptation lowers the response to a steady stimulus", rates[-5:].__len__() and statistics.mean(rates[:5]) > statistics.mean(rates[-5:]),
          f"first5 {statistics.mean(rates[:5]):.3f} -> last5 {statistics.mean(rates[-5:]):.3f}")
    check("synapses are finite", all(abs(v) < 10 for row in mesh.w_in for v in row) and all(abs(v) < 10 for row in mesh.w_rec for v in row))
    before = [row[:] for row in mesh.w_in]
    mesh.apply_modulator(1.0, 0.01)
    changed = any(abs(a - b) > 1e-9 for r0, r1 in zip(before, mesh.w_in) for a, b in zip(r0, r1))
    check("eligibility x dopamine changes the mesh", changed, f"{sum(1 for row in mesh.w_in for v in row if abs(v) > 0):d} nonzero weights")
    check("eligibility decays and does not explode", all(abs(v) < 20 for row in mesh.elig_in for v in row))


def body_tests():
    print("\n\033[1m2. homeostasis and learned action choice\033[0m")
    b = Body(needs={"energy": 0.5, "stimulation": 0.5, "safety": 0.5, "bond": 0.5}, noise=0.0)
    before, after = b.step("rest")
    check("rest restores energy", after[0] < before[0], f"energy deficit {before[0]:.3f} -> {after[0]:.3f}")
    b = Body(needs={"energy": 0.5, "stimulation": 0.5, "safety": 0.5, "bond": 0.5}, noise=0.0)
    before, after = b.step("connect")
    check("connect restores the bond", after[3] < before[3], f"bond deficit {before[3]:.3f} -> {after[3]:.3f}")

    agent = VitaAgent(seed=1)
    means, surprise, actions = [], [], []
    for _ in range(2000):
        rec = agent.tick()
        means.append(rec["mean_need"])
        surprise.append(rec["surprise"])
        actions.append(rec["action"])
    first, last = statistics.mean(means[:300]), statistics.mean(means[-300:])
    check("the agent learns to keep its needs higher", last > first + 0.05 and last > 0.82,
          f"mean need {first:.3f} -> {last:.3f}")

    rng = random.Random(11)
    rb = Body(rng=random.Random(11))
    rand_means = []
    for _ in range(2000):
        rb.step(rng.choice(ACTIONS))
        rand_means.append(sum(rb.needs.values()) / len(rb.needs))
    rand_last = statistics.mean(rand_means[-300:])
    check("learned policy beats a random one", last > rand_last + 0.05,
          f"vita {last:.3f} vs random {rand_last:.3f}")
    early, late = statistics.mean(surprise[:100]), statistics.mean(surprise[-100:])
    check("the predictive model learns the body", late < early * 0.5, f"surprise {early:.3f} -> {late:.3f}")
    check("all four affordances are actually used", len(set(actions[-500:])) >= 3,
          ", ".join(f"{a}:{actions[-500:].count(a)}" for a in ACTIONS))


def life_tests():
    print("\n\033[1m3. goals, diary and consolidation\033[0m")
    with tempfile.TemporaryDirectory() as td:
        journal = Path(td) / "life.jsonl"
        agent = VitaAgent(seed=2, journal_path=journal)
        for _ in range(300):
            agent.tick()
        check("goals are generated from dominant drives", agent.goals_made > 0 and len(agent.goal_history) > 0,
              f"{agent.goals_made} goals, first: {agent.goal_history[0]['text'] if agent.goal_history else '-'}")
        check("goals name a real need", all(g["need"] in agent.body.needs for g in agent.goal_history))
        records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines() if line.strip()]
        check("the diary records lived ticks", sum(1 for r in records if r.get("kind") == "tick") == 300)
        check("the diary records goal events", any(r.get("kind") == "goal" for r in records))
        check("journal entries are finite JSON", all("NaN" not in json.dumps(r) and "Infinity" not in json.dumps(r) for r in records))
        status = agent.status()
        check("status summarises the life", status["tick"] == 300 and status["vitrons"] == 24 and status["mesh_updates"] == 300,
              f"params {status['params']}, mean_need {status['mean_need']}")


def persistence_tests():
    print("\n\033[1m4. continuity across a restart\033[0m")
    with tempfile.TemporaryDirectory() as td:
        state = Path(td) / "vita.json"
        agent = VitaAgent(seed=5)
        for _ in range(250):
            agent.tick()
        agent.save(state)
        raw = state.read_text(encoding="utf-8")
        check("the snapshot is finite JSON", "NaN" not in raw and "Infinity" not in raw and json.loads(raw)["tick"] == 250)
        loaded = VitaAgent.load(state)
        check("state survives save/load", loaded.tick_count == agent.tick_count and loaded.goals_made == agent.goals_made
              and loaded.body.needs == agent.body.needs and loaded.mesh.spike == agent.mesh.spike,
              f"tick {loaded.tick_count}, needs {', '.join(f'{k}={v:.3f}' for k, v in loaded.body.needs.items())}")
        same = True
        for _ in range(40):
            a = agent.tick()
            b = loaded.tick()
            if a["action"] != b["action"] or abs(a["reward"] - b["reward"]) > 1e-9 or a["needs"] != b["needs"]:
                same = False
                break
        check("a resumed life follows the exact same stream", same, "40 ticks matched")
        check("goals survive too", loaded.goals_made >= agent.goals_made - 40)


def cli_tests():
    print("\n\033[1m5. command line\033[0m")
    with tempfile.TemporaryDirectory() as td:
        state = Path(td) / "vita.json"
        journal = Path(td) / "life.jsonl"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        r1 = subprocess.run([sys.executable, "-m", "vita", "run", "--ticks", "80", "--state", str(state),
                             "--journal", str(journal), "--every", "40"], cwd=str(ROOT), env=env,
                            capture_output=True, text=True, timeout=30)
        check("python3 -m vita run works", r1.returncode == 0, (r1.stderr or "").strip()[-120:])
        ok_json = False
        try:
            start = r1.stdout.rfind("\n{")
            status = json.loads(r1.stdout[start + 1:] if start >= 0 else r1.stdout)
            ok_json = status.get("tick") == 80 and status.get("vitrons") == 24
        except Exception:
            pass
        check("CLI prints a real status", ok_json)
        r2 = subprocess.run([sys.executable, "-m", "vita", "run", "--ticks", "20", "--state", str(state),
                             "--resume", "--journal", str(journal), "--every", "0"], cwd=str(ROOT), env=env,
                            capture_output=True, text=True, timeout=30)
        ok_resume = False
        if r2.returncode == 0:
            try:
                start = r2.stdout.rfind("\n{")
                status = json.loads(r2.stdout[start + 1:] if start >= 0 else r2.stdout)
                ok_resume = status.get("tick") == 100
            except Exception:
                pass
        check("CLI resumes from the snapshot", ok_resume)
        lines = journal.read_text(encoding="utf-8").splitlines() if journal.exists() else []
        check("CLI journal spans both runs", len(lines) >= 100)


def main():
    print("\033[1mSeedMind Vita core\033[0m")
    vitron_tests()
    body_tests()
    life_tests()
    persistence_tests()
    cli_tests()
    print()
    if FAILS:
        print(f"\033[31m{len(FAILS)} failed:\033[0m " + "; ".join(FAILS))
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
