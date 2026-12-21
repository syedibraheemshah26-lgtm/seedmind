"""Command line for the Vita core.

Examples:
    python3 -m vita run --ticks 600 --seed 7
    python3 -m vita run --ticks 600 --state /tmp/vita.json --journal /tmp/vita.jsonl
    python3 -m vita run --ticks 200 --state /tmp/vita.json --resume
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import ACTIONS, VitaAgent


def cmd_run(args) -> int:
    agent = None
    if args.resume and args.state and Path(args.state).is_file():
        agent = VitaAgent.load(args.state, journal_path=args.journal or None)
    if agent is None:
        agent = VitaAgent(seed=args.seed, n_vitrons=args.vitrons,
                          journal_path=args.journal or None)

    last = None
    for _ in range(max(0, args.ticks)):
        last = agent.tick()
        if args.every > 0 and agent.tick_count % args.every == 0:
            goal = f" | goal: {last['goal']}" if last.get("goal") else ""
            print("tick %5d  action %-11s mean_need %.3f  reward %+.3f  rpe %+.3f  surprise %.3f%s"
                  % (last["tick"], last["action"], last["mean_need"],
                     last["reward"], last["rpe"], last["surprise"], goal))

    if args.state:
        agent.save(args.state)
    print(json.dumps(agent.status(), indent=2, sort_keys=True))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="vita", description="Run SeedMind's homeostatic Vita core.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run a bounded life (or resume one)")
    p.add_argument("--ticks", type=int, default=600)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--vitrons", type=int, default=24)
    p.add_argument("--state", default="", help="snapshot file to save/resume")
    p.add_argument("--journal", default="", help="JSONL diary to append to")
    p.add_argument("--resume", action="store_true", help="load --state when it exists")
    p.add_argument("--every", type=int, default=100, help="print a summary every N ticks (0 = never)")
    p.set_defaults(func=cmd_run)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
