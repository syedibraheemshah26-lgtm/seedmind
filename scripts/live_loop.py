#!/usr/bin/env python3
"""Run one seed's always-on living loop alone, for a set number of beats.

The live server runs the same loop through ``server/living.py``. This script
shows it without a chat client or a task list:

    python3 scripts/live_loop.py --dir runtime/living --fresh --beats 30

The environment offers passages from a text file. The loop itself chooses
whether to read one, recall a memory, try its own voice, or rest. It predicts
before it learns, records the surprise and the error drop, and measures its
loss on held-out passages that were never offered.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
sys.path.insert(0, str(ROOT / "server"))

import living as living_mod  # noqa: E402


class Engine:
    def __init__(self, work: Path, cortex_max: int, prior: str = "",
                 no_bpe: bool = False) -> None:
        work.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2")}
        if no_bpe:
            env["SM_PX_NO_BPE"] = "1"
        else:
            env.pop("SM_PX_NO_BPE", None)
        env["SEEDMIND_PREDICT_PRIOR"] = str(Path(prior).resolve()) if prior \
            else str(work / "no-such-prior")
        self.err = open(work / "err.log", "w")
        self.proc = subprocess.Popen(
            [str(CORE), "--state", str(work / "brain.mmap"), "--seed", "1",
             "--cortex", str(work / "cortex.mmap"), "--cortex-max", str(cortex_max),
             "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
            text=True, bufsize=1, env=env)

    def call(self, **kw) -> dict:
        self.proc.stdin.write(json.dumps(kw) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("engine closed: " +
                               Path(self.proc.stderr.name).read_text(errors="replace")[-400:])
        return json.loads(line)

    def close(self) -> None:
        try:
            self.call(cmd="quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def load_passages(paths: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for name in paths:
        p = Path(name)
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = " ".join(line.split())
            if len(s) < 24:
                continue
            if len(s) > living_mod.MAX_TEXT:
                s = living_mod._clean(s)
            if s in seen:
                continue
            seen.add(s)
            out.append(s)
    return out


def mean_loss(core: Engine, texts: list[str]) -> float:
    if not texts:
        return 0.0
    vals = []
    for text in texts:
        ev = core.call(cmd="predict_eval", text=text)
        if not isinstance(ev, dict) or ev.get("ok") is False or ev.get("loss") is None:
            raise RuntimeError(f"held-out evaluation failed: {ev!r}")
        v = float(ev["loss"])
        if not math.isfinite(v) or v <= 0.0:
            raise RuntimeError(f"held-out evaluation gave non-real loss: {ev!r}")
        vals.append(v)
    return sum(vals) / len(vals)


def _field(value, fmt: str = "{:.3f}") -> str:
    return "unmeasured" if value is None else fmt.format(float(value))


def _errors(m) -> str:
    return "; ".join(str(m[k]) for k in
                     ("eval_error", "predict_error", "train_error", "speak_error",
                      "rest_error", "status_error")
                     if m.get(k)) or "no measurement"


def show_moment(m, width: int = 0) -> str:
    head = f"[{int(m.get('id', 0)):0{width}d}] {m.get('act', '?'):<6}"
    act = m.get("act")
    if act in ("read", "recall"):
        if m.get("surprise") is None or m.get("after") is None:
            return (f"{head} UNMEASURED error={_errors(m)} "
                    f"value={_field(m.get('value'))} | {str(m.get('memory', ''))[:46]}")
        extra = ""
        if m.get("predict_error"):
            extra = f" predict_error={m.get('predict_error')}"
        if m.get("eval_error") or m.get("train_error"):
            extra += f" error={_errors(m)}"
        return (f"{head} surprise={_field(m.get('surprise'))} -> "
                f"{_field(m.get('after'))} gain={float(m.get('gain') or 0):+.3f} "
                f"hit={'yes' if m.get('hit') else 'no'} guess={m.get('guess', '')!r} "
                f"value={_field(m.get('value'))}{extra} | {str(m.get('memory', ''))[:46]}")
    if act == "speak":
        if m.get("quiet"):
            extra = f" error={_errors(m)}" if m.get("speak_error") else ""
            state = "UNMEASURED" if m.get("value") is None else "quiet"
            words = "" if state == "quiet" else " (no words)"
            return (f"{head} {state}{words}{extra} "
                    f"value={_field(m.get('value'))}")
        if m.get("own_loss") is None:
            return (f"{head} UNMEASURED said={m.get('reply', '')!r} "
                    f"error={_errors(m)} value={_field(m.get('value'))}")
        extra = f" error={_errors(m)}" if m.get("eval_error") else ""
        return (f"{head} said={m.get('reply', '')!r} source={m.get('source', '')} "
                f"own_loss={float(m.get('own_loss')):.2f}{extra} "
                f"value={_field(m.get('value'))}")
    if m.get("value") is None or m.get("rest_error"):
        return (f"{head} UNMEASURED error={_errors(m)} "
                f"value={_field(m.get('value'))}")
    return (f"{head} fe {float(m.get('fe_before', 0)):.3f} -> "
            f"{float(m.get('fe_after', 0)):.3f} mood={m.get('mood_after', '')} "
            f"value={_field(m.get('value'))}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "runtime" / "living"))
    ap.add_argument("--text", action="append", default=[],
                    help="text file(s) to offer as experience (default: data/corpus/stories.txt)")
    ap.add_argument("--beats", type=int, default=30)
    ap.add_argument("--holdout", type=int, default=6,
                    help="last passages kept back to measure learning (0=off)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--prior", default="")
    ap.add_argument("--no-bpe", action="store_true")
    ap.add_argument("--cortex-max", type=int, default=1 << 28)
    ap.add_argument("--list", type=int, default=12, help="moments to print at the end")
    args = ap.parse_args()

    if not CORE.is_file():
        print("build first: make", file=sys.stderr)
        return 1
    work = Path(args.dir)
    if args.fresh and work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    paths = args.text or [str(ROOT / "data" / "corpus" / "stories.txt")]
    passages = load_passages(paths)
    if not passages:
        print("no usable passages", file=sys.stderr)
        return 1
    holdout = passages[-args.holdout:] if args.holdout > 0 else []
    feed = passages[:len(passages) - len(holdout)] if holdout else list(passages)

    engine = Engine(work, args.cortex_max, args.prior, args.no_bpe)
    try:
        engine.call(cmd="setparams", params=3e12)
        loop = living_mod.LivingLoop(work / "living", seed=args.seed)
        before = mean_loss(engine, holdout)
        print(f"[live] {len(feed)} passages to offer, {len(holdout)} held out, "
              f"{args.beats} beats, start tick {loop.tick_count}", flush=True)
        cursor = 0
        for _ in range(args.beats):
            # The world keeps presenting what happens; the loop chooses what
            # to attend to.
            if cursor < len(feed) and len(loop.inbox) < 2:
                loop.offer(feed[cursor], kind="world")
                cursor += 1
            m = loop.tick(engine.call)
            print(show_moment(m), flush=True)
        after = mean_loss(engine, holdout)
        vals = " ".join(f"{a}={loop.values[a]['value']:.3f}({loop.values[a]['n']})"
                        for a in living_mod.ACTS)
        counts = {a: 0 for a in living_mod.ACTS}
        for m in loop.moments:
            counts[m.get("act", "")] = counts.get(m.get("act", ""), 0) + 1
        spoke = sum(1 for m in loop.moments if m.get("act") == "speak" and not m.get("quiet"))
        print(f"[live] acts read={counts.get('read', 0)} recall={counts.get('recall', 0)} "
              f"speak={counts.get('speak', 0)} rest={counts.get('rest', 0)} "
              f"spoke={spoke} memories={len(loop.memories)}", flush=True)
        print(f"[live] values {vals}", flush=True)
        if holdout:
            print(f"[live] held-out loss {before:.4f} -> {after:.4f} "
                  f"({'better' if after < before else 'not better'})", flush=True)
        else:
            print("[live] no held-out passages", flush=True)
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
