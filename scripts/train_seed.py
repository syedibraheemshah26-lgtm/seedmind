#!/usr/bin/env python3
"""Train one seed on the shipped corpus and score it on the unseen probes.

This is the honest training harness: it drives the real engine over the same
JSONL bridge the server uses, feeds dialogue pairs to the speaking region the
way the live seed learns them, reads the prose with `speak=1`, and asks the
unseen scoreboard what the seed can say about prompts it was never taught.

    python3 scripts/train_seed.py --dir runtime/trained --epochs 3
    python3 scripts/train_seed.py --dir runtime/trained --epochs 3 --continue

Each epoch prints one JSON line: tokens, speaking weights, shape, loss,
merges and the scoreboard (clean / on topic / useful / held-out loss).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
sys.path.insert(0, str(ROOT / "server"))
import digest as digest_mod  # noqa: E402
import pathway as pathway_mod  # noqa: E402
import probes as probes_mod  # noqa: E402

PROSE_FILES = ("science.txt", "language.txt", "reading.txt", "engineering.txt",
               "mathematics.txt", "computer_science.txt", "stories.txt")
DIALOGUE_FILES = ("conversation.txt", "dialogue.txt", "firstbook.txt", "worldbook.txt")


def corpus_vocab() -> set[str]:
    words: set[str] = set()
    for folder in ("corpus", "code"):
        for p in sorted((ROOT / "data" / folder).glob("*")):
            try:
                words.update(w.lower() for w in p.read_text(encoding="utf-8", errors="replace").split())
            except OSError:
                pass
    return words


def dialogue_pairs() -> list[str]:
    pairs: list[str] = []
    seen: set[str] = set()
    for name in DIALOGUE_FILES:
        path = ROOT / "data" / "corpus" / name
        for pair in digest_mod.extract_dialogue(path.read_text(encoding="utf-8", errors="replace")):
            key = pair.lower()
            if key not in seen:
                seen.add(key)
                pairs.append(pair)
    return pairs


def prose_docs() -> list[str]:
    docs: list[str] = []
    for name in PROSE_FILES:
        path = ROOT / "data" / "corpus" / name
        raw = path.read_text(encoding="utf-8", errors="replace")
        docs.extend(pathway_mod.chunks(raw))
    return docs


class Engine:
    def __init__(self, work: Path, cortex_max: int) -> None:
        work.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2")}
        # A newborn seed starts from the birth prior when one has been built
        # (scripts/build_prior.sh -> runtime/priors/birth.prior), exactly as the
        # server passes it to the engine for a new seed.
        prior = ROOT / "runtime" / "priors" / "birth.prior"
        if prior.is_file() and not env.get("SEEDMIND_PREDICT_PRIOR", "").strip():
            env["SEEDMIND_PREDICT_PRIOR"] = str(prior)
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
            raise RuntimeError("engine closed: " + (Path(self.proc.stderr.name).read_text()[-400:]))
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


def score(core: Engine, prompts: list[str], vocab: set[str]) -> dict:
    rows = []
    for p in prompts:
        r = core.call(cmd="probe", text=p)
        reply = str(r.get("reply") or "").strip()
        if reply:
            reply = reply[0].upper() + reply[1:]
        ev = core.call(cmd="predict_eval", text=p)
        rows.append({"prompt": p, "reply": reply, "source": r.get("source", ""),
                     "loss": float(ev.get("loss") or 0.0), "acc": float(ev.get("acc") or 0.0),
                     "score": probes_mod.score_reply(p, reply, vocab)})
    return {"rows": rows, **probes_mod.summarize(rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "runtime" / "trained"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--weight", type=int, default=2, help="exposures per dialogue pair (1..8)")
    ap.add_argument("--cortex-max", type=int, default=1 << 30)
    ap.add_argument("--fresh", action="store_true", help="delete the seed dir and start over")
    ap.add_argument("--no-prose", action="store_true")
    ap.add_argument("--curve", default="")
    args = ap.parse_args()
    if not CORE.is_file():
        print("build first: make", file=sys.stderr)
        return 1
    work = Path(args.dir)
    if args.fresh and work.exists():
        shutil.rmtree(work, ignore_errors=True)
    curve_path = Path(args.curve) if args.curve else work / "curve.jsonl"
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    core = Engine(work, args.cortex_max)
    vocab = corpus_vocab()
    prompts = probes_mod.load_probes()
    pairs = dialogue_pairs()
    docs = prose_docs()
    print(f"[train] {len(pairs)} talk pairs, {len(docs)} prose passages, "
          f"{len(prompts)} unseen probes, weight {args.weight}", flush=True)
    try:
        core.call(cmd="setparams", params=3e12)
        st = core.call(cmd="status")
        px = st["cortex"]["predict"]
        print(f"[start] tokens={px['tokens']} params={px['params']} arch={px['arch']} "
              f"loss={px['loss']:.3f} merges={px['merges']}", flush=True)
        epoch0 = len(curve_path.read_text().splitlines()) if curve_path.is_file() else 0
        for ep in range(args.epochs):
            t0 = time.time()
            # Talk first: every question/answer pair trains the speaking region.
            for pair in pairs:
                core.call(cmd="nurture", text=pair, domain="dialogue",
                          weight=max(1, min(8, args.weight)), surface=1)
            # Then reading: prose goes straight to the speaking region (`speak=1`)
            # and each definition in it becomes a question the seed asks itself.
            if not args.no_prose:
                for doc in docs:
                    core.call(cmd="ingest", text=doc, speak=1, bias=0.03, salience=0.5)
                    for pair in digest_mod.self_questions(doc, limit=4)[:2]:
                        core.call(cmd="nurture", text=pair, domain="dialogue",
                                  weight=2, surface=1)
                core.call(cmd="sleep")
            st = core.call(cmd="status")
            px = st["cortex"]["predict"]
            res = score(core, prompts, vocab)
            row = {
                "epoch": epoch0 + ep + 1,
                "secs": round(time.time() - t0, 1),
                "tokens": px.get("tokens"), "params": px.get("params"),
                "arch": px.get("arch"), "window": px.get("window"),
                "vocab": px.get("vocab"), "merges": px.get("merges"),
                "loss": round(float(px.get("loss") or 0.0), 3),
                "growth": px.get("growth"),
                "answered": res.get("answered"), "clean": res.get("clean"),
                "on_topic": res.get("on_topic"), "good": res.get("good"),
                "babble": res.get("babble"),
                "held_out_loss": res.get("held_out_loss"), "top1_acc": res.get("top1_acc"),
            }
            with curve_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print("[epoch] " + json.dumps(row), flush=True)
            with (work / f"rows-{epoch0 + ep + 1}.json").open("w") as fh:
                json.dump(res["rows"], fh, indent=1)
        rows = score(core, prompts, vocab)["rows"]
        for r in rows:
            print(f"  {r['prompt']!r} -> {r['reply']!r} [{r['source']}] loss {r['loss']:.2f}")
    finally:
        core.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
