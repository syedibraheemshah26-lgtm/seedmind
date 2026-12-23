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
import random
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
               "mathematics.txt", "computer_science.txt", "stories.txt",
               "definitions.txt")
CORE_FILES = ("core.txt",)
DIALOGUE_FILES = ("core.txt", "conversation.txt", "dialogue.txt", "firstbook.txt", "worldbook.txt")


def corpus_vocab() -> set[str]:
    words: set[str] = set()
    for folder in ("corpus", "code"):
        for p in sorted((ROOT / "data" / folder).glob("*")):
            try:
                words.update(w.lower() for w in p.read_text(encoding="utf-8", errors="replace").split())
            except OSError:
                pass
    return words


def dialogue_pairs(names: tuple[str, ...] | None = None) -> list[str]:
    pairs: list[str] = []
    seen: set[str] = set()
    for name in (names if names is not None else DIALOGUE_FILES):
        path = ROOT / "data" / "corpus" / name
        if not path.is_file():
            continue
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
    def __init__(self, work: Path, cortex_max: int, no_prior: bool = False,
                 grow_lexicon: bool = False) -> None:
        work.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2")}
        # A seed that starts from a prior already has its alphabet. Hold it
        # still during training so the tokenizer does not change under the
        # weights; --grow-lexicon (or a random birth) lets it grow instead.
        if not grow_lexicon and not no_prior:
            env["SM_PX_NO_BPE"] = "1"
        # A newborn seed starts from the birth prior when one has been built
        # (scripts/build_prior.sh -> runtime/priors/birth.prior), exactly as the
        # server passes it to the engine for a new seed. --no-prior starts from
        # random weights instead, so a fresh mind can be trained end to end.
        prior = ROOT / "runtime" / "priors" / "birth.prior"
        if no_prior:
            env["SEEDMIND_PREDICT_PRIOR"] = str(work / "no-such-prior")
        elif prior.is_file() and not env.get("SEEDMIND_PREDICT_PRIOR", "").strip():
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
    ap.add_argument("--core-weight", type=int, default=6,
                    help="extra exposures per pair from data/corpus/core.txt (0..8)")
    ap.add_argument("--cortex-max", type=int, default=1 << 30)
    ap.add_argument("--fresh", action="store_true", help="delete the seed dir and start over")
    ap.add_argument("--no-prose", action="store_true")
    ap.add_argument("--no-prior", action="store_true", help="start from random weights")
    ap.add_argument("--grow-lexicon", action="store_true",
                    help="let the byte-pair alphabet grow during training")
    ap.add_argument("--dialogue", default="", help="comma list of dialogue files (default: all)")
    ap.add_argument("--prose", default="", help="comma list of prose files (default: all)")
    ap.add_argument("--curve", default="")
    args = ap.parse_args()
    global DIALOGUE_FILES, PROSE_FILES
    if args.dialogue:
        DIALOGUE_FILES = tuple(x.strip() for x in args.dialogue.split(",") if x.strip())
    if args.prose:
        PROSE_FILES = tuple(x.strip() for x in args.prose.split(",") if x.strip())
    if not CORE.is_file():
        print("build first: make", file=sys.stderr)
        return 1
    work = Path(args.dir)
    if args.fresh and work.exists():
        shutil.rmtree(work, ignore_errors=True)
    curve_path = Path(args.curve) if args.curve else work / "curve.jsonl"
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    core = Engine(work, args.cortex_max, no_prior=args.no_prior,
                  grow_lexicon=args.grow_lexicon)
    vocab = corpus_vocab()
    prompts = probes_mod.load_probes()
    pairs = dialogue_pairs()
    core_pairs = dialogue_pairs(CORE_FILES)
    docs = prose_docs()
    probes_low = [p.lower() for p in prompts]

    def leaks_probe(text: str) -> bool:
        low = text.lower()
        return any(p in low for p in probes_low)

    kept = [p for p in pairs if not leaks_probe(p)]
    if len(kept) != len(pairs):
        print(f"[train] WARNING dropped {len(pairs) - len(kept)} talk pairs that leak a probe",
              file=sys.stderr, flush=True)
        pairs = kept
    print(f"[train] {len(pairs)} talk pairs, {len(docs)} prose passages, "
          f"{len(prompts)} unseen probes, weight {args.weight}", flush=True)
    try:
        core.call(cmd="setparams", params=3e12)
        st = core.call(cmd="status")
        px = st["cortex"]["predict"]
        print(f"[start] tokens={px['tokens']} params={px['params']} arch={px['arch']} "
              f"loss={px['loss']:.3f} merges={px['merges']}", flush=True)
        epoch0 = len(curve_path.read_text().splitlines()) if curve_path.is_file() else 0
        rng = random.Random(20261222)
        for ep in range(args.epochs):
            t0 = time.time()
            # Shuffle every epoch. A fixed order makes the speaking region fit
            # the last file it saw and forget the first one; a fresh order
            # spreads each lesson across the whole run so all of it stays.
            talk = list(pairs)
            rng.shuffle(talk)
            read = list(docs)
            rng.shuffle(read)
            # The core lessons (the everyday talk and the definitions a
            # visitor asks about) get extra practice before the wider set.
            if args.core_weight > 0:
                core_talk = list(core_pairs)
                rng.shuffle(core_talk)
                for pair in core_talk:
                    core.call(cmd="nurture", text=pair, domain="dialogue",
                              weight=max(1, min(8, args.core_weight)), surface=1)
            # Talk first: every question/answer pair trains the speaking region.
            for pair in talk:
                core.call(cmd="nurture", text=pair, domain="dialogue",
                          weight=max(1, min(8, args.weight)), surface=1)
            # Then reading: prose goes straight to the speaking region (`speak=1`)
            # and each definition in it becomes a question the seed asks itself.
            if not args.no_prose:
                for doc in read:
                    core.call(cmd="ingest", text=doc, speak=1, bias=0.03, salience=0.5)
                    for pair in digest_mod.self_questions(doc, limit=4)[:2]:
                        if leaks_probe(pair):
                            continue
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
