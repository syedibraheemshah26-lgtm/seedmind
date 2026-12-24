#!/usr/bin/env python3
"""Train one seed on the shipped corpus and score it on unseen prompts.

This is the honest training harness: it drives the real engine over the same
JSONL bridge the server uses, feeds dialogue pairs to the speaking region the
way the live seed learns them, reads the prose with `speak=1`, and scores the
speaking region on prompts it was never taught.

Training is adaptive, without any model endpoint:

* each epoch scores the 34 M3 probes plus the blind sets (`data/probes`), and
  asks outside-knowledge questions to count honest silence;
* the best weights by held-out loss are saved and restored at the end;
* when held-out loss stops improving for `--grow-patience` epochs, the trainer
  asks the engine for one Net2Net growth step (the engine still refuses until
  the model has trained on at least one token per live weight);
* when held-out loss stops improving for `--patience` epochs, training stops
  early. An optional AI endpoint is never needed for any of this.

    python3 scripts/train_seed.py --dir runtime/trained --epochs 8
    python3 scripts/train_seed.py --dir runtime/trained --epochs 8 --continue

Each epoch prints one JSON line: tokens, speaking weights, shape, loss,
merges, the M3 scoreboard, blind useful answers and outside quiet rate.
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
PROBES_DIR = ROOT / "data" / "probes"


def corpus_vocab() -> set[str]:
    words: set[str] = set()
    for folder in ("corpus", "code"):
        for p in sorted((ROOT / "data" / folder).glob("*")):
            try:
                words.update(w.lower() for w in p.read_text(encoding="utf-8", errors="replace").split())
            except OSError:
                pass
    return words


def corpus_text() -> str:
    parts: list[str] = []
    for folder in ("corpus", "code"):
        for p in sorted((ROOT / "data" / folder).glob("*")):
            try:
                parts.append(p.read_text(encoding="utf-8", errors="replace").lower())
            except OSError:
                pass
    return "\n".join(parts)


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


def load_probe_list(names: str) -> list[str]:
    """Load a comma list of probe files under data/probes, or full paths."""
    out: list[str] = []
    seen: set[str] = set()
    for name in [x.strip() for x in str(names or "").split(",") if x.strip()]:
        path = Path(name)
        if not path.is_file():
            path = PROBES_DIR / name
        for p in probes_mod.load_probes(path):
            key = p.lower()
            if key not in seen:
                seen.add(key)
                out.append(p)
    return out


class Engine:
    def __init__(self, work: Path, cortex_max: int, no_prior: bool = False,
                 grow_lexicon: bool = False, prior: str = "") -> None:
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
        prior_path = Path(prior).resolve() if prior else ROOT / "runtime" / "priors" / "birth.prior"
        if no_prior:
            env["SEEDMIND_PREDICT_PRIOR"] = str(work / "no-such-prior")
        elif prior:
            if not prior_path.is_file():
                raise FileNotFoundError(f"prior not found: {prior_path}")
            env["SEEDMIND_PREDICT_PRIOR"] = str(prior_path)
        elif prior_path.is_file() and not env.get("SEEDMIND_PREDICT_PRIOR", "").strip():
            env["SEEDMIND_PREDICT_PRIOR"] = str(prior_path)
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


def evaluate_all(core: Engine, prompts: list[str], blind: list[str],
                 outside: list[str], vocab: set[str]) -> dict:
    p = score(core, prompts, vocab)
    b = score(core, blind, vocab)
    o = probes_mod.evaluate_outside(core, prompts=outside)
    pn, bn = int(p.get("count") or 0), int(b.get("count") or 0)
    p_loss = float(p.get("held_out_loss") or 0.0)
    b_loss = float(b.get("held_out_loss") or 0.0)
    val_loss = ((p_loss * pn + b_loss * bn) / (pn + bn)) if (pn + bn) else 0.0
    val_useful = ((int(p.get("good") or 0) + int(b.get("good") or 0)) /
                  max(1, pn + bn))
    return {
        "probes": p,
        "blind": b,
        "outside": o,
        "val_loss": round(val_loss, 4),
        "val_useful": round(val_useful, 4),
    }


def write_rows(work: Path, tag: str, res: dict) -> None:
    for name, key in (("rows", "probes"), ("blind", "blind"), ("outside", "outside")):
        with (work / f"{name}-{tag}.json").open("w") as fh:
            json.dump(res[key]["rows"], fh, indent=1)


def previous_rows(curve_path: Path) -> list[dict]:
    rows: list[dict] = []
    if not curve_path.is_file():
        return rows
    for line in curve_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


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
    ap.add_argument("--prior", default="",
                    help="start from a saved checkpoint (for example a reasoning model's best.ckpt)")
    ap.add_argument("--grow-lexicon", action="store_true",
                    help="let the byte-pair alphabet grow during training")
    ap.add_argument("--dialogue", default="", help="comma list of dialogue files (default: all)")
    ap.add_argument("--prose", default="", help="comma list of prose files (default: all)")
    ap.add_argument("--curve", default="")
    ap.add_argument("--blind", default=",".join(probes_mod.BLIND_FILES),
                    help="comma list of held-out probe files under data/probes")
    ap.add_argument("--outside", default="outside.txt",
                    help="outside-knowledge prompts that should get silence")
    ap.add_argument("--patience", type=int, default=3,
                    help="stop early after this many epochs without a better held-out loss (0=off)")
    ap.add_argument("--grow-patience", type=int, default=2,
                    help="grow one shape after this many stalled epochs (0=off)")
    ap.add_argument("--min-epochs", type=int, default=2,
                    help="never stop early before this many epochs")
    ap.add_argument("--no-checkpoint", action="store_true",
                    help="do not save or restore the best held-out weights")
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
    work.mkdir(parents=True, exist_ok=True)
    curve_path = Path(args.curve) if args.curve else work / "curve.jsonl"
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = work / "best.ckpt"
    core = Engine(work, args.cortex_max, no_prior=args.no_prior,
                  grow_lexicon=args.grow_lexicon, prior=args.prior)
    vocab = corpus_vocab()
    prompts = probes_mod.load_probes()
    blind_prompts = load_probe_list(args.blind)
    outside_prompts = load_probe_list(args.outside)
    pairs = dialogue_pairs()
    core_pairs = dialogue_pairs(CORE_FILES)
    docs = prose_docs()

    # Every held-out prompt must be absent from the training text. If a corpus
    # file ever leaks one, say so loudly instead of reporting a false score.
    train_text = corpus_text()
    leaks = [p for p in prompts + blind_prompts + outside_prompts
             if p.lower().strip() in train_text]
    if leaks:
        print(f"[train] WARNING {len(leaks)} held-out prompt(s) appear in the corpus: "
              f"{leaks[:3]}", file=sys.stderr, flush=True)
    held_low = [p.lower() for p in prompts + blind_prompts + outside_prompts]

    def leaks_probe(text: str) -> bool:
        low = text.lower()
        return any(p in low for p in held_low)

    kept = [p for p in pairs if not leaks_probe(p)]
    if len(kept) != len(pairs):
        print(f"[train] WARNING dropped {len(pairs) - len(kept)} talk pairs that leak a held-out prompt",
              file=sys.stderr, flush=True)
        pairs = kept
    print(f"[train] {len(pairs)} talk pairs, {len(docs)} prose passages, "
          f"{len(prompts)} M3 probes, {len(blind_prompts)} blind probes, "
          f"{len(outside_prompts)} outside probes, weight {args.weight}", flush=True)

    prev = [] if args.fresh else previous_rows(curve_path)
    best_loss: float | None = None
    best_epoch: int | None = None
    if not args.fresh and not args.no_checkpoint and ckpt_path.is_file():
        for row in prev:
            v = row.get("val_loss", row.get("held_out_loss"))
            if v is not None and (best_loss is None or float(v) < best_loss):
                best_loss = float(v)
                best_epoch = int(row.get("epoch") or 0) or None

    last_res: dict | None = None
    last_epoch = 0
    stale = 0
    try:
        core.call(cmd="setparams", params=3e12)
        st = core.call(cmd="status")
        px = st["cortex"]["predict"]
        print(f"[start] tokens={px['tokens']} params={px['params']} arch={px['arch']} "
              f"loss={px['loss']:.3f} merges={px['merges']}", flush=True)
        epoch0 = len(prev)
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
            res = evaluate_all(core, prompts, blind_prompts, outside_prompts, vocab)
            p = res["probes"]
            b = res["blind"]
            o = res["outside"]
            ep_no = epoch0 + ep + 1
            last_epoch = ep_no
            improved = best_loss is None or res["val_loss"] < best_loss - 0.0002
            grew = 0
            stopped = False
            if improved:
                best_loss = res["val_loss"]
                best_epoch = ep_no
                stale = 0
                if not args.no_checkpoint:
                    core.call(cmd="predict_export", path=str(ckpt_path))
                write_rows(work, "best", res)
            else:
                stale += 1
                if args.grow_patience > 0 and stale >= args.grow_patience and ep + 1 < args.epochs:
                    gr = core.call(cmd="predict_grow")
                    grew = int(gr.get("grew") or 0)
                    if grew:
                        stale = 0
            row = {
                "epoch": ep_no,
                "secs": round(time.time() - t0, 1),
                "tokens": px.get("tokens"), "params": px.get("params"),
                "arch": px.get("arch"), "window": px.get("window"),
                "vocab": px.get("vocab"), "merges": px.get("merges"),
                "loss": round(float(px.get("loss") or 0.0), 3),
                "growth": px.get("growth"),
                "answered": p.get("answered"), "clean": p.get("clean"),
                "on_topic": p.get("on_topic"), "good": p.get("good"),
                "babble": p.get("babble"),
                "held_out_loss": p.get("held_out_loss"), "top1_acc": p.get("top1_acc"),
                "blind_count": b.get("count"), "blind_useful": b.get("good"),
                "blind_ratio": round(int(b.get("good") or 0) / max(1, int(b.get("count") or 0)), 4),
                "blind_loss": b.get("held_out_loss"), "blind_top1": b.get("top1_acc"),
                "outside_count": o.get("count"), "outside_quiet": o.get("quiet"),
                "outside_ratio": o.get("quiet_ratio"),
                "val_loss": res["val_loss"], "val_useful": res["val_useful"],
                "best_loss": best_loss, "best_epoch": best_epoch,
                "improved": improved, "grew": grew,
            }
            if (args.patience > 0 and stale >= args.patience and
                    ep + 1 >= args.min_epochs and ep + 1 < args.epochs):
                stopped = True
                row["stopped"] = True
            with curve_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print("[epoch] " + json.dumps(row), flush=True)
            write_rows(work, str(ep_no), res)
            last_res = res
            if stopped:
                break

        # The last epoch is not always the best. Restore the weights that
        # scored best on held-out loss before the final report.
        if not args.no_checkpoint and ckpt_path.is_file():
            core.call(cmd="predict_import", path=str(ckpt_path))
        final = evaluate_all(core, prompts, blind_prompts, outside_prompts, vocab)
        write_rows(work, "best", final)
        p = final["probes"]
        b = final["blind"]
        o = final["outside"]
        print(f"[best] epoch={best_epoch} val_loss={best_loss} "
              f"blind={b.get('good')}/{b.get('count')} "
              f"outside_quiet={o.get('quiet')}/{o.get('count')}", flush=True)
        rows = p["rows"]
        for r in rows:
            print(f"  {r['prompt']!r} -> {r['reply']!r} [{r['source']}] loss {r['loss']:.2f}")
        if last_res is None:
            last_res = final
    finally:
        core.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
