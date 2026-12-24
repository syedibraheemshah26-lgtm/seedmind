#!/usr/bin/env python3
"""Run one seed's always-on living loop alone, for a set number of beats.

The live server runs the same loop through ``server/living.py``. This script
shows it without a chat client or a task list:

    python3 scripts/live_loop.py --dir runtime/living --fresh --beats 30

The environment offers passages from a text file. The loop itself chooses
whether to read one, recall a memory, try its own voice, or rest. It predicts
before it learns, records the surprise and the error drop, and measures its
loss on held-out passages that were never offered.

For a controlled run, ``--report-every N --replies K --log <path>`` records the
held-out loss, model shape, token count, act values and K sampled greetings at
fixed beat intervals. That is the curve that shows when replies stop improving.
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
import evolving_corpus  # noqa: E402


class Engine:
    def __init__(self, work: Path, cortex_max: int, prior: str = "",
                 no_bpe: bool = False) -> None:
        work.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")}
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


def load_passages(paths: list[str], chunk_limit: int | None = None) -> list[str]:
    """Group corpus lines into reading chunks up to the living text limit.

    A line-by-line feed gave one short sentence per read beat, so the model
    saw very little text for each act. Chunks keep several lines together
    (with their newlines, so greeting openings are still seen at line starts).
    """
    limit = int(chunk_limit or living_mod.MAX_TEXT)
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    files: list[Path] = []
    for name in paths:
        p = Path(name)
        if p.is_dir():
            files.extend(sorted(p.glob("*.txt")))
        elif p.is_file():
            files.append(p)
    for p in files:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = " ".join(line.split())
            if not s:
                continue
            if len(s) > limit:
                s = living_mod._clean(s, limit)
            if cur and cur_len + 1 + len(s) > limit:
                chunks.append("\n".join(cur))
                cur = []
                cur_len = 0
            cur.append(s)
            cur_len += len(s) + (1 if cur_len else 0)
            if cur_len >= limit:
                chunks.append("\n".join(cur))
                cur = []
                cur_len = 0
    if cur:
        chunks.append("\n".join(cur))
    out: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        s = living_mod._clean(chunk)
        if len(s) < 24 or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def mean_loss(core: Engine, texts: list[str]) -> tuple[float, float]:
    """Mean held-out loss (nats/token) and bits per input character."""
    if not texts:
        return 0.0, 0.0
    vals = []
    bpcs = []
    for text in texts:
        ev = core.call(cmd="predict_eval", text=text)
        if not isinstance(ev, dict) or ev.get("ok") is False or ev.get("loss") is None:
            raise RuntimeError(f"held-out evaluation failed: {ev!r}")
        v = float(ev["loss"])
        if not math.isfinite(v) or v <= 0.0:
            raise RuntimeError(f"held-out evaluation gave non-real loss: {ev!r}")
        vals.append(v)
        bpcs.append(float(ev.get("bpc") or 0.0))
    mean_bpc = sum(bpcs) / len(bpcs) if any(bpcs) else 0.0
    return sum(vals) / len(vals), mean_bpc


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
        preview = " ".join(str(m.get("memory", "")).split())[:46]
        return (f"{head} surprise={_field(m.get('surprise'))} -> "
                f"{_field(m.get('after'))} gain={float(m.get('gain') or 0):+.3f} "
                f"hit={'yes' if m.get('hit') else 'no'} guess={m.get('guess', '')!r} "
                f"value={_field(m.get('value'))}{extra} | {preview}")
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


class Anchor:
    """Keep the model at its best measured held-out loss.

    Endless growth needs a direction. This anchor saves a checkpoint whenever
    held-out loss improves over the best so far, and restores it when later
    growth or training makes held-out loss worse than that best by more than
    the allowed slack. The anchor is a checkpoint for control, not a ceiling.
    """

    def __init__(self, work: Path, enabled: bool = True, slack: float = 0.20) -> None:
        self.path = work / "anchor.ckpt"
        self.meta = work / "anchor.json"
        self.enabled = bool(enabled)
        self.slack = max(0.0, float(slack))
        self.best = None
        self.best_beat = None
        self.saves = 0
        self.restores = 0
        if self.enabled and self.meta.is_file() and self.path.is_file():
            try:
                row = json.loads(self.meta.read_text(encoding="utf-8"))
                best = row.get("best_loss")
                if isinstance(best, (int, float)) and math.isfinite(float(best)) and float(best) > 0.0:
                    self.best = float(best)
                    self.best_beat = row.get("best_beat")
                    self.saves = int(row.get("saves", 0) or 0)
                    self.restores = int(row.get("restores", 0) or 0)
            except (OSError, ValueError, TypeError):
                pass

    def _write_meta(self) -> None:
        try:
            self.meta.write_text(json.dumps({
                "best_loss": self.best, "best_beat": self.best_beat,
                "saves": self.saves, "restores": self.restores,
            }), encoding="utf-8")
        except OSError:
            pass

    def observe(self, core: Engine, loss: float | None, beat: int) -> tuple[dict, bool]:
        rec = {"enabled": self.enabled, "path": str(self.path),
               "best_loss": None if self.best is None else round(self.best, 4),
               "best_beat": self.best_beat, "saved": False, "restored": False,
               "saves": self.saves, "restores": self.restores}
        if not self.enabled or loss is None:
            return rec, False
        if self.best is None or loss < self.best - 0.0005:
            try:
                res = core.call(cmd="predict_export", path=str(self.path))
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"
                return rec, False
            if isinstance(res, dict) and res.get("ok"):
                self.best = float(loss)
                self.best_beat = int(beat)
                self.saves += 1
                rec.update(best_loss=round(self.best, 4), best_beat=self.best_beat,
                           saved=True, saves=self.saves)
                self._write_meta()
            else:
                rec["error"] = str(res.get("error") if isinstance(res, dict) else res)
            return rec, False
        if (self.path.is_file() and
                loss > self.best * (1.0 + self.slack) + 0.05):
            try:
                res = core.call(cmd="predict_import", path=str(self.path))
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"
                return rec, False
            if isinstance(res, dict) and res.get("ok"):
                self.restores += 1
                rec.update(restored=True, restores=self.restores)
                self._write_meta()
                return rec, True
            rec["error"] = str(res.get("error") if isinstance(res, dict) else res)
        return rec, False


def model_stats(core: Engine) -> tuple[dict, dict]:
    st = core.call(cmd="status")
    if not isinstance(st, dict):
        return {}, {}
    cx = st.get("cortex") if isinstance(st.get("cortex"), dict) else {}
    px = cx.get("predict") if isinstance(cx.get("predict"), dict) else {}
    return st, px


def sample_replies(core: Engine, count: int) -> list[dict]:
    out: list[dict] = []
    for _ in range(max(0, int(count))):
        rec: dict = {}
        try:
            g = core.call(cmd="greet", force=1)
        except Exception as exc:
            out.append({"error": f"{type(exc).__name__}: {exc}"})
            continue
        if not isinstance(g, dict):
            out.append({"error": "greet returned no object"})
            continue
        reply = str(g.get("reply") or "").strip()
        rec = {"reply": reply, "source": str(g.get("source") or "none"),
               "held": bool(g.get("held")), "quiet": bool(g.get("quiet")) or not reply}
        if reply:
            gl = g.get("own_loss")
            if isinstance(gl, (int, float)) and math.isfinite(float(gl)) and float(gl) > 0.0:
                rec["own_loss"] = round(float(gl), 4)
            else:
                try:
                    ev = core.call(cmd="predict_eval", text=reply)
                    if isinstance(ev, dict) and ev.get("ok") is not False and ev.get("loss") is not None:
                        rec["own_loss"] = round(float(ev["loss"]), 4)
                    else:
                        rec["eval_error"] = str(ev.get("error") if isinstance(ev, dict) else ev)
                except Exception as exc:
                    rec["eval_error"] = f"{type(exc).__name__}: {exc}"
        out.append(rec)
    return out


def report(loop, engine: Engine, holdout: list[str], beat: int, elapsed: float,
           counts: dict, replies_k: int, log_fh, evolve=None, anchor=None) -> dict:
    loss, loss_bpc = mean_loss(engine, holdout) if holdout else (None, None)
    anchor_rec, restored = (None, False)
    if anchor is not None:
        anchor_rec, restored = anchor.observe(engine, loss, beat)
        if restored:
            loss, loss_bpc = mean_loss(engine, holdout) if holdout else (None, None)
    st, px = model_stats(engine)
    rec = {
        "beat": beat,
        "elapsed_s": round(elapsed, 2),
        "held_out_loss": None if loss is None else round(loss, 4),
        "held_out_bpc": None if loss_bpc is None else round(loss_bpc, 4),
        "model": {
            "arch": px.get("arch"),
            "dim": px.get("dim"),
            "layers": px.get("layers"),
            "params": px.get("params"),
            "tokens": px.get("tokens"),
            "passages": px.get("passages"),
            "updates": px.get("updates"),
            "loss": px.get("loss"),
            "loss_recent": px.get("loss_recent"),
            "merges": px.get("merges"),
            "growth": px.get("growth"),
            "window": px.get("window"),
        },
        "acts": dict(counts),
        "values": {a: round(float(loop.values[a]["value"]), 4) for a in living_mod.ACTS},
        "memories": len(loop.memories),
        "inbox": len(loop.inbox),
        "corpus": evolve.stats() if evolve is not None else None,
        "anchor": anchor_rec,
        "replies": sample_replies(engine, replies_k) if replies_k > 0 else [],
    }
    if log_fh is not None:
        log_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_fh.flush()
    m = rec["model"]
    print(f"[report] beat={beat} t={rec['elapsed_s']:.1f}s "
          f"held_out={_field(rec['held_out_loss'], '{:.4f}')} "
          f"bpc={_field(rec['held_out_bpc'], '{:.4f}')} "
          f"arch={m.get('arch')} params={m.get('params')} "
          f"tokens={m.get('tokens')} passages={m.get('passages')} "
          f"loss={_field(m.get('loss'), '{:.4f}')} "
          f"recent={_field(m.get('loss_recent'), '{:.4f}')} "
          f"merges={m.get('merges')} growth={m.get('growth')} "
          f"values={rec['values']} acts={rec['acts']}"
          + (f" evolved={rec['corpus']['generated']} corpus_units={rec['corpus']['units']}"
             if rec.get("corpus") else "")
          + (f" anchor={'restore' if rec['anchor'].get('restored') else ('save' if rec['anchor'].get('saved') else 'keep')}"
             " best=" + _field(rec['anchor'].get('best_loss'), '{:.4f}')
             if rec.get("anchor") and rec['anchor'].get('enabled') else ""), flush=True)
    for r in rec["replies"]:
        if r.get("quiet"):
            print(f"[reply] quiet source={r.get('source', '')}"
                  + (f" error={r['error']}" if r.get("error") else ""), flush=True)
        else:
            own = r.get("own_loss")
            print(f"[reply] {r.get('reply', '')!r} source={r.get('source', '')} "
                  f"own_loss={_field(own, '{:.3f}')}", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "runtime" / "living"))
    ap.add_argument("--text", action="append", default=[],
                    help="text file(s) to offer as experience (default: data/corpus/stories.txt)")
    ap.add_argument("--beats", type=int, default=30)
    ap.add_argument("--holdout", type=int, default=2,
                    help="reading chunks spread across the corpus kept back to measure learning (0=off)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--prior", default="")
    ap.add_argument("--no-bpe", action="store_true")
    ap.add_argument("--cortex-max", type=int, default=1 << 28)
    ap.add_argument("--list", type=int, default=12, help="moments to print at the end")
    ap.add_argument("--report-every", type=int, default=0,
                    help="report held-out loss, model shape and replies every N beats")
    ap.add_argument("--replies", type=int, default=3,
                    help="unprompted replies sampled at each report")
    ap.add_argument("--log", default="", help="write report records to this JSONL file")
    ap.add_argument("--pre-codec", type=int, default=0,
                    help="pre-coin N word-piece merges from the reading feed and freeze them")
    ap.add_argument("--quiet-moments", action="store_true",
                    help="do not print every beat line; reports still print")
    ap.add_argument("--no-evolve", action="store_true",
                    help="wrap the first feed instead of composing new passages from it")
    ap.add_argument("--evolve-seed", type=int, default=0,
                    help="seed for the evolving corpus stream (default: derived from --seed)")
    ap.add_argument("--no-anchor", action="store_true",
                    help="do not save or restore the best held-out checkpoint")
    ap.add_argument("--anchor-slack", type=float, default=0.20,
                    help="restore the best checkpoint when held-out loss is this much worse (default 0.20 = 20%)")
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
    if args.holdout > 0 and passages:
        n = min(int(args.holdout), len(passages))
        if n == 1:
            idx = {len(passages) // 2}
        else:
            idx = {min(len(passages) - 1, (len(passages) - 1) * k // (n - 1)) for k in range(n)}
        holdout = [passages[i] for i in sorted(idx)]
        feed = [p for i, p in enumerate(passages) if i not in idx]
    else:
        holdout = []
        feed = list(passages)

    log_fh = None
    if args.log:
        lp = Path(args.log)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(lp, "w", encoding="utf-8")
    engine = Engine(work, args.cortex_max, args.prior, args.no_bpe)
    t0 = time.time()
    try:
        engine.call(cmd="setparams", params=3e12)
        if args.pre_codec > 0 and feed:
            codec_path = work / "codec-corpus.txt"
            codec_path.write_text("\n".join(feed), encoding="utf-8")
            cr = engine.call(cmd="predict_codec", path=str(codec_path),
                             want=args.pre_codec, freeze=1)
            print(f"[live] pre-codec added={cr.get('added')} "
                  f"ok={cr.get('ok')}" + (f" error={cr.get('error')}" if cr.get("error") else ""),
                  flush=True)
        loop = living_mod.LivingLoop(work / "living", seed=args.seed)
        anchor = Anchor(work, enabled=not args.no_anchor, slack=args.anchor_slack)
        counts = {a: 0 for a in living_mod.ACTS}
        before, before_bpc = mean_loss(engine, holdout)
        print(f"[live] {len(feed)} reading chunks to offer, {len(holdout)} held out, "
              f"{args.beats} beats, start tick {loop.tick_count}, "
              f"stream={'wrap' if args.no_evolve else 'evolve'} "
              f"anchor={'off' if args.no_anchor else 'on'}", flush=True)
        if args.report_every > 0:
            report(loop, engine, holdout, 0, time.time() - t0, counts,
                   args.replies, log_fh, anchor=anchor)
        cursor = 0
        evolve = None
        evolved_chunks = 0
        evolve_seed = args.evolve_seed or (args.seed * 7919 + 17)
        for i in range(args.beats):
            # The world keeps presenting what happens; the loop chooses what
            # to attend to. After the first pass the stream composes fresh
            # passages from the same true source sentences (holdout excluded),
            # so a long run never starves and never repeats the same order.
            if len(loop.inbox) < 8:
                chunk = None
                if feed and cursor < len(feed):
                    chunk = feed[cursor]
                    cursor += 1
                elif not args.no_evolve:
                    if evolve is None:
                        evolve = evolving_corpus.EvolvingCorpus(
                            paths, seed=evolve_seed, exclude_texts=holdout,
                            store_path=work / "evolved-corpus.jsonl")
                    elif evolved_chunks and evolved_chunks % 64 == 0:
                        evolve.refresh()
                    chunk = evolve.compose()
                    if chunk:
                        evolved_chunks += 1
                elif feed:
                    cursor = 0
                    chunk = feed[cursor]
                    cursor += 1
                if chunk:
                    loop.offer(chunk, kind="world")
            m = loop.tick(engine.call)
            counts[m.get("act", "")] = counts.get(m.get("act", ""), 0) + 1
            if not args.quiet_moments:
                print(show_moment(m), flush=True)
            if args.report_every > 0 and (i + 1) % args.report_every == 0 and i + 1 < args.beats:
                report(loop, engine, holdout, i + 1, time.time() - t0, counts,
                       args.replies, log_fh, evolve, anchor)
        after, after_bpc = mean_loss(engine, holdout)
        if args.report_every > 0:
            final_rec = report(loop, engine, holdout, args.beats, time.time() - t0, counts,
                               args.replies, log_fh, evolve, anchor)
            if final_rec.get("held_out_loss") is not None:
                after = float(final_rec["held_out_loss"])
                after_bpc = float(final_rec.get("held_out_bpc") or 0.0)
        elif anchor.enabled and holdout:
            # A run without interval reports still keeps one anchor at the end.
            _, restored = anchor.observe(engine, after, args.beats)
            if restored:
                after, after_bpc = mean_loss(engine, holdout)
        if anchor.enabled:
            print(f"[live] anchor best={_field(anchor.best, '{:.4f}')} "
                  f"beat={anchor.best_beat} saves={anchor.saves} "
                  f"restores={anchor.restores} path={anchor.path}", flush=True)
        if evolve is not None:
            cs = evolve.stats()
            print(f"[live] evolving corpus units={cs['units']} words={cs['words']} "
                  f"generated={cs['generated']} bytes={cs['bytes']}", flush=True)
        vals = " ".join(f"{a}={loop.values[a]['value']:.3f}({loop.values[a]['n']})"
                        for a in living_mod.ACTS)
        spoke = sum(1 for m in loop.moments if m.get("act") == "speak" and not m.get("quiet"))
        print(f"[live] acts read={counts.get('read', 0)} recall={counts.get('recall', 0)} "
              f"speak={counts.get('speak', 0)} rest={counts.get('rest', 0)} "
              f"spoke_recent={spoke} memories={len(loop.memories)}", flush=True)
        print(f"[live] values {vals}", flush=True)
        if holdout:
            print(f"[live] held-out loss {before:.4f} -> {after:.4f} nats/token, "
                  f"{before_bpc:.4f} -> {after_bpc:.4f} bits/char "
                  f"({'better' if after < before else 'not better'})", flush=True)
        else:
            print("[live] no held-out passages", flush=True)
        if args.list > 0:
            for m in loop.moments[-args.list:]:
                print(show_moment(m), flush=True)
    finally:
        engine.close()
        if log_fh is not None:
            log_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
