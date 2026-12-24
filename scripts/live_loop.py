#!/usr/bin/env python3
"""Run one seed's always-on living loop alone, for a set number of beats.

The live server runs the same loop through ``server/living.py``. This script
shows it without a chat client or a task list:

    python3 scripts/live_loop.py --dir runtime/living --fresh --beats 30

The environment offers a couple of local chunks to start, then, with the
network on, prefers real pages through ``server/stream.py`` (deduplicated,
mixed, and remembered across restarts) and digests them with
``server/digest.py`` into question/answer and dialogue practice. The rest of
the local feed is still used if the web gives nothing. It never invents a
passage or shuffles one sentence into another. Trained tokens are counted by
source (digested lessons, raw web, local corpus) and reported as it learns.
If the network is off, it wraps the local feed instead of making up data.

For a controlled run, ``--report-every N --replies K --log <path>`` records the
held-out loss, model shape, token count, act values and K sampled greetings at
fixed beat intervals. That is the curve that shows when replies stop improving.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
sys.path.insert(0, str(ROOT / "server"))

import living as living_mod  # noqa: E402
import digest as digest_mod  # noqa: E402
import stream as web_stream_mod  # noqa: E402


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


QA_STOP = frozenset("""
a an the and or but if then else of to in on at by for with from as is are was
were be been being it its this that these those they them their he she his her
we our you your i me my not no so than too very can will just do does did have
has had there here when where which who whom what how why all any each more
most some such only own same also into over under again once about up out off
""".split())


def _qa_words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z0-9']+", str(text or ""))
            if len(w) > 1 and w.lower() not in QA_STOP]


def _qa_f1(answer: str, reference: str) -> float:
    ref = set(_qa_words(reference))
    got = set(_qa_words(answer))
    if not ref or not got:
        return 0.0
    shared = len(ref & got)
    if not shared:
        return 0.0
    precision = shared / len(got)
    recall = shared / len(ref)
    return 2.0 * precision * recall / (precision + recall)


def qa_pairs_from_loop(loop, limit: int) -> list[dict]:
    """Take real question/answer lessons the seed digested from web pages."""
    if limit <= 0:
        return []
    cands: list[dict] = []
    seen: set[str] = set()
    for mem in list(loop.memories) + list(loop.inbox):
        if str(mem.get("origin") or "") != "digest":
            continue
        for line in str(mem.get("text") or "").splitlines():
            line = " ".join(line.split())
            mark = line.find("? ")
            if mark < 4 or mark > len(line) - 6:
                continue
            q = line[:mark + 1].strip()
            a = line[mark + 2:].strip()
            if len(q.split()) < 2 or len(a.split()) < 3:
                continue
            key = q.lower()
            if key in seen:
                continue
            seen.add(key)
            cands.append({"q": q, "a": a[:360]})
    if len(cands) <= limit:
        return cands
    if limit == 1:
        return [cands[len(cands) // 2]]
    picks: list[int] = []
    for k in range(limit):
        idx = int(round(k * (len(cands) - 1) / float(limit - 1)))
        if idx not in picks:
            picks.append(idx)
    return [cands[i] for i in picks]


def load_or_build_qa_eval(path: Path, loop, limit: int) -> list[dict]:
    """Load a fixed quiz, or freeze one from digested web lessons."""
    if limit <= 0:
        return []
    if path.is_file():
        rows: list[dict] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                q = str(row.get("q") or "").strip()
                a = str(row.get("a") or "").strip()
                if q and a:
                    rows.append({"q": q, "a": a})
        except (OSError, ValueError, TypeError):
            rows = []
        if rows:
            return rows[:limit]
    pairs = qa_pairs_from_loop(loop, limit)
    if pairs:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n",
                            encoding="utf-8")
        except OSError:
            pass
    return pairs


def eval_web_qa(core: Engine, pairs: list[dict], sample_count: int = 2) -> dict | None:
    """Ask the fixed digested-web questions and score the replies."""
    if not pairs:
        return None
    losses: list[float] = []
    f1s: list[float] = []
    answered = 0
    samples: list[dict] = []
    for row in pairs:
        q = str(row.get("q") or "")
        ref = str(row.get("a") or "")
        if not q or not ref:
            continue
        try:
            ev = core.call(cmd="predict_eval", text=f"{q} {ref}")
            if isinstance(ev, dict) and ev.get("ok") is not False and ev.get("loss") is not None:
                v = float(ev["loss"])
                if math.isfinite(v) and v > 0.0:
                    losses.append(v)
        except Exception:
            pass
        ans = ""
        try:
            r = core.call(cmd="predict_say", prompt=q, bias="", sentences=1,
                          temperature=0.2, answer=1)
            if isinstance(r, dict) and r.get("ok") is not False:
                ans = str(r.get("text") or "").strip()
        except Exception:
            pass
        if ans:
            answered += 1
            if len(samples) < sample_count:
                samples.append({"q": q, "answer": ans[:240], "ref": ref[:240]})
        f1s.append(_qa_f1(ans, ref))
    n = len(f1s)
    if n == 0:
        return None
    return {
        "n": n,
        "answered": answered,
        "word_f1": round(sum(f1s) / n, 4),
        "answer_loss": round(sum(losses) / len(losses), 4) if losses else None,
        "samples": samples,
    }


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


def digest_lessons(text: str, limit: int = 3) -> list[tuple[str, str]]:
    """Turn one real passage into short question/answer practice lines.

    The answers are always sentences the page actually contained. Definitions
    become self-questions, dialogue-shaped pages become turn pairs, and other
    concept lines are reshaped only when their grammar holds. Nothing here
    invents a fact or rewrites one sentence into another.
    """
    if limit <= 0:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(line: str, kind: str) -> None:
        s = living_mod._clean(line, 480)
        if len(s) < 24:
            return
        key = s.lower()
        if key in seen:
            return
        seen.add(key)
        out.append((s, kind))

    try:
        for line in digest_mod.self_questions(text, limit=limit):
            add(line, "reason")
        if len(out) < limit + 1:
            for line in digest_mod.extract_dialogue(text)[:limit]:
                add(line, "dialogue")
        if len(out) < limit:
            for line in digest_mod.extract_concepts(text, limit=limit):
                add(digest_mod.digest_line(line), "concept")
    except Exception:
        return out[:limit + 1]
    return out[:limit + 1]


class WebFeed:
    """Real web reading that feeds digested practice into the living loop."""

    def __init__(self, directory: Path, offline: bool = False, simple: bool = False,
                 topics: list[str] | None = None, urls: list[str] | None = None,
                 raw_share: float = 0.25, lessons: int = 3, batch: int = 4) -> None:
        self.offline = bool(offline)
        self.raw_share = max(0.0, min(1.0, float(raw_share)))
        self.lessons_per_doc = max(0, int(lessons))
        self.batch = max(1, int(batch))
        self.every = max(1, int(round(1.0 / self.raw_share))) if self.raw_share > 0 else 0
        self.stream = None
        self.last_error = ""
        self.errors = 0
        self.docs = 0
        self.lessons = 0
        self.raw_offered = 0
        self.topics_added = 0
        if self.offline:
            return
        try:
            self.stream = web_stream_mod.Stream(directory, online=True)
            self.stream.online = True
            if simple:
                self.stream.simple = True
            for topic in topics or []:
                self.stream.add_topic(topic)
            for url in urls or []:
                res = self.stream.add_url(url)
                if not isinstance(res, dict) or not res.get("ok"):
                    self.errors += 1
                    self.last_error = str((res or {}).get("reason") if isinstance(res, dict)
                                          else res)
        except Exception as exc:
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:160]
            self.stream = None

    def offer(self, loop) -> int:
        if self.stream is None:
            return 0
        try:
            self.stream.poll_web(rounds=1)
            docs = self.stream.take(self.batch, weak=set(self.stream.weak_domains()))
        except Exception as exc:
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:160]
            return 0
        offered = 0
        for doc in docs:
            text = str(doc.get("text") or "")
            if len(text) < 40:
                continue
            self.docs += 1
            for line, kind in digest_lessons(text, self.lessons_per_doc):
                if loop.offer(line, kind=kind, origin="digest") is not None:
                    self.lessons += 1
                    offered += 1
            if self.every and (self.docs - 1) % self.every == 0:
                if loop.offer(text, kind="world", origin="web_raw") is not None:
                    self.raw_offered += 1
                    offered += 1
            title = str(doc.get("title") or "").strip()
            if title and 4 <= len(title) <= 70 and self.docs % 3 == 0:
                try:
                    res = self.stream.add_topic(title)
                    if isinstance(res, dict) and res.get("ok"):
                        self.topics_added += 1
                except Exception:
                    pass
        return offered

    def stats(self) -> dict:
        out = {"enabled": self.stream is not None, "offline": self.offline,
               "lessons": self.lessons, "raw": self.raw_offered,
               "docs": self.docs, "topics_added": self.topics_added,
               "errors": self.errors, "last_error": self.last_error}
        if self.stream is None:
            return out
        try:
            st = self.stream.stats()
        except Exception:
            return out
        out.update({
            "online": bool(st.get("online")),
            "pages": int(st.get("pages") or 0),
            "docs_in": int(st.get("docs_in") or 0),
            "docs_deduped": int(st.get("docs_deduped") or 0),
            "queue_total": int(st.get("queue_total") or 0),
            "seen": int(st.get("seen") or 0),
            "urls_seen": int(st.get("urls_seen") or 0),
            "topics": len(st.get("topics") or []),
            "last_error": str(st.get("last_error") or self.last_error)[:160],
        })
        return out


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
           counts: dict, replies_k: int, log_fh, web=None, anchor=None,
           qa_state=None) -> dict:
    loss, loss_bpc = mean_loss(engine, holdout) if holdout else (None, None)
    anchor_rec, restored = (None, False)
    if anchor is not None:
        anchor_rec, restored = anchor.observe(engine, loss, beat)
        if restored:
            loss, loss_bpc = mean_loss(engine, holdout) if holdout else (None, None)
    qa_rec = None
    if qa_state is not None and int(qa_state.get("limit", 0)) > 0:
        if not qa_state.get("pairs"):
            qa_state["pairs"] = load_or_build_qa_eval(
                Path(str(qa_state.get("path") or "")), loop, int(qa_state["limit"]))
        if qa_state.get("pairs"):
            qa_rec = eval_web_qa(engine, qa_state["pairs"],
                                 int(qa_state.get("samples", 2)))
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
        "trained_tokens": {k: int(loop.token_account.get(k, 0))
                           for k in living_mod.TOKEN_SOURCES},
        "memories": len(loop.memories),
        "inbox": len(loop.inbox),
        "web": web.stats() if web is not None else None,
        "web_qa": qa_rec,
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
          f"values={rec['values']} acts={rec['acts']} "
          f"tok_digest={rec['trained_tokens'].get('digest', 0)} "
          f"tok_web_raw={rec['trained_tokens'].get('web_raw', 0)} "
          f"tok_local={rec['trained_tokens'].get('local', 0)} "
          f"tok_other={rec['trained_tokens'].get('other', 0)}"
          + (f" web_pages={rec['web'].get('pages', 0)} web_docs={rec['web'].get('docs_in', 0)}"
             f" web_lessons={rec['web'].get('lessons', 0)} web_seen={rec['web'].get('seen', 0)}"
             if rec.get("web") and rec['web'].get('enabled') else "")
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
    if qa_rec:
        print(f"[qa] n={qa_rec['n']} answered={qa_rec['answered']}/{qa_rec['n']} "
              f"word_f1={qa_rec['word_f1']:.3f} "
              f"answer_loss={_field(qa_rec['answer_loss'], '{:.4f}')}", flush=True)
        for s in qa_rec.get("samples", []):
            print(f"[qa] Q: {s['q']} -> {s['answer']!r}", flush=True)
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
    ap.add_argument("--offline", action="store_true",
                    help="do not fetch from the web; wrap the local feed after it ends")
    ap.add_argument("--web-topic", action="append", default=[],
                    help="an extra topic for the web crawler to study (repeatable)")
    ap.add_argument("--web-url", action="append", default=[],
                    help="an extra allowlisted page for the web crawler (repeatable)")
    ap.add_argument("--web-raw", type=float, default=0.25,
                    help="share of fetched pages also offered raw, not only digested (default 0.25)")
    ap.add_argument("--web-lessons", type=int, default=3,
                    help="digested question/answer lines per fetched passage (default 3, 0=off)")
    ap.add_argument("--web-batch", type=int, default=4,
                    help="passages taken from the web queue per refill (default 4)")
    ap.add_argument("--web-after", type=int, default=2,
                    help="local chunks offered before the web is preferred (default 2)")
    ap.add_argument("--simple-web", action="store_true",
                    help="prefer Simple English Wikipedia pages while the seed is young")
    ap.add_argument("--no-anchor", action="store_true",
                    help="do not save or restore the best held-out checkpoint")
    ap.add_argument("--anchor-slack", type=float, default=0.20,
                    help="restore the best checkpoint when held-out loss is this much worse (default 0.20 = 20%)")
    ap.add_argument("--qa-eval", type=int, default=8,
                    help="number of digested web questions kept as a fixed answer check (0=off)")
    ap.add_argument("--qa-eval-file", default="",
                    help="path for the fixed question/answer check (default: <dir>/web-qa-eval.jsonl)")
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
        web = WebFeed(work / "stream", offline=args.offline, simple=args.simple_web,
                      topics=args.web_topic, urls=args.web_url,
                      raw_share=args.web_raw, lessons=args.web_lessons,
                      batch=args.web_batch)
        qa_state = None
        if args.qa_eval > 0:
            qa_path = Path(args.qa_eval_file) if args.qa_eval_file else work / "web-qa-eval.jsonl"
            qa_state = {"path": str(qa_path), "limit": args.qa_eval, "pairs": []}
        counts = {a: 0 for a in living_mod.ACTS}
        before, before_bpc = mean_loss(engine, holdout)
        print(f"[live] {len(feed)} reading chunks to offer, {len(holdout)} held out, "
              f"{args.beats} beats, start tick {loop.tick_count}, "
              f"stream={'offline-wrap' if args.offline else 'web+digest'} "
              f"anchor={'off' if args.no_anchor else 'on'}", flush=True)
        if args.report_every > 0:
            report(loop, engine, holdout, 0, time.time() - t0, counts,
                   args.replies, log_fh, web=web, anchor=anchor, qa_state=qa_state)
        cursor = 0
        refills = 0
        for i in range(args.beats):
            # The world keeps presenting what happens; the loop chooses what
            # to attend to. A couple of local chunks start the mind, then real
            # web pages are preferred and digested into practice while the
            # rest of the local corpus still waits. No synthetic text is made.
            if len(loop.inbox) < 8:
                refills += 1
                got = 0
                local_left = bool(feed) and cursor < len(feed)
                prefer_web = (not args.offline and web.stream is not None
                              and (refills > args.web_after or not local_left))
                if prefer_web:
                    got = web.offer(loop)
                if got == 0 and local_left:
                    loop.offer(feed[cursor], kind="world", origin="local")
                    cursor += 1
                elif got == 0 and args.offline and feed:
                    cursor = 0
                    loop.offer(feed[cursor], kind="world", origin="local")
                    cursor += 1
            m = loop.tick(engine.call)
            counts[m.get("act", "")] = counts.get(m.get("act", ""), 0) + 1
            if not args.quiet_moments:
                print(show_moment(m), flush=True)
            if args.report_every > 0 and (i + 1) % args.report_every == 0 and i + 1 < args.beats:
                report(loop, engine, holdout, i + 1, time.time() - t0, counts,
                       args.replies, log_fh, web, anchor, qa_state)
        after, after_bpc = mean_loss(engine, holdout)
        if args.report_every > 0:
            final_rec = report(loop, engine, holdout, args.beats, time.time() - t0, counts,
                               args.replies, log_fh, web, anchor, qa_state)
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
        if web.stream is not None:
            ws = web.stats()
            print(f"[live] web pages={ws.get('pages', 0)} docs={ws.get('docs_in', 0)} "
                  f"deduped={ws.get('docs_deduped', 0)} seen={ws.get('seen', 0)} "
                  f"lessons={ws.get('lessons', 0)} raw={ws.get('raw', 0)} "
                  f"topics={ws.get('topics', 0)} errors={ws.get('errors', 0)} "
                  f"error={ws.get('last_error') or 'none'}", flush=True)
        vals = " ".join(f"{a}={loop.values[a]['value']:.3f}({loop.values[a]['n']})"
                        for a in living_mod.ACTS)
        spoke = sum(1 for m in loop.moments if m.get("act") == "speak" and not m.get("quiet"))
        print(f"[live] acts read={counts.get('read', 0)} recall={counts.get('recall', 0)} "
              f"speak={counts.get('speak', 0)} rest={counts.get('rest', 0)} "
              f"spoke_recent={spoke} memories={len(loop.memories)}", flush=True)
        acct = {k: int(loop.token_account.get(k, 0)) for k in living_mod.TOKEN_SOURCES}
        total_tok = sum(acct.values())
        digest_share = (100.0 * acct.get("digest", 0) / total_tok) if total_tok else 0.0
        print(f"[live] trained tokens digest={acct.get('digest', 0)} "
              f"web_raw={acct.get('web_raw', 0)} local={acct.get('local', 0)} "
              f"other={acct.get('other', 0)} total={total_tok} "
              f"digest_share={digest_share:.1f}%", flush=True)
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
