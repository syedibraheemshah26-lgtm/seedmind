"""Shared measurements for the living loop, the server and the dashboard.

Held-out loss, the fixed digested-web question check, and unprompted greeting
samples live here so ``scripts/live_loop.py`` and ``server/app.py`` report the
same numbers with the same code. Nothing here invents a question or an answer:
the Q/A pairs come from real digested web lessons already in the loop's
memories.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import living as living_mod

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


def eval_web_qa(call, pairs: list[dict], sample_count: int = 2) -> dict | None:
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
            ev = call(cmd="predict_eval", text=f"{q} {ref}")
            if isinstance(ev, dict) and ev.get("ok") is not False and ev.get("loss") is not None:
                v = float(ev["loss"])
                if math.isfinite(v) and v > 0.0:
                    losses.append(v)
        except Exception:
            pass
        ans = ""
        try:
            r = call(cmd="predict_say", prompt=q, bias="", sentences=1,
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


def mean_loss(call, texts: list[str]) -> tuple[float, float]:
    """Mean held-out loss (nats/token) and bits per input character."""
    if not texts:
        return 0.0, 0.0
    vals = []
    bpcs = []
    for text in texts:
        ev = call(cmd="predict_eval", text=text)
        if not isinstance(ev, dict) or ev.get("ok") is False or ev.get("loss") is None:
            raise RuntimeError(f"held-out evaluation failed: {ev!r}")
        v = float(ev["loss"])
        if not math.isfinite(v) or v <= 0.0:
            raise RuntimeError(f"held-out evaluation gave non-real loss: {ev!r}")
        vals.append(v)
        bpcs.append(float(ev.get("bpc") or 0.0))
    mean_bpc = sum(bpcs) / len(bpcs) if any(bpcs) else 0.0
    return sum(vals) / len(vals), mean_bpc


def sample_replies(call, count: int) -> list[dict]:
    """Sample unprompted greetings and score the ones it actually spoke."""
    out: list[dict] = []
    for _ in range(max(0, int(count))):
        try:
            g = call(cmd="greet", force=1)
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
                    ev = call(cmd="predict_eval", text=reply)
                    if isinstance(ev, dict) and ev.get("ok") is not False and ev.get("loss") is not None:
                        rec["own_loss"] = round(float(ev["loss"]), 4)
                    else:
                        rec["eval_error"] = str(ev.get("error") if isinstance(ev, dict) else ev)
                except Exception as exc:
                    rec["eval_error"] = f"{type(exc).__name__}: {exc}"
        out.append(rec)
    return out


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


def holdout_split(passages: list[str], count: int) -> tuple[list[str], list[str]]:
    """Split passages into a fixed holdout and the rest, spread over the corpus."""
    if count <= 0 or not passages:
        return [], list(passages)
    n = min(int(count), len(passages))
    if n == 1:
        idx = {len(passages) // 2}
    else:
        idx = {min(len(passages) - 1, (len(passages) - 1) * k // (n - 1))
               for k in range(n)}
    holdout = [passages[i] for i in sorted(idx)]
    feed = [p for i, p in enumerate(passages) if i not in idx]
    return holdout, feed
