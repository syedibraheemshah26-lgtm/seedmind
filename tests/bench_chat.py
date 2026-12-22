#!/usr/bin/env python3
"""Conversation bench: does the seed answer like someone who was taught to talk?

Drives the real engine over JSONL in a scratch directory under /tmp (never in
the project tree). The seed is born, reads the shipped corpus through the
normal ingest path (study region + digest gate), is taught the same first
conversation priors a companion would trigger, then answers 20 prompts.

Scores are deliberately simple and mechanical so they cannot be gamed:
  * answered   - a non-empty reply came back
  * sentence   - ends in . ! or ?, has >= 3 words, no 1-letter junk words
  * on_topic   - the reply uses a content word from the prompt, or is a
                 greeting for a greeting
  * no_stutter - no word repeated three times in a row and no 3-gram loop
  * length     - words in the reply (reported, not scored)
Also prints the raw transcript so a human can judge what the score cannot.

Usage: python3 tests/bench_chat.py [--json OUT] [--corpus DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
sys.path.insert(0, str(ROOT / "server"))
import digest as digest_mod  # noqa: E402

PROMPTS = [
    "hey", "hello", "how are you", "what is your name", "who are you",
    "what are you doing", "what is a cache", "what is memory", "what is a function",
    "what is a loop", "what is a variable", "how do you learn", "do you like reading",
    "can you help me", "do you understand", "thank you", "good night", "what is a list",
    "how is your day", "what are you thinking about",
]
GREETINGS = {"hey", "hello", "good morning", "good evening", "hi"}
STOP = {"what", "is", "a", "an", "the", "are", "you", "your", "how", "do", "does",
        "can", "i", "me", "to", "of", "and", "in", "on", "it", "this", "that", "be",
        "with", "for", "my", "am", "about"}
BAD_JUNK = re.compile(r"\b(?![ai]\b)(?:[a-z]|[0-9]+)\b")


def content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 2 and w not in STOP}


def score(prompt: str, reply: str) -> dict:
    r = (reply or "").strip()
    words = r.split()
    low = " " + r.lower() + " "
    p_low = prompt.lower().strip()
    out = {"answered": bool(r), "sentence": False, "on_topic": False, "no_stutter": False,
           "words": len(words)}
    if not r:
        return out
    out["sentence"] = (
        len(words) >= 3 and r[-1] in ".?!" and
        not BAD_JUNK.search(r) and any(ch.isalpha() for ch in r)
    )
    if p_low in GREETINGS:
        out["on_topic"] = any(g in low for g in ("hello", "hi.", "hi ", "hey", "good morning",
                                                 "good evening", "glad", "good to see"))
    else:
        out["on_topic"] = bool(content_words(prompt) & content_words(r))
    toks = [w.lower() for w in re.findall(r"[a-z']+", r)]
    triples = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    out["no_stutter"] = (
        not any(toks[i] == toks[i + 1] == toks[i + 2] for i in range(len(toks) - 2)) and
        len(triples) == len(set(triples))
    )
    return out


class Core:
    def __init__(self, scratch: Path) -> None:
        self.proc = subprocess.Popen(
            [str(CORE), "--state", str(scratch / "s.json"), "--seed", "7",
             "--cortex", str(scratch / "cx.mmap"), "--cortex-max", str(64 << 20), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, env={**os.environ, "SEEDMIND_PREDICT_PRIOR": ""})

    def call(self, **kw) -> dict:
        self.proc.stdin.write(json.dumps(kw) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("engine closed")
        return json.loads(line)

    def close(self) -> None:
        try:
            self.call(cmd="quit")
        except Exception:
            pass
        self.proc.kill()


def read_corpus(corpus: Path, limit_docs: int) -> list[tuple[str, str]]:
    docs = []
    for path in sorted(corpus.glob("*.txt"))[:limit_docs]:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if text.strip():
            docs.append((path.stem, text))
    return docs


def run(corpus: Path, limit_docs: int, teach: bool = True, prior_reps: int = 64) -> dict:
    scratch = Path(tempfile.mkdtemp(prefix="seedmind-bench-"))
    os.environ["SM_PX_PRIOR_REPS"] = str(prior_reps)
    core = Core(scratch)
    t0 = time.time()
    try:
        if teach:
            docs = read_corpus(corpus, limit_docs)
            prose: list[tuple[str, str]] = []
            # Stage 1, talk: dialogue documents go to the speaking region as
            # clean question/answer pairs, one pair at a time.
            for name, text in docs:
                pairs = digest_mod.extract_dialogue(text)
                if pairs:
                    for pair in pairs[:64]:
                        core.call(cmd="nurture", text=pair, domain="dialogue", weight=2,
                                  surface=1)
                else:
                    prose.append((name, text))
            # Stage 2, reading: now that the speaking region can talk, raw
            # reading trains the speaking region itself (speak=1) and concept
            # lines cross into the speaking region too.
            for name, text in prose:
                core.call(cmd="ingest", text=text[:4000], bias=0.03, salience=0.5, speak=1)
                for line in digest_mod.extract_concepts(text, limit=6):
                    core.call(cmd="digest", text=digest_mod.digest_line(line), weight=2)
        # The unseen scoreboard first, before the taught prompts touch the
        # weights: read-only probes from data/probes (never in the stream).
        unseen = None
        try:
            import probes as probes_mod
            unseen = probes_mod.evaluate(core)
        except Exception as exc:  # a bench without a scoreboard still runs
            unseen = {"error": f"{type(exc).__name__}: {exc}"[:120]}
        rows = []
        for p in PROMPTS:
            r = core.call(cmd="perceive", text=p, domain="dialogue", weight=5)
            reply = str(r.get("reply") or "").strip()
            rows.append({"prompt": p, "reply": reply, "source": r.get("source", ""),
                         "score": score(p, reply)})
        st = core.call(cmd="status")
        cx = st.get("cortex", {})
        return {
            "rows": rows,
            "unseen": unseen,
            "secs": round(time.time() - t0, 1),
            "base": {k: cx.get("predict", {}).get(k) for k in ("tokens", "loss", "params", "arch", "merges")},
            "study": {k: cx.get("study", {}).get(k) for k in ("tokens", "loss", "params", "arch", "merges")},
            "params": st.get("params"),
        }
    finally:
        core.close()
        shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus"))
    ap.add_argument("--docs", type=int, default=40)
    ap.add_argument("--json", default="")
    ap.add_argument("--teach", type=int, default=1)
    ap.add_argument("--reps", type=int, default=64)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if not CORE.is_file():
        print("bin/seedmind-core missing; run make first", file=sys.stderr)
        return 2
    res = run(Path(a.corpus), a.docs, bool(a.teach), a.reps)
    rows = res["rows"]
    n = len(rows)
    agg = {k: sum(1 for r in rows if r["score"][k]) for k in ("answered", "sentence", "on_topic", "no_stutter")}
    agg["words"] = round(sum(r["score"]["words"] for r in rows) / max(1, n), 1)
    if not a.quiet:
        for r in rows:
            s = r["score"]
            flag = "".join(c if s[k] else "-" for c, k in
                           (("A", "answered"), ("S", "sentence"), ("T", "on_topic"), ("N", "no_stutter")))
            print(f"  you> {r['prompt']}\n  seed> {r['reply'] or '(no reply)'}   [{flag}]")
    print(f"\nanswered {agg['answered']}/{n}  sentence {agg['sentence']}/{n}  "
          f"on_topic {agg['on_topic']}/{n}  no_stutter {agg['no_stutter']}/{n}  avg_words {agg['words']}")
    u = res.get("unseen") or {}
    if u.get("rows"):
        m = u["count"]
        print(f"UNSEEN  useful {u['good']}/{m}  answered {u['answered']}/{m}  clean {u['clean']}/{m}  "
              f"on_topic {u['on_topic']}/{m}  babble {u['babble']}/{m}  "
              f"held_out_loss {u['held_out_loss']}  top1 {u['top1_acc']}")
        if not a.quiet:
            for r in u["rows"]:
                if r["reply"] or r["score"]["sentence"]:
                    print(f"  unseen> {r['prompt']}\n  seed>   {r['reply'] or '(quiet)'}   "
                          f"[babble={r['score']['babble']} loss={r['loss']}]")
    print(f"base  {res['base']}")
    print(f"study {res['study']}   secs {res['secs']}")
    if a.json:
        Path(a.json).write_text(json.dumps({"agg": agg, **res}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
