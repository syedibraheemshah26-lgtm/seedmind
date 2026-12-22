"""The unseen scoreboard: the only number that says it can answer new things.

A seed that answers its lessons looks fluent and has learned nothing it was
not told. These probes are short prompts about things outside every corpus it
has read (see data/probes/unseen.txt), asked through the same speaking path a
visitor's message takes, with two guarantees:

* nothing is learned while scoring. The engine's ``probe`` command speaks
  through the conversation path and files nothing back, and ``predict_eval``
  is a read-only pass of the speaking region;
* the probes are never in the training stream (data/probes is not a stream
  path), so a rising score means the speaking region generalises, not that it
  memorised the test.

Scores are mechanical so they cannot be gamed:
  answered   - a non-empty reply came back from the speaking region
  sentence   - ends in . ! or ?, at least three words, no one-letter junk
  on_topic   - uses a content word from the prompt (or greets a greeting)
  no_stutter - no word three times in a row, no repeated 3-gram
  babble     - most words are outside the vocabulary the seed has read
  held_out   - mean next-token loss of the speaking region on the probe text
  top1       - share of next tokens it predicts exactly right on the probes
"""
from __future__ import annotations

import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROBES = ROOT / "data" / "probes" / "unseen.txt"

GREETINGS = {"hey", "hello", "good morning", "good evening", "good afternoon",
             "hi", "hi there", "hey there"}
STOP = {"what", "is", "a", "an", "the", "are", "you", "your", "how", "do", "does",
        "can", "i", "me", "to", "of", "and", "in", "on", "it", "this", "that", "be",
        "with", "for", "my", "am", "about", "have", "has", "did", "where", "who",
        "why", "when", "there"}
# One-letter junk, except the two real one-letter words: "a" and "i".
BAD_JUNK = re.compile(r"\b(?![ai]\b)(?:[a-z]|[0-9]+)\b")
WORD = re.compile(r"[A-Za-z][A-Za-z']+")
BABBLE_KNOWN_RATIO = 0.75


def load_probes(path: str | Path | None = None) -> list[str]:
    p = Path(path) if path else DEFAULT_PROBES
    try:
        raw = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out = []
    for line in raw.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 2 and w not in STOP}


def speech_like(reply: str, question: str, vocab: set[str]) -> bool:
    """True when most of the reply's words are words the seed has read.

    A small speaking region answers what it was never taught with word-shaped
    noise. That babble is honestly what the model produced and may be shown,
    but it is not speech and must not be filed back as dialogue.
    """
    words = [w.lower() for w in WORD.findall(str(reply or ""))]
    if not words:
        return False
    if not vocab:
        return True
    qwords = {w.lower() for w in WORD.findall(str(question or ""))}
    known = sum(1 for w in words if w in vocab or w in qwords)
    return known >= BABBLE_KNOWN_RATIO * len(words)


def score_reply(prompt: str, reply: str, vocab: set[str] | None = None) -> dict:
    r = (reply or "").strip()
    words = r.split()
    low = " " + r.lower() + " "
    p_low = prompt.lower().strip()
    out = {"answered": bool(r), "sentence": False, "on_topic": False,
           "no_stutter": False, "babble": False, "words": len(words)}
    if not r:
        return out
    out["sentence"] = (
        len(words) >= 3 and r[-1] in ".?!" and
        not BAD_JUNK.search(r) and any(ch.isalpha() for ch in r)
    )
    if p_low in GREETINGS:
        out["on_topic"] = any(g in low for g in ("hello", "hi.", "hi ", "hey", "good morning",
                                                 "good afternoon", "good evening", "glad",
                                                 "good to see"))
    else:
        out["on_topic"] = bool(content_words(prompt) & content_words(r))
    toks = [w.lower() for w in re.findall(r"[a-z']+", r)]
    triples = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
    out["no_stutter"] = (
        not any(toks[i] == toks[i + 1] == toks[i + 2] for i in range(len(toks) - 2)) and
        len(triples) == len(set(triples))
    )
    out["babble"] = not speech_like(r, prompt, vocab or set())
    return out


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    agg = {k: sum(1 for r in rows if r["score"][k]) for k in
           ("answered", "sentence", "on_topic", "no_stutter", "babble")}
    losses = [r["loss"] for r in rows if r.get("loss")]
    accs = [r["acc"] for r in rows if r.get("acc") is not None]
    # The headline: a clean sentence that is actually about the prompt and is
    # not babble. A model that answers every question with one memorised
    # sentence scores high on "clean" and near zero here, which is the truth.
    good = sum(1 for r in rows
               if r["score"]["sentence"] and r["score"]["on_topic"]
               and not r["score"]["babble"] and r["score"]["no_stutter"])
    return {
        "at": time.time(),
        "count": n,
        "answered": agg["answered"],
        "good": good,
        "clean": agg["sentence"] - sum(1 for r in rows if r["score"]["sentence"]
                                       and r["score"]["babble"]),
        "sentence": agg["sentence"],
        "on_topic": agg["on_topic"],
        "no_stutter": agg["no_stutter"],
        "babble": agg["babble"],
        "held_out_loss": round(sum(losses) / len(losses), 4) if losses else None,
        "top1_acc": round(sum(accs) / len(accs), 4) if accs else None,
    }


def evaluate(core, prompts: list[str] | None = None,
             vocab: set[str] | None = None) -> dict:
    """Ask the unseen probes, read-only, and summarise the answers."""
    prompts = prompts if prompts is not None else load_probes()
    rows = []
    for p in prompts:
        r = core.call(cmd="probe", text=p)
        reply = str(r.get("reply") or "").strip()
        if reply:
            # The spoken surface, as chat shows it: a capital opens it.
            reply = reply[0].upper() + reply[1:]
        ev = core.call(cmd="predict_eval", text=p)
        rows.append({
            "prompt": p, "reply": reply, "source": r.get("source", ""),
            "loss": float(ev.get("loss") or 0.0),
            "acc": float(ev.get("acc") or 0.0),
            "score": score_reply(p, reply, vocab),
        })
    return {"rows": rows, **summarize(rows)}
