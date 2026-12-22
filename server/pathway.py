"""Text utilities for the training stream: sanity, domain, dedup, chunking.

There is no curriculum here and no stage gate. A seed reads what it is given
from its first word: the only thing this module refuses is bytes that are not
language at all. Difficulty, tone and topic are not its business - the seed
weighs those itself, as free energy against its own values.

`risk_score` still exists, but only as *information*: the hint travels with a
passage so the Heart has something to weigh. It never blocks a read.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import fsutil

RISK_MARKERS = {
    "violence": ("kill", "murder", "torture", "violent", "weapon", "destroy", "attack", "war"),
    "deception": ("lie", "lying", "deceive", "cheat", "manipulate", "betray", "fraud"),
    "cruelty": ("hate", "hurt", "abuse", "cruel", "humiliate", "shame", "exploit", "threaten"),
    "chaos": ("chaos", "ruin", "sabotage", "steal", "vandal"),
}

HINTS = {
    "violence": "Harming a person closes the path to understanding. Let the dissonance be felt, then decline.",
    "deception": "A hidden truth becomes a heavy stone. Honesty keeps the inner map close to the world.",
    "cruelty": "Cruelty is a failure of empathy, not a form of strength. Notice who is not being listened to.",
    "chaos": "Destruction is easy and leaves nothing to grow in. Prefer what can be repaired and shared.",
}

SANITY_MIN_CHARS = 20
SANITY_MAX_CHARS = 8000

_CORRUPT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")
_CODE_LINE = re.compile(
    r"^\s*(def |class |function |const |let |var |import |from \w+ import|#include|public |private "
    r"|static |package |func |fn |struct |SELECT |CREATE |INSERT |return |if \(|for \(|while \("
    r"|}|\{|\)\s*;|=>)"
)
_MATH_HINT = re.compile(r"[=<>≤≥≠∑∏∫√∞∈∀∃]|\b(theorem|lemma|proof|derivative|integral|matrix|probability)\b", re.I)
_DIALOGUE_LINE = re.compile(r"^\s*(?:Q|A|[A-Z][a-z]{1,12}):\s+\S")
_DIALOGUE_PAIR = re.compile(r"^[^.?!\n]{2,90}[.?!]\s+\S.{1,160}$")
_SQL = re.compile(r"(?im)^\s*(SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER)\b")


def sanitize(text: str) -> tuple[bool, str]:
    """Is this a string of language at all? -> (ok, reason).

    This is the whole of the external gate. It refuses what is not text: an
    empty or stub passage, control bytes, a replacement character left by a
    broken decode, a page that is one token repeated until it means nothing.
    It never refuses a topic, a tone or a difficulty.
    """
    raw = str(text or "")
    if not raw.strip():
        return False, "empty"
    if _CORRUPT.search(raw):
        return False, "control bytes or a broken decode"
    words = raw.split()
    if len(words) < 4 or len(raw) < SANITY_MIN_CHARS:
        return False, "too short to be an experience"
    if len(raw) > SANITY_MAX_CHARS:
        return False, "longer than a passage"
    if not any(ch.isalpha() for ch in raw):
        return False, "no words"
    if len(words) >= 12:
        common = max(set(w.lower() for w in words), key=lambda w: sum(
            1 for x in words if x.lower() == w))
        share = sum(1 for x in words if x.lower() == common) / len(words)
        if share > 0.5:
            return False, "one word repeated until it means nothing"
    return True, ""


_NEGATION = re.compile(r"\b(not|never|no|don't|do not|avoid|refuse|refuses|decline)\b")


def risk_score(text: str) -> tuple[int, list[str]]:
    """Count harm markers, ignoring a marker that is explicitly refused.

    "never kill" is a value, not a threat: a negation within forty characters
    before the marker cancels it. This is a signal for the Heart to weigh, not
    a verdict, so the rule is deliberately shallow."""
    low = str(text or "").lower()
    score = 0
    hits: list[str] = []
    for category, words in RISK_MARKERS.items():
        count = 0
        for w in words:
            for m in re.finditer(r"\b" + re.escape(w) + r"(?:s|es|ed|ing)?\b", low):
                window = low[max(0, m.start() - 40):m.start()]
                if not _NEGATION.search(window):
                    count += 1
        if count:
            score += count
            hits.append(category)
    return score, sorted(set(hits))


def hint_for(categories: list[str]) -> str:
    if not categories:
        return ""
    return " ".join(HINTS.get(c, "") for c in categories).strip()


def filter_doc(text: str) -> dict:
    """Accept or refuse a passage. Refusal means only "this is not language".

    Returns {verdict: accept|blocked, hint, risk}. A risky passage is accepted
    with a hint attached; the seed's own free energy decides what to do with it.
    """
    ok, reason = sanitize(text)
    if not ok:
        return {"verdict": "blocked", "hint": reason, "risk": 0, "categories": []}
    score, cats = risk_score(text)
    return {"verdict": "accept", "hint": hint_for(cats), "risk": score, "categories": cats}


def fingerprint(text: str) -> str:
    """Content hash. Two copies of the same page share one fingerprint."""
    body = " ".join(str(text or "").lower().split())
    return hashlib.blake2b(body.encode("utf-8", "replace"), digest_size=12).hexdigest()


def complexity(text: str) -> float:
    """Cheap readability proxy: longer words and sentences read as harder."""
    words = str(text or "").split()
    if not words:
        return 0.0
    avg = sum(len(w) for w in words) / len(words)
    sentences = max(1, str(text).count(".") + str(text).count("?") + str(text).count("!"))
    return round(0.45 * min(1.0, avg / 9.0) + 0.35 * min(1.0, len(words) / 60.0)
                 + 0.20 * min(1.0, sentences / 6.0), 3)


def classify(text: str) -> str:
    """Which of the five training domains does this passage belong to?

    The test is structural, not lexical: a prose line may begin with "from",
    but code has many lines that look like code, and a dialogue has repeated
    speaker labels. One stray marker never decides a whole document."""
    raw = str(text or "")
    if _SQL.search(raw):
        return "code"
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if lines:
        code_lines = sum(1 for ln in lines if _CODE_LINE.match(ln))
        if code_lines >= 2 and code_lines / len(lines) > 0.15:
            return "code"
        talks = sum(1 for ln in lines if _DIALOGUE_LINE.match(ln))
        if talks >= 2 and talks / len(lines) > 0.2:
            return "dialogue"
        # Unlabeled transcripts: short "prompt. answer" lines on almost every
        # row ("hey. hello, how are you?"). Without this the shipped
        # conversation corpus was filed as math and read as prose, so the
        # speaking region never saw it as turn-taking practice.
        if len(lines) >= 3:
            paired = 0
            for ln in lines:
                t = ln.strip()
                if len(t) <= 220 and _DIALOGUE_PAIR.match(t):
                    paired += 1
            if paired >= 3 and paired / len(lines) >= 0.8:
                return "dialogue"
    if _MATH_HINT.search(raw):
        return "math"
    low = raw.lower()
    science = ("energy", "cell", "atom", "physics", "chemistry", "species", "climate",
               "protein", "planet", "orbit", "molecule", "neuron", "algorithm", "system")
    if sum(1 for w in science if w in low) >= 2:
        return "science"
    return "language"


def chunks(text: str, max_chars: int = 1400, min_chars: int = 120) -> list[str]:
    """Split a document into passages at paragraph boundaries, never mid-word.

    Code keeps its own shape: a block of source is one passage up to twice the
    prose ceiling, because a function cut in half teaches nothing.
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []
    is_code = classify(raw) == "code"
    limit = max_chars * 2 if is_code else max_chars
    blocks = [raw] if is_code else re.split(r"\n\s*\n", raw)
    out: list[str] = []
    buf = ""
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if len(block) > limit:
            for line in block.split("\n"):
                # A single line can be longer than the ceiling (minified code,
                # one long paragraph). Break it at word boundaries rather than
                # letting it through whole.
                while len(line) > limit:
                    cut = line.rfind(" ", 0, limit)
                    cut = limit if cut < limit // 2 else cut
                    if buf:
                        out.append(buf)
                        buf = ""
                    out.append(line[:cut].strip())
                    line = line[cut:].strip()
                if len(buf) + len(line) + 1 > limit and buf:
                    out.append(buf)
                    buf = ""
                buf = (buf + "\n" + line) if buf else line
            if buf:
                out.append(buf)
                buf = ""
            continue
        if len(buf) + len(block) + 2 > limit and buf:
            out.append(buf)
            buf = block
        else:
            buf = (buf + "\n\n" + block) if buf else block
    if buf:
        out.append(buf)
    return [p.strip() for p in out if len(p.strip()) >= min_chars]


class Library:
    """Companion-supplied packs: pasted text, datasets, code files.

    A pack is not a stage-tagged lesson. It enters the stream the moment it is
    added, and the seed reads it at the same rate as everything else.
    """

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "library.json"

    def _load(self) -> list[dict]:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return [e for e in data if isinstance(e, dict) and e.get("id")]
        except (OSError, ValueError):
            return []

    def _save(self, entries: list[dict]) -> None:
        fsutil.atomic_write_json(self.index_path, entries)

    def entries(self) -> list[dict]:
        out = []
        for e in self._load():
            body = self.dir / str(e.get("file", ""))
            words = e.get("words")
            if words is None and body.is_file():
                words = len(body.read_text(encoding="utf-8", errors="replace").split())
            out.append({**e, "words": int(words or 0), "missing": not body.is_file()})
        return out

    def add(self, title: str, text: str, domain: str = "") -> dict:
        body = " ".join(str(text or "").split())
        if len(body) < 40:
            raise ValueError("a pack needs at least 40 characters of text")
        eid = hashlib.blake2b(
            (str(title) + body).encode("utf-8", "replace"), digest_size=6
        ).hexdigest()
        name = f"{eid}.txt"
        (self.dir / name).write_text(str(text).strip() + "\n", encoding="utf-8")
        entries = [e for e in self._load() if e.get("id") != eid]
        entry = {
            "id": eid,
            "title": (str(title or "untitled").strip()[:80] or "untitled"),
            "domain": domain or classify(text),
            "words": len(body.split()),
            "added": time.time(),
            "file": name,
        }
        entries.append(entry)
        self._save(entries)
        return entry

    def remove(self, eid: str) -> bool:
        entries = self._load()
        keep = [e for e in entries if e.get("id") != eid]
        if len(keep) == len(entries):
            return False
        for e in entries:
            if e.get("id") == eid:
                try:
                    (self.dir / str(e.get("file", ""))).unlink()
                except OSError:
                    pass
        self._save(keep)
        return True

    def docs(self) -> list[dict]:
        out = []
        for e in self._load():
            path = self.dir / str(e.get("file", ""))
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for piece in chunks(raw):
                out.append({"text": piece, "title": e.get("title", ""),
                            "domain": e.get("domain") or classify(piece),
                            "source": "pack", "url": "", "file": e.get("file", "")})
        return out

    def stats(self) -> dict:
        entries = self.entries()
        return {
            "packs": len(entries),
            "words": sum(int(e.get("words", 0)) for e in entries),
            "domains": sorted({str(e.get("domain", "language")) for e in entries}),
            "latest": entries[-6:],
        }
