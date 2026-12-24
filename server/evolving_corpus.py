"""An endless, evolving reading stream composed from the corpus that exists.

The fixed corpus is a shelf: once every chunk has been read, wrapping it only
repeats the same order. This composer keeps a stream moving without inventing
facts. It splits the existing corpus into complete sentences and dialogue
turns, indexes them by their own content words, and writes each new passage by
joining related units. Every unit is kept verbatim, so a composed passage is
as true as the text it came from; it never generates a new claim or a new
word. New source files added to the corpus directory enter the bank on refresh,
and later passages get longer as the stream grows.

The stream is deterministic from its seed and is unbounded: the combinations
of related units are far larger than any run can exhaust, and a passage is
never repeated inside the recent window. Reading holdout text can be excluded,
so a controlled run measures learning on text the composer never reuses.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because
been before being below between both but by can could did do does doing down
during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my myself
no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were
what when where which while who whom why will with would you your yours
yourself yourselves
""".split())

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_SENT = re.compile(r"(?<=[.!?])\s+")
_SPACE = re.compile(r"\s+")

MIN_UNIT_CHARS = 24
MAX_UNIT_CHARS = 300
MAX_PASSAGE_CHARS = 1800
MAX_RECENT = 4096


def _ascii(text: str) -> str:
    text = str(text or "").encode("ascii", "ignore").decode("ascii")
    return _SPACE.sub(" ", text).strip()


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _clean_unit(text: str) -> str:
    s = _ascii(text).strip(" \"'`")
    if len(s) < MIN_UNIT_CHARS or len(s) > MAX_UNIT_CHARS:
        return ""
    words = _words(s)
    if len(words) < 4:
        return ""
    if not any(ch.isalpha() for ch in s):
        return ""
    # A line that is only a fragment of punctuation or symbols is not language.
    if len(s.split()) < 4:
        return ""
    return s


def split_units(text: str) -> list[str]:
    """Split text into complete, speakable units without cutting a turn.

    A dialogue line with a question and its answer stays together, because the
    pair is one exchange. Narrative paragraphs split at sentence boundaries.
    """
    out: list[str] = []
    for line in str(text or "").splitlines():
        line = _ascii(line)
        if not line:
            continue
        if "?" in line and len(line) <= MAX_UNIT_CHARS:
            unit = _clean_unit(line)
            if unit:
                out.append(unit)
            continue
        for piece in _SENT.split(line):
            unit = _clean_unit(piece)
            if unit:
                out.append(unit)
    return out


def _content_words(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for w in _words(text):
        if len(w) < 3 or w in STOPWORDS or w in seen:
            continue
        seen.add(w)
        out.append(w)
    return out


class EvolvingCorpus:
    """Compose new passages forever from a live bank of source sentences."""

    def __init__(self, paths: list[str] | Path, seed: int = 1,
                 exclude_texts: list[str] | tuple[str, ...] = (),
                 store_path: str | Path | None = None) -> None:
        self.paths = [Path(p) for p in (paths if isinstance(paths, (list, tuple)) else [paths])]
        self.rng = random.Random(int(seed))
        self.exclude_units: set[str] = set()
        for text in exclude_texts or ():
            for unit in split_units(text):
                self.exclude_units.add(_ascii(unit).lower())
        self.store_path = Path(store_path) if store_path else None
        if self.store_path:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.files: dict[str, float] = {}
        self.units: list[str] = []
        self.sources: list[int] = []
        self.orders: list[int] = []
        self.generated = 0
        self.unique = 0
        self.bytes = 0
        self._recent: list[str] = []
        self._recent_set: set[str] = set()
        self._uses: list[int] = []
        self._last_used: list[int] = []
        self._word_units: dict[str, set[int]] = {}
        self._unit_words: list[set[str]] = []
        self._df: dict[str, int] = {}
        self.refresh(force=True)

    # ------------------------------------------------------------- loading
    def _source_files(self) -> list[Path]:
        files: list[Path] = []
        for p in self.paths:
            if p.is_dir():
                files.extend(sorted(p.glob("*.txt")))
            elif p.is_file():
                files.append(p)
        return files

    def _stamp(self, files: list[Path]) -> dict[str, float]:
        out: dict[str, float] = {}
        for p in files:
            try:
                out[str(p.resolve())] = p.stat().st_mtime
            except OSError:
                continue
        return out

    def refresh(self, force: bool = False) -> bool:
        """Reload only when a source file was added or changed."""
        files = self._source_files()
        stamp = self._stamp(files)
        if not force and stamp == self.files:
            return False
        self.files = stamp
        units: list[str] = []
        sources: list[int] = []
        orders: list[int] = []
        seen: set[str] = set()
        for fid, path in enumerate(files):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            order = 0
            for unit in split_units(text):
                key = _ascii(unit).lower()
                if key in self.exclude_units or key in seen:
                    continue
                seen.add(key)
                units.append(unit)
                sources.append(fid)
                orders.append(order)
                order += 1
        self.units = units
        self.sources = sources
        self.orders = orders
        self._uses = [0] * len(units)
        self._last_used = [-1] * len(units)
        self._unit_words = []
        self._word_units = {}
        self._df = {}
        for i, unit in enumerate(units):
            words = set(_content_words(unit))
            self._unit_words.append(words)
            for w in words:
                self._word_units.setdefault(w, set()).add(i)
                self._df[w] = self._df.get(w, 0) + 1
        return True

    # -------------------------------------------------------------- scoring
    def _idf(self, word: str) -> float:
        n = len(self.units) or 1
        df = self._df.get(word, 1)
        return math.log(1.0 + n / max(1, df))

    def _target_units(self) -> int:
        # Longer thoughts as the stream matures; capped so a passage stays
        # inside the reader's one-reading text limit.
        return 4 + min(12, self.generated // 256)

    def _pick_seed(self) -> int:
        n = len(self.units)
        pool = self.rng.sample(range(n), min(48, n))
        now = self.generated
        return min(pool, key=lambda i: (self._uses[i],
                                        -1 if self._last_used[i] < 0 else now - self._last_used[i],
                                        self.rng.random()))

    def _candidates(self, picked: list[int], taken: set[int]) -> list[int]:
        around: set[int] = set()
        for idx in picked:
            for w in self._unit_words[idx]:
                around.update(self._word_units.get(w, ()))
        if not around:
            return []
        now = self.generated
        picked_sources = {self.sources[i]: self.orders[i] for i in picked}
        scored: list[tuple[float, int]] = []
        for idx in around:
            if idx in taken:
                continue
            words = self._unit_words[idx]
            # Two template twins ("the boy ..." / "the girl ...") say the same
            # thing; keep one so a passage adds information, not a repeat.
            if any(words and len(words & self._unit_words[j]) / float(
                    len(words | self._unit_words[j])) > 0.8 for j in picked):
                continue
            shared = words.intersection(*[self._unit_words[j] for j in picked])
            weight = sum(self._idf(w) for w in shared)
            score = weight
            # Adjacent sentences from one source keep a story in its own order
            # and are much more coherent than a random topical join.
            src = self.sources[idx]
            if src in picked_sources and abs(self.orders[idx] - picked_sources[src]) == 1:
                score += 2.5
            score -= 0.35 * math.log1p(self._uses[idx])
            if self._last_used[idx] >= 0:
                score -= 1.2 / (1.0 + max(0, now - self._last_used[idx]))
            score += self.rng.random() * 0.35
            scored.append((score, idx))
        scored.sort(reverse=True)
        return [idx for _, idx in scored[:80]]

    def _choose(self, candidates: list[int], picked: list[int]) -> int:
        if not candidates:
            return -1
        top = candidates[:6]
        # Roulette over the top few: varied but biased toward the best join.
        weights = [len(top) - i for i in range(len(top))]
        r = self.rng.random() * sum(weights)
        acc = 0.0
        for idx, weight in zip(top, weights):
            acc += weight
            if r <= acc:
                return idx
        return top[-1]

    def _order(self, picked: list[int]) -> list[int]:
        first: list[int] = []
        groups: dict[int, list[int]] = {}
        for idx in picked:
            src = self.sources[idx]
            if src not in groups:
                groups[src] = []
                first.append(src)
            groups[src].append(idx)
        ordered: list[int] = []
        for src in first:
            ordered.extend(sorted(groups[src], key=lambda i: self.orders[i]))
        return ordered

    def _remember(self, text: str, digest: str) -> None:
        self._recent.append(digest)
        self._recent_set.add(digest)
        if len(self._recent) > MAX_RECENT:
            old = self._recent.pop(0)
            if old not in self._recent:
                self._recent_set.discard(old)

    # ------------------------------------------------------------- composing
    def compose(self) -> str:
        """Return one new passage, or "" when the bank has nothing usable."""
        if not self.units:
            return ""
        target = self._target_units()
        for _ in range(24):
            seed_idx = self._pick_seed()
            picked = [seed_idx]
            taken = {seed_idx}
            while len(picked) < target:
                cand = self._candidates(picked, taken)
                if not cand:
                    break
                idx = self._choose(cand, picked)
                if idx < 0:
                    break
                picked.append(idx)
                taken.add(idx)
            ordered = self._order(picked)
            chosen: list[int] = []
            size = 0
            for idx in ordered:
                add = len(self.units[idx]) + (1 if chosen else 0)
                if chosen and size + add > MAX_PASSAGE_CHARS:
                    break
                chosen.append(idx)
                size += add
            if not chosen:
                continue
            text = " ".join(self.units[i] for i in chosen)
            digest = hashlib.sha1(text.encode("ascii", "ignore")).hexdigest()
            if digest in self._recent_set:
                continue
            now = self.generated
            for i in chosen:
                self._uses[i] += 1
                self._last_used[i] = now
            self._remember(text, digest)
            self.generated += 1
            self.unique += 1
            self.bytes += len(text) + 1
            if self.store_path:
                try:
                    with open(self.store_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(
                            {"n": self.generated, "t": round(time.time(), 3),
                             "text": text}, ensure_ascii=False) + "\n")
                except OSError:
                    pass
            return text
        return ""

    def stream(self):
        """Yield passages forever, refreshing when source files change."""
        while True:
            if self.generated and self.generated % 64 == 0:
                self.refresh()
            text = self.compose()
            if text:
                yield text

    def stats(self) -> dict:
        return {
            "units": len(self.units),
            "words": len(self._word_units),
            "files": len(self.files),
            "generated": self.generated,
            "unique": self.unique,
            "bytes": self.bytes,
            "longest_passage_units": self._target_units(),
        }
