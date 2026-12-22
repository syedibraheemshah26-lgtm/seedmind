"""Speech-faculty lesions at the output boundary.

The self decides and records its intent *before* the mouth moves. These modes
damage only the mouth, so the decision record still shows what it meant to say
while the delivered text is jumbled, naming the wrong thing, full of gaps, or
absent. That separation is the point: the person is still there.

Modes
-----
``none``        normal speech
``jumble``      words come out in the wrong order (fluent rhythm, broken sense)
``wrong_word``  a few common meanings are swapped (table <-> chair, ...)
``codec_gap``   some words are missing pieces, as if the word shape were lost
``mute``        the intent to answer is present, no words come out

This is a demo / research switch, not a medical claim.
"""
from __future__ import annotations

import random
import re
import zlib

MODES = ("none", "jumble", "wrong_word", "codec_gap", "mute")

NOTE = {
    "none": "speech intact",
    "jumble": "output order is scrambled; intent is intact",
    "wrong_word": "word retrieval swaps common meanings; intent is intact",
    "codec_gap": "parts of some word shapes are missing; intent is intact",
    "mute": "the intent to speak is recorded but no words are produced",
}

_SWAPS = (
    ("table", "chair"), ("chair", "table"),
    ("water", "fire"), ("fire", "water"),
    ("day", "night"), ("night", "day"),
    ("friend", "stranger"), ("stranger", "friend"),
    ("yes", "no"), ("no", "yes"),
    ("cold", "warm"), ("warm", "cold"),
    ("open", "closed"), ("closed", "open"),
)


def apply_lesion(mode: str, text: str) -> str:
    """Return what the mouth manages to say for an already-formed reply."""
    text = str(text or "")
    if mode in (None, "", "none"):
        return text
    if mode not in MODES:
        return text
    if mode == "mute":
        return ""
    if not text.strip():
        return text
    if mode == "wrong_word":
        table = dict(_SWAPS)
        pattern = re.compile(r"\b(" + "|".join(re.escape(a) for a, _ in _SWAPS) + r")\b",
                             re.IGNORECASE)

        def swap(m):
            word = m.group(0)
            new = table.get(word.lower(), word)
            return new.capitalize() if word[:1].isupper() else new

        out = pattern.sub(swap, text)
        return out
    if mode == "jumble":
        parts = re.split(r"(\s+)", text)
        words = [p for p in parts if p and not p.isspace()]
        if len(words) < 4:
            return " ".join(reversed(words))
        rng = random.Random(zlib.crc32(text.encode("utf-8")))
        first, rest, last = words[0], words[1:-1], words[-1]
        for _ in range(6):
            rng.shuffle(rest)
            if rest != words[1:-1]:
                break
        return " ".join([first] + rest + [last])
    if mode == "codec_gap":
        pieces = []
        for word in text.split(" "):
            bare = word.strip(".,!?;:\"'()").lower()
            # short glue words usually survive; long or rare words lose shape
            keep = len(bare) <= 3 or (zlib.crc32(word.encode("utf-8")) % 100) < 42
            if keep or not bare:
                pieces.append(word)
            else:
                pieces.append(bare[:2] + "…")
        out = " ".join(pieces)
        return out if out != text else text.replace("e", "…", 1)
    return text


def describe(mode: str) -> str:
    return NOTE.get(mode, NOTE["none"])
