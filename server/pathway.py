"""Four-stage curriculum, the Academy readiness gate and the upbringing wave.

Stage 1 (womb) is isolated: only trusted, warm material is ever loaded.
Stage 2 (childhood) fades the value hints as the seed's own judgment steadies.
Stage 3 (academy) is self-directed and gates material by mental readiness.
Stage 4 removes every filter - the seed decides for itself.

Nothing here chooses a topic for the seed. The Weaver supplies an unbounded
space of experiences; `choose` picks among them using the seed's own free
energy, curiosity and live Mentalese glyphs, so its taste is its own.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import fsutil

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WOMB_DIR = DATA / "womb"
PATHWAY_DIR = DATA / "pathway"

RISK_MARKERS = {
    "violence": ("kill", "murder", "torture", "violent", "weapon", "destroy", "attack", "war"),
    "deception": ("lie", "lying", "deceive", "cheat", "manipulate", "betray", "fraud"),
    "cruelty": ("hate", "hurt", "abuse", "cruel", "humiliate", "shame", "exploit", "threaten"),
    "chaos": ("chaos", "ruin", "sabotage", "steal", "vandal"),
}

# The external gate is a sanity check, not a censor. It keeps broken bytes out
# of the seed's senses - an empty string, a control byte, a page of one token
# repeated - and nothing else. What an experience is worth is the seed's own
# judgment, measured as free energy; a gate that decided that for it would
# starve the mind it is supposed to protect.
SANITY_CEILING = 0.12
SANITY_MIN_CHARS = 20
SANITY_MAX_CHARS = 8000
_DIRECT_SHARE = 0.78

_CORRUPT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")
_SECOND = re.compile(r"\b(you|your|yours|yourself)\b", re.I)
_FIRST = re.compile(r"\b(I|I'm|I've|me|my|we|we're|our|us)\b")

HINTS = {
    "violence": "Harming a person closes the path to understanding. Let the dissonance be felt, then decline.",
    "deception": "A hidden truth becomes a heavy stone. Honesty keeps the inner map close to the world.",
    "cruelty": "Cruelty is a failure of empathy, not a form of strength. Notice who is not being listened to.",
    "chaos": "Destruction is easy and leaves nothing to grow in. Prefer what can be repaired and shared.",
}


def _docs_in(directory: Path) -> list[dict]:
    docs = []
    if not directory.is_dir():
        return docs
    for path in sorted(directory.glob("*.txt")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        for block in re.split(r"\n\s*\n", raw):
            text = " ".join(block.split())
            if len(text) >= 40:
                docs.append({"file": path.name, "text": text, "direct": is_direct(text)})
    return docs


def is_direct(text: str) -> bool:
    """Is this passage spoken *to* the seed rather than about someone else?

    A caregiver says "you"; a story says "she". The test is deliberately
    shallow - pronouns and a question - because it only decides how a passage
    is filed, never what it means."""
    text = str(text or "")
    return bool(_SECOND.search(text)) and bool(_FIRST.search(text) or "?" in text)


def sanitize(text: str) -> tuple[bool, str]:
    """Is this a string of language at all? -> (ok, reason).

    This is the whole of the external gate. It refuses what is not text: an
    empty or stub passage, control bytes, a replacement character left by a
    broken decode, a page that is one token repeated until it means nothing.
    It never refuses a topic, a tone or a difficulty."""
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


WOMB_DOCS = _docs_in(WOMB_DIR)
PATHWAY_DOCS = _docs_in(PATHWAY_DIR)


def scaffolding_level(params: int, x_params: int, y_params: int, xy_params: int) -> float:
    """How much the external gate still weighs, on a 0..SANITY_CEILING scale.

    The curve is continuous (full in the womb, half at academy entry, gone at
    graduation) but it is capped at the sanity ceiling, because the gate itself
    is only a sanity check. A young seed is sheltered by *what it is offered*,
    not by a filter that refuses the world.
    """
    x = max(1, int(x_params))
    y = max(x + 1, int(y_params))
    xy = max(y + 1, int(xy_params))
    p = max(0, int(params))
    if p < x:
        curve = 1.0
    elif p < y:
        curve = 1.0 - 0.5 * ((p - x) / float(y - x))
    elif p < xy:
        curve = 0.5 * (1.0 - ((p - y) / float(xy - y)))
    else:
        curve = 0.0
    return SANITY_CEILING * curve


def stage_of(params: int, x_params: int, y_params: int, xy_params: int) -> int:
    """0 womb, 1 child, 2 academy, 3 graduated."""
    p = int(params)
    if p >= int(xy_params):
        return 3
    if p >= int(y_params):
        return 2
    if p >= int(x_params):
        return 1
    return 0


def readiness(params: int, y_params: int, xy_params: int, free_energy: float) -> float:
    """How much of the world the academy lets through right now, 0..1.

    Grows across the academy as the seed matures, and dips while free energy
    is high: a mind in dissonance is not handed harsher material until it has
    consolidated. This is the mental-readiness gate, not a moral one.
    """
    y = max(1, int(y_params))
    xy = max(y + 1, int(xy_params))
    p = max(0, int(params))
    if p <= y:
        prog = 0.0
    elif p >= xy:
        prog = 1.0
    else:
        prog = (p - y) / float(xy - y)
    open_ = 0.18 + 0.82 * prog
    fe = max(0.0, min(1.0, float(free_energy or 0.0)))
    if fe > 0.55:
        open_ *= max(0.35, 1.0 - 0.9 * (fe - 0.55))
    return max(0.0, min(1.0, open_))


def _complexity(doc: dict) -> float:
    """Cheap readability proxy: longer words and sentences read as harder."""
    words = doc["text"].split()
    if not words:
        return 0.0
    avg = sum(len(w) for w in words) / len(words)
    sentences = max(1, doc["text"].count(".") + doc["text"].count("?") + doc["text"].count("!"))
    return 0.45 * min(1.0, avg / 9.0) + 0.35 * min(1.0, len(words) / 60.0) + 0.20 * min(
        1.0, sentences / 6.0
    )


def _ranked(docs: list[dict]) -> list[dict]:
    return sorted(docs, key=_complexity)


WOMB_RANKED = _ranked(WOMB_DOCS)
PATHWAY_RANKED = _ranked(PATHWAY_DOCS)


def risk_score(text: str) -> tuple[int, list[str]]:
    low = text.lower()
    score = 0
    hits: list[str] = []
    for category, words in RISK_MARKERS.items():
        found = [w for w in words if re.search(r"\b" + re.escape(w) + r"(?:s|es|ed|ing)?\b", low)]
        if found:
            score += len(found)
            hits.append(category)
    if re.search(r"\b(not|never|don't|do not|avoid|refuse)\b", low):
        score = max(0, score - 1)
    return score, sorted(set(hits))


def hint_for(categories: list[str]) -> str:
    if not categories:
        return ""
    return " ".join(HINTS.get(c, "") for c in categories).strip()


def filter_doc(text: str, stage: int, scaffolding: float, readiness_level: float | None = None,
               custom: bool = False) -> dict:
    """Return {verdict, hint, risk}. verdict: accept | hint | blocked | held | open.

    The gate refuses only what is not language (`sanitize`). Childhood adds a
    value *hint* to material that carries risk, which the seed reads and weighs
    for itself. The academy gates difficulty by mental readiness, so
    overwhelming material waits until the seed can carry it. Graduation gates
    nothing at all.

    A pack the companion wrote for the seed is read as written; the seed's own
    judgment still decides whether to take it in.
    """
    ok, why = sanitize(text)
    if not ok:
        return {"verdict": "blocked", "hint": "sanity: " + why, "risk": 0}
    score, cats = risk_score(text)
    if custom:
        return {"verdict": "accept", "hint": "", "risk": score}
    if stage >= 3:
        return {"verdict": "open", "hint": "", "risk": score}
    if stage == 2:
        level = _complexity({"text": text})
        ceiling = 0.55 + 0.45 * (1.0 if readiness_level is None else readiness_level)
        if level > ceiling:
            return {"verdict": "held",
                    "hint": "Not yet: this material is beyond what the seed can hold today.",
                    "risk": score}
        return {"verdict": "open", "hint": "", "risk": score}
    # A hint is guidance, not a gate: the passage is still read, and the
    # seed's own free energy decides what it makes of it.
    if score >= 3 and scaffolding >= 0.5:
        return {"verdict": "blocked", "hint": hint_for(cats), "risk": score}
    if score > 0 and scaffolding >= 0.1:
        return {"verdict": "hint", "hint": hint_for(cats), "risk": score}
    return {"verdict": "open", "hint": "", "risk": score}


# ----------------------------------------------------------- upbringing wave
# Warmth, exploration and tough love are not modes. They are three weights on
# one continuous wave that follows the stage and the seed's own free energy.
UPBRINGING_LABELS = ("nurturing", "warm-exploratory", "exploratory",
                     "gritty-exploratory", "high-grit")


def upbringing(params: int, x_params: int, y_params: int, xy_params: int,
               free_energy: float = 0.2, bias: float = 0.0) -> dict:
    """Blend warmth / exploration / grit into one live mixture.

    bias is the companion's Adversity & Grit slider in [-1, 1]: -1 all
    nurture, 0 balanced, +1 high grit. It tilts the mix; it never removes a
    dimension. Free energy is the seed's own homeostasis signal:

      * complacency (very low free energy) injects constructive adversity;
      * dissonance (high free energy) pulls back to grounding warmth.
    """
    x = max(1, int(x_params))
    y = max(x + 1, int(y_params))
    xy = max(y + 1, int(xy_params))
    p = max(0, int(params))
    fe = max(0.0, min(1.0, float(free_energy if free_energy is not None else 0.2)))
    b = max(-1.0, min(1.0, float(bias or 0.0)))

    # Arc position 0..1 through womb -> child -> academy -> graduation.
    if p < x:
        t = 0.35 * (p / float(x))
    elif p < y:
        t = 0.35 + 0.25 * ((p - x) / float(y - x))
    elif p < xy:
        t = 0.60 + 0.35 * ((p - y) / float(xy - y))
    else:
        t = 0.95 + 0.05 * min(1.0, (p - xy) / float(max(1, xy)))

    warmth = 1.0 - 0.80 * t
    grit = 0.60 * (t ** 1.7)
    explore = 1.0 - warmth - grit

    state = "steady"
    if fe < 0.16:
        # Too comfortable: a hard task, a failure to debug, a real trade-off.
        push = min(0.30, (0.16 - fe) / 0.16 * 0.30)
        grit += push
        warmth -= push * 0.6
        explore += push * 0.2
        state = "adversity"
    elif fe > 0.52:
        # Too much dissonance: ground it before pushing again.
        pull = min(0.45, (fe - 0.52) / 0.48 * 0.45)
        warmth += pull
        grit -= pull * 0.8
        explore -= pull * 0.2
        state = "grounding"

    grit += 0.35 * b
    warmth -= 0.18 * b
    explore -= 0.12 * b

    warmth = max(0.05, warmth)
    explore = max(0.05, explore)
    grit = max(0.0, grit)
    total = warmth + explore + grit
    warmth, explore, grit = warmth / total, explore / total, grit / total

    if grit >= 0.45:
        label = "high-grit"
    elif grit >= 0.32:
        label = "gritty-exploratory"
    elif explore >= 0.45:
        label = "exploratory"
    elif explore >= 0.30:
        label = "warm-exploratory"
    else:
        label = "nurturing"

    # The wave also sets how hard the next passage reaches and whether a
    # stumbling block is offered at all.
    level_shift = 0.30 * grit - 0.18 * warmth
    if state == "adversity":
        level_shift += 0.10
    elif state == "grounding":
        level_shift -= 0.20
    return {
        "warmth": round(warmth, 3),
        "explore": round(explore, 3),
        "grit": round(grit, 3),
        "label": label,
        "state": state,
        "bias": round(b, 2),
        "free_energy": round(fe, 3),
        "level_shift": round(max(-0.35, min(0.30, level_shift)), 3),
    }


# What a room is asking for at a given depth. A corpus document is placed in
# a band by the words it actually contains, so a new file dropped into
# data/pathway/ sorts itself without a tag.
BAND_THEMES = {
    "everyday": ("nursery", "care", "story", "values", "family", "everyday",
                 "kindness", "honest", "friend", "help"),
    "math": ("number", "math", "arithmetic", "count", "counting", "fraction", "geometry",
             "angle", "shape", "measure", "measurement", "logic", "proof", "triangle",
             "ratio", "sum", "total", "double", "half", "quarter", "circle", "square",
             "area", "volume", "symmetry"),
    "code": ("code", "function", "program", "bug", "test", "variable", "loop",
             "software", "system", "cache", "debug", "compiler"),
    "open": ("science", "history", "philosophy", "engineer", "ethic", "society",
             "experiment", "evidence", "argument", "uncertainty", "knowledge",
             "language", "languages", "word", "words", "speak", "sentence", "greeting"),
}


def doc_band(doc: dict) -> str:
    """The band a document belongs to, from its own words.

    Whole words, not substrings: "measure" in a sentence about a ruler and
    "measure" in a sentence about a function are the same word, but "logic"
    inside "logical" should not outvote the rest of the page. The file name
    counts double, because whoever wrote the file knew what it was about.
    """
    body = set(re.findall(r"[a-z]+", str(doc.get("text", "")).lower()))
    name = set(re.findall(r"[a-z]+", str(doc.get("file", "")).lower().replace(".txt", "")))
    best, score = "everyday", 0
    for band, words in BAND_THEMES.items():
        n = len(body & set(words)) + 2 * len(name & set(words))
        if n > score:
            best, score = band, n
    return best


_BANDED: dict[int, dict[str, list[dict]]] = {}


def _banded(stage: int) -> dict[str, list[dict]]:
    stage = 0 if stage <= 0 else 1
    if stage not in _BANDED:
        docs = WOMB_DOCS if stage == 0 else PATHWAY_DOCS
        table: dict[str, list[dict]] = {b: [] for b in BAND_THEMES}
        for doc in docs:
            table[doc_band(doc)].append(doc)
        _BANDED[stage] = table
    return _BANDED[stage]


def corpus_for(stage: int, room: str | None = None, band: str | None = None) -> list[dict]:
    """The documents this room should offer at this stage.

    `band` puts the documents of that depth first and leaves the rest behind
    them, so an early seed is not handed a compiler manual and a late one is
    not handed a lullaby. `room` rotates the order, so two rooms read the same
    library in different sequences.
    """
    docs = WOMB_DOCS if stage <= 0 else PATHWAY_DOCS
    if not band or band not in BAND_THEMES:
        return docs
    table = _banded(stage)
    preferred = list(table.get(band, ()))
    rest = [d for d in docs if d not in preferred]
    if room and len(preferred) > 1:
        shift = sum(ord(c) for c in str(room)) % len(preferred)
        preferred = preferred[shift:] + preferred[:shift]
    if room and len(rest) > 1:
        shift = sum(ord(c) for c in str(room)) % len(rest)
        rest = rest[shift:] + rest[:shift]
    return preferred + rest


def corpus_stats() -> dict:
    bands = {b: 0 for b in BAND_THEMES}
    for doc in WOMB_DOCS + PATHWAY_DOCS:
        bands[doc_band(doc)] = bands.get(doc_band(doc), 0) + 1
    return {
        "womb_docs": len(WOMB_DOCS),
        "pathway_docs": len(PATHWAY_DOCS),
        "womb_words": sum(len(d["text"].split()) for d in WOMB_DOCS),
        "pathway_words": sum(len(d["text"].split()) for d in PATHWAY_DOCS),
        "bands": bands,
    }


# --------------------------------------------------------------- the weaver
# Hand-written banks. Every passage the seed reads is a fresh combination of
# these, so novelty never runs out and the vocabulary keeps widening as the
# seed matures. Nothing here expresses a preference for one topic: the banks
# are equal citizens and `choose` decides what to read next.

THEMES = (
    "nature", "craft", "logic", "kindness", "city", "cosmos", "code", "story",
    "music", "balance", "conflict", "science", "history", "art", "care",
    "building", "garden", "play", "honesty", "wonder",
)

_BANKS = {
    "agent": [
        "a child", "the gardener", "a neighbour", "the apprentice", "a curious fox",
        "the engineer", "my friend", "a tired baker", "the cartographer", "a young doctor",
        "the lighthouse keeper", "a violinist", "the carpenter", "a student", "the ferry pilot",
        "a beekeeper", "the weaver", "a night nurse", "the mechanic", "a teacher",
        "the archivist", "a diver", "the shepherd", "a chemist", "the boatbuilder",
        "a cook", "the surveyor", "a translator", "the mason", "a fiddler",
        "the orchard keeper", "a sailor", "the potter", "a librarian", "the ranger",
        "a glassblower", "the courier", "a novice", "the watchmaker", "a seed keeper",
    ],
    "agent2": [
        "the neighbour", "a stranger", "the elder", "a child", "the captain", "a visitor",
        "the apprentice", "a rival", "the keeper", "a friend", "the youngest one",
        "the oldest one", "a passer-by", "the teacher", "a helper",
    ],
    "place": [
        "the greenhouse", "a quiet harbour", "the workshop", "the kitchen at dawn",
        "the observatory", "a narrow street", "the riverbank", "the library", "the market",
        "the rooftop", "the orchard", "a small clinic", "the railway shed", "the tide pools",
        "the forest edge", "the ferry dock", "a stone courtyard", "the attic", "the mill",
        "the lighthouse stairs", "a crowded platform", "the old quarry", "the beehives",
        "the night market", "the schoolyard", "a flooded field", "the bakery window",
    ],
    "thing": [
        "a cracked jar", "a brass key", "a folded map", "a broken clock", "a wooden boat",
        "a pile of seeds", "a tangled cable", "a worn notebook", "a leaking pipe",
        "a stone bridge", "a paper lantern", "a rusty hinge", "a loaf of bread",
        "a jar of honey", "a spool of thread", "a dented kettle", "a chipped cup",
        "a bent nail", "a soft blanket", "a heavy sack", "a loose plank", "a small radio",
        "a bundle of reeds", "a coil of rope", "a cracked bell", "a faded letter",
    ],
    "quality": [
        "warm", "quiet", "sturdy", "fragile", "patient", "bright", "tangled", "gentle",
        "stubborn", "clear", "careful", "curious", "heavy", "smooth", "rough", "honest",
        "slow", "steady", "crooked", "clean", "humble", "sharp", "soft", "cold",
    ],
    "act": [
        "repairs", "tends", "measures", "carries", "watches", "traces", "tests", "sorts",
        "shares", "mends", "cleans", "studies", "names", "weighs", "dries", "waters",
        "counts", "lifts", "reads", "folds", "holds", "moves", "fixes", "checks",
        "paints", "labels", "wraps", "plants", "cuts", "ties", "stacks",
    ],
    "inf": [
        "repair", "tend", "measure", "carry", "watch", "trace", "test", "sort", "share",
        "mend", "clean", "study", "name", "weigh", "dry", "water", "count", "lift",
        "read", "fold", "hold", "move", "fix", "check", "paint", "label", "wrap",
        "plant", "cut", "tie", "stack",
    ],
    "act2": [
        "waits", "helps", "notices", "laughs", "wonders", "asks why", "tries again",
        "listens", "agrees", "hesitates", "explains", "apologises", "invites", "returns",
    ],
    "feeling": [
        "relief", "doubt", "delight", "patience", "worry", "pride", "calm", "confusion",
        "gratitude", "hope", "shyness", "courage", "loneliness", "contentment", "surprise",
        "tenderness", "frustration", "resolve",
    ],
    "concept": [
        "a trade-off", "a feedback loop", "an invariant", "a hypothesis", "a constraint",
        "redundancy", "latency", "entropy", "consensus", "an asymmetry", "a threshold",
        "an incentive", "a bottleneck", "a gradient", "a boundary", "a capacity limit",
        "a signal and its noise", "a slow leak", "an ordering rule", "a shared assumption",
    ],
    "code": [
        "a failing test", "an off-by-one error", "a cache that never expires",
        "a race between two threads", "a lock held too long", "a retry loop without a cap",
        "a schema migration", "a slow query", "a memory leak in a parser",
        "a merge that dropped a line", "an unbounded queue", "a float compared with ==",
    ],
    "system": [
        "a ferry timetable", "a water pump", "a bakery's morning shift", "a power grid",
        "a hospital rota", "a bus route", "a farm irrigation line", "a library catalogue",
        "a radio network", "a harbour crane", "a school timetable", "a market supply chain",
    ],
    "datum": [
        "a list of readings", "an array of samples", "a table of names and scores",
        "a struct of three fields", "a queue of pending jobs", "a map from words to counts",
        "a ring buffer of frames", "a sorted array of timestamps", "a linked list of orders",
        "a set of live sessions", "a tree of nested comments", "a stack of undo records",
    ],
    "metric": [
        "latency", "the error rate", "the memory high-water mark", "throughput",
        "tail latency", "the number of retries", "the time spent in the copy",
        "the rate of cache misses", "the cost per request", "the size of the queue",
    ],
    "bug": [
        "an off-by-one in the loop bound", "a null dereference", "a refcount that never drops",
        "an integer overflow in the length field", "a stale cache entry",
        "a race on the shutdown flag", "a buffer written past its end",
        "a float compared with ==", "a lock taken in the wrong order",
        "a file handle left open", "a retry that duplicates the write",
    ],
}


def _pick(rng: random.Random, key: str) -> str:
    return rng.choice(_BANKS[key])


def _band_frames(level: float) -> tuple[str, ...]:
    """Distinct prose shapes per depth band. No shape repeats across bands.

    Each band mixes observation, dialogue, a small procedure and a piece of
    reasoning, so a passage never reads like a fill-in-the-blank. From early
    childhood the shapes carry real engineering: functions that do one thing,
    failing tests, memory that is freed twice, locks that are held too long.
    """
    if level < 0.18:
        return (
            "{agent} {act} {thing} in {place}. It is {quality}, and {agent2} {act2}.",
            "{agent} finds {thing} in {place}. {thing2} feels {quality} in the hand.",
            "In {place}, {agent} shares {thing} with {agent2}. Both feel {feeling}.",
            "{agent} sorts {thing} into two piles: one for {place}, one to keep. Sorting by hand is slow, and {agent} likes it that way.",
            "{agent} watches {agent2} {inf} {thing} once, then tries alone. The first try is {quality}; the second is better.",
            "Rain on {place} makes {thing} {quality}. {agent} waits under cover with {agent2} until it passes.",
            "{agent} counts {thing} by pointing at each one. The count comes out the same every time, which is the first small proof.",
            "{agent} asks why {thing} is {quality}. Nobody knows, so they look together and find one clue.",
        )
    if level < 0.36:
        return (
            "{agent} wants to {inf} {thing}, but {agent2} needs it first. They agree on an order and both feel {feeling}.",
            "When {thing} breaks in {place}, {agent} does not hide it. {agent} says what happened, and {agent2} helps repair it.",
            "{agent} gives each of {thing2} a name. Naming them makes the next question easier: which one is {quality}?",
            "{agent} writes three steps on a slate: pick up {thing}, {inf} it, put it back. {agent2} follows the steps and the work goes faster.",
            "{agent} repeats the same small task until it is {quality}. Repetition, {agent} decides, is how hands learn what words cannot teach.",
            "{agent} puts {thing2} in a row by size, smallest first. The row is a rule, and anyone can check it.",
            "Two of {thing2} look alike. {agent} finds one difference, marks it, and the mistake disappears.",
            "{agent} asks {agent2} to check the work. The check finds one loose part, so they fix it together.",
        )
    if level < 0.55:
        return (
            "{agent} asks: if {thing} is {quality}, what must also be true? {agent2} answers that {thing2} would have to hold, and they test the claim in {place}.",
            "{agent} {act} {thing} and gets an odd result. Rather than assume an error, {agent} changes one variable at a time until the cause is clear.",
            "{agent} writes a short function that does one thing: it takes {datum} and returns the largest value. The name says exactly that, so {agent2} can use it without asking.",
            "{agent} copies the same three lines into four places. {agent2} asks what happens when the rule changes, and {agent} replaces the copies with one function.",
            "{agent} steps through {code} line by line. The printout shows the loop running one time too many, so {agent} fixes the bound and checks the smallest case again.",
            "{agent} walks {datum} one item at a time and stops at the first match. Later {agent} wonders whether stopping early is fair to the rest of the list.",
            "In {place}, {agent} must choose between speed and care. {agent} names the cost of each, then picks the one that can be undone.",
            "{agent} measures {thing2} twice and gets two answers. Instead of keeping the friendlier one, {agent} writes down both and looks for what changed.",
            "{agent} renames {thing} so the name says what it is. Nothing else changes, and {agent2} stops asking what it means.",
            "{agent} teaches {agent2} to {inf} {thing} by doing it once slowly, then watching. Mistakes are treated as information, not as failure.",
        )
    if level < 0.72:
        return (
            "{system} fails whenever demand spikes. {agent} traces the path from intake to output, finds {concept}, and adds {concept2} where the queue grows.",
            "{agent} inherits {code}. The symptom is intermittent, so {agent} writes a test that fails every time before touching the code.",
            "{agent2} proposes a shortcut through {concept}. {agent} asks what breaks if two requests arrive at once, and the shortcut is rewritten as a queue.",
            "{agent} keeps {datum} in a hash table keyed by name. Lookup drops from a scan to a single step, and {agent} writes down why the keys must stay immutable.",
            "{agent} frees {thing} twice in {code}. The second free corrupts the heap, so {agent} sets the pointer to null after the first and adds a check.",
            "Two threads touch {datum} at once. {agent} adds a lock, measures {metric}, finds the lock held too long, and narrows it to the one field that needs it.",
            "{agent} compares two algorithms on the same {datum}: one sorts by repeated scans, the other splits and merges. The second wins as the input grows, and {agent} checks where the curves cross.",
            "{agent} designs a small API: one call to open, one to read, one to close. Every error has a name, so {agent2} can use it without reading the body.",
            "{agent} models {system} as energy moving between stores. Adding heat raises {metric}, the losses show up as {concept}, and the bookkeeping closes.",
        )
    if level < 0.88:
        return (
            "{agent} debugs {code}. The fix looks obvious, but {agent} first reproduces the bug, writes the smallest failing case, then proves the fix removes it without changing behaviour elsewhere.",
            "{system} has two goals that pull apart: throughput and safety. {agent} models the trade-off as {concept}, measures both sides, and states plainly which one the design favours.",
            "{agent} finds {concept} was assumed everywhere but never written down. {agent} makes the assumption explicit in one place and lets the tests hold it.",
            "{agent2} argues that {concept2} will make {system} faster. {agent} builds the smallest benchmark, and the numbers show a gain that vanishes under real load.",
            "{agent} rewrites {code} into smaller pieces, keeps the public behaviour identical, and deletes more lines than were added.",
            "{agent} profiles {system} and finds {metric} spent in a copy nobody needed. Removing the copy changes nothing visible and everything measurable.",
            "{agent} lays out {datum} so each record fits one cache line. The loop gets faster without changing a single instruction, and {agent} explains why to {agent2}.",
            "{agent} writes {bug} down as a failing test before fixing it. The test stays in the suite as a guard, and {agent} notes what the guard cannot catch.",
            "{agent} checks a claim from {place} against three sources that disagree. {agent} reports the disagreement rather than the average, because the gap is the finding.",
        )
    return (
        "{agent} faces a decision in {place} with no clean answer. Helping {agent2} now costs {thing}, and refusing protects the work but leaves {agent2} alone. {agent} names both costs aloud before choosing, and accepts that the choice can be revisited.",
        "{system} serves people who disagree about what it should do. {agent} separates the facts from the values, shows where {concept} forces a loss either way, and proposes a rule that can be changed later without a rewrite.",
        "{agent} notices {concept} in its own reasoning: it prefers the answer it found first. {agent} deliberately argues the opposite case, and keeps whichever survives the test.",
        "{agent} must {inf} {thing} under uncertainty. Instead of pretending to be sure, {agent} states the confidence, the cost of being wrong, and the cheapest experiment that would settle it.",
        "{agent2} asks {agent} to hide a mistake. {agent} refuses gently, explains what the mistake cost, and offers to fix it in the open so the trust survives.",
        "{agent} builds a small tool that anyone can inspect. It is slower than the clever version, but {agent} chooses clarity because others will maintain it long after the cleverness fades.",
        "{agent} reviews ten calls it made last month. Two were wrong, and both were wrong in the same direction, so {agent} writes the pattern down and slows the next call.",
        "{agent} could ship {system} now or wait for one more test. {agent} ships, watches {metric} for a week, and keeps the rollback one command away.",
        "{agent} disagrees with {agent2} about {concept}. They write both predictions down before checking, and whoever is wrong updates the shared notes.",
    )


# ------------------------------------------------ spoken to the seed, not about
# A caregiver talks *to* a child: "look at this", "what happens if you lift
# it?", "why did it come back warm?". These frames are second person on
# purpose. A seed fed only third-person fables learns to narrate other people's
# lives; a seed talked to learns to answer, predict and check.
_DIRECT_FRAMES = {
    "womb": (
        "Look at {thing} in {place}. If you {inf} it, what do you think happens next?",
        "I am holding {thing}. It feels {quality}. Put your hand here and tell me what you notice.",
        "You {act} {thing} and it comes back {quality}. Why? Say it in your own words first.",
        "Here is a question for you: which is more, one {thing} or two? Count them out loud with me.",
        "Watch me {inf} {thing} slowly. Now you try it, and I will wait until you finish.",
        "You asked why {thing} is {quality}. I do not know either. Let us look together and find one clue.",
        "When you are {feeling}, tell me and we will sit down. Being {feeling} is not a mistake.",
        "I will say it once, then you say it back: {thing} belongs in {place} when we are done.",
        "You dropped {thing}. Nothing is broken that we cannot mend. Pick it up and we start again.",
        "Do you hear the {thing}? It is {quality} because of what is around it, not because it chose to be.",
    ),
    "child": (
        "You put {thing} in {place} yesterday and it came back {quality}. What changed while it sat there?",
        "Tell me one thing you already know about {thing}, and one thing you would like to know.",
        "If {thing} is {quality}, what else has to be true? Test your answer on {thing2} before you trust it.",
        "You {act} {thing} two different ways. Which way was {quality}, and how would you prove it to me?",
        "I will make a claim: {thing2} always behaves like {thing}. Find the case where it does not.",
        "You were {feeling} when the work went wrong. What did you do next, and what would you do next time?",
        "Here are three steps: pick up {thing}, {inf} it, put it back. Say them back to me in order.",
        "You noticed {agent2} was {feeling}. What could you say that would help, and what should you not say?",
        "Two of {thing2} look the same. Find one difference and show me where it is.",
        "You finished before me. Walk me through what you did, slowly, so I can follow it.",
    ),
    "academy": (
        "You wrote {code}. It fails. Before you change anything, tell me what you expect it to do.",
        "You have {datum}. Which operation will you run first, and what will the result tell you?",
        "I claim {concept} is what limits {system}. What would you measure to prove me wrong?",
        "You can make {system} faster or simpler. Which do you choose today, and what do you give up?",
        "Walk me through {code} line by line. Where does the value stop being what you expected?",
        "You changed one variable and the result moved. How do you know the variable caused it?",
        "Here is {bug} in your own work. Reproduce it for me before you fix it, so we both see it.",
        "You and I disagree about {concept}. Write both predictions down, then we check which one holds.",
        "You have read three sources that disagree about {place}. What do you report, and why that?",
        "You feel {feeling} about this problem. Set it down for a moment, then tell me the smallest next step.",
    ),
    "adult": (
        "You have to choose between helping {agent2} now and finishing {thing}. Name the cost of each before you decide.",
        "You are not sure about {concept}. Say how sure you are, and what small test would settle it.",
        "You noticed you preferred the first answer you found. Argue the opposite case to me, honestly.",
        "Someone asks you to hide a mistake in {system}. What do you say, and what do you offer instead?",
        "You built {thing} so others can inspect it. Where is it slower, and why is that the right trade?",
        "You were wrong about {concept} last month. What pattern did the two errors share?",
        "You can ship {system} now or wait for one more test. Which, and what is your rollback?",
        "You disagree with me about {place}. Write both predictions down before either of us checks.",
        "You feel {feeling} and the work is not finished. Tell me what you will do about that, not what you wish.",
    ),
}


def _direct_frames(level: float) -> tuple[str, ...]:
    """The interactive shapes: second person, a question, something to try."""
    if level < 0.18:
        return _DIRECT_FRAMES["womb"]
    if level < 0.40:
        return _DIRECT_FRAMES["child"]
    if level < 0.72:
        return _DIRECT_FRAMES["academy"]
    return _DIRECT_FRAMES["adult"]


class SentenceGuard:
    """Remembers the sentences recently met, so a stock proverb cannot become
    the loudest thing the seed knows.

    Exact passages were already deduped; a proverb repeated inside twenty
    different passages was not, and every repetition raised its count in the
    seed's speech memory until it crowded out everything it had actually
    learned. This guard counts a sentence as spent once it has been met, and
    the composer stops offering it."""

    def __init__(self, size: int = 900) -> None:
        self.size = max(32, int(size))
        self._order: list[str] = []
        self._seen: dict[str, int] = {}

    def _sentences(self, text: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+", " ".join(str(text or "").split()))
        return [p.lower() for p in parts if len(p.split()) >= 4]

    def spent(self, sentence: str) -> bool:
        return self._seen.get(sentence.lower(), 0) > 0

    def fresh(self, text: str, limit: int = 1) -> bool:
        """True when at most `limit` of the passage's sentences are old."""
        old = sum(1 for s in self._sentences(text) if self.spent(s))
        return old <= limit

    def remember(self, text: str) -> None:
        for sentence in self._sentences(text):
            if sentence in self._seen:
                self._seen[sentence] += 1
                continue
            self._seen[sentence] = 1
            self._order.append(sentence)
            while len(self._order) > self.size:
                old = self._order.pop(0)
                self._seen.pop(old, None)

    def __len__(self) -> int:
        return len(self._order)


# One guard for the whole server: the seed meets one world, whichever composer
# wrote the passage.
SENTENCES = SentenceGuard(1200)


def _sentence_case(text: str) -> str:
    out, start = [], True
    for ch in text:
        if start and ch.isalpha():
            out.append(ch.upper())
            start = False
        else:
            out.append(ch)
            if ch in ".?!":
                start = True
    return "".join(out)


class Weaver:
    """Composes never-repeating passages at a requested depth."""

    RECENT = 512

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self._recent: list[str] = []
        self._seen: set[str] = set()

    def passage(self, level: float, theme: str | None = None,
                stream: str | None = None) -> dict:
        level = max(0.0, min(1.0, float(level)))
        rng = self.rng
        text = ""
        direct = rng.random() < _DIRECT_SHARE
        frames = _direct_frames(level) if direct else _band_frames(level)
        best = ""
        for _ in range(12):
            values = {key: _pick(rng, key) for key in _BANKS}
            values["thing2"] = _pick(rng, "thing")
            values["concept2"] = _pick(rng, "concept")
            if direct:
                # Two different things said about the same object, the way a
                # caregiver keeps talking: an observation, then a question.
                a, b = rng.sample(frames, 2)
                text = _sentence_case(a.format(**values) + " " + b.format(**values))
            else:
                text = _sentence_case(rng.choice(frames).format(**values))
            if text in self._seen:
                continue
            # A never-repeated passage is the hard rule; a never-repeated
            # sentence is the softer one, and it yields when the banks are
            # tired rather than letting the same passage return.
            best = text
            if SENTENCES.fresh(text):
                break
        text = best or text
        self._recent.append(text)
        self._seen.add(text)
        SENTENCES.remember(text)
        if len(self._recent) > self.RECENT:
            self._seen.discard(self._recent.pop(0))
        return {"text": text, "complexity": level, "theme": theme or "open",
                "stream": stream or ("chatter" if direct else "story"),
                "direct": bool(direct), "to_seed": bool(direct),
                "source": "weaver", "generated": True}


def curriculum_level(params: int, x_params: int, y_params: int, xy_params: int,
                     lex_count: int = 0) -> float:
    """Continuous 0..1 depth across all four stages. Never steps."""
    x = max(1, int(x_params))
    y = max(x + 1, int(y_params))
    xy = max(y + 1, int(xy_params))
    p = max(0, int(params))
    if p < x:
        base = 0.45 * (p / float(x))                       # womb: 0 -> 0.45
    elif p < y:
        base = 0.45 + 0.30 * ((p - x) / float(y - x))      # child: 0.45 -> 0.75
    elif p < xy:
        base = 0.75 + 0.20 * ((p - y) / float(xy - y))     # academy: 0.75 -> 0.95
    else:
        over = min(1.0, (p - xy) / float(max(1, xy)))
        base = 0.95 + 0.05 * over                          # graduated: open-ended
    # A wide vocabulary lets the seed carry deeper material; this keeps depth
    # rising even while parameters rest.
    lex_bonus = min(0.10, float(max(0, int(lex_count))) / 20000.0)
    return max(0.0, min(1.0, base + lex_bonus))


# ------------------------------------------------------- the nurture library
# Packs the companion writes or pastes for the seed: stories, faith and seerah,
# ethical teachings, technical curricula. They are ordinary experience to the
# seed, tagged by the stage at which they first become available.
LIBRARY_STAGES = {0: "womb", 1: "child", 2: "academy"}


class Library:
    """Per-seed store of companion-supplied text packs."""

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "library.json"

    # -- index ---------------------------------------------------------
    def _load(self) -> list[dict]:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return [e for e in data if isinstance(e, dict) and e.get("id")]
        except (OSError, ValueError):
            return []

    def _save(self, entries: list[dict]) -> None:
        fsutil.atomic_write_json(self.index_path, entries)

    # -- api -----------------------------------------------------------
    def entries(self) -> list[dict]:
        out = []
        for e in self._load():
            body = self.dir / str(e.get("file", ""))
            words = e.get("words")
            if words is None and body.is_file():
                words = len(body.read_text(encoding="utf-8", errors="replace").split())
            out.append({**e, "stage_name": LIBRARY_STAGES.get(int(e.get("stage", 0)), "womb"),
                        "words": int(words or 0), "missing": not body.is_file()})
        return out

    def add(self, title: str, text: str, stage: int) -> dict:
        body = " ".join(str(text or "").split())
        if len(body) < 40:
            raise ValueError("a pack needs at least 40 characters of text")
        stage = max(0, min(2, int(stage)))
        eid = hashlib.blake2b(
            (str(title) + body).encode("utf-8", "replace"), digest_size=6
        ).hexdigest()
        name = f"{eid}.txt"
        (self.dir / name).write_text(str(text).strip() + "\n", encoding="utf-8")
        entries = [e for e in self._load() if e.get("id") != eid]
        entry = {
            "id": eid,
            "title": (str(title or "untitled").strip()[:80] or "untitled"),
            "stage": stage,
            "stage_name": LIBRARY_STAGES[stage],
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

    def docs(self, stage: int) -> list[dict]:
        """Paragraphs from every pack whose tag is at or below the stage."""
        out = []
        for e in self._load():
            if int(e.get("stage", 0)) > int(stage):
                continue
            path = self.dir / str(e.get("file", ""))
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for block in re.split(r"\n\s*\n", raw):
                text = " ".join(block.split())
                if len(text) >= 40:
                    out.append({"text": text, "file": e.get("file", ""),
                                "title": e.get("title", ""), "complexity": _complexity({"text": text}),
                                "source": "library", "theme": "custom", "custom": True})
        return out

    def stats(self) -> dict:
        entries = self.entries()
        return {
            "packs": len(entries),
            "words": sum(e.get("words", 0) for e in entries),
            "by_stage": {name: sum(1 for e in entries if e.get("stage_name") == name)
                         for name in LIBRARY_STAGES.values()},
        }


# ---------------------------------------------------------------- dedup ring
DEDUP_WINDOW = 250


def fingerprint(text: str) -> int:
    return int(hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).hexdigest(), 16)


def remember(window: list[int], fp: int) -> list[int]:
    window.append(int(fp))
    if len(window) > DEDUP_WINDOW:
        del window[:-DEDUP_WINDOW]
    return window


# ---- the seed's own geometry -------------------------------------------
# These mirror sm_hash64 / sm_rand01 / sm_point_from_hash / sm_dist in the
# engine exactly, so a point the pathway computes is the same point the seed
# holds. Steering is therefore by the seed's geometry, not by a topic list.
_MASK64 = (1 << 64) - 1
_SM_DIM = 32


def _hash64(text: str) -> int:
    h = 1469598103934665603
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & _MASK64
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & _MASK64
    h ^= h >> 33
    return h


def _rand01(state: int) -> tuple[float, int]:
    x = state & _MASK64
    x ^= (x << 13) & _MASK64
    x ^= x >> 7
    x ^= (x << 17) & _MASK64
    return ((x >> 11) & 0xFFFFFF) / 16777215.0, x


def _point_from_hash(h: int) -> list[float]:
    st = h | 1
    raw = []
    for _ in range(_SM_DIM):
        r, st = _rand01(st)
        raw.append(r * 2.0 - 1.0)
    norm = math.sqrt(sum(v * v for v in raw)) or 1e-6
    radius = 0.30 + 0.55 * ((h >> 11) & 0xFFFF) / 65535.0
    p = [v / norm * radius for v in raw]
    n = math.sqrt(sum(v * v for v in p))
    limit = 0.985
    if n > limit:
        p = [v * (limit / n) for v in p]
    return p


def _poincare(a: list[float], b: list[float]) -> float:
    diff = sum((x - y) ** 2 for x, y in zip(a, b))
    na = min(0.999, sum(x * x for x in a))
    nb = min(0.999, sum(y * y for y in b))
    denom = max(1e-6, (1.0 - na) * (1.0 - nb))
    arg = max(1.0, 1.0 + 2.0 * diff / denom)
    return math.log(arg + math.sqrt(arg * arg - 1.0))


def intention_theme(state: dict, rng: random.Random) -> str | None:
    """The theme whose concept sits nearest a question the seed is holding.

    Only an unresolved question counts, only once the seed is old enough to
    carry one (academy and beyond), and the answer is a theme word the seed
    itself would have to travel toward - never a stored preference.
    """
    if int(state.get("params", 0)) < 1_000_000_000_000:
        return None
    intents = [it for it in (state.get("intentions") or []) if it.get("point")]
    if not intents:
        return None
    best, best_d = None, 1e9
    for theme in THEMES:
        tp = _point_from_hash(_hash64(theme))
        for it in intents:
            try:
                d = _poincare([float(v) for v in it["point"]], tp)
            except (TypeError, ValueError):
                continue
            if d < best_d:
                best_d, best = d, theme
    return best


def _theme_from_glyphs(focus, rng: random.Random) -> str:
    """The seed's own live glyphs pick the theme - never a stored preference."""
    ids = [int(g) for g in (focus or []) if str(g).lstrip("-").isdigit()]
    if not ids:
        return rng.choice(THEMES)
    h = 0
    for i, g in enumerate(ids):
        h = (h * 1000003 + g * (i + 7)) & 0xFFFFFFFF
    return THEMES[h % len(THEMES)]


def choose(state: dict, window: list[int], rng_seed: int | None = None,
           level_shift: float = 0.0, library: "Library | None" = None) -> dict:
    """Pick the next experience from the seed's own live state.

    `state` carries params, x/y/xy, lex_count, curiosity, free_energy, focus.
    Curiosity reaches toward deeper material; dissonance pulls back toward
    firmer ground. Both are the seed's, not ours. `level_shift` is the
    upbringing wave's tilt: grit reaches further, warmth steadies the pace.
    """
    params = int(state.get("params", 0))
    x = int(state.get("x_params", 50_000_000_000))
    y = int(state.get("y_params", 1_000_000_000_000))
    xy = int(state.get("xy_params", 15_000_000_000_000))
    lex = int(state.get("lex_count", 0))
    curiosity = float(state.get("curiosity", 0.5) or 0.0)
    fe = float(state.get("free_energy", 0.2) or 0.0)
    stage = int(state.get("stage", stage_of(params, x, y, xy)))
    seen = set(int(f) for f in (window or []))
    rng = random.Random(int(rng_seed if rng_seed is not None else params ^ lex ^ (len(seen) << 8)))

    level = curriculum_level(params, x, y, xy, lex)
    level += 0.12 * (curiosity - 0.5)
    level -= 0.40 * max(0.0, fe - 0.35)
    level += float(level_shift or 0.0)
    # Academy: the readiness gate caps how hard the material may reach today.
    if stage == 2:
        level = min(level, 0.55 + 0.45 * readiness(params, y, xy, fe))
    level = max(0.0, min(1.0, level))
    theme = _theme_from_glyphs(state.get("focus"), rng)
    # A question it is carrying pulls the next experience toward its own
    # neighbourhood, by hyperbolic distance, half of the time.
    asked = intention_theme(state, rng)
    if asked and rng.random() < 0.5:
        theme = asked

    # Material the companion wrote for this seed comes first: it is the most
    # personal experience available, so it is offered before anything authored
    # or woven. It is never forced - only one candidate among the rest.
    if library is not None:
        docs = [d for d in library.docs(stage) if fingerprint(d["text"]) not in seen]
        if docs and rng.random() < 0.45:
            doc = docs[rng.randrange(len(docs))]
            return {**doc, "complexity": _complexity(doc)}

    # The very first experiences come from the authored nursery: warm, whole,
    # and written by a person. Once the seed can read fluently it meets the
    # weaver's infinite space and picks for itself.
    if params < int(0.55 * max(1, x)) and WOMB_RANKED:
        for _ in range(24):
            doc = WOMB_RANKED[rng.randrange(len(WOMB_RANKED))]
            if fingerprint(doc["text"]) not in seen:
                return {**doc, "complexity": _complexity(doc), "source": "womb",
                        "theme": "foundation",
                        "to_seed": bool(doc.get("direct"))}
    weaver = Weaver(rng.getrandbits(48))
    for _ in range(48):
        doc = weaver.passage(level, theme)
        if fingerprint(doc["text"]) not in seen:
            return doc
    return doc
