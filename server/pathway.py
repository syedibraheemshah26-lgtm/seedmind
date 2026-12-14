"""Womb nursery corpora, the Guided Pathway filter and decaying scaffolding.

Stage 1 (womb) is isolated: only trusted, warm material is ever loaded.
Stage 2 (pathway) gradually removes the value hints as the seed's own
judgment stabilises. Stage 3 removes the filter entirely - the seed decides.

Nothing here chooses a topic for the seed. The Weaver supplies an unbounded
space of experiences; `choose` picks among them using the seed's own free
energy, curiosity and live Mentalese glyphs, so its taste is its own.
"""
from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path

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
                docs.append({"file": path.name, "text": text})
    return docs


WOMB_DOCS = _docs_in(WOMB_DIR)
PATHWAY_DOCS = _docs_in(PATHWAY_DIR)


def scaffolding_level(params: int, x_params: int, xy_params: int) -> float:
    """100% -> 50% -> 10% -> 0% as the seed grows from X to XY."""
    if params < x_params:
        return 1.0
    if params >= xy_params:
        return 0.0
    progress = (params - x_params) / max(1, xy_params - x_params)
    if progress < 0.25:
        return 1.0
    if progress < 0.60:
        return 0.5
    if progress < 0.85:
        return 0.1
    return 0.0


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


def filter_doc(text: str, stage: int, scaffolding: float) -> dict:
    """Return {verdict, hint, risk}. verdict: accept | hint | blocked | open."""
    score, cats = risk_score(text)
    if stage == 0:
        if score == 0:
            return {"verdict": "accept", "hint": "", "risk": 0}
        return {
            "verdict": "blocked",
            "hint": "Womb isolation: negative or chaotic material never reaches the seed.",
            "risk": score,
        }
    if stage >= 2:
        return {"verdict": "open", "hint": "", "risk": score}
    if score >= 3 and scaffolding >= 0.5:
        return {"verdict": "blocked", "hint": hint_for(cats), "risk": score}
    if score > 0 and scaffolding >= 0.1:
        return {"verdict": "hint", "hint": hint_for(cats), "risk": score}
    return {"verdict": "open", "hint": "", "risk": score}


def corpus_for(stage: int) -> list[dict]:
    return WOMB_DOCS if stage <= 0 else PATHWAY_DOCS


def corpus_stats() -> dict:
    return {
        "womb_docs": len(WOMB_DOCS),
        "pathway_docs": len(PATHWAY_DOCS),
        "womb_words": sum(len(d["text"].split()) for d in WOMB_DOCS),
        "pathway_words": sum(len(d["text"].split()) for d in PATHWAY_DOCS),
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
}


def _pick(rng: random.Random, key: str) -> str:
    return rng.choice(_BANKS[key])


def _band_frames(level: float) -> tuple[str, ...]:
    if level < 0.18:
        return (
            "{agent} {act} {thing} in {place}. It is {quality}, and {agent2} {act2}.",
            "{agent} finds {thing} in {place}. {thing2} feels {quality} in the hand.",
            "{agent} sits in {place} with {thing}. Nothing is urgent, so {agent2} {act2}.",
            "{agent} {act} {thing2} until it is {quality}. Then {agent} rests.",
            "In {place}, {agent} shares {thing} with {agent2}. Both feel {feeling}.",
        )
    if level < 0.36:
        return (
            "{agent} wants to {inf} {thing}, but {agent2} needs it first. They agree on an order and both feel {feeling}.",
            "{agent} {act} {thing} in {place} and asks {agent2} to check the work. The check finds one loose part, so they fix it together.",
            "{agent} notices that {thing2} is {quality}. Instead of guessing, {agent} {act} it slowly and writes down what changed.",
            "{agent} and {agent2} disagree about how to {inf} {thing}. They take turns explaining, and the disagreement shrinks to one small question.",
            "When {thing} breaks in {place}, {agent} does not hide it. {agent} says what happened, and {agent2} helps repair it.",
        )
    if level < 0.55:
        return (
            "{agent} asks: if {thing} is {quality}, what must also be true? {agent2} answers that {thing2} would have to hold, and they test the claim in {place}.",
            "{agent} {act} {thing} and gets an odd result. Rather than assume an error, {agent} changes one variable at a time until the cause is clear.",
            "{agent2} claims {concept} explains the failure. {agent} asks for a case where it would not, and the two of them find a boundary.",
            "In {place}, {agent} must choose between speed and care. {agent} names the cost of each, then picks the one that can be undone.",
            "{agent} teaches {agent2} to {inf} {thing} by doing it once slowly, then watching. Mistakes are treated as information, not shame.",
        )
    if level < 0.72:
        return (
            "{system} fails whenever demand spikes. {agent} traces the path from intake to output, finds {concept}, and adds {concept2} where the queue grows.",
            "{agent} inherits {code}. The symptom is intermittent, so {agent} writes a test that fails every time before touching the code.",
            "{agent} must {inf} {thing} while {system} keeps running. {agent} stages the change, measures {concept}, and rolls back the moment the signal worsens.",
            "{agent2} proposes a shortcut through {concept}. {agent} asks what breaks if two requests arrive at once, and the shortcut is rewritten as a queue.",
            "In {place}, {agent} documents why {thing2} is {quality}, so the next person does not have to rediscover the reason from a failing build.",
        )
    if level < 0.88:
        return (
            "{agent} debugs {code}. The fix looks obvious, but {agent} first reproduces the bug, writes the smallest failing case, then proves the fix removes it without changing behaviour elsewhere.",
            "{system} has two goals that pull apart: throughput and safety. {agent} models the trade-off as {concept}, measures both sides, and states plainly which one the design favours.",
            "{agent} finds that {concept} was assumed everywhere but never written down. {agent} makes the assumption explicit in one place and lets the tests hold it.",
            "{agent2} argues that {concept2} will make the system faster. {agent} builds the smallest benchmark, and the numbers show a gain that vanishes under real load.",
            "{agent} rewrites {code} into smaller pieces, keeps the public behaviour identical, and deletes more lines than were added.",
        )
    return (
        "{agent} faces a decision in {place} with no clean answer. Helping {agent2} now costs {thing}, and refusing protects the work but leaves {agent2} alone. {agent} names both costs aloud before choosing, and accepts that the choice can be revisited.",
        "{system} serves people who disagree about what it should do. {agent} separates the facts from the values, shows where {concept} forces a loss either way, and proposes a rule that can be changed later without a rewrite.",
        "{agent} notices {concept} in its own reasoning: it prefers the answer it found first. {agent} deliberately argues the opposite case, and keeps whichever survives the test.",
        "{agent} must {inf} {thing} under uncertainty. Instead of pretending to be sure, {agent} states the confidence, the cost of being wrong, and the cheapest experiment that would settle it.",
        "{agent2} asks {agent} to hide a mistake. {agent} refuses gently, explains what the mistake cost, and offers to fix it in the open so the trust survives.",
        "{agent} builds a small tool that anyone can inspect. It is slower than the clever version, but {agent} chooses clarity because others will maintain it long after the cleverness fades.",
    )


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

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def passage(self, level: float, theme: str | None = None) -> dict:
        level = max(0.0, min(1.0, float(level)))
        frame = self.rng.choice(_band_frames(level))
        rng = self.rng
        text = frame.format(
            agent=_pick(rng, "agent"), agent2=_pick(rng, "agent2"),
            place=_pick(rng, "place"), thing=_pick(rng, "thing"),
            thing2=_pick(rng, "thing"), quality=_pick(rng, "quality"),
            act=_pick(rng, "act"), act2=_pick(rng, "act2"),
            feeling=_pick(rng, "feeling"), concept=_pick(rng, "concept"),
            concept2=_pick(rng, "concept"), code=_pick(rng, "code"),
            system=_pick(rng, "system"), inf=_pick(rng, "inf"),
        )
        text = _sentence_case(text)
        return {"text": text, "complexity": level, "theme": theme or "open",
                "source": "weaver", "generated": True}


def curriculum_level(params: int, x_params: int, xy_params: int, lex_count: int = 0) -> float:
    """Continuous 0..1 depth. Never steps: params and vocabulary both lift it."""
    x = max(1, int(x_params))
    xy = max(x + 1, int(xy_params))
    p = max(0, int(params))
    if p < x:
        base = 0.55 * (p / float(x))          # womb: 0 -> 0.55
    elif p < xy:
        base = 0.55 + 0.40 * ((p - x) / float(xy - x))   # pathway: 0.55 -> 0.95
    else:
        over = min(1.0, (p - xy) / float(max(1, xy)))
        base = 0.95 + 0.05 * over             # graduated: open-ended
    # A wide vocabulary lets the seed carry deeper material; this keeps depth
    # rising even while parameters rest.
    lex_bonus = min(0.10, float(max(0, int(lex_count))) / 20000.0)
    return max(0.0, min(1.0, base + lex_bonus))


def stage_of(params: int, x_params: int, xy_params: int) -> int:
    if int(params) >= int(xy_params):
        return 2
    if int(params) >= int(x_params):
        return 1
    return 0


# ---------------------------------------------------------------- dedup ring
DEDUP_WINDOW = 250


def fingerprint(text: str) -> int:
    return int(hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).hexdigest(), 16)


def remember(window: list[int], fp: int) -> list[int]:
    window.append(int(fp))
    if len(window) > DEDUP_WINDOW:
        del window[:-DEDUP_WINDOW]
    return window


def _theme_from_glyphs(focus, rng: random.Random) -> str:
    """The seed's own live glyphs pick the theme - never a stored preference."""
    ids = [int(g) for g in (focus or []) if str(g).lstrip("-").isdigit()]
    if not ids:
        return rng.choice(THEMES)
    h = 0
    for i, g in enumerate(ids):
        h = (h * 1000003 + g * (i + 7)) & 0xFFFFFFFF
    return THEMES[h % len(THEMES)]


def choose(state: dict, window: list[int], rng_seed: int | None = None) -> dict:
    """Pick the next experience from the seed's own live state.

    `state` carries params, x/xy, lex_count, curiosity, free_energy, focus.
    Curiosity reaches toward deeper material; dissonance pulls back toward
    firmer ground. Both are the seed's, not ours.
    """
    params = int(state.get("params", 0))
    x = int(state.get("x_params", 50_000_000_000))
    xy = int(state.get("xy_params", 1_000_000_000_000))
    lex = int(state.get("lex_count", 0))
    curiosity = float(state.get("curiosity", 0.5) or 0.0)
    fe = float(state.get("free_energy", 0.2) or 0.0)
    seen = set(int(f) for f in (window or []))
    rng = random.Random(int(rng_seed if rng_seed is not None else params ^ lex ^ (len(seen) << 8)))

    level = curriculum_level(params, x, xy, lex)
    level += 0.12 * (curiosity - 0.5)
    level -= 0.40 * max(0.0, fe - 0.35)
    level = max(0.0, min(1.0, level))
    theme = _theme_from_glyphs(state.get("focus"), rng)

    # The very first experiences come from the authored nursery: warm, whole,
    # and written by a person. Once the seed can read fluently it meets the
    # weaver's infinite space and picks for itself.
    if params < int(0.55 * max(1, x)) and WOMB_RANKED:
        for _ in range(24):
            doc = WOMB_RANKED[rng.randrange(len(WOMB_RANKED))]
            if fingerprint(doc["text"]) not in seen:
                return {**doc, "complexity": _complexity(doc), "source": "womb",
                        "theme": "foundation"}
    weaver = Weaver(rng.getrandbits(48))
    for _ in range(48):
        doc = weaver.passage(level, theme)
        if fingerprint(doc["text"]) not in seen:
            return doc
    return doc
