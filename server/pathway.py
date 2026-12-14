"""Womb nursery corpora, the Guided Pathway filter and decaying scaffolding.

Stage 1 (womb) is isolated: only trusted, warm material is ever loaded.
Stage 2 (pathway) gradually removes the value hints as the seed's own
judgment stabilises. Stage 3 removes the filter entirely - the seed decides.
"""
from __future__ import annotations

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


def blend_plan(params: int, x_params: int, xy_params: int) -> list[dict]:
    """Smooth curriculum: no abrupt jump when the seed leaves the womb.

    Early womb: 100% warm foundation. Late womb (60% -> 100% of X): 80/20 blend
    of womb and gentle curiosity. Guided pathway: one stream whose complexity
    ramps from simple puzzles (0.2) to advanced material (1.0).
    """
    x = max(1, int(x_params))
    xy = max(x + 1, int(xy_params))
    p = max(0, int(params))
    if p < int(0.6 * x):
        return [{"source": "womb", "weight": 1.0, "complexity": 0.05}]
    if p < x:
        return [
            {"source": "womb", "weight": 0.8, "complexity": 0.15},
            {"source": "pathway", "weight": 0.2, "complexity": 0.25},
        ]
    t = max(0.0, min(1.0, (p - x) / float(xy - x)))
    return [{"source": "pathway", "weight": 1.0, "complexity": 0.2 + 0.8 * t}]


def pick_doc(source: str, complexity: float, cursor: int) -> dict | None:
    """Pick a document near the requested complexity, rotating with cursor."""
    ranked = WOMB_RANKED if source == "womb" else PATHWAY_RANKED
    if not ranked:
        return None
    centre = int(round(max(0.0, min(1.0, complexity)) * (len(ranked) - 1)))
    window = 2
    lo = max(0, centre - window)
    hi = min(len(ranked), centre + window + 1)
    return ranked[lo + (cursor % max(1, hi - lo))]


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
