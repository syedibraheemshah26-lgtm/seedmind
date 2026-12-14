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
