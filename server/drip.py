"""The chocolate drip: a belief layer that hardens a little, and reflows when falsified.

Every answer the seed is taught or speaks is a drip. A drip does not set at
once: it coats the question thinly (``FIRST``), each later answer that says
the same thing adds another coat (``COAT``), and after enough coats the belief
is *hard* (``HARD_AT``) - it no longer shifts for one stray remark.

Hard is not frozen. A different answer to the same question falsifies the
current one: the coat is cut back hard (``SOFTEN``) and marked ``reopened``,
and the new answer starts dripping beside it as a challenger. When the
challenger holds more chocolate than the old answer - a correction is a
thick drip - the layer *reflows*: the old answer is kept underneath as
superseded, the new one becomes current, and it is cold and soft again until
it earns its coats. Evidence for the old answer later can drip it back.

The layer never speaks. It is a memory of what has set, used to show what the
seed holds and to know what is still soft; every word a companion hears still
comes from the speaking region alone.
"""
from __future__ import annotations

import re
import time

FIRST = 0.22          # the first thin coat
COAT = 0.10           # one more confirmation
CORRECTION_COAT = 0.34  # a person saying "no, it is ..." is a thick drip
HARD_AT = 0.80        # from here the layer counts as set
CAP = 0.96            # nothing sets completely: there is always a little give
SOFTEN = 0.45         # falsification cuts the coat back to under half
MAX_ENTRIES = 320
MAX_PENDING = 6
MAX_SUPERSEDED = 3
MAX_EVENTS = 12

_WORD = re.compile(r"[a-z0-9']+")
_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "of", "to",
    "in", "on", "at", "for", "and", "or", "it", "its", "this", "that", "these",
    "those", "as", "by", "with", "from", "so", "then", "than", "there", "here",
}


def _norm(s: str) -> str:
    return " ".join(str(s or "").lower().split())


def _qkey(q: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", _norm(q))
    return " ".join(s.split())[:120]


def _content(s: str) -> set[str]:
    return {w for w in _WORD.findall(str(s or "").lower())
            if w not in _STOP and len(w) > 1}


def same_claim(a: str, b: str) -> bool:
    """Do two answers say the same thing?

    Identical after normalising, or nearly all the same content words. The
    bar is deliberately high (Jaccard >= 0.8): "one plus one is two" and
    "one plus two is three" share most of their words and are *not* the same
    claim, and an arithmetic layer that confuses them is worse than none.
    """
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ca, cb = _content(a), _content(b)
    if not ca or not cb:
        return False
    inter = len(ca & cb)
    union = len(ca | cb)
    return union > 0 and inter / union >= 0.8


class DripLayer:
    def __init__(self, state: dict | None = None) -> None:
        st = state if isinstance(state, dict) else {}
        self.e: dict[str, dict] = {}
        for ent in st.get("entries") or []:
            if not isinstance(ent, dict):
                continue
            key = _qkey(str(ent.get("q", "")))
            if not key or not str(ent.get("a", "")).strip():
                continue
            self.e[key] = {
                "q": str(ent.get("q", ""))[:200],
                "a": str(ent.get("a", ""))[:600],
                "strength": max(0.0, min(CAP, float(ent.get("strength", FIRST) or 0.0))),
                "confirmed": int(ent.get("confirmed", 1) or 0),
                "falsified": int(ent.get("falsified", 0) or 0),
                "state": str(ent.get("state") or "soft"),
                "at": float(ent.get("at", 0.0) or 0.0),
                "seen": float(ent.get("seen", 0.0) or 0.0),
                "superseded": list(ent.get("superseded") or [])[-MAX_SUPERSEDED:],
                "pending": dict(ent.get("pending") or {}),
            }
        self.reflows = int(st.get("reflows", 0) or 0)
        self.coats = int(st.get("coats", 0) or 0)
        self.events: list[dict] = list(st.get("events") or [])[-MAX_EVENTS:]

    # -- internals ---------------------------------------------------------
    def _event(self, kind: str, e: dict, at: float, **extra) -> dict:
        ev = {"event": kind, "state": e["state"], "strength": round(e["strength"], 3),
              "q": e["q"][:80], "a": e["a"][:100], "at": at, **extra}
        self.events = (self.events + [ev])[-MAX_EVENTS:]
        return ev

    def _trim(self) -> None:
        if len(self.e) <= MAX_ENTRIES:
            return
        # Forget the softest, least recently seen belief first; keep the set chocolate.
        ranked = sorted(self.e.items(),
                        key=lambda kv: (kv[1]["state"] == "hard", kv[1]["strength"], kv[1]["seen"]))
        for key, _ in ranked[: max(1, len(self.e) - MAX_ENTRIES)]:
            self.e.pop(key, None)

    @staticmethod
    def _decay_challengers(e: dict, answer: str) -> None:
        for pk in list(e["pending"].keys()):
            p = e["pending"][pk]
            if same_claim(str(p.get("a", "")), answer):
                continue
            p["strength"] = float(p.get("strength", 0.0)) * 0.75
            if p["strength"] < 0.04:
                e["pending"].pop(pk, None)

    # -- the drip ----------------------------------------------------------
    def observe(self, question: str, answer: str, weight: float = 1.0,
                kind: str = "lesson", at: float | None = None) -> dict:
        """One answer to one question arrives. Coat, harden, soften, or reflow."""
        q = " ".join(str(question or "").split())[:200]
        a = " ".join(str(answer or "").split())[:600]
        if len(q) < 4 or len(a) < 3:
            return {"event": "ignored"}
        key = _qkey(q)
        if not key:
            return {"event": "ignored"}
        t = float(at if at is not None else time.time())
        w = max(0.1, min(2.0, float(weight or 1.0)))
        if kind == "correction":
            w = max(w, 1.5)
        e = self.e.get(key)
        if e is None:
            e = {"q": q, "a": a, "strength": FIRST, "confirmed": 1, "falsified": 0,
                 "state": "soft", "at": t, "seen": t, "superseded": [], "pending": {}}
            self.e[key] = e
            self._trim()
            self.coats += 1
            return self._event("coated", e, t)

        e["seen"] = t
        if same_claim(a, e["a"]):
            e["strength"] = min(CAP, e["strength"] + COAT * w)
            e["confirmed"] += 1
            if e["state"] == "reopened":
                # It has to climb back over the hard line to count as set again.
                if e["strength"] >= HARD_AT:
                    e["state"] = "hard"
            else:
                e["state"] = "hard" if e["strength"] >= HARD_AT else "soft"
            self._decay_challengers(e, e["a"])
            self.coats += 1
            kind_ev = "hardened" if (e["state"] == "hard" and e["strength"] - COAT * w < HARD_AT) else "coated"
            return self._event(kind_ev, e, t)

        # A different answer: it contradicts what is set down. The coat is cut
        # back, never erased in one stroke, and the new answer starts to drip.
        before = e["strength"]
        was_hard = before >= HARD_AT or e["state"] == "hard"
        e["falsified"] += 1
        e["strength"] = round(before * SOFTEN, 4)
        if was_hard or e["strength"] < HARD_AT:
            e["state"] = "reopened"
        pk = _norm(a)[:80]
        p = e["pending"].get(pk)
        if p is None:
            p = {"a": a, "strength": 0.0, "count": 0}
            e["pending"][pk] = p
        inc = (CORRECTION_COAT if kind == "correction" else COAT) * w
        p["strength"] = min(CAP, float(p.get("strength", 0.0)) + inc)
        p["count"] = int(p.get("count", 0)) + 1
        if len(e["pending"]) > MAX_PENDING:
            keep = sorted(e["pending"].items(), key=lambda kv: -float(kv[1].get("strength", 0.0)))
            e["pending"] = dict(keep[:MAX_PENDING])
        if float(p["strength"]) > e["strength"]:
            # Reflow. The old answer is kept underneath, never deleted; the new
            # one is current and soft, so it must earn its own hardness.
            e["superseded"] = (e["superseded"] + [{
                "a": e["a"][:300], "strength": round(before, 3),
                "said": e["confirmed"], "falsified": e["falsified"], "at": t,
            }])[-MAX_SUPERSEDED:]
            e["a"] = p["a"]
            e["strength"] = round(min(CAP, max(FIRST, float(p["strength"]))), 4)
            e["confirmed"] = int(p["count"])
            e["falsified"] = 0
            e["state"] = "soft"
            e["pending"].pop(pk, None)
            self.reflows += 1
            return self._event("reflowed", e, t, was=str(e["superseded"][-1]["a"])[:100])
        ev_name = "softened" if was_hard else "challenged"
        return self._event(ev_name, e, t, contender=a[:100])

    # -- views -------------------------------------------------------------
    def state(self) -> dict:
        return {"entries": list(self.e.values()), "reflows": self.reflows,
                "coats": self.coats, "events": self.events[-MAX_EVENTS:]}

    def view(self) -> dict:
        cur = sorted(self.e.values(),
                     key=lambda e: (e["state"] != "hard", -e["strength"], -e["seen"]))
        return {
            "entries": len(cur),
            "hard": sum(1 for e in cur if e["state"] == "hard"),
            "soft": sum(1 for e in cur if e["state"] == "soft"),
            "reopened": sum(1 for e in cur if e["state"] == "reopened"),
            "reflows": self.reflows,
            "coats": self.coats,
            "superseded": sum(len(e["superseded"]) for e in cur),
            "top": [{"q": e["q"][:90], "a": e["a"][:110],
                     "strength": round(e["strength"], 2), "state": e["state"],
                     "confirmed": e["confirmed"], "falsified": e["falsified"]}
                    for e in cur[:5]],
            "events": self.events[-4:],
        }
