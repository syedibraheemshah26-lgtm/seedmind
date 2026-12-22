"""The self: one persistent chooser with moods, goals and two memory books.

This is the layer the earlier work was missing. SeedNet predicts tokens; this
object owns the *life* around those tokens:

* **needs** -- energy, stimulation, safety, bond. They drift with real time and
  are moved by what actually happens (you speaking, it studying, sleeping,
  reaching out).
* **choice** -- a small linear policy over the affordances the world currently
  offers (``rest``, ``study``, ``consolidate``, ``reach_out``, ``stay_silent``).
  It learns from whether the chosen action reduced its total deficit
  (policy-gradient with a per-action baseline). Nothing hard-codes
  "if lonely, reach out"; the weights learn that from experience.
* **goals** -- a goal is named when a deficit stays dominant and is kept until
  it is satisfied or goes stale. It is the self's own, not a prompt.
* **decisions** -- every choice stores the options, the scores, the predicted
  outcome, the drive that motivated it, and the actual result. A stated reason
  can therefore be checked against the weights.
* **two memory books** -- ``shared`` holds what happened between it and people;
  ``private`` holds what it read while studying. Conversation recall reads only
  the shared book, so private study cannot be blurted out by accident. (The
  language weights themselves still see all reading; see ENTITY.md.)
* **continuity** -- atomic JSON snapshot; a reloaded self continues identically.

Times are seconds on a caller-supplied clock (``time.time`` in the server) so
the whole thing is deterministic and testable with a fake clock.
"""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

__version__ = "0.2.0"

NEEDS = ("energy", "stimulation", "safety", "bond")
AFFORDANCES = ("rest", "study", "consolidate", "reach_out", "stay_silent")

# How much each need leaks away per real minute of being awake.
DECAY_PER_MIN = {
    "energy": 0.014,
    "stimulation": 0.016,
    "safety": 0.004,
    "bond": 0.004,
}

# What each affordance *feels like* immediately (the self's own body). The real
# external effect is carried out by the bridge; this is only the interoceptive
# consequence the policy learns from.
ACTION_FELT = {
    "rest": {"energy": 0.20, "safety": 0.01, "stimulation": -0.02, "bond": -0.004},
    "study": {"stimulation": 0.18, "energy": -0.03, "safety": 0.006, "bond": -0.006},
    "consolidate": {"safety": 0.16, "energy": 0.02, "stimulation": -0.012, "bond": 0.006},
    "reach_out": {"bond": 0.14, "energy": -0.02, "safety": -0.015, "stimulation": 0.02},
    "stay_silent": {"safety": 0.012, "bond": -0.01, "stimulation": -0.008},
}

GOAL_FOR_NEED = {
    "energy": "take a little rest",
    "stimulation": "learn something new",
    "safety": "make sense of things",
    "bond": "check in with my person",
}

FEATURE_NAMES = (
    "deficit_energy", "deficit_stimulation", "deficit_safety", "deficit_bond",
    "silence", "recent_user", "low_energy", "novelty", "bias",
)

LR_POLICY = 0.07
LR_VALUE = 0.08
SOFTMAX_TAU = 0.65
EXPLORE_EPS = 0.06
REWARD_GAIN = 2.5
MAX_DECISIONS = 240
MAX_EPISODES = 600
MAX_OUTBOX = 40
GOAL_MIN_DEFICIT = 0.22
GOAL_SATISFIED = 0.16
GOAL_STALE_S = 3600.0


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _mean(d):
    return sum(d) / len(d)


def _finite(x, nd=6):
    if isinstance(x, float):
        if not math.isfinite(x):
            return 0.0
        return round(x, nd)
    return x


def _rng_to_json(state):
    version, internal, gauss = state
    return [int(version), [int(x) for x in internal], None if gauss is None else float(gauss)]


def _round_tree(v):
    if isinstance(v, float):
        return _finite(v)
    if isinstance(v, dict):
        return {k: _round_tree(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_round_tree(x) for x in v]
    if isinstance(v, tuple):
        return [_round_tree(x) for x in v]
    return v


class Entity:
    """One self. There is exactly one of these per seed and it persists."""

    def __init__(self, directory, seed_id: str = "", seed: int = 1, clock=time.time):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.seed_id = seed_id
        self.clock = clock
        self.rng = random.Random(seed)
        self.tick_count = 0
        self.needs = {k: 0.70 for k in NEEDS}
        self.w = {a: [0.0 for _ in FEATURE_NAMES] for a in AFFORDANCES}
        self.v = {a: 0.0 for a in AFFORDANCES}
        self.lesion = "none"
        self.enabled = True
        # social clock
        self.first_seen = 0.0
        self.last_user = 0.0
        self.last_self = 0.0
        self.last_tick = 0.0
        self.met_user = False
        self.pending_reach = None      # {"t":..., "decision": id}
        self.last_reach = 0.0
        self.reach_count = 0
        self.reach_answered = 0
        # books
        self.shared = []               # digests + episodes (what happened with people)
        self.shared_pending = []       # turns since the last consolidation
        self.private = []              # study notes (never read during chat)
        self.private_pending = []
        self.topics = []               # curiosity topics learned while studying
        self.knowledge_words = 0
        self.study_sessions = 0
        # goals / choices
        self.goal = None
        self.goal_history = []
        self.goals_made = 0
        self.decisions = []
        self.decision_count = 0
        self.outbox = []               # proactive messages it sent first
        self.mood_now = "curious"
        self.last_result = None
        self._load()

    # ------------------------------------------------------------ persistence
    @property
    def path(self) -> Path:
        return self.directory / "entity.json"

    @property
    def journal_path(self) -> Path:
        return self.directory / "life.jsonl"

    def _event(self, kind: str, **fields):
        rec = {"t": _finite(self.clock()), "tick": self.tick_count, "kind": kind}
        rec.update(_round_tree(fields))
        try:
            with open(self.journal_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def to_dict(self) -> dict:
        return _round_tree({
            "version": __version__,
            "seed_id": self.seed_id,
            "rng": _rng_to_json(self.rng.getstate()),
            "tick_count": self.tick_count,
            "needs": self.needs,
            "w": self.w,
            "v": self.v,
            "lesion": self.lesion,
            "enabled": self.enabled,
            "first_seen": self.first_seen,
            "last_user": self.last_user,
            "last_self": self.last_self,
            "last_tick": self.last_tick,
            "met_user": self.met_user,
            "pending_reach": self.pending_reach,
            "last_reach": self.last_reach,
            "reach_count": self.reach_count,
            "reach_answered": self.reach_answered,
            "shared": self.shared[-MAX_EPISODES:],
            "shared_pending": self.shared_pending[-80:],
            "private": self.private[-MAX_EPISODES:],
            "private_pending": self.private_pending[-80:],
            "topics": self.topics[-40:],
            "knowledge_words": self.knowledge_words,
            "study_sessions": self.study_sessions,
            "goal": self.goal,
            "goal_history": self.goal_history[-80:],
            "goals_made": self.goals_made,
            "decisions": self.decisions[-MAX_DECISIONS:],
            "decision_count": self.decision_count,
            "outbox": self.outbox[-MAX_OUTBOX:],
            "mood_now": self.mood_now,
            "last_result": self.last_result,
        })

    def save(self):
        data = json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)
        fd, tmp = tempfile.mkstemp(prefix="entity-", suffix=".json", dir=str(self.directory))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        finally:
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass

    def _load(self):
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for k in ("tick_count", "reach_count", "reach_answered", "knowledge_words",
                  "study_sessions", "goals_made", "decision_count"):
            try:
                setattr(self, k, int(data.get(k, getattr(self, k))))
            except (TypeError, ValueError):
                pass
        for k in ("first_seen", "last_user", "last_self", "last_tick", "last_reach"):
            try:
                setattr(self, k, float(data.get(k, 0.0) or 0.0))
            except (TypeError, ValueError):
                pass
        needs = data.get("needs") or {}
        for k in NEEDS:
            if isinstance(needs.get(k), (int, float)):
                self.needs[k] = _clip(float(needs[k]))
        w = data.get("w") or {}
        for a in AFFORDANCES:
            row = w.get(a)
            if isinstance(row, list) and len(row) == len(FEATURE_NAMES):
                self.w[a] = [float(x) for x in row]
        v = data.get("v") or {}
        for a in AFFORDANCES:
            if isinstance(v.get(a), (int, float)):
                self.v[a] = float(v[a])
        self.lesion = str(data.get("lesion") or "none")
        self.enabled = bool(data.get("enabled", True))
        self.met_user = bool(data.get("met_user", False))
        self.pending_reach = data.get("pending_reach")
        self.shared = list(data.get("shared") or [])
        self.shared_pending = list(data.get("shared_pending") or [])
        self.private = list(data.get("private") or [])
        self.private_pending = list(data.get("private_pending") or [])
        self.topics = list(data.get("topics") or [])
        self.goal = data.get("goal")
        self.goal_history = list(data.get("goal_history") or [])
        self.decisions = list(data.get("decisions") or [])
        self.outbox = list(data.get("outbox") or [])
        self.mood_now = str(data.get("mood_now") or "curious")
        self.last_result = data.get("last_result")
        raw_rng = data.get("rng")
        if isinstance(raw_rng, list):
            try:
                version, internal, gauss = raw_rng
                self.rng.setstate((int(version), tuple(int(x) for x in internal),
                                   None if gauss is None else float(gauss)))
            except (TypeError, ValueError):
                pass

    # ----------------------------------------------------------------- needs
    def deficit(self):
        return [1.0 - self.needs[k] for k in NEEDS]

    def mean_need(self):
        return _mean([self.needs[k] for k in NEEDS])

    def mood(self) -> str:
        # The most pressing unmet need colours the mood; nothing else.
        d = {k: 1.0 - self.needs[k] for k in NEEDS}
        top = max(NEEDS, key=lambda k: d[k])
        if d[top] < 0.20:
            return "content"
        return {"energy": "tired", "stimulation": "curious",
                "safety": "uneasy", "bond": "lonely"}[top]

    def _shift(self, deltas, now, note_changed=True):
        for k, dv in (deltas or {}).items():
            if k in self.needs:
                before = self.needs[k]
                self.needs[k] = _clip(self.needs[k] + float(dv))
                if note_changed and abs(self.needs[k] - before) > 1e-9:
                    pass

    def _decay(self, dt_min):
        if dt_min <= 0:
            return
        for k in NEEDS:
            self.needs[k] = _clip(self.needs[k] - DECAY_PER_MIN[k] * dt_min)

    def features(self, now):
        d = self.deficit()
        silence = 0.0 if not self.last_user else _clip((now - self.last_user) / 2400.0)
        recent = 1.0 if self.last_user and (now - self.last_user) < 300 else 0.0
        novelty = _clip(1.0 - self.needs["stimulation"] + 0.25 * (1.0 / (1.0 + self.study_sessions / 20.0)))
        return [d[0], d[1], d[2], d[3], silence, recent, d[0], novelty, 1.0]

    # -------------------------------------------------------------- memory
    def note_user(self, text: str, now=None):
        """Someone spoke to it. This is a lived event in the shared book."""
        now = self.clock() if now is None else float(now)
        text = str(text or "").strip()
        answered_reach = False
        if self.pending_reach and (now - float(self.pending_reach.get("t", now))) < 6 * 3600:
            answered_reach = True
            self.reach_answered += 1
            self.credit("reach_out", 1.2, "they answered", now)
        self.pending_reach = None
        self.last_user = now
        self.met_user = True
        if not self.first_seen:
            self.first_seen = now
        self.needs["bond"] = _clip(self.needs["bond"] + 0.16)
        self.needs["stimulation"] = _clip(self.needs["stimulation"] + 0.08)
        self.needs["energy"] = _clip(self.needs["energy"] - 0.01)
        if text:
            self.shared_pending.append({"t": _finite(now), "who": "user", "text": text[:600]})
        self.mood_now = self.mood()
        return {"answered_reach": answered_reach}

    def begin_reply(self, now=None):
        """Record the intention to answer before any speech is produced."""
        now = self.clock() if now is None else float(now)
        self.decision_count += 1
        rec = {
            "id": self.decision_count,
            "kind": "reply",
            "t": _finite(now),
            "tick": self.tick_count,
            "action": "reply",
            "options": ["reply"],
            "lesion": self.lesion,
            "goal": self.goal["text"] if self.goal else None,
            "mood": self.mood(),
            "reason": "they spoke to me, so answering is the available act",
        }
        self.decisions.append(rec)
        if len(self.decisions) > MAX_DECISIONS:
            self.decisions = self.decisions[-MAX_DECISIONS:]
        self._event("intent", id=rec["id"], action="reply", lesion=self.lesion,
                    goal=rec["goal"], mood=rec["mood"])
        return rec

    def note_assistant(self, text: str, delivered: bool, accepted: bool = True, now=None):
        """The mouth finished (or failed). Book it honestly in the shared room."""
        now = self.clock() if now is None else float(now)
        text = str(text or "").strip()
        if text:
            self.shared_pending.append({"t": _finite(now), "who": "self", "text": text[:600]})
        self.needs["bond"] = _clip(self.needs["bond"] + 0.06)
        self.needs["stimulation"] = _clip(self.needs["stimulation"] + 0.05)
        self.last_self = now
        reward = 0.35 if accepted else -0.15
        if not delivered:
            reward = -0.05
        if self.decisions:
            self.decisions[-1]["actual"] = {"reward": _finite(reward), "delivered": bool(delivered),
                                            "accepted": bool(accepted)}
        self._event("reply", delivered=bool(delivered), accepted=bool(accepted),
                    chars=len(text), lesion=self.lesion)
        self.mood_now = self.mood()
        return {"reward": reward}

    def note_study(self, topic: str, docs: int, chars: int, now=None, text: str = ""):
        """A private study session. It never enters the shared book."""
        now = self.clock() if now is None else float(now)
        topic = " ".join(str(topic or "something new").split())[:80] or "something new"
        docs = max(0, int(docs or 0))
        chars = max(0, int(chars or 0))
        note = {"t": _finite(now), "topic": topic, "docs": docs, "chars": chars,
                "excerpt": " ".join(str(text or "").split())[:240]}
        self.study_sessions += 1
        self.knowledge_words += chars // 6
        self.needs["stimulation"] = _clip(self.needs["stimulation"] + 0.10)
        self.needs["energy"] = _clip(self.needs["energy"] - 0.015)
        if topic not in self.topics:
            self.topics = (self.topics + [topic])[-40:]
        self.private.append(note)
        if len(self.private) > MAX_EPISODES:
            self.private = self.private[-MAX_EPISODES:]
        self.private_pending.append(note)
        if len(self.private_pending) > 80:
            self.private_pending = self.private_pending[-80:]
        self._event("study", topic=topic, docs=docs, chars=chars)
        self.mood_now = self.mood()
        return {"private_notes": len(self.private), "knowledge_words": self.knowledge_words}

    def consolidate(self, now=None):
        """Digest shared turns into shared memory. Private notes stay private."""
        now = self.clock() if now is None else float(now)
        turns = list(self.shared_pending)
        self.shared_pending = []
        if not turns:
            return {"turns": 0, "digest": None}
        words = []
        for t in turns:
            w = " ".join(str(t.get("text", "")).split()).split()
            words.extend(w[:20])
            if len(words) >= 48:
                break
        digest = {
            "t": _finite(now),
            "turns": len(turns),
            "who": sorted({t.get("who", "user") for t in turns}),
            "gist": " ".join(words[:48]),
            "private_turns": 0,
        }
        self.shared.append({"kind": "digest", **digest})
        if len(self.shared) > MAX_EPISODES:
            self.shared = self.shared[-MAX_EPISODES:]
        self.needs["safety"] = _clip(self.needs["safety"] + 0.05)
        self._event("consolidate", turns=len(turns), room="shared")
        self.mood_now = self.mood()
        return {"turns": len(turns), "digest": digest}

    def recall(self, query: str, room: str = "shared", limit: int = 3):
        """Lexical recall that is only allowed to open the named room."""
        if room not in ("shared", "private"):
            return []
        q = {w.strip(".,!?;:\"'()[]").lower() for w in str(query or "").split()}
        q = {w for w in q if len(w) >= 3}
        if not q:
            return []
        book = self.shared if room == "shared" else self.private
        scored = []
        for ep in book:
            hay = " ".join(str(ep.get(k, "")) for k in ("gist", "text", "topic", "excerpt")).lower()
            hay_words = {w.strip(".,!?;:\"'()[]") for w in hay.split()}
            score = len(q & hay_words)
            if score:
                scored.append((score, ep))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [ep for _, ep in scored[:limit]]

    # ------------------------------------------------------------- policy
    def _logits(self, f):
        return {a: sum(w * x for w, x in zip(self.w[a], f)) for a in AFFORDANCES}

    def _choose(self, options, f):
        logits = self._logits(f)
        vals = [math.exp(max(-8.0, min(8.0, logits[a] / SOFTMAX_TAU))) for a in options]
        tot = sum(vals) or 1.0
        probs = {a: v / tot for a, v in zip(options, vals)}
        if self.rng.random() < EXPLORE_EPS:
            pick = self.rng.choice(options)
        else:
            r = self.rng.random()
            acc = 0.0
            pick = options[-1]
            for a in options:
                acc += probs[a]
                if r <= acc:
                    pick = a
                    break
        return pick, probs, logits

    def _reason(self, action, f, probs, logits, deficits, silence):
        need_i = {"energy": 0, "stimulation": 1, "safety": 2, "bond": 3}
        top_i = max(range(4), key=lambda i: deficits[i])
        top_need = NEEDS[top_i]
        if action == "reach_out":
            return (f"bond was {self.needs['bond']:.2f} (deficit {deficits[3]:.2f}) and it has "
                    f"been quiet for {int(silence / 60)} min, so reaching out scored highest")
        if action == "stay_silent":
            return ("nothing was pressing enough to interrupt; staying quiet kept the "
                    f"chosen score at {logits[action]:.2f}")
        if action == "rest":
            return (f"energy was {self.needs['energy']:.2f} (deficit {deficits[0]:.2f}), "
                    f"and rest scored {logits[action]:.2f}")
        if action == "study":
            return (f"stimulation was {self.needs['stimulation']:.2f} "
                    f"(deficit {deficits[1]:.2f}), so study scored {logits[action]:.2f}")
        if action == "consolidate":
            return (f"safety was {self.needs['safety']:.2f} (deficit {deficits[2]:.2f}); "
                    f"consolidating scored {logits[action]:.2f}")
        return f"{top_need} was the dominant deficit ({deficits[top_i]:.2f})"

    def _update_goal(self, deficits, now):
        if self.goal is not None:
            idx = NEEDS.index(self.goal["need"])
            age = now - float(self.goal.get("created", now))
            if age >= 60 and deficits[idx] < GOAL_SATISFIED:
                self.goal["status"] = "satisfied"
                self.goal["done"] = _finite(now)
                self._event("goal_done", text=self.goal["text"], need=self.goal["need"])
                self.goal_history.append(dict(self.goal))
                if len(self.goal_history) > 80:
                    self.goal_history = self.goal_history[-80:]
                self.goal = None
            elif age > GOAL_STALE_S:
                self.goal["status"] = "stale"
                self.goal["done"] = _finite(now)
                self._event("goal_dropped", text=self.goal["text"], need=self.goal["need"])
                self.goal_history.append(dict(self.goal))
                if len(self.goal_history) > 80:
                    self.goal_history = self.goal_history[-80:]
                self.goal = None
        if self.goal is None:
            idx = max(range(4), key=lambda i: deficits[i])
            if deficits[idx] >= GOAL_MIN_DEFICIT:
                need = NEEDS[idx]
                goal = {"need": need, "text": GOAL_FOR_NEED[need], "created": _finite(now),
                        "status": "active"}
                self.goal = goal
                self.goals_made += 1
                self.goal_history.append(dict(goal))
                if len(self.goal_history) > 80:
                    self.goal_history = self.goal_history[-80:]
                self._event("goal", text=goal["text"], need=need)

    def step(self, now=None, dt_min=0.5, can_study=True, can_consolidate=True,
             can_reach=False, forced=None):
        """One quiet tick of life: drift, choose, feel the choice, learn, save.

        ``forced`` is for explicit operator requests ("let it speak now") and
        still goes through the same bookkeeping and learning.
        """
        now = self.clock() if now is None else float(now)
        if self.last_tick and now > self.last_tick:
            span = min(5.0, (now - self.last_tick) / 60.0)
            self._decay(span)
        self.last_tick = now
        self.tick_count += 1
        deficits = self.deficit()
        f = self.features(now)
        options = ["rest", "stay_silent"]
        if can_study:
            options.append("study")
        if can_consolidate:
            options.append("consolidate")
        if can_reach:
            options.append("reach_out")
        if forced and forced in options:
            action = forced
            logits = self._logits(f)
            probs = {a: (1.0 if a == action else 0.0) for a in options}
        elif forced:
            action, probs, logits = forced, {forced: 1.0}, self._logits(f)
        else:
            action, probs, logits = self._choose(options, f)
        before_mean = _mean(deficits)
        pred = self.v[action]
        # The felt consequence of the action (the bridge does the real thing).
        self._shift(ACTION_FELT.get(action, {}), now)
        after_mean = _mean(self.deficit())
        reward = REWARD_GAIN * (before_mean - after_mean)
        # policy-gradient update with a per-action baseline
        adv = reward - self.v[action]
        self.v[action] += LR_VALUE * adv
        row = self.w[action]
        for i in range(len(row)):
            row[i] = max(-6.0, min(6.0, row[i] + LR_POLICY * adv * f[i]))
        # decay very lightly toward zero so early accidents do not entrench
        for a in AFFORDANCES:
            for i in range(len(self.w[a])):
                self.w[a][i] *= 0.99995
        self._update_goal(self.deficit(), now)
        self.decision_count += 1
        silence = 0.0 if not self.last_user else max(0.0, now - self.last_user)
        rec = {
            "id": self.decision_count,
            "kind": "choice",
            "t": _finite(now),
            "tick": self.tick_count,
            "action": action,
            "options": list(options),
            "probs": {a: round(probs.get(a, 0.0), 4) for a in options},
            "scores": {a: round(logits.get(a, 0.0), 4) for a in options},
            "predicted": round(pred, 4),
            "needs_before": {k: round(1.0 - v, 4) for k, v in zip(NEEDS, deficits)},
            "needs_after": {k: round(v, 4) for k, v in self.needs.items()},
            "reward": round(reward, 4),
            "features": [round(x, 5) for x in f],
            "reason": (("asked to " + action + "; " if forced else "")
                       + self._reason(action, f, probs, logits, deficits, silence)),
            "goal": self.goal["text"] if self.goal else None,
            "mood": self.mood(),
            "lesion": self.lesion,
            "actual": None,
        }
        self.decisions.append(rec)
        if len(self.decisions) > MAX_DECISIONS:
            self.decisions = self.decisions[-MAX_DECISIONS:]
        self.last_result = None
        self.mood_now = self.mood()
        self._event("choice", id=rec["id"], action=action, reward=rec["reward"],
                    predicted=rec["predicted"], reason=rec["reason"], goal=rec["goal"],
                    mood=rec["mood"])
        return rec

    def credit(self, action: str, reward: float, note: str = "", now=None):
        """An external outcome arrived after the fact. Credit the last choice."""
        now = self.clock() if now is None else float(now)
        reward = float(reward)
        # Credit the most recent still-open choice of this action. The external
        # outcome is a real teaching signal: it updates the baseline *and* the
        # policy weights along the features that were present when it chose.
        target = None
        for rec in reversed(self.decisions):
            if rec.get("kind") == "choice" and rec.get("action") == action and rec.get("actual") is None:
                target = rec
                break
        adv = reward - self.v[action]
        self.v[action] += LR_VALUE * adv
        if target is not None:
            f = target.get("features") or []
            if len(f) == len(FEATURE_NAMES):
                row = self.w[action]
                for i in range(len(row)):
                    row[i] = max(-6.0, min(6.0, row[i] + LR_POLICY * adv * float(f[i])))
            target["actual"] = {"reward": _finite(reward), "note": str(note)[:160]}
        self.last_result = {"t": _finite(now), "action": action, "reward": _finite(reward),
                            "note": str(note)[:160]}
        self._event("outcome", action=action, reward=_finite(reward), note=str(note)[:160])
        return self.last_result

    # ------------------------------------------------------------- speech gate
    def set_lesion(self, mode: str):
        from .lesion import MODES
        mode = str(mode or "none")
        if mode not in MODES:
            raise ValueError(f"unknown lesion mode: {mode}")
        self.lesion = mode
        self._event("lesion", mode=mode)
        return mode

    def add_outbox(self, text: str, now=None, decision_id=None, source: str = "seed-greet"):
        now = self.clock() if now is None else float(now)
        text = " ".join(str(text or "").split())[:1000]
        msg = {"id": len(self.outbox) + 1, "t": _finite(now), "text": text, "mood": self.mood(),
               "decision": decision_id, "source": source, "answered": False}
        self.outbox.append(msg)
        if len(self.outbox) > MAX_OUTBOX:
            self.outbox = self.outbox[-MAX_OUTBOX:]
        self.last_reach = now
        self.reach_count += 1
        self.pending_reach = {"t": now, "decision": decision_id}
        self._event("reach_out", id=msg["id"], chars=len(text), source=source)
        return msg

    # ---------------------------------------------------------------- views
    def status(self, decisions: int = 8, outbox: int = 4) -> dict:
        return _round_tree({
            "version": __version__,
            "seed_id": self.seed_id,
            "tick": self.tick_count,
            "enabled": self.enabled,
            "lesion": self.lesion,
            "mood": self.mood_now,
            "goal": self.goal,
            "goals_made": self.goals_made,
            "needs": {k: round(v, 3) for k, v in self.needs.items()},
            "mean_need": round(self.mean_need(), 3),
            "met_user": self.met_user,
            "reach_count": self.reach_count,
            "reach_answered": self.reach_answered,
            "study_sessions": self.study_sessions,
            "knowledge_words": self.knowledge_words,
            "topics": self.topics[-6:],
            "shared_turns": len(self.shared_pending),
            "shared_digests": sum(1 for e in self.shared if e.get("kind") == "digest"),
            "private_notes": len(self.private),
            "last_result": self.last_result,
            "decisions": self.decisions[-max(1, int(decisions)):],
            "outbox": self.outbox[-max(1, int(outbox)):],
            "policy": {a: [round(x, 3) for x in self.w[a]] for a in AFFORDANCES},
        })
