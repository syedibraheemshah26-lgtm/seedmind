"""The always-on loop: attend, predict, act, see the result, remember, learn.

This is not a task trainer. It is the small base of a living mind:

* a stream of events arrives in its inbox (what it read, what was said);
* on each beat it chooses one act from what is available: ``read`` (attend to
  one experience), ``recall`` (test itself on one of its own memories),
  ``speak`` (try its own voice with no prompt), or ``rest`` (one quiet thought);
* before it learns, it predicts: a raw continuation from the model and its own
  loss on the event.  Then it acts, sees what happened, and measures surprise
  and how much its own error fell;
* each act's value is the outcome it really got (relative drop in its own
  error, free-energy drop, or how much it believes what it said).  The loop
  learns those values from experience and picks the next act from them, with
  a little exploration.  Nothing here hard-codes a mood, a goal or a reply;
* every beat becomes a moment in a persistent stream, and every read/recall
  becomes a memory it can meet again.

The engine is reached only through ``call(**kw)`` so the loop runs in the live
server or alone in a test.  State is finite JSON in ``living.json`` and every
moment is appended to ``living.jsonl``.  A reloaded loop continues with the
same RNG, the same values, inbox, memories and stream.
"""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

__version__ = "0.1.0"

ACTS = ("read", "recall", "speak", "rest")
MAX_MEMORIES = 160
MAX_MOMENTS = 120
MAX_INBOX = 48
MAX_TEXT = 480
VALUE_PRIOR = 0.15
TAU = 0.08
EXPLORE = 0.12
MIN_TEXT = 12


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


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


def _clean(text, limit=MAX_TEXT):
    s = " ".join(str(text or "").split())
    if len(s) > limit:
        cut = s[:limit]
        if " " in cut:
            cut = cut[:cut.rfind(" ")]
        s = cut.rstrip(" ,;:-")
    return s


def split_cue(text):
    """Split an experience into what comes before and what happens next.

    No task and no answer key: the first part is the cue the mind sees, the
    rest is the world's continuation it tries to predict.
    """
    words = str(text or "").split()
    if len(words) < 4:
        k = max(1, len(text) // 2)
        return text[:k].strip(), text[k:].strip()
    cut = max(1, min(len(words) - 1, int(round(len(words) * 0.65))))
    return " ".join(words[:cut]), " ".join(words[cut:])


def _first_word(s):
    words = str(s or "").split()
    if not words:
        return ""
    return words[0].strip(".,!?;:\"'()[]").lower()


def _outcome(value):
    if not math.isfinite(float(value)):
        return 0.0
    return _clip(float(value))


class LivingLoop:
    """One persistent loop. There is one of these per seed."""

    def __init__(self, directory, seed: int = 1, clock=time.time):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.rng = random.Random(seed)
        self.tick_count = 0
        self.values = {a: {"n": 0, "value": VALUE_PRIOR} for a in ACTS}
        self.inbox = []
        self.memories = []
        self.moments = []
        self.last = None
        self._load()

    # ------------------------------------------------------------ persistence
    @property
    def path(self) -> Path:
        return self.directory / "living.json"

    @property
    def journal_path(self) -> Path:
        return self.directory / "living.jsonl"

    def _event(self, event: str, **fields):
        rec = {"t": _finite(self.clock()), "tick": self.tick_count, "kind": event}
        rec.update(_round_tree(fields))
        try:
            with open(self.journal_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def to_dict(self) -> dict:
        return _round_tree({
            "version": __version__,
            "rng": _rng_to_json(self.rng.getstate()),
            "tick_count": self.tick_count,
            "values": self.values,
            "inbox": self.inbox,
            "memories": self.memories,
            "moments": self.moments[-MAX_MOMENTS:],
            "last": self.last,
        })

    def save(self):
        data = json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)
        fd, tmp = tempfile.mkstemp(prefix="living-", suffix=".json", dir=str(self.directory))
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
        try:
            self.tick_count = int(data.get("tick_count", 0) or 0)
        except (TypeError, ValueError):
            pass
        vals = data.get("values") or {}
        for a in ACTS:
            row = vals.get(a)
            if isinstance(row, dict):
                try:
                    self.values[a] = {"n": max(0, int(row.get("n", 0) or 0)),
                                      "value": _clip(float(row.get("value", VALUE_PRIOR)))}
                except (TypeError, ValueError):
                    pass
        self.inbox = [x for x in (data.get("inbox") or []) if isinstance(x, dict) and x.get("text")]
        self.memories = [x for x in (data.get("memories") or [])
                         if isinstance(x, dict) and x.get("text")]
        self.moments = [x for x in (data.get("moments") or []) if isinstance(x, dict)]
        last = data.get("last")
        self.last = last if isinstance(last, dict) else None
        raw_rng = data.get("rng")
        if isinstance(raw_rng, list):
            try:
                version, internal, gauss = raw_rng
                self.rng.setstate((int(version), tuple(int(x) for x in internal),
                                   None if gauss is None else float(gauss)))
            except (TypeError, ValueError):
                pass

    # ---------------------------------------------------------------- senses
    def offer(self, text: str, kind: str = "world", now=None):
        """An event arrives from the world. It waits in the inbox to be attended."""
        now = self.clock() if now is None else float(now)
        s = _clean(text)
        if len(s) < MIN_TEXT:
            return None
        if any(str(old.get("text", "")) == s for old in self.inbox[-8:]):
            return None
        item = {"t": _finite(now), "kind": str(kind or "world")[:24], "text": s}
        self.inbox.append(item)
        if len(self.inbox) > MAX_INBOX:
            self.inbox = self.inbox[-MAX_INBOX:]
        return item

    def _pick(self, options):
        options = list(options)
        if len(options) == 1:
            return options[0]
        vals = {a: max(0.0, float(self.values[a]["value"])) for a in options}
        top = max(vals.values())
        ex = {a: math.exp((vals[a] - top) / TAU) for a in options}
        total = sum(ex.values()) or 1.0
        if self.rng.random() < EXPLORE:
            return self.rng.choice(options)
        r = self.rng.random() * total
        acc = 0.0
        for a in options:
            acc += ex[a]
            if r <= acc:
                return a
        return options[-1]

    def _reward(self, action, outcome):
        old = self.values[action]
        n = int(old.get("n", 0)) + 1
        v = _outcome(outcome)
        val = v if n == 1 else float(old.get("value", 0.0)) + (v - float(old.get("value", 0.0))) / n
        self.values[action] = {"n": n, "value": _clip(val)}

    def _remember(self, text, kind, now, surprise, after):
        mem = {"t": _finite(now), "text": text, "kind": kind,
               "surprise": _finite(float(surprise)), "after": _finite(float(after))}
        self.memories.append(mem)
        if len(self.memories) > MAX_MEMORIES:
            self.memories = self.memories[-MAX_MEMORIES:]

    # ---------------------------------------------------------------- actions
    def _do_read(self, call, item, now):
        text = _clean(item.get("text", ""))
        cue, actual = split_cue(text)
        guess = ""
        try:
            raw = call(cmd="predict_raw", prompt=cue, max_tokens=8, temperature=0.0)
            guess = str(raw.get("text") or "").strip()
        except Exception:
            guess = ""
        try:
            surprise = float(call(cmd="predict_eval", text=text).get("loss") or 0.0)
        except Exception:
            surprise = 0.0
        res = {}
        try:
            res = call(cmd="nurture", text=text, domain="living", weight=1, surface=1)
        except Exception:
            res = {}
        try:
            after = float(call(cmd="predict_eval", text=text).get("loss") or surprise)
        except Exception:
            after = surprise
        gain = (surprise - after) / max(surprise, 1e-3)
        hit = bool(guess) and _first_word(guess) == _first_word(actual)
        self._remember(text, item.get("kind", "world"), now, surprise, after)
        return {
            "surprise": _finite(surprise), "after": _finite(after), "gain": _finite(gain),
            "hit": hit, "guess": guess[:120], "cue": cue[:240], "actual": actual[:240],
            "source_kind": str(item.get("kind", "world")),
            "memory": text[:160],
            "free_energy": res.get("free_energy"), "mood": res.get("mood"),
            "reward": _clip(gain),
        }

    def _do_recall(self, call, now):
        mem = self.rng.choice(self.memories)
        text = _clean(mem.get("text", ""))
        cue, actual = split_cue(text)
        guess = ""
        try:
            raw = call(cmd="predict_raw", prompt=cue, max_tokens=8, temperature=0.0)
            guess = str(raw.get("text") or "").strip()
        except Exception:
            guess = ""
        try:
            surprise = float(call(cmd="predict_eval", text=text).get("loss") or 0.0)
        except Exception:
            surprise = 0.0
        hit = bool(guess) and _first_word(guess) == _first_word(actual)
        weight = 1 if hit else 2
        res = {}
        try:
            res = call(cmd="nurture", text=text, domain="living", weight=weight, surface=1)
        except Exception:
            res = {}
        try:
            after = float(call(cmd="predict_eval", text=text).get("loss") or surprise)
        except Exception:
            after = surprise
        gain = (surprise - after) / max(surprise, 1e-3)
        mem["surprise"] = _finite(surprise)
        mem["after"] = _finite(after)
        return {
            "surprise": _finite(surprise), "after": _finite(after), "gain": _finite(gain),
            "hit": hit, "guess": guess[:120], "cue": cue[:240], "actual": actual[:240],
            "source_kind": str(mem.get("kind", "memory")),
            "memory": text[:160], "weight": weight,
            "free_energy": res.get("free_energy"), "mood": res.get("mood"),
            "reward": _clip(gain),
        }

    def _do_speak(self, call, now):
        reply, source, quiet = "", "none", True
        res = {}
        try:
            res = call(cmd="greet")
            reply = str(res.get("reply") or "").strip()
            source = str(res.get("source") or "none")
            quiet = not bool(reply)
        except Exception:
            res = {}
        own_loss = 0.0
        if reply:
            try:
                own_loss = float(call(cmd="predict_eval", text=reply[:480]).get("loss") or 0.0)
            except Exception:
                own_loss = 0.0
        reward = 1.0 / (1.0 + max(0.0, own_loss)) if reply else 0.0
        return {
            "reply": reply[:300], "source": source, "quiet": quiet,
            "own_loss": _finite(own_loss),
            "thought": str(res.get("thought") or "")[:160],
            "free_energy": res.get("free_energy"), "mood": res.get("mood"),
            "reward": _outcome(reward),
        }

    def _do_rest(self, call, now, fe_before):
        res = {}
        try:
            res = call(cmd="contemplate")
        except Exception:
            res = {}
        fe_after = res.get("free_energy", fe_before)
        try:
            fe_after = float(fe_after)
        except (TypeError, ValueError):
            fe_after = float(fe_before)
        gain = (float(fe_before) - fe_after) / max(float(fe_before), 0.05)
        return {
            "thought": str(res.get("thought") or "")[:200],
            "free_energy": _finite(fe_after), "mood": res.get("mood"),
            "reward": _clip(gain),
        }

    # ------------------------------------------------------------------ tick
    def tick(self, call, now=None, status=None, force=None):
        """One beat of the loop. ``call(**kw)`` is the live engine (or a fake)."""
        now = self.clock() if now is None else float(now)
        self.tick_count += 1
        if status is None:
            try:
                status = call(cmd="status") or {}
            except Exception:
                status = {}
        fe_before = float(status.get("free_energy", 0.5) or 0.5)
        mood_before = str(status.get("mood", "") or "")
        options = [a for a in ACTS
                   if (a != "read" or self.inbox) and (a != "recall" or self.memories)]
        if force is not None:
            if force not in options:
                raise ValueError(f"act {force!r} is not available: {options}")
            action = force
        else:
            action = self._pick(options)
        if action == "read":
            item = self.inbox.pop(0)
            detail = self._do_read(call, item, now)
        elif action == "recall":
            detail = self._do_recall(call, now)
        elif action == "speak":
            detail = self._do_speak(call, now)
        else:
            detail = self._do_rest(call, now, fe_before)
        reward = detail.pop("reward", 0.0)
        self._reward(action, reward)
        fe_after = detail.get("free_energy", fe_before)
        try:
            fe_after = float(fe_after)
        except (TypeError, ValueError):
            fe_after = fe_before
        moment = {
            "id": self.tick_count,
            "t": _finite(now),
            "act": action,
            "value": _finite(float(reward)),
            "fe_before": _finite(fe_before),
            "fe_after": _finite(fe_after),
            "mood_before": mood_before,
            "mood_after": str(detail.get("mood") or mood_before or ""),
            "inbox": len(self.inbox),
            "memories": len(self.memories),
        }
        moment.update(detail)
        self.moments.append(moment)
        if len(self.moments) > MAX_MOMENTS:
            self.moments = self.moments[-MAX_MOMENTS:]
        self.last = moment
        self._event("moment", **moment)
        self.save()
        return moment

    # ------------------------------------------------------------------ view
    def status(self, moments: int = 12) -> dict:
        out = {
            "version": __version__,
            "tick": self.tick_count,
            "inbox": len(self.inbox),
            "memories": len(self.memories),
            "values": {a: {"n": int(self.values[a].get("n", 0)),
                           "value": _finite(float(self.values[a].get("value", 0.0)))}
                       for a in ACTS},
            "last": self.last,
            "moments": self.moments[-max(0, int(moments)):],
        }
        return out
