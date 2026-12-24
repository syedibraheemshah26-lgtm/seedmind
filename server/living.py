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
TOKEN_SOURCES = ("digest", "web_raw", "local", "other")
MAX_MEMORIES = 256
MAX_MOMENTS = 120
MAX_INBOX = 48
MAX_TEXT = 2048
MAX_READ_TEXT = 8192
READ_BATCH = 16  # short digested lines pack many ideas into one read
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
    # Keep line breaks: the model learns greeting openings line by line, and a
    # reading may now hold several lines instead of one short sentence.
    lines = [" ".join(line.split()) for line in str(text or "").splitlines()]
    s = "\n".join(x for x in lines if x)
    if len(s) > limit:
        cut = s[:limit]
        pos = max(cut.rfind("\n"), cut.rfind(" "))
        if pos > 0:
            cut = cut[:pos]
        s = cut.rstrip(" ,;:-\n")
    return s


def split_cue(text):
    """Split an experience into what comes before and what happens next.

    No task and no answer key: the first part is the cue the mind sees, the
    rest is the world's continuation it tries to predict. When the text is a
    question followed by its answer (the digest lessons), the question is the
    cue, so the model predicts the answer instead of guessing where a line will
    break.
    """
    raw = str(text or "")
    mark = raw.find("? ")
    if 0 <= mark < len(raw) - 4:
        cue = raw[:mark + 1].strip()
        actual = raw[mark + 2:].strip()
        if len(cue.split()) >= 2 and len(actual.split()) >= 2:
            return cue, actual
    words = raw.split()
    if len(words) < 4:
        k = max(1, len(raw) // 2)
        return raw[:k].strip(), raw[k:].strip()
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


def _predict_raw(call, cue):
    """The engine's own greedy continuation, or the reason it failed."""
    try:
        raw = call(cmd="predict_raw", prompt=cue, max_tokens=8, temperature=0.0)
    except Exception as exc:
        return "", f"predict_raw failed: {type(exc).__name__}: {exc}"
    if not isinstance(raw, dict):
        return "", "predict_raw returned no object"
    if raw.get("ok") is False:
        return "", str(raw.get("error") or "predict_raw not ok")
    if "text" not in raw:
        return "", str(raw.get("error") or "predict_raw gave no text")
    return str(raw.get("text") or "").strip(), ""


def _eval_loss(call, text):
    """The model's own loss on text, or the reason it could not be measured.

    A failed or empty call never becomes a real zero surprise. Zero is only
    a surprise when the engine measured a positive, finite loss.
    """
    try:
        ev = call(cmd="predict_eval", text=text)
    except Exception as exc:
        return None, f"predict_eval failed: {type(exc).__name__}: {exc}"
    if not isinstance(ev, dict):
        return None, "predict_eval returned no object"
    if ev.get("ok") is False:
        return None, str(ev.get("error") or "predict_eval not ok")
    if ev.get("loss") is None:
        return None, str(ev.get("error") or "predict_eval gave no loss")
    try:
        loss = float(ev["loss"])
    except (TypeError, ValueError):
        return None, f"predict_eval gave bad loss {ev.get('loss')!r}"
    if not math.isfinite(loss) or loss <= 0.0:
        return None, f"predict_eval gave non-real loss {loss!r}"
    return loss, ""


class LivingLoop:
    """One persistent loop. There is one of these per seed."""

    def __init__(self, directory, seed: int = 1, clock=time.time,
                 max_read_text: int = MAX_READ_TEXT, read_batch: int = READ_BATCH):
        self.directory = Path(directory)
        self.max_read_text = max(256, min(65536, int(max_read_text)))
        self.read_batch = max(1, min(64, int(read_batch)))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.rng = random.Random(seed)
        self.tick_count = 0
        self.values = {a: {"n": 0, "value": VALUE_PRIOR} for a in ACTS}
        self.token_account = {k: 0 for k in TOKEN_SOURCES}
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
            "token_account": self.token_account,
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
        acct = data.get("token_account") or {}
        for k in TOKEN_SOURCES:
            try:
                self.token_account[k] = max(0, int(acct.get(k, 0) or 0))
            except (TypeError, ValueError, AttributeError):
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
    def offer(self, text: str, kind: str = "world", now=None, origin: str = ""):
        """An event arrives from the world. It waits in the inbox to be attended."""
        now = self.clock() if now is None else float(now)
        s = _clean(text)
        if len(s) < MIN_TEXT:
            return None
        if any(str(old.get("text", "")) == s for old in self.inbox[-8:]):
            return None
        item = {"t": _finite(now), "kind": str(kind or "world")[:24],
                "origin": str(origin or "")[:24], "text": s}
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

    def _remember(self, text, kind, now, surprise, after, error="", origin=""):
        mem = {"t": _finite(now), "text": text, "kind": kind,
               "origin": str(origin or "")[:24],
               "surprise": None if surprise is None else _finite(float(surprise)),
               "after": None if after is None else _finite(float(after)),
               "measured": surprise is not None and after is not None,
               "recalls": 0, "last_tick": 0}
        if error:
            mem["eval_error"] = error[:240]
        self.memories.append(mem)
        if len(self.memories) > MAX_MEMORIES:
            self.memories = self.memories[-MAX_MEMORIES:]

    def _pick_memory(self):
        """Pick a memory that still needs rehearsal, not a random repeat.

        A random pick kept meeting the same small set forever. The loop now
        looks at a sample and prefers the least rehearsed one, then the one
        left alone longest, then the one it last found hardest.
        """
        if not self.memories:
            return None
        pool = self.rng.sample(self.memories, min(16, len(self.memories)))

        def need(m):
            rec = int(m.get("recalls", 0) or 0)
            last = int(m.get("last_tick", 0) or 0)
            after = m.get("after")
            hard = float(after) if isinstance(after, (int, float)) else 0.0
            return (rec, last, -hard)

        return min(pool, key=need)

    # ---------------------------------------------------------------- actions
    @staticmethod
    def _token_source(origin, kind=""):
        """Which stream paid for the trained tokens: digest, web raw or local."""
        o = str(origin or "").lower()
        if o:
            return o if o in TOKEN_SOURCES else "other"
        k = str(kind or "").lower()
        if k in ("dialogue", "reason", "concept"):
            return "digest"
        if k in ("local", "web_raw"):
            return k
        return "other"

    def _study(self, call, text, now, kind, weight_fn, tokens_before=None, origin=""):
        """Predict, measure, learn, measure again. Failures stay visible."""
        cue, actual = split_cue(text)
        guess, guess_err = _predict_raw(call, cue)
        surprise, sur_err = _eval_loss(call, text)
        hit = bool(guess) and _first_word(guess) == _first_word(actual)
        weight = int(weight_fn(hit))
        res = {}
        train_err = ""
        # Digested lessons (question/answer, dialogue, concept) are filed as
        # dialogue practice, not as raw reading, so the mind learns answering
        # rather than only continuing whatever page it last saw.
        domain = "dialogue" if kind in ("dialogue", "reason", "concept") else "living"
        try:
            res = call(cmd="nurture", text=text, domain=domain, weight=weight, surface=1)
            if not isinstance(res, dict):
                res = {}
                train_err = "nurture returned no object"
            elif res.get("ok") is False:
                train_err = str(res.get("error") or "nurture not ok")
        except Exception as exc:
            res = {}
            train_err = f"nurture failed: {type(exc).__name__}: {exc}"
        tok_after = None
        try:
            cx = res.get("cortex") if isinstance(res, dict) else None
            px = cx.get("predict") if isinstance(cx, dict) else None
            if isinstance(px, dict) and px.get("tokens") is not None:
                tok_after = int(px["tokens"])
        except (TypeError, ValueError):
            tok_after = None
        trained = None
        if tok_after is not None and tokens_before is not None:
            trained = max(0, tok_after - int(tokens_before))
        after, after_err = _eval_loss(call, text)
        measured = surprise is not None and after is not None
        gain = (surprise - after) / max(surprise, 1e-3) if measured else None
        eval_error = "; ".join(e for e in (sur_err, after_err) if e)
        return {
            "surprise": None if surprise is None else _finite(surprise),
            "after": None if after is None else _finite(after),
            "gain": None if gain is None else _finite(gain),
            "measured": bool(measured),
            "hit": hit, "guess": guess[:120], "cue": cue[:240], "actual": actual[:240],
            "source_kind": kind, "origin": str(origin or ""),
            "token_source": self._token_source(origin, kind),
            "trained_tokens": trained,
            "memory": text[:160], "weight": weight,
            "eval_error": eval_error or None,
            "predict_error": guess_err or None,
            "train_error": train_err or None,
            "free_energy": res.get("free_energy"), "mood": res.get("mood"),
            "reward": _outcome(gain) if measured else None,
        }, surprise, after, eval_error

    def _do_read(self, call, item, now, extra=(), tokens_before=None):
        parts = [_clean(item.get("text", ""))]
        for other in extra:
            parts.append(_clean(other.get("text", "")))
        text = _clean("\n".join(p for p in parts if p), MAX_READ_TEXT)
        kind = str(item.get("kind", "world"))
        origin = str(item.get("origin") or "")
        practice = kind in ("dialogue", "reason", "concept")
        detail, surprise, after, eval_error = self._study(
            call, text, now, kind, lambda hit: 2 if practice else 1,
            tokens_before=tokens_before, origin=origin)
        detail["batch"] = len(parts)
        self._remember(text, kind, now, surprise, after, eval_error, origin=origin)
        return detail

    def _do_recall(self, call, now, tokens_before=None):
        mem = self._pick_memory()
        if mem is None:
            return {"measured": False, "eval_error": "no memory to recall"}
        text = _clean(mem.get("text", ""), self.max_read_text)
        origin = str(mem.get("origin") or "")
        detail, surprise, after, eval_error = self._study(
            call, text, now, str(mem.get("kind", "memory")), lambda hit: 1 if hit else 2,
            tokens_before=tokens_before, origin=origin)
        mem["surprise"] = detail["surprise"]
        mem["after"] = detail["after"]
        mem["measured"] = detail["measured"]
        mem["recalls"] = int(mem.get("recalls", 0) or 0) + 1
        mem["last_tick"] = self.tick_count
        if eval_error:
            mem["eval_error"] = eval_error[:240]
        else:
            mem.pop("eval_error", None)
        return detail

    def _do_speak(self, call, now):
        reply, source, quiet = "", "none", True
        res = {}
        speak_err = ""
        try:
            res = call(cmd="greet")
            if not isinstance(res, dict):
                res = {}
                speak_err = "greet returned no object"
            elif res.get("ok") is False:
                speak_err = str(res.get("error") or "greet not ok")
            reply = str(res.get("reply") or "").strip()
            source = str(res.get("source") or "none")
            quiet = not bool(reply)
        except Exception as exc:
            res = {}
            speak_err = f"greet failed: {type(exc).__name__}: {exc}"
        own_loss = None
        eval_err = ""
        if reply:
            # The engine judged the line in the learned start context. Use that
            # value; only an engine that does not report it falls back here.
            rl = res.get("own_loss")
            try:
                if rl is not None and math.isfinite(float(rl)) and float(rl) > 0.0:
                    own_loss = float(rl)
            except (TypeError, ValueError):
                own_loss = None
            if own_loss is None:
                own_loss, eval_err = _eval_loss(call, reply[:480])
        if speak_err:
            measured = False
            reward = None
        elif reply:
            measured = own_loss is not None
            reward = _outcome(1.0 / (1.0 + max(0.0, own_loss))) if measured else None
        else:
            measured = True
            reward = 0.0
        return {
            "reply": reply[:300], "source": source, "quiet": quiet,
            "own_loss": None if own_loss is None else _finite(own_loss),
            "measured": bool(measured),
            "speak_error": speak_err or None,
            "eval_error": eval_err or None,
            "thought": str(res.get("thought") or "")[:160],
            "free_energy": res.get("free_energy"), "mood": res.get("mood"),
            "reward": reward,
        }

    def _do_rest(self, call, now, fe_before, fe_known=True):
        res = {}
        rest_err = "" if fe_known else "status failed: no free energy to compare"
        if not rest_err:
            try:
                res = call(cmd="contemplate")
                if not isinstance(res, dict):
                    res = {}
                    rest_err = "contemplate returned no object"
                elif res.get("ok") is False:
                    rest_err = str(res.get("error") or "contemplate not ok")
            except Exception as exc:
                res = {}
                rest_err = f"contemplate failed: {type(exc).__name__}: {exc}"
        if rest_err:
            return {
                "thought": str(res.get("thought") or "")[:200],
                "free_energy": None, "mood": res.get("mood"),
                "measured": False, "rest_error": rest_err, "reward": None,
            }
        fe_after = res.get("free_energy", fe_before)
        try:
            fe_after = float(fe_after)
        except (TypeError, ValueError):
            fe_after = float("nan")
        if not math.isfinite(fe_after):
            return {
                "thought": str(res.get("thought") or "")[:200],
                "free_energy": None, "mood": res.get("mood"),
                "measured": False,
                "rest_error": "contemplate gave bad free energy", "reward": None,
            }
        gain = (float(fe_before) - fe_after) / max(float(fe_before), 0.05)
        return {
            "thought": str(res.get("thought") or "")[:200],
            "free_energy": _finite(fe_after), "mood": res.get("mood"),
            "measured": True, "reward": _clip(gain),
        }

    # ------------------------------------------------------------------ tick
    def tick(self, call, now=None, status=None, force=None):
        """One beat of the loop. ``call(**kw)`` is the live engine (or a fake)."""
        now = self.clock() if now is None else float(now)
        self.tick_count += 1
        status_error = ""
        if status is None:
            try:
                status = call(cmd="status") or {}
            except Exception as exc:
                status = {}
                status_error = f"status failed: {type(exc).__name__}: {exc}"
        fe_before = float(status.get("free_energy", 0.5) or 0.5)
        mood_before = str(status.get("mood", "") or "")
        tokens_before = None
        try:
            cx = status.get("cortex") if isinstance(status, dict) else None
            px = cx.get("predict") if isinstance(cx, dict) else None
            if isinstance(px, dict) and px.get("tokens") is not None:
                tokens_before = int(px["tokens"])
        except (TypeError, ValueError):
            tokens_before = None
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
            extra = []
            total = len(str(item.get("text", "")))
            origin = str(item.get("origin") or "")
            while self.inbox and len(extra) + 1 < self.read_batch:
                nxt = self.inbox[0]
                if str(nxt.get("origin") or "") != origin:
                    break
                n = len(str(nxt.get("text", "")))
                if total + 1 + n > self.max_read_text:
                    break
                extra.append(self.inbox.pop(0))
                total += 1 + n
            detail = self._do_read(call, item, now, extra, tokens_before=tokens_before)
        elif action == "recall":
            detail = self._do_recall(call, now, tokens_before=tokens_before)
        elif action == "speak":
            detail = self._do_speak(call, now)
        else:
            detail = self._do_rest(call, now, fe_before, fe_known=not status_error)
        reward = detail.pop("reward", None)
        if reward is not None:
            self._reward(action, reward)
        trained = detail.get("trained_tokens")
        if trained is not None:
            bucket = str(detail.get("token_source") or "other")
            if bucket not in self.token_account:
                bucket = "other"
            self.token_account[bucket] = int(self.token_account.get(bucket, 0)) + max(0, int(trained))
        fe_after = detail.get("free_energy", fe_before)
        if fe_after is None:
            fe_after = fe_before
        try:
            fe_after = float(fe_after)
        except (TypeError, ValueError):
            fe_after = fe_before
        if not math.isfinite(fe_after):
            fe_after = fe_before
        moment = {
            "id": self.tick_count,
            "t": _finite(now),
            "act": action,
            "value": None if reward is None else _finite(float(reward)),
            "fe_before": _finite(fe_before),
            "fe_after": _finite(fe_after),
            "mood_before": mood_before,
            "mood_after": str(detail.get("mood") or mood_before or ""),
            "inbox": len(self.inbox),
            "memories": len(self.memories),
        }
        if "measured" not in detail:
            detail["measured"] = reward is not None
        if status_error:
            detail["status_error"] = status_error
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
            "token_account": dict(self.token_account),
            "last": self.last,
            "moments": self.moments[-max(0, int(moments)):],
        }
        return out
