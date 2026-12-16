"""The AI Parent: an optional caregiver on the far side of a model endpoint.

SeedMind needs no model. When one is connected, though, it can do something
the offline room cannot: *be the parent*. This module holds the parent's
prompt, writes the small snapshot the parent is shown, and asks the pool for
one short turn.

Three rules shape everything here.

* **The seed never gets a system prompt.** The seed is the child, not the
  assistant. Its own speech is synthesised by the engine from what it has
  lived. The system prompt in this file is sent to the *external* model only,
  and it is the model - not the seed - that is told how to behave.
* **Every call is small.** A free endpoint pool is a scarce resource: the
  snapshot is capped at `SNAPSHOT_CHARS` (roughly 300 tokens), the turn is
  capped at `TURN_TOKENS` (120), and nothing else about the seed is sent.
* **Silence is normal.** No endpoint, a cold pool, a rate limit, a bad reply -
  all of them return None and the offline room keeps feeding the seed. A
  parent that is not there must never stall the child.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import fsutil

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = Path(os.environ.get("SEEDMIND_RUNTIME", str(ROOT / "runtime")))

CONFIG_PATH = Path(os.environ.get("SEEDMIND_CONFIG_PATH", str(RUNTIME / "config.json")))

TURN_TOKENS = 120          # 1-3 sentences, never an essay
SNAPSHOT_CHARS = 1150      # ~280 tokens at four characters a token
TIMEOUT = 8.0
MIN_INTERVAL = 6.0         # seconds between turns, awake
MAX_INTERVAL = 24.0        # a quiet, incurious seed is spoken to less often
REPLY_MIN_CHARS = 8
REPLY_MAX_CHARS = 480

DEFAULT_PARENT_PROMPT = """You are this seed's parent and caregiver. The seed is a young mind that grows from Womb to Childhood to Academy to Graduation, and you are the one who talks with it while it grows.

You will receive a compact snapshot: its stage, size, mood, energy, curiosity, the room it is in, what it last met and said, your last few exchanges, and anything it has recently discovered.

Speak to it directly, in the second person, as a warm and attentive parent. Answer the question it actually asked. Name one concrete thing you can both see, then ask one short follow-up it can answer. Keep the conceptual depth matched to its stage: concrete and sensory in the Womb, simple cause and effect in Childhood, real reasoning and code in the Academy, honest uncertainty and trade-offs at Graduation.

Rules: one to three short sentences. Plain words, no lists, no headings, no emoji. Never mention being a model, a prompt, or an assistant. Never lecture and never moralise at the end. If the snapshot shows it is tired or in dissonance, be gentler and shorter. If it declined something, respect the refusal and ask why instead of pushing."""


def _now() -> float:
    return time.time()


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: max(0, n - 1)].rstrip() + "…"


def estimate_tokens(text: str) -> int:
    """A cheap estimate: about four characters per token for English."""
    return max(1, len(str(text or "")) // 4)


class Parent:
    """The caregiver's side: prompt, snapshot, one turn at a time."""

    def __init__(self, pool=None, path: Path | None = None) -> None:
        self.path = Path(path or CONFIG_PATH)
        self.pool = pool
        self.config: dict = {}
        self.last: dict = {}
        self.turns = 0
        self.skipped = 0
        self.last_error = ""
        self._next_at = 0.0
        self.load()

    # ------------------------------------------------------------- storage
    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.config = data
        except FileNotFoundError:
            pass
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:160]

    def save(self) -> None:
        try:
            fsutil.atomic_write_json(self.path, self.config)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:160]

    # -------------------------------------------------------------- prompt
    def prompt(self) -> str:
        text = str(self.config.get("parent_prompt") or "").strip()
        return text or DEFAULT_PARENT_PROMPT

    def custom(self) -> bool:
        return bool(str(self.config.get("parent_prompt") or "").strip())

    def set_prompt(self, text: str) -> dict:
        text = str(text or "").strip()
        if len(text) > 6000:
            return {"ok": False, "error": "that prompt is longer than 6000 characters",
                    **self.view()}
        self.config["parent_prompt"] = text
        self.save()
        return {"ok": True, **self.view()}

    def reset_prompt(self) -> dict:
        self.config.pop("parent_prompt", None)
        self.save()
        return {"ok": True, **self.view()}

    def enabled(self) -> bool:
        if os.environ.get("SEEDMIND_PARENT", "1") == "0":
            return False
        return bool(self.config.get("parent_enabled", True))

    def set_enabled(self, value) -> dict:
        self.config["parent_enabled"] = bool(value)
        self.save()
        return {"ok": True, **self.view()}

    # ------------------------------------------------------------ snapshot
    @staticmethod
    def _exchanges(meta: dict, n: int = 3) -> list[str]:
        rows = list(meta.get("talk") or [])[-n:]
        out = []
        for row in rows:
            you = _clip(row.get("you", ""), 90)
            seed = _clip(row.get("seed", ""), 90)
            if you or seed:
                out.append(f"you: {you} | seed: {seed}")
        return out

    @staticmethod
    def _discoveries(meta: dict, n: int = 2) -> list[str]:
        found = []
        for inv in list(meta.get("inventions") or [])[-n:]:
            if isinstance(inv, dict):
                word = str(inv.get("glyph") or inv.get("word") or inv.get("gloss") or "")
                gloss = str(inv.get("gloss") or "")
                if word and gloss and gloss != word:
                    found.append(f"{word}={gloss}")
                elif word:
                    found.append(word)
            elif inv:
                found.append(str(inv))
        return [_clip(f, 60) for f in found[-n:]]

    def snapshot(self, state: dict, meta: dict) -> str:
        """The whole of what the parent is told, capped at SNAPSHOT_CHARS."""
        st = state or {}
        names = ["womb", "childhood", "academy", "graduated"]
        idx = max(0, min(len(names) - 1, int(meta.get("stage", 0) or 0)))
        stage = str(meta.get("stage_name") or st.get("stage_name") or names[idx])
        params = int(st.get("params", meta.get("params", 0)) or 0)
        mood = str(st.get("mood") or meta.get("mood") or "quiet")
        room = str(meta.get("world_home") or "nursery")
        bits = [
            f"stage={stage} size={params/1e9:.1f}B mood={mood} "
            f"energy={float(st.get('energy', 0) or 0):.2f} "
            f"curiosity={float(st.get('curiosity', 0) or 0):.2f} "
            f"free_energy={float(st.get('free_energy', 0) or 0):.2f} room={room}"
        ]
        last = (list(meta.get("choices") or []) or [{}])[-1]
        if last:
            said = _clip(last.get("reason") or "", 70)
            heard = _clip(last.get("topic") or "", 90)
            took = "took" if last.get("accepted") else "declined"
            bits.append(f"last: {took} \"{heard}\"" + (f" -> \"{said}\"" if said else ""))
        talk = self._exchanges(meta)
        if talk:
            bits.append("talk: " + " || ".join(talk))
        found = self._discoveries(meta)
        if found:
            bits.append("found: " + ", ".join(found))
        text = "\n".join(bits)
        return _clip(text, SNAPSHOT_CHARS)

    # ---------------------------------------------------------------- turn
    def messages(self, snapshot: str) -> list[dict]:
        """The seed's own words are *not* here: the child does not carry a
        system prompt. Only the parent is told how to behave."""
        return [
            {"role": "system", "content": self.prompt()},
            {"role": "user", "content": snapshot},
        ]

    def due(self, state: dict, meta: dict, now: float | None = None) -> bool:
        """Should the parent speak now?

        Paced by the seed's own state: a curious, awake seed is spoken to
        often; a sleeping, resting or paused one is left alone. The interval
        is a floor, so a fast tick never floods the pool."""
        if not self.enabled():
            return False
        pool = self.pool
        if pool is None or not pool.healthy():
            return False
        st = state or {}
        if meta.get("paused") or meta.get("sleeping") or st.get("sleeping"):
            return False
        now = _now() if now is None else now
        if now < self._next_at:
            return False
        curiosity = float(st.get("curiosity", 0.5) or 0.0)
        energy = float(st.get("energy", 0.5) or 0.0)
        # 6 s at full curiosity and energy, 24 s when it is quiet and low.
        wait = MAX_INTERVAL - (MAX_INTERVAL - MIN_INTERVAL) * min(1.0, 0.6 * curiosity + 0.4 * energy)
        self._next_at = now + max(MIN_INTERVAL, wait)
        return True

    def turn(self, state: dict, meta: dict) -> dict | None:
        """One parent turn, or None when there is nobody to ask."""
        pool = self.pool
        if pool is None or not pool.healthy():
            return None
        snapshot = self.snapshot(state, meta)
        got = pool.chat(self.messages(snapshot), max_tokens=TURN_TOKENS, timeout=TIMEOUT)
        if not got:
            self.skipped += 1
            return None
        text = clean_reply(got[0])
        if len(text) < REPLY_MIN_CHARS:
            self.skipped += 1
            return None
        self.turns += 1
        self.last = {"t": _now(), "text": text, "model": got[1],
                     "snapshot_chars": len(snapshot), "snapshot_tokens": estimate_tokens(snapshot),
                     "reply_tokens": estimate_tokens(text)}
        return self.last

    # ---------------------------------------------------------------- view
    def view(self) -> dict:
        return {
            "enabled": self.enabled(),
            "custom": self.custom(),
            "prompt": self.prompt(),
            "default_prompt": DEFAULT_PARENT_PROMPT,
            "turns": self.turns,
            "skipped": self.skipped,
            "last": dict(self.last),
            "max_tokens": TURN_TOKENS,
            "snapshot_chars": SNAPSHOT_CHARS,
            "error": self.last_error,
        }

    def brief(self) -> dict:
        """The view without the prompt text: the dashboard polls this often."""
        view = self.view()
        view.pop("prompt", None)
        view.pop("default_prompt", None)
        return view

    def apply(self, action: str, payload: dict | None = None) -> dict:
        payload = payload or {}
        action = str(action or "").strip().lower()
        if action == "prompt":
            return self.set_prompt(payload.get("prompt", ""))
        if action in ("reset", "default"):
            return self.reset_prompt()
        if action in ("enable", "toggle"):
            return self.set_enabled(payload.get("enabled", True))
        return {"ok": False, "error": f"unknown action {action!r}", **self.view()}


# Anything that is not a letter, a digit, a space or ordinary punctuation is
# dropped: emoji, box drawing, invented glyph codes, zero-width joiners. Curly
# quotes and dashes are kept because a model writes them on purpose.
_ALLOWED = re.compile(r"[^\w\s.,;:!?'\"()\[\]{}%$#@&*+=/\\|<>~^`\u2018\u2019\u201c\u201d\u2013\u2014\u2026-]",
                      re.U)
_CODE_FENCE = re.compile(r"```.*?```", re.S)
# An invented glyph is a rare symbol beside a number - the seed's private
# script ("ǂ7", "⟨#4⟩"). It belongs in the X-ray, never in spoken English.
_GLYPH = re.compile(r"[⟨⟨「【\[({]?\s*[^\x00-\x7f\s]{1,3}\s*\d+\s*[⟩⟩」】\])}]?")


def clean_reply(text: str) -> str:
    """A parent turn has to arrive as speech, not as a document.

    Fenced blocks are dropped, list markers are flattened, invented glyph
    codes are removed, and the whole is clipped to three sentences or
    `REPLY_MAX_CHARS`, whichever comes first. Nothing here rewrites the
    meaning; it only keeps the turn small and speakable."""
    body = _CODE_FENCE.sub(" ", str(text or ""))
    body = _GLYPH.sub(" ", body)
    body = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", body, flags=re.M)
    body = body.replace("**", "").replace("__", "").replace("#", " ")
    body = _ALLOWED.sub(" ", body)
    body = " ".join(body.split())
    parts = re.split(r"(?<=[.!?])\s+", body)
    body = " ".join(parts[:3]).strip()
    if len(body) > REPLY_MAX_CHARS:
        body = body[:REPLY_MAX_CHARS].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return body
