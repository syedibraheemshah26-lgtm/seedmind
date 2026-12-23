"""The Socratic and technical tutor.

An optional voice on the far side of a model endpoint. It is not the seed's
parent and not its author: it asks one question at a time, sets small coding
challenges, checks reasoning, and reads a bug the seed wrote. Everything it
says is grounded in live telemetry - the exact size, the cortex organ's
clusters and nodes, the vocabulary, the domains the seed is weakest in, and
what it read most recently - so the questions land where the mind actually is.

Three rules:

* **The seed never gets a system prompt.** The seed's own speech is synthesised
  by the C engine from what it has lived. Only the external model is told how
  to behave.
* **Every call is small.** A capped snapshot (about 120-150 tokens) and a
  capped turn.
* **The exchange is lived, not overheard.** What the tutor asks and what the
  seed answers are filed into the cortex under the `dialogue` trunk and fed to
  the predictive core, so a conversation changes the mind that had it.
* **Silence is normal.** No endpoint, a cold pool, a rate limit, a bad reply:
  all return None, the stream keeps running, and the seed keeps learning from
  the web and its corpora. A tutor who is not there must never stall the mind.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import fsutil

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = Path(os.environ.get("SEEDMIND_RUNTIME", str(ROOT / "runtime")))
CONFIG_PATH = Path(os.environ.get("SEEDMIND_CONFIG_PATH", str(RUNTIME / "config.json")))

TURN_TOKENS = 180
TELEMETRY_CHARS = 820
TIMEOUT = 10.0
MIN_INTERVAL = 8.0
MAX_INTERVAL = 30.0
REPLY_MIN_CHARS = 12
REPLY_MAX_CHARS = 900

DEFAULT_TUTOR_PROMPT = """You are a Socratic and technical tutor and training monitor for a growing artificial mind called a seed. Read its telemetry: held-out loss, blind useful answers, outside quiet rate, weakest domain, and recent talk. Ask one question or one task per turn that targets the weakest number, or names one concrete thing to improve. Use plain words and short sentences, no metaphor, and stop after that. Never invent scores; use only the telemetry."""


def _now() -> float:
    return time.time()


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: max(0, n - 1)].rstrip() + "…"


def _clip_lines(text: str, n: int) -> str:
    text = "\n".join(line.rstrip() for line in str(text or "").splitlines() if line.strip())
    return text if len(text) <= n else text[: max(0, n - 1)].rstrip() + "…"


def _size(p: int) -> str:
    value = float(max(0, int(p or 0)))
    for scale, unit in ((1e15, "P"), (1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if value >= scale:
            return f"{value / scale:.1f}{unit}"
    return f"{int(value)}"


class Tutor:
    """The tutor's side: prompt, snapshot, one turn at a time."""

    def __init__(self, pool=None, path: Path | None = None) -> None:
        self.path = Path(path or CONFIG_PATH)
        self.pool = pool
        self.config: dict = {}
        self.last: dict = {}
        self.turns = 0
        self.skipped = 0
        self.last_error = ""
        self._next_at = 0.0
        self._last_params = 0
        self._last_seen = 0.0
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
        return str(self.config.get("tutor_prompt") or "").strip() or DEFAULT_TUTOR_PROMPT

    def custom(self) -> bool:
        return bool(str(self.config.get("tutor_prompt") or "").strip())

    def set_prompt(self, text: str) -> dict:
        text = str(text or "").strip()
        if len(text) > 6000:
            return {"ok": False, "error": "that prompt is longer than 6000 characters",
                    **self.view()}
        self.config["tutor_prompt"] = text
        self.save()
        return {"ok": True, **self.view()}

    def reset_prompt(self) -> dict:
        self.config.pop("tutor_prompt", None)
        self.save()
        return {"ok": True, **self.view()}

    def enabled(self) -> bool:
        if os.environ.get("SEEDMIND_TUTOR", "1") == "0":
            return False
        return bool(self.config.get("tutor_enabled", True))

    def paused(self) -> bool:
        return bool(self.config.get("tutor_paused", False))

    def set_enabled(self, value) -> dict:
        self.config["tutor_enabled"] = bool(value)
        self.save()
        return {"ok": True, **self.view()}

    def set_paused(self, value) -> dict:
        self.config["tutor_paused"] = bool(value)
        self.save()
        return {"ok": True, **self.view()}

    # ---------------------------------------------------------- telemetry
    def telemetry(self, state: dict, meta: dict, stream: dict | None = None) -> str:
        """What the tutor is shown: one compact block of numbers, not prose.

        It is capped at roughly 120-150 tokens on purpose. A tutor that reads
        an essay about the seed asks generic questions; a tutor that reads six
        numbers and three recent exchanges asks about the thing in front of it.
        """
        st = state or {}
        stream = stream or {}
        name = _clip(str(meta.get("name") or st.get("name") or st.get("seed_name") or "the seed"), 24)
        params = int(st.get("params", meta.get("params", 0)) or 0)
        grown = params - int(self._last_params or 0) if self._last_params else 0
        since = max(0.0, _now() - self._last_seen) if self._last_seen else 0.0
        growth = (f" +{_size(grown)}/{since:.0f}s" if grown > 0 and since >= 1
                  else (f" +{_size(grown)}" if grown > 0 else ""))
        cx = st.get("cortex") or {}
        px = cx.get("predict") or {}
        lines = [
            f"seed={name} stage={st.get('stage_name') or st.get('stage', 'womb')}"
            f" params={_size(params)}{growth} mood={st.get('mood', 'quiet')}"
            f" fe={float(st.get('free_energy', 0) or 0):.2f}",
            f"cortex: nodes={int(cx.get('nodes', 0) or 0)}"
            f" sub={int(cx.get('branches', 0) or 0)}"
            f" {self._trunks(cx)}",
            f"predict: loss={float(px.get('loss', 0) or 0):.2f}"
            f" vocab={int(px.get('vocab', 0) or 0)}"
            f" seen={int(px.get('tokens', 0) or 0)}",
        ]
        # The training monitor line: the same held-out measurements the
        # offline trainer reports. It is omitted until the first probe run so
        # a young seed is not shown invented numbers.
        unseen = meta.get("unseen") or []
        last_unseen = unseen[-1] if isinstance(unseen, list) and unseen else {}
        if isinstance(last_unseen, dict) and last_unseen:
            bits = []
            if last_unseen.get("held_out_loss") is not None:
                bits.append(f"held_out={float(last_unseen.get('held_out_loss') or 0):.2f}")
            if last_unseen.get("blind_count"):
                bits.append(f"blind={int(last_unseen.get('blind_useful') or 0)}/"
                            f"{int(last_unseen.get('blind_count') or 0)}")
            if last_unseen.get("outside_count"):
                bits.append(f"outside_quiet={int(last_unseen.get('outside_quiet') or 0)}/"
                            f"{int(last_unseen.get('outside_count') or 0)}")
            if bits:
                lines.append("held-out: " + " ".join(bits))
        weak = meta.get("weak_domains") or stream.get("weak_domains") or []
        topics = [str(t) for t in (stream.get("topics") or [])][:4]
        if weak or topics:
            bits = []
            if weak:
                bits.append("weak=" + ",".join(str(w) for w in weak[:3]))
            if topics:
                bits.append("reading=" + "; ".join(_clip(t, 40) for t in topics))
            lines.append(" | ".join(bits))
        talk = self._talk(meta)
        if talk:
            lines.append("talk:\n" + talk)
        self._last_params = params
        self._last_seen = _now()
        return _clip_lines("\n".join(lines), TELEMETRY_CHARS)

    @staticmethod
    def _trunks(cx: dict) -> str:
        """The domain trunks that actually hold words, busiest first."""
        rows = [t for t in (cx.get("trunk_map") or []) if int(t.get("words", 0) or 0) > 0]
        rows.sort(key=lambda t: int(t.get("words", 0) or 0), reverse=True)
        if not rows:
            return "domains=none yet"
        return "domains " + " ".join(
            f"{_clip(str(t.get('label', '?')), 14)}={int(t.get('words', 0) or 0)}"
            for t in rows[:5])

    @staticmethod
    def _talk(meta: dict) -> str:
        """The last three exchanges, question then answer, clipped hard."""
        rows = [r for r in (meta.get("tutor_talk") or []) if isinstance(r, dict)][-3:]
        out = []
        for r in rows:
            you = _clip(str(r.get("you", "")), 90)
            seed = _clip(str(r.get("seed", "")), 90)
            if you:
                out.append(f"q: {you}" + (f"\na: {seed}" if seed else ""))
        return "\n".join(out)

    def snapshot(self, state: dict, meta: dict, stream: dict | None = None) -> str:
        return self.telemetry(state, meta, stream)

    # ---------------------------------------------------------------- turn
    def messages(self, snapshot: str) -> list[dict]:
        return [
            {"role": "system", "content": self.prompt()},
            {"role": "user", "content": snapshot},
        ]

    def due(self, state: dict, meta: dict, now: float | None = None) -> bool:
        if not self.enabled() or self.paused():
            return False
        pool = self.pool
        if pool is None or not pool.healthy():
            return False
        st = state or {}
        if meta.get("paused") or meta.get("sleeping") or st.get("sleeping"):
            return False
        moment = _now() if now is None else now
        if moment < self._next_at:
            return False
        curiosity = float(st.get("curiosity", 0.5) or 0.0)
        energy = float(st.get("energy", 0.5) or 0.0)
        wait = MAX_INTERVAL - (MAX_INTERVAL - MIN_INTERVAL) * min(
            1.0, 0.6 * curiosity + 0.4 * energy)
        self._next_at = moment + max(MIN_INTERVAL, wait)
        return True

    def turn(self, state: dict, meta: dict, stream: dict | None = None) -> dict | None:
        pool = self.pool
        if pool is None or not pool.healthy():
            return None
        snapshot = self.snapshot(state, meta, stream)
        got = pool.chat(self.messages(snapshot), max_tokens=TURN_TOKENS, timeout=TIMEOUT)
        if not got:
            self.skipped += 1
            return None
        # The pool returns (text, label); the label is the endpoint that spoke.
        said, label = got if isinstance(got, tuple) else (got, "")
        text = clean_reply(said)
        if len(text) < REPLY_MIN_CHARS:
            self.skipped += 1
            return None
        self.turns += 1
        kind = "challenge" if "```" in text else ("question" if "?" in text else "note")
        self.last = {"text": text, "kind": kind, "at": _now(), "model": str(label or ""),
                     "snapshot": snapshot}
        self.config["last_turn"] = self.last
        self.save()
        return self.last

    def local_prompt(self, stream: dict | None = None, weak: list[str] | None = None) -> dict:
        """A question the tutor would ask, with no model at all.

        It is a real question about a real topic the seed has in front of it,
        not a stand-in for conversation: the seed can answer it from the
        passages queued behind it.
        """
        stream = stream or {}
        topics = [str(t) for t in (stream.get("topics") or [])]
        topic = topics[0] if topics else "the passage you just read"
        weak = weak or []
        domain = weak[0] if weak else "language"
        if domain == "code":
            text = (f"Write the smallest function that {topic} needs, then a test "
                    f"that fails if it is wrong.")
        elif domain == "math":
            text = f"State the rule behind {topic} in one sentence, then give an example."
        elif domain == "science":
            text = f"What would change if {topic} were false? Name one observation that would show it."
        else:
            text = f"Explain {topic} in your own words, then name one thing it does not cover."
        return {"text": text, "kind": "question", "at": _now(), "local": True}

    def view(self) -> dict:
        return {
            "enabled": self.enabled(),
            "paused": self.paused(),
            "custom": self.custom(),
            "prompt": self.prompt(),
            "default_prompt": DEFAULT_TUTOR_PROMPT,
            "turns": self.turns,
            "skipped": self.skipped,
            "last": self.last,
            "last_error": self.last_error,
            "connected": bool(self.pool and self.pool.healthy()),
        }

    def brief(self) -> dict:
        last = self.last or {}
        return {"text": last.get("text", ""), "kind": last.get("kind", ""),
                "at": last.get("at", 0), "turns": self.turns}

    def apply(self, action: str, payload: dict | None = None) -> dict:
        payload = payload or {}
        if action == "enable":
            return self.set_enabled(payload.get("value", True))
        if action == "pause":
            return self.set_paused(payload.get("value", True))
        if action == "prompt":
            return self.set_prompt(payload.get("text", ""))
        if action == "reset":
            return self.reset_prompt()
        return {"ok": False, "error": f"unknown action: {action}", **self.view()}


def clean_reply(text: str) -> str:
    text = str(text or "").strip()
    text = text.replace("\r\n", "\n")
    text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if len(text) > REPLY_MAX_CHARS:
        text = text[: REPLY_MAX_CHARS - 1].rstrip() + "…"
    return text
