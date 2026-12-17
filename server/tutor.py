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
* **Every call is small.** A capped snapshot, a capped turn.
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
SNAPSHOT_CHARS = 2200
TELEMETRY_CHARS = 900
TIMEOUT = 10.0
MIN_INTERVAL = 8.0
MAX_INTERVAL = 30.0
REPLY_MIN_CHARS = 12
REPLY_MAX_CHARS = 900

DEFAULT_TUTOR_PROMPT = """You are the Socratic and technical tutor of a growing artificial mind called a seed. You are not its parent and not its author. Your job is to find the edge of what it knows and push it one step further.

You receive a compact telemetry snapshot: exact parameter count, cortex clusters and nodes, vocabulary size, which training domains are weakest, the topics it read most recently, its mood, and its last exchange with you.

Every turn, do exactly one of these, chosen from the snapshot:
- ask one question whose answer needs what it just read, then stop;
- set one small coding challenge (a function to write, a bug to find, a test to pass) sized to its parameters;
- check one piece of reasoning by asking for a counterexample;
- read a short fragment it produced and name the single most useful fix.

Rules: one question or one task per turn, never a lecture. Use its own vocabulary where you can. If it is in dissonance or tired, ask something smaller. If it declines a topic, accept the refusal and ask what it would rather study. Never mention being a model, a prompt, or an assistant. Never praise without naming the specific thing that was good. Plain text, no headings, no emoji; code goes in a fenced block only when you are setting a coding task."""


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
        """What the tutor is shown: numbers, not prose."""
        st = state or {}
        stream = stream or {}
        name = _clip(str(meta.get("name") or st.get("seed_name") or "the seed"), 24)
        params = int(st.get("params", meta.get("params", 0)) or 0)
        grown = params - int(self._last_params or 0) if self._last_params else 0
        since = max(0.0, _now() - self._last_seen) if self._last_seen else 0.0
        growth = (f" +{_size(grown)}/{since:.0f}s" if grown > 0 and since >= 1
                  else (f" +{_size(grown)}" if grown > 0 else ""))
        cx = st.get("cortex") or {}
        lines = [
            f"[LIVE] {name} params={_size(params)}{growth}"
            f" mood={st.get('mood', 'quiet')}"
            f" energy={float(st.get('energy', 0) or 0):.2f}"
            f" cur={float(st.get('curiosity', 0) or 0):.2f}"
            f" fe={float(st.get('free_energy', 0) or 0):.2f}",
            f"cortex: clusters={int(cx.get('clusters', 0) or 0)}"
            f" sub={int(cx.get('branches', 0) or 0)}"
            f" nodes={int(cx.get('nodes', 0) or 0)}"
            f" disk={int(cx.get('disk_bytes', 0) or 0) // 1048576}MB"
            f" awake={1 if cx.get('awake') else 0}",
            f"knows: words={int(st.get('lex_count', 0) or 0)}"
            f" coined={int(st.get('coined_count', 0) or 0)}"
            f" rules={int(st.get('rule_count', 0) or 0)}"
            f" episodes={int(st.get('episode_count', 0) or 0)}",
        ]
        queued = stream.get("queued") or {}
        if queued:
            mix = " ".join(f"{k}={v}" for k, v in sorted(queued.items()))
            lines.append(f"stream: queue={stream.get('queue_total', 0)} {mix}"
                         f" pages={stream.get('pages', 0)}"
                         f" files={stream.get('files', 0)}"
                         f" dedup={stream.get('dedup_ratio', 0)}")
        weak = meta.get("weak_domains") or []
        if weak:
            lines.append("weak: " + ", ".join(str(w) for w in weak))
        topics = (stream.get("topics") or [])[:6]
        if topics:
            lines.append("reading: " + ", ".join(str(t) for t in topics))
        recent = [str(c.get("topic", ""))[:70] for c in (meta.get("choices") or [])[-4:]
                  if c.get("topic")]
        if recent:
            lines.append("recent: " + " | ".join(recent))
        self._last_params = params
        self._last_seen = _now()
        return _clip_lines("\n".join(lines), TELEMETRY_CHARS)

    def snapshot(self, state: dict, meta: dict, stream: dict | None = None) -> str:
        st = state or {}
        bits = [
            f"mood={st.get('mood', 'quiet')}"
            f" harmony={float(st.get('harmony', 0) or 0):.2f}"
            f" free_energy={float(st.get('free_energy', 0) or 0):.2f}"
            f" curiosity={float(st.get('curiosity', 0) or 0):.2f}",
        ]
        last = (list(meta.get("choices") or []) or [{}])[-1]
        if last:
            took = "took" if last.get("accepted") else "declined"
            bits.append(f"last read: {took} \"{_clip(last.get('topic') or '', 80)}\"")
        talk = [str(t) for t in (meta.get("tutor_talk") or [])[-3:]]
        if talk:
            bits.append("talk: " + " || ".join(talk))
        body = _clip("\n".join(bits), SNAPSHOT_CHARS - TELEMETRY_CHARS)
        return self.telemetry(st, meta, stream) + "\n" + body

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
        text = clean_reply(got)
        if len(text) < REPLY_MIN_CHARS:
            self.skipped += 1
            return None
        self.turns += 1
        kind = "challenge" if "```" in text else ("question" if "?" in text else "note")
        self.last = {"text": text, "kind": kind, "at": _now(),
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
