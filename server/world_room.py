"""The Living World: regions that open as the seed matures.

The nursery is one warm room. Beyond it are a backyard, a workshop, a library,
an open world of history and frontier science, and finally an unbounded world
where nothing external screens what the seed meets. Each region has its own
depth band, its own kinds of experience, and its own door: it opens when the
seed has grown enough to carry it.

Two background streams keep the world alive without ever blocking the
dashboard:

* a passage harvester that tops up the region the seed is ready for, from the
  allowlisted educational sources in `organs.WEB`, or from the local weaver
  when the network is away;
* a prosody stream that listens to short public-domain speech clips and feeds
  their shape - pitch contour, cadence, breath pauses, emphasis - into the
  seed's *general* audio model. The companion's bond voiceprint is never
  touched, and the temporary audio is deleted as soon as it is measured.

Everything is stdlib. Nothing here decides what the seed believes; it only
decides what is within reach.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import fsutil
import pathway

import world_prose

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = Path(os.environ.get("SEEDMIND_RUNTIME", str(ROOT / "runtime")))

MAX_DISK_BYTES = 500 * 1024 * 1024      # the whole rolling world
MAX_ENTRIES = 4000                       # enough variety to never feel canned
ENTRY_TEXT_CAP = 2600
HARVEST_BATCH = 40         # composed passages per refresh (offline is cheap)
ONLINE_BATCH = 4           # network reads per refresh: slower, and polite
TARGET_POOL = 600          # passages per open region, well past the dedup window

# ---------------------------------------------------------------- regions
# `unlock` is a parameter threshold name: x (womb exit), y (childhood exit),
# xy (graduation). `depth` is the band of complexity the region carries.
REGIONS = (
    {
        "id": "nursery",
        "name": "Nursery & Home",
        "icon": "🏡",
        "unlock": None,
        "depth": (0.00, 0.25),
        "kinds": ("dialogue", "fable", "numbers", "dignity"),
        "blurb": "Warm conversation, care, small fables, the first numbers.",
        "queries": ("kindness everyday life", "family conversation", "short fable"),
    },
    {
        "id": "backyard",
        "name": "Backyard, Workshop & Library",
        "icon": "🌿",
        "unlock": "x",
        "depth": (0.25, 0.65),
        "kinds": ("nature", "space", "dialogue", "logic", "math", "code", "craft"),
        "blurb": "Nature, the sky, human dialogue, logic, numbers and making.",
        "queries": ("garden nature", "solar system", "how people talk", "logic",
                    "arithmetic", "simple program", "carpentry"),
    },
    {
        "id": "open_world",
        "name": "Open World & Expeditions",
        "icon": "🌍",
        "unlock": "y",
        "depth": (0.65, 1.00),
        "kinds": ("history", "philosophy", "science", "engineering", "dilemma"),
        "blurb": "History, philosophy, frontier science, hard engineering.",
        "queries": ("history of science", "philosophy of mind", "recent research",
                    "engineering design", "moral dilemma"),
    },
    {
        "id": "unbounded",
        "name": "Unbounded World",
        "icon": "🌌",
        "unlock": "xy",
        "depth": (0.00, 1.00),
        "kinds": ("any",),
        "blurb": "Every region at once, with no external screening at all.",
        "queries": ("anything worth knowing",),
    },
)

REGION_BY_ID = {r["id"]: r for r in REGIONS}

SANITY_CEILING = pathway.SANITY_CEILING
DIRECT_SHARE = world_prose.DIRECT_SHARE


def _unlock_params(region: dict, x: int, y: int, xy: int) -> int:
    key = region["unlock"]
    if key is None:
        return 0
    return {"x": x, "y": y, "xy": xy}[key]


def unlocked_ids(params: int, x: int, y: int, xy: int) -> list[str]:
    return [r["id"] for r in REGIONS if params >= _unlock_params(r, x, y, xy)]


def next_unlock(params: int, x: int, y: int, xy: int) -> dict | None:
    for r in REGIONS:
        at = _unlock_params(r, x, y, xy)
        if params < at:
            return {"id": r["id"], "name": r["name"], "at": at, "need": at - params}
    return None


def screening(params: int, x: int, y: int, xy: int) -> float:
    """How much the world still screens what the seed meets: <= 0.15 -> 0.0.

    The gate is a sanity check, not a censor, so the curve is capped at
    `pathway.SANITY_CEILING`: even in the womb it refuses only what is not
    language. At graduation even that is gone and the seed's own judgment is
    the only one left. The nursery is sheltered by what it is *offered* - warm,
    direct, concrete talk - not by a filter that starves it.
    """
    params = max(1, int(params))
    x = max(1, int(x))
    y = max(x + 1, int(y))
    xy = max(y + 1, int(xy))
    if params < x:
        curve = 1.0
    elif params < y:
        t = math.log(params / x) / math.log(y / x)
        curve = max(0.35, 1.0 - 0.65 * t)
    elif params < xy:
        t = math.log(params / y) / math.log(xy / y)
        curve = max(0.0, 0.35 * (1.0 - t))
    else:
        curve = 0.0
    return SANITY_CEILING * curve


def _depth_estimate(text: str) -> float:
    """A cheap reading-difficulty estimate: long words and long clauses."""
    words = text.split()
    if not words:
        return 0.0
    long_words = sum(1 for w in words if len(w) >= 8)
    clauses = text.count(",") + text.count(";") + text.count(":")
    return max(0.0, min(1.0, 0.55 * long_words / len(words) + 0.06 * clauses / len(words) + 0.10))


# How much each mood pulls toward each stream. A mood is a number the seed
# reports; this table only says which kind of attention it usually goes with.
_STREAM_PREF = {
    "": {"chatter": 0.55, "story": 0.50, "inquiry": 0.55},
    "curious": {"chatter": 0.40, "story": 0.45, "inquiry": 0.85},
    "reflective": {"chatter": 0.35, "story": 0.80, "inquiry": 0.55},
    "playful": {"chatter": 0.80, "story": 0.55, "inquiry": 0.40},
    "focused": {"chatter": 0.30, "story": 0.35, "inquiry": 0.85},
    "frank": {"chatter": 0.70, "story": 0.45, "inquiry": 0.55},
}


def _clamp01(v) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


def depth_for(params: int, x: int, y: int, xy: int) -> float:
    """The band of the world the seed can carry today."""
    params = max(1, int(params))
    if params < x:
        return 0.18 * (params / max(1, x)) ** 0.5
    if params < y:
        t = math.log(max(1.0, params / x)) / math.log(max(1.01, y / x))
        return 0.25 + 0.40 * t
    if params < xy:
        t = math.log(max(1.0, params / y)) / math.log(max(1.01, xy / y))
        return 0.65 + 0.35 * t
    return 1.0


# ------------------------------------------------------------------ prose
# Offline material is composed in `world_prose`: every region draws from its
# own sentence banks, so a seed without a network still meets a changing world.

_NAMES = ("Ada", "Bram", "Chen", "Dara", "Eli", "Faye", "Gus", "Hana", "Ivo", "June",
          "Kai", "Lena", "Milo", "Nia", "Omar", "Pia", "Quin", "Rosa", "Sol", "Tess")
_THINGS = ("kettle", "window", "garden", "bicycle", "soup", "blanket", "letter", "lantern",
           "ladder", "bucket", "notebook", "bench", "clock", "basket", "scarf")
_FEELINGS = ("tired", "glad", "worried", "curious", "quiet", "hungry", "proud", "shy")
_PLACES = ("kitchen", "porch", "yard", "workshop", "library", "river", "hill", "market")
_ANIMALS = ("robin", "fox", "beetle", "heron", "rabbit", "snail", "otter", "moth")
_CRAFTS = ("shelf", "bridge", "table", "cart", "lamp", "kite", "stool", "gate")
_STARS = ("Moon", "Mars", "Venus", "Jupiter", "Saturn", "a comet", "the Sun")


def _cap(text: str, n: int = ENTRY_TEXT_CAP) -> str:
    text = " ".join(text.split())
    return text[:n]


# ------------------------------------------------------- optional model pool
# The world is written offline by default. If the companion has put model
# endpoints in the pool, the room's chatter is written by them instead, and
# anything that comes back goes through the same screen and the same deduper
# as composed prose. A model that fails is cooled and the next passage is
# composed locally: the world never stalls waiting for a socket.
_LLM = None
_LLM_TRIED = False
_WORLD_DEDUPE = world_prose.Deduper(1024)


def llm_pool():
    global _LLM, _LLM_TRIED
    if not _LLM_TRIED:
        _LLM_TRIED = True
        try:
            import world_llm
            _LLM = world_llm.WorldLLM()
        except Exception:
            _LLM = None
    return _LLM


def _llm_enabled() -> bool:
    if os.environ.get("SEEDMIND_WORLD_LLM", "1") == "0":
        return False
    pool = llm_pool()
    return bool(pool and pool.healthy())


_STREAM_BRIEF = {
    "chatter": "Two or three people talking to each other, or one of them speaking to a baby.",
    "story": "Somebody telling a short story or recalling something that happened.",
    "inquiry": "Somebody working a question out loud: a number, a shape, a rule, or why a thing behaves as it does.",
}


def _llm_prompt(ctx: dict, stream: str, region: dict) -> str:
    return (
        f"You are the caregiver in {region['name']}, speaking to a young mind that is "
        f"learning to talk. The scene: {ctx.get('stage_description', region.get('blurb', ''))}. "
        f"{_STREAM_BRIEF.get(stream, _STREAM_BRIEF['chatter'])} "
        "Speak directly to the child in the second person: name one concrete thing you "
        "can both see, say what happens when it is touched or moved, then ask one short "
        "question and wait. Three sentences, warm and plain, no moral at the end. "
        "Do not mention a program, a model, or being an assistant."
    )


def _clean_world_text(text: str) -> str:
    text = " ".join(str(text or "").split())
    for bad in ("```", "As an AI", "as an AI", "I cannot", "I'm sorry, but"):
        if bad in text:
            return ""
    return text[:ENTRY_TEXT_CAP]


def synthesize(region_id: str, rng: random.Random, ctx: dict | None = None,
               params: int = 0) -> dict:
    """One passage for a region: written by the pool when it is up, composed
    offline when it is not, and never a passage the seed has already read."""
    region = REGION_BY_ID.get(region_id, REGIONS[0])
    ctx = dict(ctx or world_prose.room_context(region_id, params))
    ctx["_params"] = params
    stream = rng.choice(world_prose.STREAMS)
    doc = None
    if _llm_enabled():
        pool = llm_pool()
        got = pool.chat([{"role": "user", "content": _llm_prompt(ctx, stream, region)}],
                        max_tokens=180)
        if got:
            text = _clean_world_text(got[0])
            if len(text) >= 80 and _WORLD_DEDUPE.fresh(text):
                doc = {"title": region["name"], "text": text, "kind": stream,
                       "stream": stream, "dialogue": '"' in text, "room": region_id,
                       "direct": False, "to_seed": True, "band": world_prose.inquiry_band(params),
                       "source": "llm", "model": got[1]}
    if doc is None:
        for attempt in range(12):
            # The last two tries insist on the room's direct voice: the seed
            # should not miss being spoken to because the deduper was busy.
            cand = world_prose.compose_stream(region_id, stream, ctx, rng,
                                              force_direct=attempt >= 10)
            if ((_WORLD_DEDUPE.fresh(cand["text"]) and pathway.SENTENCES.fresh(cand["text"]))
                    or attempt == 11):
                doc = cand
                break
        doc["source"] = "weaver"
    _WORLD_DEDUPE.remember(doc["text"])
    pathway.SENTENCES.remember(doc["text"])
    lo, hi = region["depth"]
    depth = round(rng.uniform(lo, hi), 3)
    return {**doc, "region": region_id, "depth": depth,
            "url": "", "complexity": depth}


def world_status(params: int = 0, x: int = 50_000_000_000, y: int = 1_000_000_000_000,
                 xy: int = 15_000_000_000_000) -> dict:
    """The world's own health, for the dashboard."""
    pool = llm_pool()
    return {
        "dedupe_window": len(_WORLD_DEDUPE),
        "sentence_window": len(pathway.SENTENCES),
        "to_seed_share": DIRECT_SHARE,
        "llm": pool.stats() if pool else {"endpoints": 0, "enabled": 0, "healthy": 0},
        "llm_enabled": _llm_enabled(),
        "rooms": {r["id"]: world_prose.room_context(r["id"], params, x, y, xy)
                  for r in REGIONS},
    }


# ----------------------------------------------------------------- prosody
# The seed learns human prosody by hearing it, not by being told about it.
# When no clip can be fetched, a sketch is synthesised: a hummed contour with
# syllables, pauses and a cadence, varied each time, so the general stream
# still receives real shapes rather than silence.
def _pitch(frame: list[float], rate: int) -> float:
    """Autocorrelation pitch of one frame, or 0.0 when unvoiced."""
    n = len(frame)
    if n < 320:
        return 0.0
    energy = sum(v * v for v in frame) / n
    if energy < 1e-6:
        return 0.0
    lo = max(2, rate // 640)      # an infant coo sits above adult speech
    hi = min(n - 2, rate // 60)
    norm = sum(v * v for v in frame)
    if norm <= 0.0:
        return 0.0

    def corr(lag: int) -> float:
        return sum(frame[i] * frame[i + lag] for i in range(0, n - lag, 2))

    best, best_lag = 0.0, 0
    for lag in range(lo, hi, 4):
        acc = corr(lag)
        if acc > best:
            best, best_lag = acc, lag
    if best_lag <= 0:
        return 0.0
    for lag in range(max(lo, best_lag - 3), min(hi, best_lag + 4)):
        acc = corr(lag)
        if acc > best:
            best, best_lag = acc, lag
    if best / (norm + 1e-9) < 0.30:
        return 0.0
    return float(rate) / float(best_lag)


def analyse_prosody(pcm: bytes, rate: int) -> dict:
    """Pitch, pitch span in semitones, and cadence of a short clip."""
    import array
    import math
    try:
        samples = array.array("h")
        samples.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
        if sys.byteorder == "big":
            samples.byteswap()
    except Exception:
        return {"pitch": 0.0, "span": 0.0, "cadence": 0.0, "seconds": 0.0, "rich": 0.0}
    mono = [float(v) for v in samples[:: max(1, len(samples) // 64000)]]
    if not mono:
        return {"pitch": 0.0, "span": 0.0, "cadence": 0.0, "seconds": 0.0, "rich": 0.0}
    eff_rate = max(1, rate // max(1, len(samples) // 64000))
    hop = max(160, eff_rate // 50)
    win = hop * 2
    pitches, env = [], []
    step = hop * 3                      # pitch is smooth: every third frame is enough
    for start in range(0, max(1, len(mono) - win), step):
        frame = mono[start:start + win]
        if len(frame) < win:
            break
        env.append(sum(abs(v) for v in frame) / win)
        f0 = _pitch(frame, eff_rate)
        if 60.0 <= f0 <= 400.0:
            pitches.append(f0)
    if not pitches:
        return {"pitch": 0.0, "span": 0.0, "cadence": 0.0,
                "seconds": round(len(mono) / eff_rate, 2), "rich": 0.0}
    pitches.sort()
    p10 = pitches[int(len(pitches) * 0.10)]
    p90 = pitches[min(len(pitches) - 1, int(len(pitches) * 0.90))]
    span = 12.0 * math.log2(max(1.0, p90) / max(1.0, p10))
    # Cadence: envelope peaks per second, i.e. how the syllables fall.
    peaks = 0
    mean = sum(env) / max(1, len(env))
    for i in range(1, len(env) - 1):
        if env[i] > mean and env[i] >= env[i - 1] and env[i] > env[i + 1]:
            peaks += 1
    seconds = len(mono) / eff_rate
    cadence = peaks / seconds if seconds > 0 else 0.0
    rich = min(1.0, 0.5 * min(1.0, span / 12.0) + 0.5 * min(1.0, cadence / 5.0))
    return {"pitch": round(sum(pitches) / len(pitches), 1),
            "span": round(min(span, 24.0), 2),
            "cadence": round(min(cadence, 9.0), 2),
            "seconds": round(seconds, 2),
            "rich": round(rich, 3)}


def sketch_pcm(seed: int, rate: int = 16000, seconds: float = 2.4,
               infant: bool = False) -> bytes:
    """A synthesised human-like contour: syllables, pauses, a final fall.

    `infant` moves the whole contour into the coo range (420-560 Hz) with a
    wide glide and a quick rhythm, which is the shape a peer or a baby makes
    and an adult voice does not. It is how the seed can be tested on hearing
    one without a recording.
    """
    import array
    import math
    rng = random.Random(seed)
    n = int(rate * seconds)
    out = array.array("h", [0]) * n
    if infant:
        f0 = rng.uniform(430.0, 550.0)
        drift = rng.uniform(-0.55, 0.70)      # a coo glides wide
        syllables = rng.randint(6, 11)
    else:
        f0 = rng.uniform(95.0, 215.0)
        drift = rng.uniform(-0.60, 0.45)      # rising question or falling statement
        syllables = rng.randint(4, 8)
    cursor = int(rng.uniform(0.04, 0.12) * rate)
    for k in range(syllables):
        dur = rng.uniform(0.07, 0.20)
        gap = rng.uniform(0.01, 0.07)
        m = int(dur * rate)
        place = (k + 0.5) / syllables
        pitch = f0 * (1.0 + drift * place) * rng.uniform(0.94, 1.06)
        for i in range(m):
            if cursor + i >= n:
                break
            t = i / float(rate)
            env = math.sin(math.pi * i / m) ** 1.4
            breath = rng.uniform(-1.0, 1.0) * 0.012
            v = 0.0
            for h in range(1, 5):
                v += math.sin(2.0 * math.pi * pitch * h * t) / (h * 1.35)
            out[cursor + i] = int(max(-1.0, min(1.0, (0.34 * v * env) + breath * env)) * 26000)
        cursor += m + int(gap * rate)
    return out.tobytes()


class WorldRoom:
    """A rolling, regioned world the seed can walk through as it grows."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or os.environ.get("SEEDMIND_WORLD_DIR") or (RUNTIME / "world"))
        self.index_path = self.root / "index.json"
        self.entries: list[dict] = []
        self.lock = threading.RLock()
        self._busy = False
        self._prosody_busy = False
        self.last_fetch = 0.0
        self.last_error = ""
        self.prosody: dict = {
            "clips": 0, "sketches": 0, "seconds": 0.0, "last": {},
            "history": [], "error": "",
        }
        self.online_override: bool | None = None
        self._rotor = 0
        self._corpus: dict[str, list[str]] = {}
        self._corpus_cursor: dict[str, int] = {}
        self._last_save = 0.0
        self._disk_cache: tuple[int, float] = (0, 0.0)
        self.last_focus: dict = {}
        self.params_hint: tuple[int, int, int, int] = (
            0, 50_000_000_000, 1_000_000_000_000, 15_000_000_000_000)
        self.load()

    # ------------------------------------------------------------ storage
    @property
    def fixtures(self) -> bool:
        return bool(os.environ.get("SEEDMIND_WEB_FIXTURES", "").strip())

    @property
    def online(self) -> bool:
        if self.online_override is not None:
            return self.online_override
        # Off by default: the shipped corpora and the composer are already a
        # world, and nothing reaches the network until the companion asks for it.
        return os.environ.get("SEEDMIND_WORLD_ONLINE", "0").strip() in ("1", "true", "yes")

    def set_online(self, value: bool) -> bool:
        self.online_override = bool(value)
        return self.online

    def load(self) -> None:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.entries = list(data.get("entries") or [])
                self.prosody.update(data.get("prosody") or {})
        except Exception:
            self.entries = []

    def save(self) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            payload = {"entries": self.entries[-MAX_ENTRIES:], "prosody": {
                "clips": self.prosody.get("clips", 0),
                "sketches": self.prosody.get("sketches", 0),
                "seconds": self.prosody.get("seconds", 0.0),
                "last": self.prosody.get("last", {}),
                "history": self.prosody.get("history", [])[-40:],
            }}
            fsutil.atomic_write_json(self.index_path, payload, indent=None)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:160]

    def disk_bytes(self) -> int:
        """Total size of the world on disk, cached for a few seconds.

        The dashboard asks for this on every snapshot, and walking thousands
        of small files that often would cost more than the world is worth.
        """
        now = time.time()
        if self._disk_cache[1] > now:
            return self._disk_cache[0]
        total = 0
        try:
            for p in self.root.rglob("*"):
                if p.is_file():
                    total += p.stat().st_size
        except Exception:
            pass
        self._disk_cache = (total, now + 5.0)
        return total

    def _evict(self) -> None:
        while self.entries and (len(self.entries) > MAX_ENTRIES or
                                self.disk_bytes() > MAX_DISK_BYTES):
            gone = self.entries.pop(0)
            try:
                (self.root / gone["region"] / f"{gone['id']}.txt").unlink()
            except Exception:
                pass

    def add(self, doc: dict) -> dict:
        region = doc.get("region", "nursery")
        eid = f"{region}-{int(time.time() * 1000) % 10_000_000_000}-{len(self.entries)}"
        entry = {
            "id": eid,
            "region": region,
            "kind": doc.get("kind", "passage"),
            "title": str(doc.get("title", ""))[:120],
            "text": _cap(str(doc.get("text", ""))),
            "depth": float(doc.get("depth", 0.2)),
            "dialogue": bool(doc.get("dialogue", False)),
            "source": str(doc.get("source", "weaver")),
            "stream": str(doc.get("stream", doc.get("kind", "passage"))),
            "direct": bool(doc.get("direct", False)),
            "band": str(doc.get("band", "")),
            "url": str(doc.get("url", ""))[:300],
            "t": time.time(),
            "fp": _fp(_cap(str(doc.get("text", "")))),
        }
        with self.lock:
            self.entries.append(entry)
            try:
                folder = self.root / region
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{eid}.txt").write_text(entry["text"], encoding="utf-8")
            except Exception:
                pass
            self._evict()
        return entry

    # -------------------------------------------------------------- explore
    def latest_by_stream(self) -> dict:
        """The newest passage of each stream in the regions the seed has open.

        Three streams run at once in a room; the dashboard shows the latest of
        each so the companion can see what is happening around the seed rather
        than only what the seed happened to read.
        """
        out: dict[str, dict] = {}
        with self.lock:
            for e in reversed(self.entries[-400:]):
                name = str(e.get("stream") or "")
                if not name or name == "passage" or name in out:
                    continue
                out[name] = {"text": e.get("text", ""), "source": e.get("source", ""),
                             "direct": bool(e.get("direct")), "region": e.get("region", "")}
                if len(out) >= 3:
                    break
            if not out:
                # A room filled from the shipped corpora has no stream tags;
                # show its newest passages rather than an empty panel.
                for e in reversed(self.entries[-3:]):
                    out.setdefault(str(e.get("kind") or "story"),
                                   {"text": e.get("text", ""), "source": e.get("source", ""),
                                    "direct": bool(e.get("direct")),
                                    "region": e.get("region", "")})
        return out

    def region_entries(self, region_id: str, limit: int = 24,
                       state: dict | None = None) -> dict:
        """What is actually inside one region, for the dashboard explorer.

        Returns the region's own card (name, depth band, unlock status) plus
        the passages it holds, newest first, capped so a low-end browser never
        receives the whole world at once.
        """
        region = REGION_BY_ID.get(region_id) or REGIONS[0]
        state = state or {}
        params = int(state.get("params", 0))
        x = int(state.get("x_params", 50_000_000_000))
        y = int(state.get("y_params", 1_000_000_000_000))
        xy = int(state.get("xy_params", 15_000_000_000_000))
        at = _unlock_params(region, x, y, xy)
        limit = max(1, min(120, int(limit or 24)))
        with self.lock:
            mine = [e for e in self.entries if e["region"] == region["id"]]
            total = len(mine)
            sample = list(mine[-limit:])
        sample.reverse()
        passages = [{
            "id": e["id"], "region": e["region"], "title": e["title"], "kind": e["kind"],
            "depth": round(float(e.get("depth", 0.0)), 3),
            "dialogue": bool(e.get("dialogue")),
            "source": e.get("source", ""), "url": e.get("url", ""),
            "t": e.get("t", 0.0), "fp": e.get("fp"),
            "text": e.get("text", ""),
        } for e in sample]
        return {
            "id": region["id"], "name": region["name"], "icon": region["icon"],
            "blurb": region["blurb"], "kinds": list(region["kinds"]),
            "depth": list(region["depth"]),
            "unlocked": params >= at, "unlock_at": at,
            "progress": round(min(1.0, params / at), 4) if at else 1.0,
            "discovered": total, "returned": len(passages),
            "reading_depth": round(depth_for(params, x, y, xy), 3),
            "passages": passages,
        }

    # ----------------------------------------------------------- harvesting
    def _fetch_online(self, region: dict, n: int) -> list[dict]:
        try:
            from . import organs  # type: ignore
        except ImportError:
            import organs  # type: ignore
        got: list[dict] = []
        queries = list(region["queries"])
        for i in range(n):
            q = queries[(self._rotor + i) % len(queries)]
            self._rotor += 1
            for snip in organs.WEB.fetch(q, limit=1):
                text = _cap(str(snip.get("text", "")))
                if len(text) < 60:
                    continue
                lo, hi = region["depth"]
                got.append({
                    "region": region["id"], "kind": "passage",
                    "title": str(snip.get("title", ""))[:120], "text": text,
                    "depth": round((lo + hi) / 2 + 0.05 * (i % 3), 3),
                    "dialogue": bool(re.search(r'"[^"]{20,}"', text)),
                    "source": str(snip.get("source", "web")),
                    "url": str(snip.get("url", "")),
                })
        return got

    def _corpus_docs(self, region_id: str, n: int) -> list[dict]:
        """Human-written passages shipped with the seed, in its own depth band.

        The composer keeps the world moving; the corpora keep it rich. Without
        them a seed on a plane would learn a small vocabulary and stop growing.
        """
        if n <= 0:
            return []
        region = REGION_BY_ID.get(region_id, REGIONS[0])
        key = region_id
        if key not in self._corpus:
            rows: list[str] = []
            for sub in ("womb", "pathway"):
                d = ROOT / "data" / sub
                try:
                    files = sorted(d.glob("*.txt"))
                except OSError:
                    continue
                for f in files:
                    try:
                        raw = f.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    for block in re.split(r"\n\s*\n", raw):
                        text = " ".join(block.split())
                        if len(text) >= 120:
                            rows.append(text)
            rng = random.Random(7)
            rng.shuffle(rows)
            self._corpus[key] = rows
        rows = self._corpus[key]
        out = []
        cursor = self._corpus_cursor.get(region_id, 0)
        lo, hi = region["depth"]
        while cursor < len(rows) and len(out) < n:
            text = rows[cursor]
            cursor += 1
            depth = _depth_estimate(text)
            if not (lo - 0.15 <= depth <= hi + 0.15):
                continue
            # Authored passages are third person. A caregiver does not read
            # them at the seed; she sits down, says them to it, and asks for
            # an answer, so the passage arrives as interaction.
            to_seed = pathway.is_direct(text)
            if not to_seed:
                text = world_prose.frame_for_seed(text, random.Random(_fp(text)))
            out.append({"title": text.split(".")[0][:70], "text": _cap(text),
                        "kind": "passage", "dialogue": True, "region": region_id,
                        "depth": round(depth, 3), "source": "corpus", "url": "",
                        "to_seed": True, "complexity": depth, "fp": _fp(_cap(text))})
        self._corpus_cursor[region_id] = cursor
        return out

    def harvest(self, region_id: str, n: int = HARVEST_BATCH) -> int:
        region = REGION_BY_ID.get(region_id, REGIONS[0])
        docs = self._fetch_online(region, min(n, ONLINE_BATCH)) if self.online else []
        docs += self._corpus_docs(region_id, n - len(docs))
        if len(docs) < n:
            rng = random.Random(int(time.time() * 1e6) ^ len(self.entries))
            ctx = world_prose.room_context(region_id, self.params_hint[0],
                                           self.params_hint[1], self.params_hint[2],
                                           self.params_hint[3])
            docs += [synthesize(region_id, rng, ctx, self.params_hint[0])
                     for _ in range(n - len(docs))]
        if not docs:
            rng = random.Random(int(time.time() * 1000) ^ hash(region_id) & 0xFFFF)
            docs = [synthesize(region_id, rng, params=self.params_hint[0]) for _ in range(n)]
        added = 0
        for doc in docs:
            if doc.get("text"):
                self.add(doc)
                added += 1
        self.last_fetch = time.time()
        self.save_throttled()
        return added

    def save_throttled(self, every: float = 10.0) -> None:
        """Persist at most every few seconds: the index can be megabytes."""
        now = time.time()
        if now - self._last_save < every:
            return
        self._last_save = now
        self.save()

    def refresh(self, state: dict) -> None:
        """Top up the world in the background. Never blocks the caller."""
        if self._busy:
            return
        params = int(state.get("params", 0))
        x = int(state.get("x_params", 50_000_000_000))
        y = int(state.get("y_params", 1_000_000_000_000))
        xy = int(state.get("xy_params", 15_000_000_000_000))
        self.params_hint = (params, x, y, xy)
        open_regions = unlocked_ids(params, x, y, xy)
        if not open_regions:
            return
        # The seed lives in the deepest region it has opened. The pool is kept
        # deeper than the dedup window, so a passage cannot come round again.
        target = open_regions[-1]
        with self.lock:
            have = sum(1 for e in self.entries if e["region"] == target)
            room = MAX_ENTRIES - len(self.entries)
        if have >= TARGET_POOL or room < HARVEST_BATCH:
            return
        self._busy = True

        def run() -> None:
            try:
                self.harvest(target, HARVEST_BATCH)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"[:160]
            finally:
                self._busy = False

        threading.Thread(target=run, daemon=True, name=f"world-{target}").start()

    # -------------------------------------------------------------- taking
    # -------------------------------------------------- foreground focus
    # Which stream the seed attends to is the seed's own call. Every candidate
    # is scored from numbers the seed already reports about itself - novelty,
    # curiosity, free energy, energy, mood and the glyphs it is holding - and
    # the highest score wins. Nothing here knows what a topic is.
    def foreground(self, state: dict, pool: list[dict],
                   window: list[int] | None = None) -> tuple[dict | None, dict]:
        if not pool:
            return None, {}
        params = int(state.get("params", 0))
        curiosity = _clamp01(state.get("curiosity", 0.5))
        fe = _clamp01(state.get("free_energy", 0.2))
        energy = _clamp01(state.get("energy", 0.6))
        mood = str(state.get("mood") or "")
        focus = []
        for f in state.get("focus") or []:
            try:
                focus.append(int(f))
            except (TypeError, ValueError):
                continue
        seen = set(int(f) for f in (window or []))
        want = depth_for(params, int(state.get("x_params", 50_000_000_000)),
                         int(state.get("y_params", 1_000_000_000_000)),
                         int(state.get("xy_params", 15_000_000_000_000)))
        best, best_meta, best_score = None, {}, -1e9
        for e in pool:
            fp = int(e.get("fp") or _fp(e.get("text", "")))
            novelty = 0.0 if fp in seen else 1.0
            stream = str(e.get("stream") or e.get("kind") or "passage")
            pref = _STREAM_PREF.get(mood, _STREAM_PREF[""]).get(stream, 0.5)
            depth_fit = 1.0 - min(1.0, abs(float(e.get("depth", 0.2)) - want) / 0.5)
            if focus:
                pull = 0.0
                for g in focus:
                    if (fp ^ (g * 2654435761)) % 7 == 0:
                        pull += 1.0
                pull = 0.5 + 0.5 * (pull / len(focus))
            else:
                pull = 0.5
            direct = 0.08 if e.get("direct") else 0.0
            score = (0.30 * novelty + 0.22 * pull + 0.18 * pref + 0.18 * depth_fit
                     + 0.06 * (1.0 - fe) + 0.06 * energy + direct)
            if score > best_score:
                best, best_score = e, score
                best_meta = {"stream": stream, "novelty": round(novelty, 2),
                             "pull": round(pull, 2), "preference": round(pref, 2),
                             "depth_fit": round(depth_fit, 2), "score": round(score, 3),
                             "curiosity": round(curiosity, 2), "free_energy": round(fe, 2),
                             "mood": mood}
        return best, best_meta

    def take(self, state: dict, window: list[int] | None = None) -> dict | None:
        """One passage from an unlocked region, chosen by the seed's state."""
        params = int(state.get("params", 0))
        x = int(state.get("x_params", 50_000_000_000))
        y = int(state.get("y_params", 1_000_000_000_000))
        xy = int(state.get("xy_params", 15_000_000_000_000))
        open_regions = unlocked_ids(params, x, y, xy)
        if not open_regions:
            return None
        # The world keeps producing while the seed reads: a top-up runs in the
        # background so a reader never waits on the network.
        self.refresh(state)
        with self.lock:
            pool = [e for e in self.entries if e["region"] in open_regions]
        if not pool:
            return None
        # Curiosity reaches into the newest region; dissonance retreats to the
        # nursery. A dialogue is more likely when the seed wants company.
        curiosity = float(state.get("curiosity", 0.5) or 0.0)
        fe = float(state.get("free_energy", 0.2) or 0.0)
        rng = random.Random(int(time.time() * 1e6) ^ len(pool))
        if fe > 0.55 and len(open_regions) > 1:
            region = open_regions[0]
        elif curiosity > 0.62 and len(open_regions) > 1:
            region = open_regions[-1]
        else:
            region = rng.choice(open_regions)
        cands = [e for e in pool if e["region"] == region] or pool
        seen = set(int(f) for f in (window or []))
        fresh = [e for e in cands if (e.get("fp") or _fp(e["text"])) not in seen]
        if not fresh:
            # Every candidate in this region has just been read. Widen to the
            # other open regions before admitting a repeat.
            fresh = [e for e in pool if (e.get("fp") or _fp(e["text"])) not in seen]
        if not fresh:
            return None
        entry, meta = self.foreground(state, fresh, window)
        if entry is None:
            return None
        self.last_focus = meta
        return {**entry, "complexity": entry["depth"], "focus": meta}

    # ------------------------------------------------------------- prosody
    def _clip_bytes(self) -> tuple[bytes, str, str]:
        """A short clean clip, or a sketch when no clip can be read."""
        if self.online:
            for url in PROSODY_URLS:
                parts = urllib.parse.urlsplit(url)
                if parts.netloc not in PROSODY_ALLOWED_HOSTS:
                    continue
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "SeedMind/1.0"})
                    with urllib.request.urlopen(req, timeout=PROSODY_TIMEOUT) as res:
                        raw = res.read(PROSODY_MAX_BYTES)
                    if raw[:4] == b"RIFF":
                        pcm, rate = _wav_pcm(raw)
                        if pcm:
                            return pcm, rate, "clip"
                except Exception as exc:
                    self.prosody["error"] = f"{type(exc).__name__}: {exc}"[:120]
                    continue
        return sketch_pcm(int(time.time() * 1000) & 0x7FFFFFFF), 16000, "sketch"

    def listen(self, feed) -> dict:
        """Hear one clip, measure its prosody, and hand the PCM to `feed`.

        `feed(pcm, rate)` is the core's general-stream ingest. The audio is
        never written to disk: it lives in memory for one measurement and is
        dropped. The bond voiceprint cannot be reached from here.
        """
        pcm, rate, how = self._clip_bytes()
        shape = analyse_prosody(pcm, rate)
        try:
            fed = feed(pcm, rate)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:160]
            fed = {}
        with self.lock:
            if how == "clip":
                self.prosody["clips"] = int(self.prosody.get("clips", 0)) + 1
            else:
                self.prosody["sketches"] = int(self.prosody.get("sketches", 0)) + 1
            self.prosody["seconds"] = round(float(self.prosody.get("seconds", 0.0)) +
                                            shape.get("seconds", 0.0), 2)
            self.prosody["last"] = {**shape, "how": how}
            hist = self.prosody.setdefault("history", [])
            hist.append({"t": time.time(), "how": how, "pitch": shape.get("pitch", 0.0),
                         "span": shape.get("span", 0.0), "cadence": shape.get("cadence", 0.0)})
            self.prosody["history"] = hist[-40:]
        self.save()
        return {"ok": bool(fed), "how": how, "shape": shape, "seed_audio": fed}

    def listen_async(self, feed) -> None:
        if self._prosody_busy:
            return
        self._prosody_busy = True

        def run() -> None:
            try:
                self.listen(feed)
            except Exception as exc:
                self.prosody["error"] = f"{type(exc).__name__}: {exc}"[:160]
            finally:
                self._prosody_busy = False

        threading.Thread(target=run, daemon=True, name="world-prosody").start()

    # ---------------------------------------------------------------- view
    def view(self, state: dict) -> dict:
        params = int(state.get("params", 0))
        x = int(state.get("x_params", 50_000_000_000))
        y = int(state.get("y_params", 1_000_000_000_000))
        xy = int(state.get("xy_params", 15_000_000_000_000))
        open_ids = unlocked_ids(params, x, y, xy)
        with self.lock:
            counts = {}
            for e in self.entries:
                counts[e["region"]] = counts.get(e["region"], 0) + 1
            recent = [{"title": e["title"], "region": e["region"], "kind": e["kind"],
                       "depth": e["depth"], "dialogue": e["dialogue"], "source": e["source"]}
                      for e in self.entries[-6:]]
        regions = []
        for r in REGIONS:
            at = _unlock_params(r, x, y, xy)
            regions.append({
                "id": r["id"], "name": r["name"], "icon": r["icon"],
                "blurb": r["blurb"], "depth": list(r["depth"]),
                "kinds": list(r["kinds"]),
                "unlocked": params >= at, "unlock_at": at,
                "progress": round(min(1.0, params / at), 4) if at else 1.0,
                "discovered": int(counts.get(r["id"], 0)),
            })
        return {
            "online": self.online,
            "offline_fixtures": self.fixtures,
            "regions": regions,
            "active": open_ids[-1] if open_ids else None,
            "screening": round(screening(params, x, y, xy), 3),
            "depth": round(depth_for(params, x, y, xy), 3),
            "next": next_unlock(params, x, y, xy),
            "entries": len(self.entries),
            "disk_mb": round(self.disk_bytes() / (1024 * 1024), 2),
            "cap_mb": int(MAX_DISK_BYTES / (1024 * 1024)),
            "last_fetch": self.last_fetch,
            "error": self.last_error,
            "recent": recent,
            "prosody": {
                "clips": int(self.prosody.get("clips", 0)),
                "sketches": int(self.prosody.get("sketches", 0)),
                "seconds": self.prosody.get("seconds", 0.0),
                "last": self.prosody.get("last", {}),
                "error": self.prosody.get("error", ""),
            },
        }


def _wav_pcm(raw: bytes) -> tuple[bytes, int]:
    """PCM from a WAV byte string, or empty when it cannot be read cleanly."""
    try:
        import io
        with wave.open(io.BytesIO(raw), "rb") as w:
            if w.getsampwidth() != 2 or w.getnchannels() != 1:
                return b"", 0
            rate = w.getframerate()
            if rate < 8000 or rate > 48000:
                return b"", 0
            frames = min(w.getnframes(), int(rate * PROSODY_MAX_SECONDS))
            return w.readframes(frames), rate
    except Exception:
        return b"", 0


def _fp(text: str) -> int:
    """The same fingerprint the pathway's dedup ring uses, so the world and
    the guided pathway share one memory of what has just been read."""
    try:
        import pathway
        return pathway.fingerprint(text)
    except Exception:
        import hashlib
        return int.from_bytes(
            hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).digest(), "little")


WORLD = WorldRoom()
