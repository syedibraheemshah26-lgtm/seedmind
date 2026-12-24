#!/usr/bin/env python3
"""SeedMind local server: zero-dependency HTTP + SSE on 127.0.0.1:8430.

The Python layer owns seeds, corpora, the developmental schedule and the UI.
All brain work happens in bin/seedmind-core over a JSONL pipe.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import queue
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, quote, unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import digest as digest_mod  # noqa: E402
import drip as drip_mod  # noqa: E402
import fsutil  # noqa: E402
import invention  # noqa: E402
import living as living_mod  # noqa: E402
import measure as measure_mod  # noqa: E402
import organogenesis  # noqa: E402
import organs  # noqa: E402
import acuity  # noqa: E402
import retina as retina_mod  # noqa: E402
import pathway  # noqa: E402
import probes as probes_mod  # noqa: E402
import sensors  # noqa: E402
import stream as stream_mod  # noqa: E402
import tutor as tutor_mod  # noqa: E402
import world_llm  # noqa: E402

TUTOR_POOL = world_llm.pool()
RETINA_CACHE = retina_mod.Cache()

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from entity import Entity, apply_lesion, describe_lesion, MODES as LESION_MODES  # noqa: E402
WEB = ROOT / "web"
RUNTIME = Path(os.environ.get("SEEDMIND_RUNTIME", str(ROOT / "runtime")))
SEEDS_DIR = RUNTIME / "seeds"
CORE = ROOT / "bin" / "seedmind-core"
HOST = os.environ.get("SEEDMIND_HOST", "127.0.0.1")
PORT = int(os.environ.get("SEEDMIND_PORT", "8430"))
# The vocal tract streams 40 ms frames; the server paces them to real time.
SM_FRAME_SECONDS = 0.040
SPEECH_MAX_FRAMES = 1500
# Developmental arc: 1M seed -> 50B womb exit -> 1T academy entry ->
# 15T graduation. 5T is mid-Academy youth, not adulthood: the upper academy
# (5T -> 15T) is where the seed studies the open web under supervision.
DEFAULT_X = int(os.environ.get("SEEDMIND_X_PARAMS", "50000000000"))
DEFAULT_Y = int(os.environ.get("SEEDMIND_Y_PARAMS", "1000000000000"))
DEFAULT_XY = int(os.environ.get("SEEDMIND_XY_PARAMS", "15000000000000"))
DEFAULT_Z = int(os.environ.get("SEEDMIND_Z_PARAMS", "15000000000000"))
# Upper academy: supervised web study begins here, one stage short of Z.
UPPER_ACADEMY = int(os.environ.get("SEEDMIND_UPPER_ACADEMY", "5000000000000"))
# Any threshold may be dialled or typed up to 10Q (10^16). A long academy is a
# choice, not a mistake: milestones below stay pinned to real maturity.
ARC_CEILING = int(os.environ.get("SEEDMIND_ARC_CEILING", "10000000000000000"))
# Cognitive milestones are absolute. Stretching graduation must never push
# speech, cortex or supervised study further out.
MILESTONE_CORTEX = 50 * 10**9
MILESTONE_SPEECH = 250 * 10**9
MILESTONE_WEB = 5 * 10**12
TEST_MODE = os.environ.get("SEEDMIND_TEST_MODE", "0") == "1"
AUTO_GROW = os.environ.get("SEEDMIND_AUTOGROW", "1") == "1"
# When the self may speak first: after this much silence with the person it
# knows, and never more often than the cooldown. Both are real seconds.
ENTITY_REACH_SILENCE = float(os.environ.get("SEEDMIND_ENTITY_REACH_S", "600"))
ENTITY_REACH_COOLDOWN = float(os.environ.get("SEEDMIND_ENTITY_REACH_COOLDOWN", "1800"))
ENTITY_CONSOLIDATE_GAP = float(os.environ.get("SEEDMIND_ENTITY_CONSOLIDATE_GAP", "180"))
# The always-on living loop: one beat every so many real seconds while the
# seed runs. It never needs a prompt. SEEDMIND_LIVING=0 turns it off.
LIVING_ON = os.environ.get("SEEDMIND_LIVING", "1") == "1"
LIVING_EVERY = float(os.environ.get("SEEDMIND_LIVING_EVERY", "30"))
# The dashboard living loop keeps each read beat small so a beat finishes
# in seconds and the seed returns to speak and recall often. The Actions
# loop keeps the larger defaults.
LIVING_READ_TEXT = max(512, int(os.environ.get("SEEDMIND_LIVING_TEXT", "1024")))
LIVING_READ_BATCH = max(1, int(os.environ.get("SEEDMIND_LIVING_BATCH", "4")))
# Training-log reports for each living seed: held-out loss, the fixed web
# question check, model shape and unprompted speech. Written every N living
# beats so the dashboard shows how learning moves over time. Set
# SEEDMIND_TRAIN_REPORT=0 to turn the periodic report off.
TRAIN_REPORT_ON = os.environ.get("SEEDMIND_TRAIN_REPORT", "1") == "1"
TRAIN_REPORT_EVERY = max(1, int(os.environ.get("SEEDMIND_REPORT_EVERY", "4")))
REPORT_HOLDOUT = 4
REPORT_QA = 8
REPORT_REPLIES = 3
# A chat reply is bounded in wall-clock time so a quiet mouth cannot keep the
# send button grey for minutes while it tries candidate after candidate. 0
# turns the bound off. Measurements never use this budget.
CHAT_REPLY_MS = max(0, int(float(os.environ.get("SEEDMIND_CHAT_REPLY_MS", "6000") or 0)))
REPORT_CORPUS = ("computer_science.txt", "conversation.txt", "dialogue.txt", "language.txt")
BATCH = int(os.environ.get("SEEDMIND_BATCH", "10"))
# One heard human contour every this many seconds of living, off the tick path.
CONTOUR_EVERY = float(os.environ.get("SEEDMIND_CONTOUR_EVERY", "10"))
# How often the seed perceives and acts in its room, in seconds. It is a
# lived interval, not a frame rate: a body turns its head a few times a minute.
SIM_EVERY = float(os.environ.get("SEEDMIND_SIM_EVERY", "1.6"))
# Growth pace: the developer loop wakes this often and feeds BATCH * pace
# passages per wake. 1x is the default and the fast path.
GROW_TICK_SECONDS = float(os.environ.get("SEEDMIND_TICK", "0.5"))
# A night is sized from the day it follows: asleep = awake * share / (1 - share),
# where the share is the core's own sm_sleep_share() (0.50 in the womb, 0.27
# graduated). The clamp keeps a night visible but never longer than a minute.
NIGHT_MIN, NIGHT_MAX = 0.8, 30.0
DEFAULT_PACE = 1.0
PACE_MIN, PACE_MAX = 0.25, 5.0
# A wide workspace unlocks a faster clock, but only as a deliberate choice:
# moving the RAM slider never moves the pace by itself.
PACE_WIDE_MAX = 20.0
PACE_WIDE_RAM_MB = 2048
# The pace each size of machine can carry at 1:1 (every internal loop scaled,
# nothing skipped). This is advice for the ratio guide and the presets, never
# a clamp: the ceiling is the only hard limit.
PACE_LADDER = ((16384, 20.0), (8192, 10.0), (PACE_WIDE_RAM_MB, 3.0))
# Anti-entropy invariants. One reflection wave per this many passages keeps the
# think-to-read ratio constant however large a batch is; the free-energy
# governor drops feeding back to 1x when the day outruns consolidation.
REFLECT_EVERY = 10
FE_GOVERNOR_HIGH = 0.45
FE_GOVERNOR_CLEAR = 0.35
# A turbo batch stops a margin short of the ceiling so the passage already in
# flight is unlikely to land past it. `settle()` covers the case where one does.
TICK_SECONDS = float(os.environ.get("SEEDMIND_TICK_SECONDS", "6.0"))
FE_GOVERNOR_MARGIN = 0.05
# Seeds created before the arc was rescaled still carry these; migrate them.
LEGACY_X, LEGACY_XY = 50_000_000, 500_000_000
# The three-stage arc shipped these; the fourth stage only adds Y between them.
PREV_X, PREV_XY = 50_000_000_000, 1_000_000_000_000
# The four-stage arc graduated at 5T; 5T is now mid-Academy.
PREV4_X, PREV4_XY = 50_000_000_000, 5_000_000_000_000
# RAM slider: a workspace floor, and a ceiling that is simply the host's RAM.
RAM_FLOOR_MB = 120
DEFAULT_RAM_MB = 120
# How long a retina request keeps the engine writing frames to disk.
RETINA_WATCH_S = 20.0
# The optional adaptive ceiling. A seed whose owner grants one (max_ram_mb)
# scales its own workspace between the floor and that ceiling as its working
# memory fills and its nights deepen. Zero means: stay on the floor, which is
# what keeps the default footprint safe on a phone.
RAM_ADAPT_MIN_MS = 4.0
RAM_ADAPT_STEP = 0.10      # only move the budget when it would move this much
# Autonomic digestion. Debt is the engine's own measurement; the threshold is
# the seed's own homeostatic one. The env cap lets a lab ask for the rhythm
# sooner, and can never make a seed more patient than it is.
DIGEST_THRESHOLD_CAP = float(os.environ.get("SEEDMIND_DIGEST_THRESHOLD", "0") or 0.0)
DIGEST_ROUNDS_MAX = int(os.environ.get("SEEDMIND_DIGEST_ROUNDS", "12"))
DIGEST_CLEAR_SHARE = 0.60   # debt must fall to this share of the threshold
DIGEST_FE_CLEAR = 0.35      # ... and free energy must be calm
DIGEST_COOLDOWN = 8.0       # seconds of ordinary reading between digests
DIGEST_CHAT_HOLD = 3.0      # a conversation holds the rhythm, never cancels it
# Graduation tapers synthetic feeding into quiet self-directed curiosity. The
# floor is not zero: a companion still reads what it is drawn to.
GRADUATE_TAPER_FROM = 0.25
GRADUATE_TAPER_TO = 0.10
GRADUATE_TAPER_TICKS = 40
# The desk a graduated seed keeps for itself: work and play.
DESK_AREAS = ("work", "play")
CHOICE_LOG_CAP = 500  # rolling UI log, not a learning limit
CORE_TIMEOUT = float(os.environ.get("SEEDMIND_CORE_TIMEOUT", "30"))
# Training and reply commands can legitimately run longer than a status call.
# Giving them room stops a big read batch from being killed at 30 s; the
# dashboard stays live from cached snapshots during the call.
HEAVY_TIMEOUT = max(CORE_TIMEOUT, float(os.environ.get("SEEDMIND_HEAVY_TIMEOUT", "180")))
HEAVY_CMDS = frozenset(("sleep", "nurture", "perceive", "ingest", "batch",
                        "predict_eval", "predict_raw", "contemplate", "mature",
                        "greet"))
# A lived exchange counts five times as much as a passage merely read, so a
# handful of greetings and answers can outweigh a shelf of encyclopedic prose.
DIALOGUE_WEIGHT = max(1, min(8, int(os.environ.get("SEEDMIND_DIALOGUE_WEIGHT", "5"))))
# A staged diet: first it learns to talk, then it learns from what it read.
# Dialogue pairs from the corpus (or from chat, when the speaking region
# answered) feed the speaking region directly; digested concept lines are held
# back until the talk stage is established. The stage is crossed once the
# speaking region has learned TALK_PAIRS_READY dialogue pairs, or once it has
# already learned TALK_TOKENS_READY tokens (an older seed, or one that has
# talked a lot). Priors alone land around 70k speaking tokens.
TALK_PAIRS_READY = 24
TALK_TOKENS_READY = 80_000
TALK_PAIR_WEIGHT = 1
MAX_TALK_PAIRS_PER_DOC = 1
PURE_REPLY_SOURCES = ("predict", "code", "fold")
# The first lesson is a one-off, heavier pass; a call that may trigger it is
# allowed to take longer than an ordinary engine command.
PRIOR_TIMEOUT = max(CORE_TIMEOUT, 180.0)
# Self-questioning: definition-shaped sentences in what the seed read become
# question/answer pairs it learns from (the speaking region, never a reply).
SELF_QA_PER_DOC = 1
SELF_QA_WEIGHT = 1
# Each page the live stream teaches is followed by a few core lessons, so new
# reading adds to what the seed can say instead of overwriting it.
CORE_REPLAY_PER_DOC = int(os.environ.get("SEEDMIND_CORE_REPLAY", "8"))
# Live lessons are trained as one weighted batch: gradients are accumulated over
# the new material and its replay together and applied in a single gentle step.
LIVE_BATCH_EPOCHS = max(1, min(4, int(os.environ.get("SEEDMIND_BATCH_EPOCHS", "1"))))
_CORE_REPLAY_CACHE: list[str] | None = None
_CORE_REPLAY_I = 0


def core_replay_pairs() -> list[str]:
    """The shipped core lessons, kept for replay while the seed reads new text.

    The files are interleaved and then shuffled with a fixed seed, so every
    replay slice mixes small-talk, first-book facts and everyday paraphrases.
    Reading them in file order spent a whole session on one slice and let the
    rest of the speech drift.
    """
    global _CORE_REPLAY_CACHE
    if _CORE_REPLAY_CACHE is None:
        sources: list[list[str]] = []
        for name in ("core.txt", "firstbook.txt", "worldbook.txt"):
            path = ROOT / "data" / "corpus" / name
            if not path.is_file():
                continue
            sources.append(digest_mod.extract_dialogue(
                path.read_text(encoding="utf-8", errors="replace")))
        pairs: list[str] = []
        i = 0
        while any(i < len(s) for s in sources):
            for s in sources:
                if i < len(s):
                    pairs.append(s[i])
            i += 1
        random.Random(20261223).shuffle(pairs)
        _CORE_REPLAY_CACHE = pairs
    return _CORE_REPLAY_CACHE
# The unseen scoreboard is re-run at most this often (seconds) the first time
# after the talk stage opens, and then while it keeps learning.
# The unseen scoreboard is expensive (138 probes, each a real decode). It
# runs on its own read-only sidecar so it never holds the seed lock; on a
# slower machine it is spaced out a little more.
PROBE_EVERY = max(30.0, float(os.environ.get("SEEDMIND_PROBE_EVERY", "1800")))
# A person saying "no, ..." or "actually, ..." is contradicting the last answer:
# that is a thick drip in the belief layer, not an ordinary turn.
CORRECTION_RE = re.compile(
    r"^\s*(?:no\b|nope\b|wrong\b|incorrect\b|actually\b|not true\b|that'?s (?:not|wrong)|"
    r"you(?:'re| are) wrong\b)", re.I)


def split_pair(text: str) -> tuple[str, str]:
    """The question and answer halves of one dialogue lesson, or (\"\", \"\")."""
    t = " ".join(str(text or "").split())
    i = t.find("?")
    if i < 0 or i > 240:
        return "", ""
    q, a = t[: i + 1].strip(), t[i + 1:].strip()
    if len(q) < 5 or len(a) < 3:
        return "", ""
    return q, a[:600]


# The beginner internet diet: while the speaking region is still young (fewer
# thinking tokens than this), web reading comes from Simple English Wikipedia,
# whose short plain sentences are what a beginner can actually digest. After
# that the ordinary diet (full Wikipedia, Wikibooks, arXiv, docs) resumes.
SIMPLE_FEED_TOKENS = 1_000_000
# Cortex disk budget: 10 GB by default, custom above that, bounded only by the
# free space of the drive the user picks.
DEFAULT_CORTEX_MAX = int(os.environ.get("SEEDMIND_CORTEX_MAX", "10000000000"))
CORTEX_MIN_BUDGET = 256 * 1024 * 1024
BOND_RETURN_GAP = 1800  # seconds away before a visit counts as a return

STAGE_META = {
    0: ("womb", "\U0001f95a", "Protected nurture"),
    1: ("child", "\U0001f331", "Early childhood"),
    2: ("academy", "\U0001f3db", "Custom Academy"),
    3: ("graduated", "\u2728", "Graduated companion"),
}

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".mmap": "application/octet-stream",
    ".zip": "application/zip",
}


def now() -> float:
    return time.time()


def log(msg: str) -> None:
    print(f"[seedmind] {msg}", flush=True)


# ------------------------------------------------------- the network itself
# A seed that is offline with nothing left to read has nothing to do: a tick
# would only repeat what it already knows. The probe is cached so the growth
# loop never pays for a socket on every tick, and both directions can be forced
# from the environment so a test never depends on a real network.
_NET = {"at": 0.0, "up": True, "forced": None}
NET_PROBE_SECONDS = 15.0
# How often a paused seed checks whether local material has appeared.
IDLE_PROBE_SECONDS = 6.0


def _forced_net() -> bool | None:
    for key, value in (("SEEDMIND_OFFLINE", False), ("SEEDMIND_ONLINE", True)):
        raw = os.environ.get(key, "").strip().lower()
        if raw in ("1", "true", "yes", "on"):
            return value
    if TEST_MODE:
        return True
    return None


def online_now(probe: bool = True) -> bool:
    """Is there a network? Cached, forced by env, and never guessed twice."""
    forced = _forced_net()
    if forced is not None:
        _NET["forced"] = forced
        _NET["up"] = forced
        return forced
    if not probe:
        return _NET["up"]
    t = time.monotonic()
    if t - _NET["at"] < NET_PROBE_SECONDS:
        return _NET["up"]
    up = False
    try:
        with socket.create_connection(("1.1.1.1", 443), timeout=0.6):
            up = True
    except OSError:
        up = False
    _NET["at"] = t
    _NET["up"] = up
    return up


# --------------------------------------------------------------- event bus
class Bus:
    def __init__(self) -> None:
        self._subs: dict[str, list[queue.Queue]] = {}
        self._lock = threading.Lock()

    def subscribe(self, sid: str) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            self._subs.setdefault(sid, []).append(q)
        return q

    def unsubscribe(self, sid: str, q: queue.Queue) -> None:
        with self._lock:
            subs = self._subs.get(sid, [])
            if q in subs:
                subs.remove(q)
            if not subs:
                self._subs.pop(sid, None)

    def emit(self, sid: str, kind: str, data: dict) -> None:
        item = {"kind": kind, "data": data, "t": now()}
        with self._lock:
            subs = list(self._subs.get(sid, []))
        for q in subs:
            try:
                q.put_nowait(item)
            except queue.Full:
                pass


BUS = Bus()


def physical_cores() -> int:
    """Count real cores, not hyper-threads; old laptops list 4 CPUs for 2."""
    try:
        ids = set()
        for topo in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology"):
            pkg = (topo / "physical_package_id").read_text().strip()
            core = (topo / "core_id").read_text().strip()
            ids.add((pkg, core))
        if ids:
            return max(1, len(ids))
    except OSError:
        pass
    try:
        return max(1, int(os.cpu_count() or 1))
    except Exception:
        return 1


# ------------------------------------------------------------- core client
class CoreError(RuntimeError):
    pass


class Core:
    """One seedmind-core process speaking JSONL over stdin/stdout."""

    def __init__(self, state_path: Path, seed: int, cortex_path: Path | None = None,
                 cortex_max: int | None = None, sidecar: bool = False,
                 bridge_dir: Path | str | None = None, threads: int | None = None) -> None:
        self.state_path = state_path
        argv = [str(CORE), "--state", str(state_path), "--seed", str(seed), "--serve"]
        if cortex_path:
            argv += ["--cortex", str(cortex_path)]
        if cortex_max:
            argv += ["--cortex-max", str(int(cortex_max))]
        # A newborn seed is born from the shared birth prior when one has been
        # placed at runtime/priors/birth.prior (or named by
        # SEEDMIND_PREDICT_PRIOR). The engine only reads it when its region
        # holds no model yet, so seeds that already lived are never reset.
        env = dict(os.environ)
        # On small machines OpenMP's default (every logical CPU) oversubscribes
        # two cores with four threads and slows both the model and the UI.
        # Real cores are the useful width; sidecars can ask for fewer still.
        if threads is not None:
            env["OMP_NUM_THREADS"] = str(max(1, int(threads)))
        else:
            env.setdefault("OMP_NUM_THREADS", str(max(1, min(4, physical_cores()))))
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        # The living seed has one mind: the cortex. Turns go straight from
        # text to the speaking region and back. Mentalese and the legacy
        # organs stay out of the live path unless an operator opts out.
        env.setdefault("SEEDMIND_CORTEX_ONLY", "1")
        if sidecar:
            # A read-only measuring copy: maps the same brain and cortex with
            # private pages so it can read the live state but never change
            # or sync the seed's files.
            env["SEEDMIND_CORE_SIDECAR"] = "1"
            env["SEEDMIND_PARK"] = "0"
            if bridge_dir is not None:
                env["SEEDMIND_BRIDGE_DIR"] = str(bridge_dir)
            else:
                env["SEEDMIND_BRIDGE"] = "0"
        # The predictor's float32 working set lives in a disk bridge file next
        # to the seed, so idle pages go back to disk and only the active core
        # stays in RAM.
        env.setdefault("SEEDMIND_BRIDGE_DIR", str(self.state_path.parent))
        if not env.get("SEEDMIND_PREDICT_PRIOR", "").strip():
            prior = RUNTIME / "priors" / "birth.prior"
            if prior.is_file():
                env["SEEDMIND_PREDICT_PRIOR"] = str(prior)
        # stderr goes to a temp file, never a pipe: an undrained pipe fills and
        # wedges the engine mid-command.
        self._err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._err,
            text=True,
            encoding="utf-8",
            errors="replace",   # a byte-capped buffer must never kill the pipe
            bufsize=1,
            env=env,
        )
        self.lock = threading.RLock()

    def alive(self) -> bool:
        return self.proc.poll() is None

    def _expire(self) -> None:
        try:
            self.proc.kill()
        except Exception:
            pass

    def _stderr_tail(self, limit: int = 400) -> str:
        try:
            self._err.flush()
            self._err.seek(0)
            return self._err.read()[-limit:].decode("utf-8", "replace")
        except Exception:
            return ""

    def call(self, timeout: float | None = None, **payload) -> dict:
        with self.lock:
            if not self.alive():
                raise CoreError(f"core process is not running: {self._stderr_tail()}")
            if timeout is None and str(payload.get("cmd") or "") in HEAVY_CMDS:
                timeout = HEAVY_TIMEOUT
            assert self.proc.stdin and self.proc.stdout
            _t_call = time.monotonic()
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            # A wedged core must surface as an error, never as a frozen UI:
            # readline() on a pipe has no timeout of its own. A call that may
            # trigger the first lesson (a one-off training pass) gets longer.
            watchdog = threading.Timer(timeout if timeout else CORE_TIMEOUT, self._expire)
            watchdog.daemon = True
            watchdog.start()
            try:
                line = self.proc.stdout.readline()
            finally:
                watchdog.cancel()
            _dt_call = time.monotonic() - _t_call
            if _dt_call >= 15.0:
                log(f"slow core command {payload.get('cmd', '?')}: {_dt_call:.1f}s")
            if not line:
                raise CoreError("core closed the pipe")
            out = json.loads(line)
            if not out.get("ok", False):
                raise CoreError(str(out.get("error", "core error")))
            return out

    def close(self) -> None:
        try:
            if self.alive():
                self.call(cmd="quit")
        except Exception:
            pass
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(timeout=2)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        try:
            self._err.close()
        except Exception:
            pass


# --------------------------------------------------------------- portability
def _zip_member_ok(name: str) -> bool:
    """No traversal, no absolute members, no backslash tricks."""
    if not name or name.startswith("/") or "\\" in name:
        return False
    if re.match(r"^[A-Za-z]:", name):
        return False
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return False
    return True


def _archive_rel_ok(rel: str) -> bool:
    if rel in ARCHIVE_ROOT_FILES or rel == "cortex.mmap":
        return True
    head = rel.split("/", 1)[0]
    return head in ARCHIVE_DIRS and "/" in rel


def _archive_root(names: list[str]) -> str:
    """The single folder the exporter wrapped the seed in, or ''."""
    metas = [n for n in names if n.rsplit("/", 1)[-1] == "seed_meta.json"]
    if not metas:
        raise ValueError("seed_meta.json missing from the archive")
    meta_name = min(metas, key=len)
    return meta_name.rsplit("/", 1)[0] + "/" if "/" in meta_name else ""


def relocate_seed_paths(meta: dict, dest: Path) -> None:
    """Rewrite the paths that only meant something on the exporting device.

    A cortex parked in a Termux home, a state path, a creation root: each one
    now resolves to the imported seed's own folder when the archive carried the
    file, and is cleared when it did not, so the new host attaches immediately.
    """
    dest = Path(dest)
    cortex_here = (dest / "cortex.mmap").is_file()

    def fix(key: str, value: str) -> str:
        if not isinstance(value, str) or not value.strip() or not DEVICE_ABS.match(value):
            return value
        base = Path(value.replace("\\", "/")).name
        if key in ("cortex_dir", "dir"):
            return str(dest)
        if key == "cortex_path":
            return str(dest / "cortex.mmap") if cortex_here else ""
        if base and (dest / base).is_file():
            return str(dest / base)
        if base.endswith((".mmap", ".lex", ".json")) or base.startswith("seedmind-"):
            return ""
        return value

    def walk(node) -> None:
        if isinstance(node, dict):
            for k, v in list(node.items()):
                if isinstance(v, str) and (k in PATH_KEYS
                                           or k.endswith(("_path", "_dir", "_file", "_root"))):
                    node[k] = fix(k, v)
                elif isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    walk(v)

    walk(meta)


def import_archive(source) -> "Seed":
    """Rebuild a seed from a portable archive on this device.

    `source` is the zip bytes or an open binary file: a large upload is
    streamed to a temp file so the server's own RAM stays flat.
    """
    try:
        zf = zipfile.ZipFile(io.BytesIO(source) if isinstance(source, (bytes, bytearray))
                             else source)
    except zipfile.BadZipFile as exc:
        raise ValueError("not a zip archive") from exc
    with zf:
        bad = zf.testzip()
        if bad:
            raise ValueError(f"corrupt archive member: {bad}")
        infos = [i for i in zf.infolist() if not i.is_dir()]
        names = [i.filename for i in infos]
        if not names:
            raise ValueError("empty archive")
        unpacked = sum(int(i.file_size) for i in infos)
        if unpacked > IMPORT_MAX_BYTES:
            raise ValueError("archive expands past the import size limit")
        for n in names:
            if not _zip_member_ok(n):
                raise ValueError(f"unsafe path in archive: {n}")
        root = _archive_root(names)
        rels: dict[str, str] = {}
        for n in names:
            rel = n[len(root):] if root and n.startswith(root) else ("" if root else n)
            if rel:
                rels[rel] = n
        if "seed_meta.json" not in rels:
            raise ValueError("seed_meta.json missing from the archive")
        if "brain.mmap" not in rels:
            raise ValueError("brain.mmap missing from the archive")
        try:
            meta = json.loads(zf.read(rels["seed_meta.json"]).decode("utf-8"))
        except Exception as exc:
            raise ValueError("seed_meta.json is not readable JSON") from exc
        if not isinstance(meta, dict):
            raise ValueError("seed_meta.json is not an object")

        old_id = str(meta.get("id") or "")
        reuse = bool(re.fullmatch(r"[0-9a-f]{6,32}", old_id)) and not (SEEDS_DIR / old_id).exists()
        sid = old_id if reuse else uuid.uuid4().hex[:10]
        dest = SEEDS_DIR / sid
        dest.mkdir(parents=True, exist_ok=True)
        base = dest.resolve()
        carried = False
        try:
            for rel, member in rels.items():
                if not _archive_rel_ok(rel):
                    continue
                target = (dest / rel).resolve()
                if base not in target.parents:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
                if rel == "cortex.mmap":
                    carried = True
        except Exception:
            # A half-written seed is worse than none: never register it.
            shutil.rmtree(dest, ignore_errors=True)
            raise

    relocate_seed_paths(meta, dest)
    if carried:
        meta["cortex_path"] = str(dest / "cortex.mmap")
    meta["id"] = sid
    meta["imported"] = {"at": now(), "from": old_id or None, "device_paths_rewritten": True}
    if not str(meta.get("name") or "").strip():
        meta["name"] = "Seed"
    fsutil.atomic_write_json(dest / "seed_meta.json", meta)

    seed = Seed(sid, meta)
    seed.save()
    seed.start()
    with MANAGER.lock:
        MANAGER.seeds[sid] = seed
    log(f"imported seed {sid} '{meta.get('name')}'" + ("" if reuse else f" (was {old_id or '?'})"))
    return seed


def _multipart_file(body: bytes, ctype: str) -> bytes | None:
    """The first uploaded file out of a multipart/form-data body."""
    m = re.search(r'boundary="?([^";]+)"?', ctype)
    if not m:
        return None
    boundary = b"--" + m.group(1).strip().encode("utf-8", "replace")
    for part in body.split(boundary):
        if b"\r\n\r\n" not in part:
            continue
        head, _, data = part.partition(b"\r\n\r\n")
        if b"filename=" not in head:
            continue
        if data.endswith(b"\r\n"):
            data = data[:-2]
        if data:
            return data
    return None


# -------------------------------------------------------------------- seed
def seed_meta_defaults(sid: str, name: str = "Seed") -> dict:
    """Everything a seed_meta.json is expected to carry today."""
    return {
        "id": sid,
        "name": (name or "Seed").strip()[:40] or "Seed",
        "created": now(),
        "seed_value": int.from_bytes(os.urandom(6), "big"),
        "x_params": DEFAULT_X,
        "y_params": DEFAULT_Y,
        "xy_params": DEFAULT_XY,
        "z_params": DEFAULT_Z,
        "stage": 0,
        "params": 1_000_000,
        "coined": 0,
        "lex_count": 1,
        "choices": [],
        "milestones": [],
        "milestone_stage": 0,
        "creations": [],
        "cursor_womb": 0,
        "cursor_pathway": 0,
        "paused": False,
        "cortex_max": DEFAULT_CORTEX_MAX,
        "cortex_path": "",
        "invention": True,
        "inventions": [],
        "organogenesis": True,
        "organs_grown": 0,
        "organogenesis_nights": 0,
        "organs_self": [],
        "auto_pause_offline": True,
        # Growth stops before the disk is full, not after: 500 MB is enough for
        # a night of consolidation on a phone.
        "auto_pause_disk": True,
        "min_free_disk_mb": 500,
        "ram_mb": DEFAULT_RAM_MB,
        # Adaptive RAM is on from birth: the seed may scale up to half of the
        # RAM the host reports free right now, and the floor still holds it
        # at 120 MB when there is nothing to carry.
        "max_ram_mb": auto_ram_ceiling(),
        "entity_enabled": True,
        "last_active": 0.0,
    }


def normalize_meta(meta: dict, sid: str) -> tuple[dict, bool]:
    """Lift any older or partial seed_meta.json onto today's schema.

    A checkpoint written by an older binary is missing keys this one reads;
    one written while the disk was full may be half a file. Neither is a
    reason to lose the seed, so every gap is filled with the default it had
    before the field existed, and the file is written back repaired."""
    changed = False
    base = seed_meta_defaults(sid, str(meta.get("name") or "Seed"))
    for key, value in base.items():
        if key not in meta:
            meta[key] = value
            changed = True
    meta["id"] = sid
    name = str(meta.get("name") or "Seed").strip()[:40]
    meta["name"] = name or "Seed"
    for key in ("params", "x_params", "y_params", "xy_params", "z_params", "coined",
                "lex_count", "cursor_womb", "cursor_pathway", "cortex_max",
                "milestone_stage", "seed_value", "min_free_disk_mb"):
        try:
            meta[key] = int(meta.get(key) or base[key])
        except (TypeError, ValueError):
            meta[key] = base[key]
            changed = True
    meta["min_free_disk_mb"] = max(0, min(1_000_000, int(meta.get("min_free_disk_mb") or 0)))
    try:
        meta["stage"] = max(0, min(len(STAGE_META) - 1, int(meta.get("stage") or 0)))
    except (TypeError, ValueError):
        meta["stage"] = 0
        changed = True
    for key in ("choices", "milestones", "creations", "inventions"):
        if not isinstance(meta.get(key), list):
            meta[key] = list(base[key])
            changed = True
    if not isinstance(meta.get("desk"), dict):
        meta["desk"] = {"ready": False, "since": 0}
        changed = True
    if migrate_defaults(meta):
        changed = True
    return meta, changed


def migrate_defaults(meta: dict) -> bool:
    """Lift an old seed onto the four-stage arc.

    Only untouched defaults are moved: a threshold the user chose on purpose
    is left exactly where they put it. The three-stage arc had no Y, so it is
    inserted at 1T and graduation moves out to 5T.
    """
    try:
        x = int(meta.get("x_params") or 0)
        xy = int(meta.get("xy_params") or 0)
    except (TypeError, ValueError):
        x = xy = 0
    moved = False
    if (x, xy) == (LEGACY_X, LEGACY_XY):
        meta["x_params"] = DEFAULT_X
        meta["xy_params"] = DEFAULT_XY
        meta["migrated_from"] = "50M/500M"
        moved = True
    elif (x, xy) == (PREV_X, PREV_XY):
        meta["xy_params"] = DEFAULT_XY
        meta["migrated_from"] = "50B/1T three-stage arc"
        moved = True
    elif (x, xy) == (PREV4_X, PREV4_XY):
        # 5T used to mean graduation. It is now mid-Academy, so the seed keeps
        # its whole history and simply has more growing to do.
        meta["xy_params"] = DEFAULT_XY
        meta["migrated_from"] = "5T graduation"
        moved = True
    if int(meta.get("z_params") or 0) in (0, PREV4_XY):
        meta["z_params"] = DEFAULT_Z
        moved = True
    if "y_params" not in meta or int(meta.get("y_params") or 0) <= int(meta["x_params"]):
        meta["y_params"] = DEFAULT_Y
        moved = True
    repair_thresholds(meta)
    return moved


# An invented symbol as it reaches the boundary: a ligature, a box mark, or a
# three-character code like "W6f." or "Sz1.". The engine translates these
# before it speaks; this is the boundary that guarantees it.
_GLYPH_CODE = re.compile(r"^[A-Z][0-9][A-Za-z]?$|^[A-Z][A-Za-z][0-9]$")


def is_symbol_token(word: str) -> bool:
    """True when a token is one of the seed's own symbols, not a word."""
    core = word.strip(".,!?;:")
    if not core:
        return False
    if any(ord(ch) > 127 for ch in core):
        return True
    return bool(_GLYPH_CODE.match(core))


def spoken_reply(text: str) -> str:
    """The reply as it is spoken: an invented symbol never opens it.

    Mentalese belongs in the thought stream, the lexicon and the bond. If a
    composer ever leaks a symbol into the spoken sentence, it is dropped here
    rather than shown as the first thing a person reads."""
    words = str(text or "").strip().split()
    while words and is_symbol_token(words[0]):
        words.pop(0)
    out = " ".join(words).strip()
    if not out:
        # A composer that produced nothing but symbols is decoded further in,
        # never answered with a canned noise: the seed always says its piece.
        return str(text or "").strip()
    return out[0].upper() + out[1:]


# --- babble check ----------------------------------------------------------
# A small speaking region answers prompts it was never taught with word-shaped
# noise ("Ot Is meds defind meds..."). That babble is honestly what the model
# produced, so it is shown; but it must never be filed back as dialogue, where
# it would drill noise into the region that is learning language. The check
# itself lives in probes.py, beside the unseen scoreboard that also uses it.
_WORD = probes_mod.WORD
BABBLE_KNOWN_RATIO = probes_mod.BABBLE_KNOWN_RATIO
speech_like = probes_mod.speech_like

_COUNT_UNITS = {"k": 10**3, "m": 10**6, "b": 10**9, "t": 10**12, "q": 10**15}


def human_params(n: int) -> str:
    """60_100_000_000 -> "60.1B", for filenames and banners."""
    n = max(0, int(n))
    for cut, suffix in ((10**15, "Q"), (10**12, "T"), (10**9, "B"), (10**6, "M"),
                        (10**3, "K")):
        if n >= cut:
            v = n / cut
            return f"{v:.1f}{suffix}" if v < 100 else f"{v:.0f}{suffix}"
    return str(n)


# What travels in a portable seed archive, and what a seed owns on disk.
ARCHIVE_ROOT_FILES = ("brain.mmap", "mentalese.lex", "bond_state.json", "seed_meta.json")
# The finest region grid the eye grows into: 256x192 on a wide workspace,
# 128x96 on a phone-sized one. Anything coarser is upsampled by the engine, so
# an older client keeps working.
VISION_CELLS_MAX = 256 * 192
ARCHIVE_DIRS = ("creations", "library", "organs", "desk", "living", "training")
# An import is streamed to disk, so this bounds the archive, not the RAM.
IMPORT_MAX_BYTES = int(os.environ.get("SEEDMIND_IMPORT_MAX", str(4 * 1024**3)))
# A path written on another device: POSIX absolute, a Windows drive, or ~.
DEVICE_ABS = re.compile(r"^(?:/|~[\\/]|[A-Za-z]:[\\/])")
PATH_KEYS = ("cortex_path", "cortex_dir", "state_path", "brain_path", "cortex_file",
             "dir", "root", "data_dir")


def parse_count(value, default: int = 0) -> int:
    """Read 50B / 1T / 100T / 1Q / 5e14 / raw digits into a parameter count."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value or "").strip().lower().replace(",", "").replace("_", "").replace(" ", "")
    if not text:
        return default
    mult = 1
    if text[-1] in _COUNT_UNITS:
        mult = _COUNT_UNITS[text[-1]]
        text = text[:-1]
    try:
        return int(round(float(text) * mult))
    except ValueError:
        return default


def recommended_pace(mb: int) -> float:
    """The pace this much workspace carries at 1:1 without skipping a loop."""
    for floor, pace in PACE_LADDER:
        if mb >= floor:
            return pace
    return 1.0


def repair_thresholds(meta: dict) -> None:
    """Keep X < Y < XY <= Z, whatever the caller asked for."""
    x = max(1_000_000, min(int(meta.get("x_params") or DEFAULT_X), ARC_CEILING))
    xy = max(x + 2, min(int(meta.get("xy_params") or DEFAULT_XY), ARC_CEILING))
    y = int(meta.get("y_params") or 0)
    if not (x < y < xy):
        y = int(round(math.sqrt(float(x) * float(xy))))
        if y <= x:
            y = x + 1
        if y >= xy:
            y = xy - 1
    # Forging stays shut for the whole academy: a seed does not write its own
    # tools while it is still being taught.
    z = max(xy, min(int(meta.get("z_params") or DEFAULT_Z), ARC_CEILING))
    meta["x_params"], meta["y_params"], meta["xy_params"] = x, y, xy
    meta["z_params"] = z


class Seed:
    def __init__(self, sid: str, meta: dict) -> None:
        self.id = sid
        self.dir = SEEDS_DIR / sid
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "creations").mkdir(exist_ok=True)
        for area in DESK_AREAS:
            (self.dir / "desk" / area).mkdir(parents=True, exist_ok=True)
        self.meta = meta
        self.deleted = False          # once true, nothing may write it back
        self.core: Core | None = None
        self.lock = threading.RLock()
        # Saves are serialised per seed and staged under a unique name, so the
        # auto-grow loop and an HTTP handler never fight over one temp file.
        self._save_lock = threading.RLock()
        self._last_config = None
        self._offline_paused = False
        self._offline_since = 0.0
        self._disk_paused = False
        self._disk_since = 0.0
        self._idle_probe_at = 0.0
        self._idle_probe_new = 0
        self._last_sleep_emit = 0.0
        self._sleep_until = 0.0
        self._sleep_started = 0.0
        self._sleep_depth = 0.0
        self._sleep_passes = 0
        self._sleep_blocks = 2
        self._sleep_gap_ms = 0.0
        self._sleep_share = 0.35
        self._awake_since = now()
        self._wake_notes = []
        self._last_invent = 0.0
        self._last_lex_write = 0.0
        self._tick = 0
        self._fe_guard = False       # free-energy entropy governor
        self._fe_guard_since = 0.0
        self._reflections = 0        # contemplation waves run this life
        self._settles = 0            # extra waves spent settling a hot batch
        self._fed_last = 0           # passages read on the last tick
        self._sleep_pending = False  # a night that has not consolidated yet
        self._sleep_tries = 0        # how often that night has been retried
        self._stranger_announced = False
        self._web_busy = False
        self._parent_lock = threading.Lock()
        self.organs = organs.Organs(self.dir)
        self.web = organs.WEB
        # The training stream: web crawler, local corpora and packs, deduped
        # and mixed by domain. It is the seed's only source of text.
        self.library = pathway.Library(self.dir / "library")
        self.stream = stream_mod.Stream(self.dir / "stream", self.library)
        # The gate between raw reading (study region) and speech (base region):
        # received documents are queued, compressed to concept lines, and only
        # those lines are allowed to train the speaking weights.
        self.gate = digest_mod.DigestGate(self.meta.get("gate"))
        # The chocolate drip: answers as a layer that hardens with every
        # confirmation and reflows when an answer is falsified. It never
        # speaks; it is what the seed holds, not a reply template.
        self.drip = drip_mod.DripLayer(self.meta.get("drip"))
        # The shipped corpora are real documents, and they are the first thing
        # a seed reads offline. They are ordinary local paths: the companion can
        # remove them like any other.
        for shipped in (ROOT / "data" / "corpus", ROOT / "data" / "code"):
            if shipped.is_dir() and str(shipped) not in self.stream.paths:
                self.stream.paths.append(str(shipped))
        # The words the seed has actually read. Used only to tell speech from
        # babble when deciding what may be taught back as dialogue.
        self._vocab: set[str] = set()
        for shipped in (ROOT / "data" / "corpus", ROOT / "data" / "code"):
            if not shipped.is_dir():
                continue
            for p in sorted(shipped.glob("*.txt")):
                try:
                    self._note_vocab(p.read_text(encoding="utf-8", errors="replace"))
                except OSError:
                    pass
        self.tutor = tutor_mod.Tutor(pool=TUTOR_POOL,
                                     path=self.dir / "tutor.json")
        # The self: one persistent chooser with moods, goals and two memory
        # books. SeedNet is still the mouth; this is the "who" around it.
        self.entity = Entity(self.dir / "entity", seed_id=sid,
                             seed=int(self.meta.get("seed_value", 1) or 1))
        self._entity_last_consolidate = 0.0
        self._entity_last_study = 0.0
        self.meta.setdefault("entity_enabled", True)
        # The living loop: one stream of attended moments around the same
        # voice. It runs on real time, with no prompt and no task list.
        self.living = living_mod.LivingLoop(
            self.dir / "living", seed=int(self.meta.get("seed_value", 1) or 1),
            max_read_text=LIVING_READ_TEXT, read_batch=LIVING_READ_BATCH)
        self._living_last = 0.0
        self._report_last_beat = -1
        self._report_next_beat = -1
        self._report_last: dict = {}
        try:
            latest = self.dir / "training" / "latest.json"
            if latest.is_file():
                rec = json.loads(latest.read_text(encoding="utf-8"))
                if isinstance(rec, dict):
                    self._report_last = rec
                self._report_last_beat = int(self._report_last.get("beat", -1))
        except Exception:
            pass
        self._report_t0 = time.time()
        self._report_holdout: list[str] | None = None
        self._report_lock = threading.Lock()
        self._report_running = False
        self._report_thread: threading.Thread | None = None
        self._report_phase = ""
        self._report_beat = -1
        self._report_started = 0.0
        self._chat_busy = False
        self._ram_pending = 0
        self._last_status: dict | None = None
        self._last_snapshot: dict | None = None
        self._last_entity: dict | None = None
        self._train_lock = threading.RLock()
        self._train_busy = False
        self._living_busy = False
        self._unseen_running = False
        self._unseen_thread: threading.Thread | None = None
        self._stream_busy = False
        self._stream_thread: threading.Thread | None = None
        self._tutor_lock = threading.Lock()
        self._last_crawl = 0.0
        self._last_local = 0.0
        # The autonomic rhythm: a digest is a phase of life, not a button.
        self._digesting = False
        self._digest_started = 0.0
        self._digest_rounds = 0
        self._digest_count = 0
        self._digest_cooldown_until = 0.0
        self._digest_resume_at = 0.0
        self._digest_debt_before = 0.0
        self._digest_core_before = 0.0
        self._digest_core_prev = 0.0
        self._digest_target = 0.0
        self._digest_milestone = 0
        self._digest_last: dict = {}
        # Graduation: the tick the taper began, and the desk it keeps.
        self._graduated_tick = 0
        self._desk_ready = False
        self._desk_cache: dict = {}
        self._desk_at = 0.0
        self._last_ram_adapt = 0.0
        self.meta.setdefault("cortex_max", DEFAULT_CORTEX_MAX)
        self.meta.setdefault("cortex_path", "")
        self.meta.setdefault("invention", True)
        self.meta.setdefault("inventions", [])
        self.meta.setdefault("pace", DEFAULT_PACE)
        self.meta.setdefault("feed_window", [])
        self.meta.setdefault("ram_mb", DEFAULT_RAM_MB)
        self.meta.setdefault("max_ram_mb", 0)      # 0 = stay on the floor
        self.meta.setdefault("device_mode", "auto")
        self.meta.setdefault("desk", {"ready": False, "since": 0})
        migrate_defaults(self.meta)
        self.meta.setdefault(
            "sensors",
            {"mic_permission": sensors.PERM_AUTO, "cam_permission": sensors.PERM_AUTO,
             "mic_live": False, "cam_live": False},
        )
        self.bond = self._load_bond()

    # -- persistence ------------------------------------------------------
    @property
    def meta_path(self) -> Path:
        return self.dir / "seed_meta.json"

    @property
    def brain_path(self) -> Path:
        return self.dir / "brain.mmap"

    @property
    def cortex_file(self) -> Path:
        custom = str(self.meta.get("cortex_path") or "").strip()
        return Path(custom) if custom else self.dir / "cortex.mmap"

    @property
    def bond_path(self) -> Path:
        return self.dir / "bond_state.json"

    def _load_bond(self) -> dict:
        base = {
            "callsign": "",
            "warmth": 0.35,
            "trust": 0.30,
            "sessions": 0,
            "last_seen": 0.0,
            "shared_glyphs": [],
            "projects": [],
            "voice": {},
            "created": now(),
        }
        try:
            data = json.loads(self.bond_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                base.update({k: data[k] for k in data if k in base})
                base["shared_glyphs"] = list(base.get("shared_glyphs") or [])[-80:]
                base["projects"] = list(base.get("projects") or [])[-40:]
        except Exception:
            pass
        return base

    def save_bond(self) -> None:
        if self.deleted:
            return
        with self._save_lock:
            fsutil.atomic_write_json(self.bond_path, self.bond)

    def save(self) -> None:
        if self.deleted:
            return
        with self._save_lock:
            if hasattr(self, "drip"):
                self.meta["drip"] = self.drip.state()
            fsutil.atomic_write_json(self.meta_path, self.meta)

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        if self.deleted:
            return
        with self.lock:
            if self.core and self.core.alive():
                return
            budget = int(self.meta.get("cortex_max", DEFAULT_CORTEX_MAX))
            # A new cortex file starts within the disk that is really free.
            # A grant larger than the free space makes the engine open no
            # cortex at all until a later tick shrinks it: the first beat then
            # runs without a predictor. Fit the birth budget up front.
            fresh = True
            try:
                fresh = not self.cortex_file.exists() or self.cortex_file.stat().st_size == 0
            except OSError:
                fresh = True
            if fresh:
                try:
                    free = shutil.disk_usage(self.cortex_file.parent).free
                except OSError:
                    free = 0
                if free:
                    fit = max(CORTEX_MIN_BUDGET, min(budget, int(free * 0.5)))
                    if fit < budget:
                        budget = fit
                        self.meta["cortex_max"] = fit
                        self._last_config = None
                        self.save()
            # Bridge files are per core process. One left behind by a killed
            # core is dead weight (tens of MB each) on a small device.
            self._cleanup_bridge_files()
            self.core = Core(
                self.brain_path,
                int(self.meta.get("seed_value", 1)),
                self.cortex_file,
                budget,
            )
            self._apply_config()
            self.restore_mass()
            self.sync_proprio()
            self.sync_bond()
            self.sync_voice()

    def restore_mass(self) -> None:
        """Give a rebuilt or lifted brain back the mass it had reached.

        The metadata is the record of how far a seed has grown; the arena is
        the record of what it has learned. A brain recreated after a layout
        change, or one that was never written, comes up newborn - so the size
        on file is handed to the engine before anything reads it. Mass is only
        ever restored upward: a mind that outgrew its file is not shrunk."""
        if not self.core:
            return
        try:
            want = int(self.meta.get("params") or 0)
            have = int(self.core.call(cmd="status").get("params") or 0)
            if want > have:
                st = self.core.call(cmd="setparams", params=want)
                self.sync_from(st, save=False)
                log(f"seed {self.id}: restored {want} parameters to a rebuilt brain")
        except CoreError as exc:  # pragma: no cover
            log(f"seed {self.id}: could not restore its mass ({exc})")

    def _cleanup_bridge_files(self) -> None:
        """Remove disk-bridge and report leftovers from dead processes."""
        try:
            for p in self.dir.glob("seedmind-bridge-*"):
                try:
                    if p.is_file():
                        p.unlink()
                except OSError:
                    pass
        except OSError:
            pass
        tdir = self.dir / "training"
        try:
            for p in tdir.glob("report-*"):
                try:
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    elif p.is_file():
                        p.unlink()
                except OSError:
                    pass
        except OSError:
            pass

    def stop(self) -> None:
        with self.lock:
            if self.core:
                self.core.close()
                self.core = None

    def close(self) -> None:
        """Release the engine and the world's own clock."""
        self.stop()
        try:
            try:
                self.stream.save()
            except Exception:
                pass
        except Exception:
            pass

    def wipe(self) -> bool:
        """Remove this seed from disk. Nothing of it may come back.

        The engine is closed first so no mapped page or open descriptor holds
        the folder alive, and a cortex the user pointed somewhere else is
        removed too: a checkpoint left behind is a seed waiting to return."""
        self.deleted = True
        paths = [self.dir]
        cortex = self.cortex_file
        try:
            inside = cortex.resolve().is_relative_to(self.dir.resolve())
        except (AttributeError, OSError):
            inside = str(cortex).startswith(str(self.dir))
        if not inside:
            paths.append(cortex)
        for path in paths:
            for attempt in range(3):
                try:
                    if path.is_dir():
                        shutil.rmtree(path)
                    elif path.exists():
                        path.unlink()
                    break
                except OSError as exc:
                    if attempt == 2:
                        log(f"could not remove {path}: {exc}")
                    time.sleep(0.1)
        return not self.dir.exists()

    def pace_gain(self, pace: float) -> float:
        """How much faster than 1x the seed lives.

        Below and at 1x the clock is honest: half pace means half the passages.
        Turbo is a lab mode, so it compounds - 5x runs about nine times the
        passages per second, which is what makes a full arc testable in
        minutes without changing the curve itself."""
        pace = max(0.0, float(pace))
        return pace if pace <= 1.0 else pace ** 1.4

    def pace_ceiling(self) -> float:
        """The fastest clock this seed's workspace can carry."""
        try:
            mb = int(self.meta.get("ram_mb", DEFAULT_RAM_MB))
        except (TypeError, ValueError):
            mb = DEFAULT_RAM_MB
        return PACE_WIDE_MAX if mb >= PACE_WIDE_RAM_MB else PACE_MAX

    def pace_recommended(self) -> float:
        try:
            mb = int(self.meta.get("ram_mb", DEFAULT_RAM_MB))
        except (TypeError, ValueError):
            mb = DEFAULT_RAM_MB
        return min(recommended_pace(mb), self.pace_ceiling())

    def pace(self) -> float:
        try:
            value = float(self.meta.get("pace", DEFAULT_PACE))
        except (TypeError, ValueError):
            value = DEFAULT_PACE
        return max(PACE_MIN, min(self.pace_ceiling(), value))

    def set_pace(self, value) -> float:
        try:
            pace = float(value)
        except (TypeError, ValueError):
            pace = DEFAULT_PACE
        pace = max(PACE_MIN, min(self.pace_ceiling(), pace))
        self.meta["pace"] = round(pace, 2)
        self.save()
        return pace

    def set_preset(self, ram_mb=None, pace=None) -> dict:
        """Apply a hardware preset: workspace first, then the pace it carries.

        Both sliders move together only because the user pressed a preset.
        Dragging either slider on its own still touches nothing else."""
        result = self.set_ram(ram_mb if ram_mb is not None else DEFAULT_RAM_MB)
        if pace is not None:
            before = self.pace()
            applied = self.set_pace(pace)
            result["pace"] = applied
            result["pace_clamped"] = applied != max(PACE_MIN, float(pace))
            result["pace_before"] = before
        result["preset"] = {"ram_mb": result["ram_mb"], "pace": self.pace(),
                            "recommended": self.pace_recommended()}
        return result

    def settle(self, cap: int = 8) -> int:
        """Think the mind back under its ceiling after a turbo batch crossed it.

        A contemplation wave is what a quiet minute is: it lowers free energy
        by about five per cent. Running a few here is the difference between
        'the brake is on' and 'the mind is calm again' at the end of the tick."""
        waves = 0
        for _ in range(cap):
            try:
                fe = float(self.core.call(cmd="status").get("free_energy", 0.0))  # type: ignore[union-attr]
            except CoreError:
                break
            if fe <= FE_GOVERNOR_HIGH:
                break
            self.contemplate()
            self._settles += 1
            waves += 1
        return waves

    def feeding_pace(self) -> float:
        """The pace feeding actually runs at, after the entropy governor.

        Reading faster than the mind can consolidate is what raises free
        energy, so the governor drops the batch back to 1x until a night has
        restored it. The user's chosen pace is untouched: it resumes on its
        own once the workspace is calm again."""
        pace = self.pace()
        return 1.0 if self._fe_guard else pace

    def _governor(self, st: dict) -> None:
        try:
            fe = float(st.get("free_energy", 0.0) or 0.0)
        except (TypeError, ValueError):
            return
        # Only turbo feeding can outrun consolidation; at or below 1x there is
        # nothing to throttle.
        if not self._fe_guard and fe > FE_GOVERNOR_HIGH and self.pace() > 1.0:
            self._fe_guard = True
            self._fe_guard_since = now()
            BUS.emit(self.id, "governor", {"active": True, "free_energy": round(fe, 3)})
        elif self._fe_guard and fe < FE_GOVERNOR_CLEAR:
            self._fe_guard = False
            self._fe_guard_since = 0.0
            BUS.emit(self.id, "governor", {"active": False, "free_energy": round(fe, 3)})

    def _apply_config(self) -> None:
        assert self.core
        cfg = (
            int(self.meta["x_params"]),
            int(self.meta["y_params"]),
            int(self.meta["xy_params"]),
            int(self.meta.get("cortex_max", DEFAULT_CORTEX_MAX)),
            int(self.meta.get("ram_mb", DEFAULT_RAM_MB)),
        )
        if cfg == self._last_config:
            return
        self.core.call(
            cmd="config",
            x_params=cfg[0],
            y_params=cfg[1],
            xy_params=cfg[2],
            cortex_max=cfg[3],
            ram_mb=cfg[4],
        )
        self._last_config = cfg

    # -- proprioception & bond -------------------------------------------
    def invention_level(self) -> int:
        return invention.level(
            int(self.meta.get("params", 0)),
            int(self.meta["x_params"]),
            int(self.meta["xy_params"]),
        )

    def sync_proprio(self) -> None:
        """Tell the Heart what its body and settings look like right now."""
        if not self.core or not self.core.alive():
            return
        params = int(self.meta.get("params", 0))
        x = int(self.meta["x_params"])
        z = int(self.meta.get("z_params", DEFAULT_Z))
        view = self.organs.summary(params, x, z, UPPER_ACADEMY)
        cortex = self.meta.get("cortex", {}) or {}
        lv = self.invention_level()
        pending = self.meta.get("pending_invention") or None
        senses = sensors.status(self.meta)
        try:
            self.core.call(
                cmd="proprio",
                cortex_budget=int(self.meta.get("cortex_max", DEFAULT_CORTEX_MAX)),
                cortex_used=int(cortex.get("disk_bytes", 0) or 0),
                cortex_awake=1 if cortex.get("awake") else 0,
                organs_tier={"locked": 0, "sandbox": 1, "open": 2}.get(view["tier"], 0),
                organs_unlocked=sum(1 for o in view["organs"] if o.get("enabled")),
                organs_total=len(view["organs"]),
                grow_paused=1 if self.meta.get("paused") else 0,
                invention_level=lv,
                invention_on=1 if self.meta.get("invention", True) else 0,
                pending_invention=1 if pending else 0,
                invention_title=str((pending or {}).get("title", ""))[:60],
                cortex_dir=str(self.cortex_file.parent),
                mic_connected=1 if senses["mic_connected"] else 0,
                mic_permission=senses["mic_permission"],
                mic_active=1 if senses["mic_active"] else 0,
                cam_connected=1 if senses["cam_connected"] else 0,
                cam_permission=senses["cam_permission"],
                cam_active=1 if senses["cam_active"] else 0,
            )
        except CoreError:
            return

    def sync_voice(self) -> None:
        """Re-install the enrolled voiceprint after a restart."""
        anchor = (self.bond.get("voice") or {}).get("print")
        if not anchor or not self.core or not self.core.alive():
            return
        try:
            self.core.call(cmd="bond_voice", print=anchor)
        except CoreError:
            return

    def sync_bond(self, returning: bool = False) -> None:
        if not self.core or not self.core.alive():
            return
        try:
            self.core.call(
                cmd="bond",
                name=str(self.bond.get("callsign", "")),
                warmth=float(self.bond.get("warmth", 0.35)),
                trust=float(self.bond.get("trust", 0.30)),
                sessions=int(self.bond.get("sessions", 0)),
                returning=1 if returning else 0,
            )
        except CoreError:
            return

    # -- senses -----------------------------------------------------------
    def social_view(self, senses: dict | None = None) -> dict:
        """The seed's own continuous judgement of the room.

        Nothing here is a mode: restraint is a float the engine computes from
        free energy, prosody tension, visitor pressure and bond resonance, and
        the reflection is the line it composed for itself.
        """
        if senses is None:
            senses = self.meta.get("senses") or {}
        social = senses.get("social") or {}
        audio = senses.get("audio") or {}
        vision = senses.get("vision") or {}
        return sensors.telemetry(social, audio, vision)

    def sensor_view(self) -> dict:
        return sensors.status(self.meta)

    def set_sensors(self, payload: dict) -> dict:
        with self.lock:
            st = self.meta.setdefault("sensors", {})
            for key in ("mic_permission", "cam_permission"):
                if key in payload:
                    try:
                        st[key] = max(0, min(2, int(payload[key])))
                    except (TypeError, ValueError):
                        pass
            for key in ("mic_live", "cam_live", "screen_live"):
                if key in payload:
                    st[key] = bool(payload[key])
            self.save()
            self.sync_proprio()
            return self.sensor_view()

    # -- the personal voiceprint -------------------------------------------
    def voice_view(self) -> dict:
        anchor = self.bond.get("voice") or {}
        live = self.meta.get("voice") or {}
        return {
            "enrolled": bool(anchor.get("print")),
            "at": anchor.get("at", 0),
            "source": anchor.get("source", ""),
            "role": live.get("role", "mic"),
            "similarity": round(float(live.get("similarity", 0.0)), 3),
            "bond_frames": int(live.get("bond_frames", 0)),
            "general_frames": int(live.get("general_frames", 0)),
            "practice_cycles": int(live.get("practice_cycles", 0)),
            "practice_syllables": int(live.get("practice_syllables", 0)),
            "last_heard": live.get("at", 0),
        }

    def enroll_voice(self, pcm_b64: str, rate: int = 16000, source: str = "enrolled") -> dict:
        """Anchor the personal voiceprint from the user's own microphone."""
        with self.lock:
            try:
                raw = base64.b64decode(pcm_b64 or "")
            except Exception:
                raise ValueError("invalid pcm")
            if sensors.energy(raw) < sensors.VOICE_MIN_RMS:
                raise ValueError("not enough voice in that sample")
            print_ = sensors.voiceprint(raw, int(rate) or 16000)
            if not print_:
                raise ValueError("could not read a timbre from that sample")
            self.bond["voice"] = {
                "print": print_,
                "at": now(),
                "rate": int(rate) or 16000,
                "source": source,
            }
            self.save_bond()
            self.meta["voice_calib"] = []
            self.start()
            self.core.call(cmd="bond_voice", print=print_)  # type: ignore[union-attr]
            self.meta["voice"] = {"role": "bond", "similarity": 1.0, "at": now()}
            self.save()
            BUS.emit(self.id, "bond_voice", self.voice_view())
            return self.voice_view()

    def clear_voice(self) -> dict:
        with self.lock:
            self.bond.pop("voice", None)
            self.meta["voice_calib"] = []
            self.save_bond()
            self.start()
            self.core.call(cmd="bond_voice", clear=1)  # type: ignore[union-attr]
            self.save()
            BUS.emit(self.id, "bond_voice", self.voice_view())
            return self.voice_view()

    def _maybe_enrol(self, frame) -> None:
        """A named companion with an always-on mic enrols on a stable voice."""
        if not frame or (self.bond.get("voice") or {}).get("print"):
            return
        if not str(self.bond.get("callsign") or "").strip():
            return
        if int(self.meta.get("sensors", {}).get("mic_permission", 0)) != sensors.PERM_ALWAYS:
            return
        calib = list(self.meta.get("voice_calib") or [])
        if calib and sensors.similarity(calib[-1], frame) < sensors.SAME_SPEAKER:
            calib = []
        calib.append(frame)
        self.meta["voice_calib"] = calib[-3:]
        if len(calib) >= 3:
            anchor = sensors.mean_print(calib)
            if anchor:
                self.bond["voice"] = {"print": anchor, "at": now(), "rate": 16000,
                                      "source": "mic"}
                self.save_bond()
                self.meta["voice_calib"] = []
                try:
                    self.core.call(cmd="bond_voice", print=anchor)  # type: ignore[union-attr]
                except CoreError:
                    pass
                BUS.emit(self.id, "bond_voice", self.voice_view())

    def practice(self, samples: int = 12000, reps: int = 1) -> dict:
        """Autonomous phonetic self-practice: no microphone involved.

        `reps` is the clock: one round of babble per unit of pace, run inside
        the engine so a 20x seed keeps its practice-to-experience ratio."""
        with self.lock:
            self.start()
            self.sync_proprio()
            r = self.core.call(cmd="practice", samples=int(samples),  # type: ignore[union-attr]
                               reps=max(1, min(32, int(reps))))
            p = r.get("practice", {}) or {}
            audio = r.get("audio", {}) or {}
            live = self.meta.setdefault("voice", {})
            live.update({
                "general_frames": int(audio.get("general_frames", 0)),
                "practice_cycles": int(audio.get("practice_cycles", 0)),
                "practice_syllables": int(audio.get("practice_syllables", 0)),
            })
            self.meta["practice"] = {
                "samples": int(p.get("samples", 0)),
                "reps": int(p.get("reps", 1)),
                "cycles": int(p.get("cycles", 0)),
                "syllables": int(p.get("syllables", 0)),
                "total_syllables": int(audio.get("practice_syllables", 0)),
                "pitch": float(p.get("pitch", 0.0)),
                "glyph": p.get("glyph", ""),
                "general_frames": int(audio.get("general_frames", 0)),
                "at": now(),
            }
            self.save()
            BUS.emit(self.id, "practice", self.meta["practice"])
            return {"ok": True, "practice": self.meta["practice"], "audio": audio}

    def hear(self, pcm_b64: str, rate: int = 16000) -> dict:
        """Compile a PCM frame straight into Mentalese: no transcription.

        The server decides who is speaking before the frame reaches the engine:
        the bonded companion, a visitor, or an unbound live voice. Training
        audio ("general") never travels through this path.
        """
        self.wake_for_companion()
        with self.lock:
            self.start()
            self.sync_proprio()
            try:
                raw = base64.b64decode(pcm_b64 or "")
            except Exception:
                raw = b""
            frame = sensors.voiceprint(raw, int(rate) or 16000)
            if sensors.energy(raw) < sensors.VOICE_MIN_RMS:
                frame = None
            anchor = (self.bond.get("voice") or {}).get("print")
            role = sensors.classify(frame, anchor) if frame else "mic"
            sim = sensors.similarity(frame, anchor) if frame and anchor else 0.0
            r = self.core.call(cmd="audio", pcm=pcm_b64, rate=int(rate), source=role)  # type: ignore[union-attr]
            audio = r.get("audio", {})
            self.meta["voice"] = {
                "role": role,
                "similarity": round(sim, 3),
                "bond_frames": int(audio.get("bond_frames", 0)),
                "general_frames": int(audio.get("general_frames", 0)),
                "practice_cycles": int(audio.get("practice_cycles", 0)),
                "practice_syllables": int(audio.get("practice_syllables", 0)),
                "at": now(),
            }
            if audio.get("heard"):
                self.meta["last_heard"] = {"prosody": audio.get("prosody", ""), "t": now()}
                # Only the bonded voice deepens the bond.
                if role == "bond":
                    self.bond["warmth"] = min(1.0, float(self.bond.get("warmth", 0.35)) + 0.004)
                    self.save_bond()
                BUS.emit(self.id, "hearing", {**audio, "role": role, "similarity": round(sim, 3)})
            if role == "mic" and frame:
                self._maybe_enrol(frame)
            self.save()
            return {"ok": True, "audio": {**audio, "role": role,
                                          "similarity": round(sim, 3)},
                    "vision": r.get("vision", {}), "proprio": r.get("proprio", {}),
                    "social": sensors.telemetry(r.get("social", {}), audio,
                                                r.get("vision", {}))}

    def _watching_retina(self) -> bool:
        """Is a dashboard drawing the retina right now?

        Writing a 1024x768 retina is 786 KB of disk. It happens only while
        somebody is actually looking, and stops a few seconds after they close
        the tab."""
        return (now() - float(getattr(self, "_retina_seen", 0.0))) < RETINA_WATCH_S

    def see(self, payload: dict) -> dict:
        """One frame. Either a full-resolution luminance frame (`gray`, base64)
        at the seed's own retina size, or the legacy coarse grid."""
        gray = payload.get("gray")
        if gray:
            return self._see_retina(payload, gray)
        cells = payload.get("cell") or []
        edges = payload.get("edge") or []
        try:
            cells = [max(0.0, min(1.0, float(v))) for v in list(cells)[:VISION_CELLS_MAX]]
            edges = [max(0.0, min(1.0, float(v))) for v in list(edges)[:VISION_CELLS_MAX]]
        except (TypeError, ValueError):
            cells, edges = [], []
        # The grid the client drew. Optional: the engine reads the shape from
        # the count, and a 4x3 frame is upsampled into a 16x12 eye.
        try:
            cell_w = int(payload.get("cell_w") or payload.get("grid_w") or 0)
            cell_h = int(payload.get("cell_h") or payload.get("grid_h") or 0)
        except (TypeError, ValueError):
            cell_w = cell_h = 0
        source = "screen" if str(payload.get("source", "")) == "screen" else "camera"
        eye_w, eye_h = self.vision_acuity()
        with self.lock:
            self.start()
            self.sync_proprio()
            r = self.core.call(
                cmd="vision",
                motion=float(payload.get("motion", 0) or 0),
                presence=float(payload.get("presence", 0) or 0),
                salience=float(payload.get("salience", 0) or 0),
                dx=float(payload.get("dx", 0) or 0),
                dy=float(payload.get("dy", 0) or 0),
                face=int(payload.get("face", 0) or 0),
                trust=1 if payload.get("trust") else 0,
                source=source,
                cell=cells,
                edge=edges,
                cell_w=cell_w,
                cell_h=cell_h,
                eye_w=eye_w,
                eye_h=eye_h,
            )  # type: ignore[union-attr]
            vision = r.get("vision", {})
            if vision.get("stranger") and not self._stranger_announced:
                self._stranger_announced = True
                BUS.emit(self.id, "visitor", {"stranger": True, "scene": vision.get("scene", "")})
            elif not vision.get("stranger"):
                self._stranger_announced = False
            return {"ok": True, "vision": vision, "audio": r.get("audio", {}),
                    "perception": r.get("perception", {}),
                    "social": sensors.telemetry(r.get("social", {}), r.get("audio", {}),
                                                vision)}

    def ram_mb(self) -> int:
        try:
            return int(self.meta.get("ram_mb", DEFAULT_RAM_MB) or DEFAULT_RAM_MB)
        except (TypeError, ValueError):
            return DEFAULT_RAM_MB

    def retina_path(self) -> Path:
        return self.dir / "retina.bin"

    def retina_png(self) -> tuple[bytes, int, int] | None:
        """The seed's own retina as a PNG, at its native size.

        The engine writes it after every look (when a browser is watching);
        asking here refreshes it on demand, so the picture is never a stale
        frame from a room the seed has left."""
        path = self.retina_path()
        got = RETINA_CACHE.png(path)
        if got:
            return got
        if self.core and self.core.alive():
            try:
                self.core.call(cmd="retina_dump", path=str(path))
            except CoreError:
                return None
            RETINA_CACHE.forget(path)
            return RETINA_CACHE.png(path)
        return None

    def vision_wide(self) -> bool:
        """Whether this workspace may grow a wide eye at all."""
        return self.ram_mb() >= acuity.VISION_WIDE_RAM_MB

    def vision_acuity(self) -> tuple[int, int]:
        """The retina this seed's mass has earned, capped by the workspace."""
        return acuity.acuity_for(int(self.meta.get("params", 0) or 0), self.ram_mb())

    def _see_retina(self, payload: dict, gray: str) -> dict:
        """A real camera frame, at the eye's own resolution.

        The browser reduces the video to one luminance byte per pixel and
        sends it base64-encoded; nothing image-like is decoded here and the
        engine never sees a codec. The frame lands in the retina at the size
        it was drawn, so a 1024x768 eye gets 1024x768 of real detail.
        """
        try:
            raw = base64.b64decode(str(gray), validate=False)
        except Exception:
            raw = b""
        try:
            w = int(payload.get("w") or 0)
            h = int(payload.get("h") or 0)
        except (TypeError, ValueError):
            w = h = 0
        eye_w, eye_h = self.vision_acuity()
        if w <= 0 or h <= 0:
            w, h = eye_w, eye_h
        if not raw or len(raw) < w * h or w > eye_w or h > eye_h:
            return {"ok": False, "error": "frame does not fit the retina"}
        source = "screen" if str(payload.get("source", "")) == "screen" else "camera"
        frame_path = self.retina_path().with_name("frame.bin")
        frame_path.write_bytes(raw[:w * h])
        with self.lock:
            self.start()
            self.sync_proprio()
            r = self.core.call(
                cmd="retina_load", path=str(frame_path), w=w, h=h,
                motion=float(payload.get("motion", 0) or 0),
                presence=float(payload.get("presence", 0) or 0),
                face=int(payload.get("face", 0) or 0),
                trust=1 if payload.get("trust") else 0,
                source=source,
                dump=str(self.retina_path()) if self._watching_retina() else "",
            )  # type: ignore[union-attr]
            vision = r.get("vision", {})
            if vision.get("stranger") and not self._stranger_announced:
                self._stranger_announced = True
                BUS.emit(self.id, "visitor", {"stranger": True, "scene": vision.get("scene", "")})
            elif not vision.get("stranger"):
                self._stranger_announced = False
            return {"ok": True, "vision": vision, "audio": r.get("audio", {}),
                    "perception": r.get("perception", {}),
                    "social": sensors.telemetry(r.get("social", {}), r.get("audio", {}),
                                                vision)}

    def vision_practice(self, cycles: int = 4) -> dict:
        """Let the visual cortex imagine on demand (the growth tick does it too)."""
        with self.lock:
            self.start()
            r = self.core.call(cmd="vision_practice", cycles=max(1, min(64, int(cycles))))  # type: ignore[union-attr]
            return {"ok": bool(r.get("ok")), "perception": r.get("perception", {})}

    def speech_begin(self, text: str) -> dict:
        """Compile a reply into a plan of Mentalese glyphs for the vocal tract."""
        with self.lock:
            self.start()
            self.sync_proprio()
            r = self.core.call(cmd="voice_begin", text=str(text)[:400])  # type: ignore[union-attr]
            if r.get("held"):
                BUS.emit(self.id, "voice", {"held": True})
            else:
                # The body behind the voice travels with the plan, so the
                # dashboard can show the tract it is hearing.
                BUS.emit(self.id, "speech", {"start": True, "plan": int(r.get("plan", 0)),
                                             "artic": float(r.get("artic", 0) or 0),
                                             "scale": float(r.get("scale", 1.0) or 1.0),
                                             "f0": float(r.get("f0_base", 0) or 0),
                                             "plan_ms": float(r.get("plan_ms", 0) or 0),
                                             "word_gap_ms": float(r.get("word_gap_ms", 0) or 0)})
            return r

    def speech_frame(self) -> dict:
        """One 40 ms articulatory frame. Cheap, so it can run while ears are open."""
        with self.lock:
            return self.core.call(cmd="voice_frame")  # type: ignore[union-attr]

    def speech_stop(self) -> dict:
        with self.lock:
            return self.core.call(cmd="voice_stop")  # type: ignore[union-attr]

    def speak_aloud(self, text: str) -> dict:
        with self.lock:
            self.start()
            self.sync_proprio()
            return self.core.call(cmd="voice", text=str(text)[:400])  # type: ignore[union-attr]

    def note_visit(self) -> bool:
        last = float(self.bond.get("last_seen") or 0)
        returning = bool(last and now() - last > BOND_RETURN_GAP)
        if returning:
            self.bond["sessions"] = int(self.bond.get("sessions", 0)) + 1
        self.bond["last_seen"] = now()
        self.save_bond()
        return returning

    def bond_view(self) -> dict:
        return {
            "callsign": self.bond.get("callsign", ""),
            "warmth": round(float(self.bond.get("warmth", 0.35)), 3),
            "trust": round(float(self.bond.get("trust", 0.30)), 3),
            "sessions": int(self.bond.get("sessions", 0)),
            "shared_glyphs": list(self.bond.get("shared_glyphs", []))[-12:],
            "projects": list(self.bond.get("projects", []))[-8:],
            "last_seen": self.bond.get("last_seen", 0),
        }

    def set_callsign(self, name: str) -> dict:
        clean = " ".join(str(name or "").split())[:40]
        self.bond["callsign"] = clean
        if clean:
            projects = self.bond.setdefault("projects", [])
            if not any(p.get("kind") == "bond" for p in projects):
                projects.append({"kind": "bond", "t": now(), "title": f"bond with {clean}"})
        self.save_bond()
        self.sync_bond()
        self.sync_proprio()
        return self.bond_view()

    def _bond_after_chat(self, accepted: bool) -> None:
        b = self.bond
        if accepted:
            b["warmth"] = min(1.0, float(b.get("warmth", 0.35)) + 0.012)
            b["trust"] = min(1.0, float(b.get("trust", 0.30)) + 0.006)
        else:
            b["warmth"] = max(0.0, float(b.get("warmth", 0.35)) - 0.010)
            b["trust"] = max(0.0, float(b.get("trust", 0.30)) - 0.008)
        b["last_seen"] = now()
        self.save_bond()

    def _bond_project(self, kind: str, title: str) -> None:
        projects = self.bond.setdefault("projects", [])
        projects.append({"kind": kind, "t": now(), "title": title[:80]})
        del projects[:-40]
        self.bond["trust"] = min(1.0, float(self.bond.get("trust", 0.30)) + 0.02)
        self.save_bond()

    def set_cortex(self, max_bytes: int | None = None, directory: str | None = None) -> dict:
        """Resize the cortex budget and/or move cortex.mmap to another drive."""
        with self.lock:
            target_dir = Path(directory).expanduser() if directory else self.dir
            target_dir.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(target_dir).free
            if free < CORTEX_MIN_BUDGET:
                raise ValueError("not enough free disk space for a cortex")
            want = int(max_bytes) if max_bytes else int(
                self.meta.get("cortex_max", DEFAULT_CORTEX_MAX)
            )
            budget = max(CORTEX_MIN_BUDGET, min(want, free))
            new_file = (
                target_dir / "cortex.mmap"
                if target_dir.resolve() == self.dir.resolve()
                else target_dir / f"seedmind-{self.id}-cortex.mmap"
            )
            moved = False
            if new_file.resolve() != self.cortex_file.resolve():
                self.stop()
                old = self.cortex_file
                if old.is_file():
                    shutil.move(str(old), str(new_file))
                    moved = True
                self.meta["cortex_path"] = "" if new_file == self.dir / "cortex.mmap" else str(new_file)
            self.meta["cortex_max"] = budget
            self._last_config = None
            self.start()
            if int(self.meta.get("stage", 0)) >= 1:
                self.core.call(cmd="cortexcap", bytes=budget)  # type: ignore[union-attr]
            self.sync_proprio()
            self.save()
            return {
                "ok": True,
                "budget": budget,
                "free": free,
                "path": str(new_file),
                "moved": moved,
                "clamped": budget < want,
            }

    def sync_from(self, st: dict, save: bool = True) -> None:
        self.meta["params"] = int(st.get("params", self.meta.get("params", 0)))
        self.meta["stage"] = int(st.get("stage", self.meta.get("stage", 0)))
        self.meta["coined"] = int(st.get("coined_count", self.meta.get("coined", 0)))
        self.meta["lex_count"] = int(st.get("lex_count", self.meta.get("lex_count", 0)))
        if st.get("focus"):
            self.meta["last_focus"] = [str(w) for w in list(st["focus"])[:4]]
        if isinstance(st.get("cortex"), dict):
            self.meta["cortex"] = st["cortex"]
            self._note_learning((st["cortex"] or {}).get("predict") or {})
        self.meta["last_active"] = now()
        stage = self.meta["stage"]
        if stage != self.meta.get("milestone_stage", -1):
            self.meta.setdefault("milestones", []).append(
                {"t": now(), "stage": stage, "params": self.meta["params"]}
            )
            self.meta["milestone_stage"] = stage
            BUS.emit(
                self.id,
                "stage",
                {"stage": stage, "name": STAGE_META[stage][0], "params": self.meta["params"]},
            )
        if save:
            self.save()

    def _note_learning(self, px: dict) -> None:
        """Keep a small curve of the speaking region as it actually grows.

        A point is added when the shape changes, when the weights move, or
        every few seconds while the token count keeps climbing. The dashboard
        draws this line: loss down, weights up. Bounded to 240 points so the
        seed's meta file stays small.
        """
        if not isinstance(px, dict) or not px.get("on"):
            return
        hist = self.meta.setdefault("learning", [])
        last = hist[-1] if hist and isinstance(hist[-1], dict) else None
        t = now()
        point = {
            "t": round(t, 1),
            "tokens": int(px.get("tokens", 0) or 0),
            "params": int(px.get("params", 0) or 0),
            "loss": round(float(px.get("loss", 0.0) or 0.0), 3),
            "arch": str(px.get("arch", "") or ""),
            "vocab": int(px.get("vocab", 0) or 0),
            "window": int(px.get("window", 0) or 0),
            "growth": int(px.get("growth", 0) or 0),
        }
        grew = bool(last and (last.get("params") != point["params"]
                              or last.get("arch") != point["arch"]))
        moved = bool(last and abs(float(last.get("loss", 0)) - point["loss"]) > 0.004)
        if last and not grew and (t - float(last.get("t", 0)) < 4.0):
            if not moved or t - float(last.get("t", 0)) < 1.0:
                return
        if last and not grew and not moved and point["tokens"] == last.get("tokens"):
            return
        hist.append(point)
        del hist[:-240]

    # -- organ gates ------------------------------------------------------
    def judge(self, text: str) -> dict:
        with self.lock:
            self.start()
            return self.core.call(cmd="judge", text=text[:4000])  # type: ignore[union-attr]

    def organ_view(self) -> dict:
        return self.organs.summary(
            int(self.meta.get("params", 0)),
            int(self.meta["x_params"]),
            int(self.meta.get("z_params", DEFAULT_Z)),
            UPPER_ACADEMY,
        )

    # -- elastic RAM workspace -------------------------------------------
    def host_ram_mb(self) -> int:
        return host_ram_mb()

    def available_ram_mb(self) -> int:
        return available_ram_mb()

    def set_ram(self, mb=None, auto: bool = False) -> dict:
        """Resize the workspace. RAM is only ever a speed and depth control.

        `auto` harvests half of what the host reports as free, which is the
        opt-in button beside the slider: it is never on by default, so a
        phone that cannot spare the memory is never asked to."""
        ceiling = self.available_ram_mb()
        if auto:
            want = max(RAM_FLOOR_MB, int(ceiling * 0.5))
        else:
            try:
                want = int(float(mb))
            except (TypeError, ValueError):
                want = DEFAULT_RAM_MB
        budget = max(RAM_FLOOR_MB, min(want, ceiling))
        self.meta["ram_mb"] = budget
        self._last_config = None
        # The slider is depth, never pace. Only a ceiling that shrank under a
        # pace the user already chose pulls that pace back down.
        pace = float(self.meta.get("pace", DEFAULT_PACE) or DEFAULT_PACE)
        pace_clamped = pace > self.pace_ceiling()
        if pace_clamped:
            self.meta["pace"] = round(self.pace_ceiling(), 2)
        self.save()
        result = {"ok": True, "ram_mb": budget, "requested_mb": want,
                  "ceiling_mb": ceiling, "clamped": budget < want,
                  "auto": bool(auto), "pace": self.pace(),
                  "pace_ceiling": self.pace_ceiling(),
                  "pace_clamped": pace_clamped}
        result["workspace"] = {}
        result["pending"] = False
        if self.lock.acquire(blocking=False):
            try:
                self.start()
                self._apply_config()
                try:
                    st = self.core.call(cmd="rambudget", mb=budget)  # type: ignore[union-attr]
                    result["workspace"] = st.get("workspace", {})
                except CoreError:
                    result["workspace"] = {}
            finally:
                self.lock.release()
        else:
            # A read beat or chat is using the core. Keep the setting now and
            # apply it to the engine as soon as the lock is free.
            self._ram_pending = budget
            result["pending"] = True
        return result

    def _apply_pending_ram(self) -> None:
        """Send a harvested RAM setting to the engine once it is free."""
        mb = int(self._ram_pending or 0)
        if mb <= 0 or not self.core or not self.core.alive():
            return
        self._ram_pending = 0
        try:
            self._apply_config()
            st = self.core.call(cmd="rambudget", mb=mb)
            BUS.emit(self.id, "workspace", {"ok": True, "ram_mb": mb,
                                             "workspace": st.get("workspace", {}),
                                             "applied": True})
        except CoreError:
            self._ram_pending = mb

    # -- adaptive workspace ----------------------------------------------
    def max_ram_mb(self) -> int:
        """The optional ceiling the owner granted. 0 means: the floor only."""
        try:
            return max(0, int(self.meta.get("max_ram_mb", 0) or 0))
        except (TypeError, ValueError):
            return 0

    def set_max_ram(self, mb=None) -> dict:
        """Grant (or revoke) a ceiling the matured seed may scale up to.

        This is not the workspace slider: it is permission. With 0 the seed
        stays on the 120 MB floor forever, which is what a phone wants."""
        ceiling = self.available_ram_mb()
        try:
            want = 0 if mb in (None, "", "0") else int(float(mb))
        except (TypeError, ValueError):
            want = 0
        if want:
            want = max(RAM_FLOOR_MB, min(want, ceiling))
        self.meta["max_ram_mb"] = want
        # Revoking the ceiling hands the workspace back at once: a floor-only
        # seed must not keep a room it is no longer allowed to use.
        if want <= RAM_FLOOR_MB and int(self.meta.get("ram_mb", RAM_FLOOR_MB) or 0) > RAM_FLOOR_MB:
            self.set_ram(RAM_FLOOR_MB)
        self.save()
        return {"ok": True, "max_ram_mb": want,
                "ram_mb": int(self.meta.get("ram_mb", RAM_FLOOR_MB)),
                "ceiling_mb": ceiling, "adaptive": want > RAM_FLOOR_MB}

    def adapt_workspace(self, st: dict) -> dict | None:
        """Scale the live workspace inside the granted ceiling, on its own.

        The width follows what the mind is actually carrying: a full working
        memory, a long episodic backlog and a deep night ask for room; a quiet
        companion gives it back. There is no stage gate: what it carries sets
        the desk at any age. Nothing is allocated up front: the engine maps
        lazily and pins only what it touches."""
        cap = self.max_ram_mb()
        if cap <= RAM_FLOOR_MB:
            return None
        if now() - self._last_ram_adapt < RAM_ADAPT_MIN_MS:
            return None
        self._last_ram_adapt = now()
        wm = st.get("working_memory") or {}
        depth = float(wm.get("depth", 0) or 0)
        capacity = max(1.0, float(wm.get("capacity", 1) or 1))
        fill = max(0.0, min(1.0, depth / capacity))
        backlog = min(1.0, float(st.get("episode_count", 0) or 0) / 64.0)
        debt = max(0.0, min(1.0, float(st.get("consolidation_debt", 0.0) or 0.0)))
        night = max(0.0, min(1.0, float(self._sleep_depth or 0.0)))
        load = 0.45 * fill + 0.35 * backlog + 0.20 * debt
        share = max(0.0, min(1.0, 0.20 + 0.60 * load + 0.20 * night))
        want = int(round(RAM_FLOOR_MB + (cap - RAM_FLOOR_MB) * share))
        have = int(self.meta.get("ram_mb", RAM_FLOOR_MB) or RAM_FLOOR_MB)
        if abs(want - have) < max(32, int(cap * RAM_ADAPT_STEP)):
            return None
        self.meta["ram_mb"] = want
        self._last_config = None
        self.save()
        try:
            r = self.core.call(cmd="rambudget", mb=want)  # type: ignore[union-attr]
        except CoreError:
            return None
        cortex = self._scale_cortex(want)
        out = {"ok": True, "ram_mb": want, "previous_mb": have, "max_ram_mb": cap,
               "load": round(load, 3), "night_depth": round(night, 3),
               "workspace": r.get("workspace", {}), "cortex": cortex}
        BUS.emit(self.id, "workspace", out)
        return out

    def _scale_cortex(self, ram_mb: int) -> dict:
        """Let the memory organ follow the workspace it lives in.

        The cortex is mmapped, so a larger budget costs disk, not RAM: a mind
        that has been granted more room to think is also allowed to keep more
        of what it thought. The budget never falls below the default and is
        always clamped by the disk that actually exists, so no slider has to
        be touched for the organ to grow with the workspace."""
        now_budget = int(self.meta.get("cortex_max", DEFAULT_CORTEX_MAX))
        want = max(DEFAULT_CORTEX_MAX, int(ram_mb) * 64 * 1024 * 1024)
        try:
            free = shutil.disk_usage(self.cortex_file.parent).free
        except OSError:
            free = 0
        if free:
            want = min(want, int(free * 0.5))
        want = max(CORTEX_MIN_BUDGET, want)
        if abs(want - now_budget) < max(CORTEX_MIN_BUDGET, int(now_budget * 0.125)):
            return {"budget_bytes": now_budget, "changed": False}
        self.meta["cortex_max"] = want
        self._last_config = None
        self.save()
        return {"budget_bytes": want, "previous_bytes": now_budget, "changed": True}

    # -- autonomic digestion ---------------------------------------------
    def debt_view(self, st: dict | None = None) -> dict:
        """The seed's consolidation debt, its own threshold, and the phase."""
        st = st or {}
        debt = float(st.get("consolidation_debt", 0.0) or 0.0)
        own = float(st.get("debt_threshold", 0.45) or 0.45)
        threshold = min(own, DIGEST_THRESHOLD_CAP) if DIGEST_THRESHOLD_CAP > 0 else own
        parts = st.get("debt_parts", {}) or {}
        # The milestone share is paid by the acknowledgement, not by the night,
        # so "is the backlog clear" is judged on the rest of the debt.
        core = max(0.0, debt - float(parts.get("milestone", 0.0) or 0.0))
        return {
            "digesting": bool(self._digesting),
            "debt": round(debt, 4),
            "debt_core": round(core, 4),
            "threshold": round(threshold, 4),
            "own_threshold": round(own, 4),
            "clears_at": round(threshold * DIGEST_CLEAR_SHARE, 4),
            # A night aims at the clearing line, but it also promises to halve
            # whatever it found: some debt (unindexed cortex, a thin corpus)
            # will not fall to the line in one night, and a night that spins
            # against a floor is worse than a night that reports progress.
            "target": round(self._digest_target if self._digest_target > 0
                            else min(threshold * DIGEST_CLEAR_SHARE,
                                     (self._digest_core_before * 0.5
                                      if self._digest_core_before > 0
                                      else threshold * DIGEST_CLEAR_SHARE)), 4),
            "parts": parts,
            "milestones_pending": int(st.get("milestones_pending", 0) or 0),
            "rounds": int(self._digest_rounds),
            "count": int(self._digest_count),
            "cooldown": round(max(0.0, self._digest_cooldown_until - now()), 2),
            "held": round(max(0.0, self._digest_resume_at - now()), 2),
            "last": self._digest_last,
        }

    def _digest_wanted(self, view: dict) -> bool:
        return bool(view["milestones_pending"]) or view["debt_core"] >= view["threshold"]

    def _end_digest(self, view: dict, cleared: bool, stalled: bool = False) -> None:
        spent = max(0.0, now() - self._digest_started)
        self._digesting = False
        self._digest_cooldown_until = now() + DIGEST_COOLDOWN
        self._digest_last = {
            "at": now(), "rounds": int(self._digest_rounds),
            "seconds": round(spent, 2),
            "debt_before": round(self._digest_debt_before, 3),
            "debt_after": view.get("debt", 0.0),
            "core_before": round(self._digest_core_before, 3),
            "core_after": view.get("debt_core", 0.0),
            "cleared": bool(cleared),
            # True when the night stopped because a round gave it nothing
            # back: the rest of the debt is a floor, not a backlog.
            "stalled": bool(stalled),
            "milestones": int(self._digest_milestone),
        }
        BUS.emit(self.id, "digest", {"phase": "done", **self._digest_last})

    def digest_tick(self, st: dict) -> bool:
        """One tick of the autonomic rhythm. True means it read nothing.

        Debt is the engine's measurement of what the mind still owes itself;
        crossing a milestone is debt too, taken the moment it is incurred. The
        phase reads nothing, replays, coins, prunes, and ends when the debt is
        actually paid - not when a timer says so."""
        view = self.debt_view(st)
        if self._digesting:
            if now() < self._digest_resume_at:
                # The companion is talking: hold the phase, keep the debt.
                return True
            self._digest_rounds += 1
            # Multi-pass: two quiet waves, then a full age-scaled night.
            self.contemplate()
            self.contemplate()
            self.sleep()
            st2 = self.core.call(cmd="status")  # type: ignore[union-attr]
            self.sync_from(st2)
            after = self.debt_view(st2)
            fe = float(st2.get("free_energy", 1.0) or 0.0)
            cleared = after["debt_core"] <= after["target"] and fe < DIGEST_FE_CLEAR
            stalled = (self._digest_rounds > 1
                       and self._digest_core_prev - after["debt_core"] < 0.002)
            self._digest_core_prev = after["debt_core"]
            done = cleared or stalled or self._digest_rounds >= DIGEST_ROUNDS_MAX
            BUS.emit(self.id, "digest", {"phase": "round", "round": self._digest_rounds,
                                         "debt": after["debt"], "threshold": after["threshold"],
                                         "free_energy": round(fe, 3)})
            if done:
                try:
                    st3 = self.core.call(cmd="digest_ack")  # type: ignore[union-attr]
                    self.sync_from(st3)
                    after = self.debt_view(st3)
                except CoreError:
                    pass
                self._end_digest(after, cleared, stalled)
            return True
        # A milestone is absorbed at once; ordinary backlog waits out the
        # refractory window so a fast reader is not digesting every second.
        if now() < self._digest_cooldown_until and not view["milestones_pending"]:
            return False
        if not self._digest_wanted(view):
            return False
        self._digesting = True
        self._digest_started = now()
        self._digest_rounds = 0
        self._digest_count += 1
        self._digest_debt_before = view["debt"]
        self._digest_core_before = view["debt_core"]
        self._digest_core_prev = view["debt_core"]
        self._digest_target = min(view["clears_at"], view["debt_core"] * 0.5)
        self._digest_milestone = view["milestones_pending"]
        BUS.emit(self.id, "digest", {"phase": "start", **view})
        return True

    # -- the companion desk ----------------------------------------------
    def desk_dir(self, area: str = "") -> Path:
        base = self.dir / "desk"
        return (base / area) if area else base

    def init_desk(self) -> dict:
        """Open the two rooms the seed keeps for itself.

        Two rooms, because a mind needs both: work for what it is building,
        play for what it is only curious about. The server makes the rooms;
        nothing is written inside them. Everything in them is the seed's."""
        for area in DESK_AREAS:
            self.desk_dir(area).mkdir(parents=True, exist_ok=True)
        self._desk_ready = True
        self._desk_at = 0.0
        self.meta["desk"] = {"ready": True, "since": now(),
                             "params": int(self.meta.get("params", 0))}
        self.save()
        BUS.emit(self.id, "desk", {"ready": True, "areas": list(DESK_AREAS)})
        return self.meta["desk"]

    def desk_ready(self) -> bool:
        """The desk is body, not reward: the rooms exist from the first open."""
        if self._desk_ready:
            return True
        if all(self.desk_dir(a).is_dir() for a in DESK_AREAS):
            self._desk_ready = True
            if not (self.meta.get("desk") or {}).get("ready"):
                self.meta["desk"] = {"ready": True, "since": now(),
                                     "params": int(self.meta.get("params", 0))}
                self.save()
        return self._desk_ready

    def desk_route(self, src: Path, area: str) -> dict | None:
        """File what the seed made where it lives: work or play."""
        if not self.desk_ready():
            self.init_desk()
        try:
            dest = self.desk_dir(area) / src.name
            shutil.copy2(src, dest)
            self._desk_at = 0.0
            return {"area": area, "name": dest.name}
        except OSError as exc:
            log(f"desk {self.id}: {exc}")
            return None

    def desk_view(self) -> dict:
        """What is on the desk right now. Cached: this is a dashboard, not a
        filesystem benchmark, and the desk changes only when the seed writes."""
        if self._desk_at and now() - self._desk_at < 2.0:
            return self._desk_cache
        ready = self.desk_ready()
        areas: dict[str, list] = {}
        for area in DESK_AREAS:
            entries = []
            d = self.desk_dir(area)
            if d.is_dir():
                files = []
                for f in d.iterdir():
                    try:
                        if f.is_file():
                            files.append((f.stat().st_mtime, f))
                    except OSError:
                        continue
                for mtime, f in sorted(files, key=lambda t: t[0], reverse=True)[:24]:
                    suffix = f.suffix.lower()
                    entries.append({
                        "name": f.name, "bytes": int(f.stat().st_size),
                        "modified": mtime, "kind": suffix.lstrip(".") or "file",
                        "viewable": suffix in (".html", ".svg", ".txt", ".md", ".py"),
                    })
            areas[area] = entries
        view = {"ready": ready,
                "since": float((self.meta.get("desk") or {}).get("since", 0) or 0),
                "areas": areas,
                "count": sum(len(v) for v in areas.values()),
                "path": str(self.desk_dir())}
        self._desk_cache = view
        self._desk_at = now()
        return view

    def desk_file(self, area: str, name: str) -> Path | None:
        if area not in DESK_AREAS or not name or "/" in name or name.startswith("."):
            return None
        path = self.desk_dir(area) / name
        try:
            if path.is_file() and path.resolve().parent == self.desk_dir(area).resolve():
                return path
        except OSError:
            return None
        return None

    # -- graduation -------------------------------------------------------
    def device_mode(self) -> str:
        mode = str(self.meta.get("device_mode", "auto") or "auto").lower()
        return mode if mode in ("auto", "companion", "grow") else "auto"

    def auto_graduated_mode(self) -> bool:
        """Names the phase on screen. It gates nothing: no room, organ or
        stream depends on it.
        """
        return int(self.meta.get("params", 0)) >= int(self.meta["xy_params"])

    def set_device_mode(self, mode) -> dict:
        want = str(mode or "auto").lower()
        if want not in ("auto", "companion", "grow"):
            want = "auto"
        self.meta["device_mode"] = want
        self.save()
        return {"ok": True, "device_mode": want}

    def graduation_step(self, st: dict) -> None:
        """Keep the desk open. It is part of the body, not a graduation gift."""
        if not self.desk_ready():
            self.init_desk()

    # -- actions ----------------------------------------------------------
    def status(self) -> dict:
        with self.lock:
            self.start()
            self._apply_config()
            self._apply_pending_ram()
            st = self.core.call(cmd="status")  # type: ignore[union-attr]
            self.sync_from(st)
            self._last_status = st
            return st

    def wake_for_companion(self) -> bool:
        """Being addressed is reason enough to wake: a companion answers.

        A night that is cut short still consolidated; the remaining interval is
        simply dropped, and the next tick resumes feeding from the fresh state.
        A digest is not cancelled, only held: the debt is still owed, and the
        rhythm picks it up again a few seconds after the conversation ends."""
        woke = False
        if self._sleep_until > now():
            self._sleep_until = 0.0
            self._awake_since = now()
            BUS.emit(self.id, "wake", {"by": "companion", "passes": self._sleep_passes,
                                       "gap_ms": round(self._sleep_gap_ms, 1)})
            woke = True
        if self._digesting:
            self._digest_resume_at = now() + DIGEST_CHAT_HOLD
            BUS.emit(self.id, "digest", {"phase": "held", "by": "companion",
                                         "held": DIGEST_CHAT_HOLD})
            woke = True
        return woke

    # -- the self: moods, choices, private/shared memory, the speech gate --
    def entity_view(self, **kw) -> dict:
        # Never wait behind a training beat for a read-only view: use the last
        # cached self if the seed lock is busy.
        if not self.lock.acquire(blocking=False):
            if isinstance(self._last_entity, dict):
                out = dict(self._last_entity)
                out["busy"] = True
                return out
            return {"enabled": bool(self.meta.get("entity_enabled", True)),
                    "lesion": "none", "lesion_note": "",
                    "lesions": list(LESION_MODES), "busy": True}
        try:
            data = self.entity.status(**kw)
            data["enabled"] = bool(self.meta.get("entity_enabled", True))
            data["lesion_note"] = describe_lesion(self.entity.lesion)
            data["lesions"] = list(LESION_MODES)
            data["reach_silence_s"] = ENTITY_REACH_SILENCE
            data["reach_cooldown_s"] = ENTITY_REACH_COOLDOWN
            self._last_entity = dict(data)
            return data
        finally:
            self.lock.release()

    def entity_action(self, payload: dict) -> dict:
        """Operator controls for the self: lesion switch, pause, speak now."""
        op = str(payload.get("op", "status") or "status")
        with self.lock:
            if op == "lesion":
                mode = str(payload.get("mode", "none"))
                if mode not in LESION_MODES:
                    return {"ok": False, "error": f"unknown lesion mode: {mode}",
                            "modes": list(LESION_MODES)}
                self.entity.set_lesion(mode)
                self.entity.save()
                return {"ok": True, "entity": self.entity_view()}
            if op == "enable":
                self.meta["entity_enabled"] = bool(payload.get("enabled", True))
                self.save()
                return {"ok": True, "entity": self.entity_view()}
            if op == "tick":
                self._entity_tick(None)
                return {"ok": True, "entity": self.entity_view()}
            if op == "reach":
                now_ts = now()
                # Go through step(forced=...) so the operator's request is
                # booked like any other choice: same scores, reason and actual.
                self.entity.step(now=now_ts, dt_min=0.0, can_study=False,
                                 can_consolidate=False, can_reach=True, forced="reach_out")
                msg = self._entity_reach_out(now_ts, forced=True)
                self.entity.save()
                return {"ok": bool(msg and msg.get("delivered")),
                        "message": msg, "entity": self.entity_view()}
            return {"ok": True, "entity": self.entity_view()}

    def _entity_reach_out(self, now_ts: float, forced: bool = False):
        """Speak first. The words come from the seed's own greeting/thought;
        the self only decided that now is the time. Speech is still subject to
        the lesion switch, so a mute mouth sends nothing."""
        if not self.core or not self.core.alive():
            return None
        ent = self.entity
        try:
            r = self.core.call(cmd="greet")
        except Exception:
            r = {}
        if r.get("held"):
            r = {}
        # Purity: it speaks first only when its speaking region produced the
        # words. There is no canned "still here" line to fall back to; a
        # quiet mouth is simply quiet.
        src = str(r.get("source", "") or "")
        intact = (spoken_reply(r.get("reply", ""))
                  if src in PURE_REPLY_SOURCES else "")
        source = "seed-greet" if intact else "quiet"
        if r:
            try:
                self.sync_from(r)
            except Exception:
                pass
        enabled = bool(self.meta.get("entity_enabled", True))
        spoken = apply_lesion(ent.lesion, intact) if enabled else intact
        delivered = bool(spoken.strip())
        decision = None
        for rec in reversed(ent.decisions):
            if rec.get("kind") == "choice" and rec.get("action") == "reach_out" and rec.get("actual") is None:
                decision = rec
                break
        if not delivered:
            ent.credit("reach_out", -0.05, "the mouth produced no words", now=now_ts)
            if decision is not None:
                decision["intended"] = intact[:400]
                decision["delivered"] = False
            return {"delivered": False, "text": "", "lesion": ent.lesion,
                    "intended": intact, "source": source, "forced": bool(forced)}
        msg = ent.add_outbox(spoken, now=now_ts,
                             decision_id=decision.get("id") if decision else None, source=source)
        if decision is not None:
            decision["intended"] = intact[:400]
            decision["delivered"] = True
        out = dict(msg)
        out["delivered"] = True
        out["lesion"] = ent.lesion
        out["forced"] = bool(forced)
        out["intended"] = intact if spoken != intact else ""
        BUS.emit(self.id, "entity", {
            "event": "reach_out", "id": msg["id"], "text": spoken,
            "t": msg["t"], "mood": msg["mood"], "lesion": ent.lesion,
            "reason": (decision or {}).get("reason", ""),
            "source": source,
            "intended": intact if spoken != intact else "",
        })
        return out

    def _entity_tick(self, st: dict | None = None) -> None:
        """Let the self choose what to do while nothing is asked of it.

        Real effects only: study steers the reading stream and records a
        private note, consolidate digests the shared book and starts a night,
        reach_out speaks first through the seed's own voice, rest and silence
        do nothing. Direct messages are never gated here."""
        if not self.meta.get("entity_enabled", True):
            return
        ent = self.entity
        now_ts = now()
        asleep = (self._sleep_until > now_ts) or self._digesting
        silence = (now_ts - ent.last_user) if ent.last_user else 0.0
        alive = bool(self.core and self.core.alive())
        can_study = (not asleep) and alive and self.stream is not None
        can_consolidate = ((not asleep) and alive and silence > 90
                           and (now_ts - self._entity_last_consolidate) >= ENTITY_CONSOLIDATE_GAP)
        can_reach = (not asleep and alive and ent.met_user
                     and silence >= ENTITY_REACH_SILENCE
                     and (now_ts - ent.last_reach) >= ENTITY_REACH_COOLDOWN)
        decision = ent.step(now=now_ts, dt_min=1.0, can_study=can_study,
                            can_consolidate=can_consolidate, can_reach=can_reach)
        action = decision["action"]
        if action == "study":
            topic = ""
            if now_ts - self._entity_last_study >= 120:
                self._entity_last_study = now_ts
                try:
                    topic = self.steer_from_questions(st) or ""
                except Exception:
                    topic = ""
            if not topic and ent.topics:
                topic = ent.topics[-1]
            if not topic:
                weak = self.meta.get("weak_domains") or []
                topic = weak[0] if weak else "something new"
            docs = int(self._fed_last or 0)
            ent.note_study(topic, docs, docs * 240, now=now_ts)
            ent.credit("study", 0.2 if docs else -0.05,
                       f"read {docs} passages on {topic}", now=now_ts)
        elif action == "consolidate":
            self._entity_last_consolidate = now_ts
            res = ent.consolidate(now=now_ts)
            ent.credit("consolidate", 0.25 if res["turns"] else -0.05,
                       f"digested {res['turns']} shared turns", now=now_ts)
            if not asleep and alive:
                try:
                    self._begin_sleep(st or {})
                except Exception:
                    pass
        elif action == "reach_out":
            self._entity_reach_out(now_ts)
        ent.save()

    def chat(self, text: str) -> dict:
        self.wake_for_companion()
        _t0 = time.monotonic()
        with self.lock:
            _t1 = time.monotonic()
            self.start()
            self._apply_config()
            self.sync_proprio()
            self.sync_bond()
            # A conversation is learned five times over: the dialogue trunk
            # and the predictive core see the greeting, the question and the
            # answer as lived language, not as one more page of prose.
            chat_kw = {"reply_ms": CHAT_REPLY_MS} if CHAT_REPLY_MS > 0 else {}
            r = self.core.call(cmd="perceive", text=text, domain="dialogue",  # type: ignore[union-attr]
                               weight=DIALOGUE_WEIGHT, timeout=PRIOR_TIMEOUT,
                               **chat_kw)
            _t2 = time.monotonic()
            # The engine already speaks in words; this is the boundary that
            # makes sure no invented symbol ever opens a sentence.
            source = str(r.get("source", "") or "")
            r["reply"] = spoken_reply(r.get("reply", ""))
            if source == "code":
                r.update(self._verify_code(r["reply"]))
            # Purity: the companion speaks only what its speaking region
            # actually generated. A composer frame, a folded spine fact or a
            # greeting fallback is the boundary talking, not the seed, so it
            # is never shown and never taught back - the seed stays quiet.
            pure = source in PURE_REPLY_SOURCES and bool(str(r.get("reply", "")).strip())
            if not pure:
                r["reply"] = ""
                r["quiet"] = True
                r["withheld_source"] = source or "none"
                r["source"] = "quiet"
            # Purity shows babble as babble: it is what the region produced.
            # It is flagged so the UI can say so, and it is not taught back.
            babble = pure and not speech_like(r.get("reply", ""), text, self._vocab)
            if babble:
                r["babble"] = True
            intact = str(r.get("reply", ""))
            # A correction is evidence: the last answer is falsified and the
            # correction itself drips in as the challenger that can reflow it.
            if CORRECTION_RE.match(text) and len(text) >= 12:
                prev = self.meta.get("last_exchange") or {}
                if prev.get("q") and prev.get("a"):
                    ev = self.drip.observe(prev["q"], text, weight=1.8, kind="correction")
                    r["drip"] = ev
                    BUS.emit(self.id, "drip", ev)
            # The self books the arrival and the intention *before* the mouth
            # moves. A lesion can only damage what comes out, never the intent.
            now_ts = now()
            ent = self.entity
            # The old self-policy layer stays off the live path: the seed is
            # one growing model, not a script of needs and goals.
            enabled = False
            banter = ent.note_user(text, now=now_ts) if enabled else {}
            lesion = ent.lesion if enabled else "none"
            decision = ent.begin_reply(now=now_ts) if enabled else None
            spoken = apply_lesion(lesion, intact) if enabled else intact
            r["reply"] = spoken
            # The exchange itself is lived language: the decoder sees the
            # question and the answer together, so it learns to answer rather
            # than only to read. Only speech the speaking region produced is
            # taught back; a quiet turn or a lesioned output is never filed.
            self._learn_exchange(text, intact, source if pure else "")
            r["timing_ms"] = {"wait": round((_t1 - _t0) * 1000),
                              "reply": round((_t2 - _t1) * 1000),
                              "learn": round((time.monotonic() - _t2) * 1000)}
            if intact:
                self.meta["last_exchange"] = {"q": text[:400], "a": intact[:600], "at": now_ts}
            try:
                lived = f"visitor said {text}. i said {intact}." if intact else f"visitor said {text}."
                self.living.offer(lived, kind="talk", now=now_ts)
            except Exception:
                pass
            self.sync_from(r)
            self._bond_after_chat(bool(r["accepted"]))
            if pure and not babble:
                self._remember_talk(text, intact, "visitor")
            self.log_choice(text, bool(r["accepted"]), "conversation", r.get("thought", ""))
            if enabled:
                ent.note_assistant(intact, delivered=bool(spoken.strip()),
                                   accepted=bool(r.get("accepted")), now=now_ts)
                ent.save()
                r["entity"] = {
                    "lesion": lesion, "lesion_note": describe_lesion(lesion),
                    "mood": ent.mood(), "goal": ent.goal["text"] if ent.goal else None,
                    "decision": decision.get("id") if decision else None,
                    "mean_need": round(ent.mean_need(), 3),
                    "answered_reach": bool(banter.get("answered_reach")),
                }
            if not r["accepted"]:
                BUS.emit(self.id, "choice", {"topic": text[:80], "accepted": False,
                                             "reason": "declined in conversation"})
            # The hold is measured from the end of the turn, not its start: a
            # first conversation may take longer than the hold itself.
            if self._digesting:
                self._digest_resume_at = now() + DIGEST_CHAT_HOLD
            return r

    def nurture(self, text: str, domain: str = "dialogue", weight: int = 1) -> dict:
        """Learn one passage the companion chose, on the same path the loop uses."""
        with self.lock:
            self.start()
            r = self.core.call(cmd="nurture", text=text[:4000], domain=domain,  # type: ignore[union-attr]
                               weight=max(1, min(int(weight), 8)),
                               surface=1 if domain == "dialogue" else 0,
                               speak=1 if (domain != "dialogue" and self.talk_ready()) else 0,
                               timeout=PRIOR_TIMEOUT if domain == "dialogue" else None)
            self.sync_from(r)
            if domain == "dialogue":
                self.meta["talk_pairs"] = int(self.meta.get("talk_pairs", 0) or 0) + 1
                self._drip_observe(text, weight=weight, kind="lesson")
            # Dialogue is filed straight into the speaking region; anything
            # else is raw reading, so it also enters the digest gate.
            if domain != "dialogue":
                self.gate.receive(text[:4000], "nurture", str(domain or ""))
                self.meta["gate"] = self.gate.state()
                self._digest_tick()
                self.save()
            return r

    def _note_vocab(self, text: str) -> None:
        """Remember the words this seed has read (for the babble check)."""
        self._vocab.update(w.lower() for w in _WORD.findall(str(text or "")))

    def _drip_observe(self, text: str, weight: float = 1.0,
                      kind: str = "lesson") -> dict | None:
        """Let one taught answer drip onto the belief layer (never a reply)."""
        q, a = split_pair(text)
        if not q:
            return None
        ev = self.drip.observe(q, a, weight=weight, kind=kind)
        if ev.get("event") in ("softened", "challenged", "reflowed"):
            BUS.emit(self.id, "drip", ev)
        return ev

    def _learn_exchange(self, question: str, answer: str, source: str = "") -> None:
        """File one conversation as a passage the decoder can answer from.

        The predictive core learns from text, and a reply is only learnable if
        it appears next to the thing it answers. The pair is filed at a lower
        weight than a tutor exchange: it is the seed's own speech, so it
        teaches shape, not authority.

        Only speech the speaking region actually produced is filed back. A
        fallback line or a rejected/garbled decode is the boundary talking,
        not the model; teaching it back would drill a template or reinforce
        noise in the region that is meant to learn language from real talk."""
        q = str(question or "").strip()
        a = str(answer or "").strip()
        if source not in PURE_REPLY_SOURCES:
            return
        if len(q) < 8 or len(a) < 8 or not self.core or not self.core.alive():
            return
        if not speech_like(a, q, self._vocab):
            # Babble: the region spoke, but not in words it has learned.
            # Filing it back would drill noise into the organ learning speech.
            self.meta["babble_skipped"] = int(self.meta.get("babble_skipped", 0) or 0) + 1
            return
        text = f"{q[:400]} {a[:600]}"
        try:
            r = self.core.call(cmd="nurture", text=text, domain="dialogue", weight=2,
                               surface=1, timeout=PRIOR_TIMEOUT)
            self.sync_from(r)
            # A lived exchange is talk practice too.
            self.meta["talk_pairs"] = int(self.meta.get("talk_pairs", 0) or 0) + 1
            # What the speaking region itself said coats the belief layer
            # thinly: its own words are the weakest evidence there is.
            self.drip.observe(q, a, weight=0.5, kind="speech")
        except Exception as exc:
            self.meta["exchange_error"] = f"{type(exc).__name__}: {exc}"[:160]

    @staticmethod
    def _verify_code(reply: str) -> dict:
        """Run the seed's own snippet through the language, not the machine.

        A syntax check is what the companion can do before showing code: it
        costs nothing, executes nothing, and lets the seed be honest when what
        it wrote does not parse. Execution stays in the sandbox organ."""
        text = str(reply or "")
        body, out, fence = [], [], False
        for line in text.splitlines():
            if line.strip().startswith("```"):
                fence = not fence
                continue
            body.append(line) if fence else out.append(line)
        code = "\n".join(body).strip("\n")
        if not code:
            return {"code": "", "code_ok": False, "code_error": "no code block"}
        try:
            compile(code, "<seedmind>", "exec")
        except SyntaxError as exc:
            msg = f"{exc.msg} (line {exc.lineno})"
            spoken = "I wrote this, but it does not parse yet: " + msg
            return {"code": code, "code_ok": False, "code_error": msg,
                    "reply": spoken + "\n" + text}
        return {"code": code, "code_ok": True, "code_error": ""}

    def living_view(self) -> dict:
        return self.living.status()

    def _living_tick(self, st: dict | None = None) -> None:
        """One beat of the always-on loop, on its own real-time cadence."""
        if not LIVING_ON or not self.meta.get("living_enabled", True):
            return None
        if not self.core or not self.core.alive():
            return None
        t = now()
        if self._living_last and (t - self._living_last) < LIVING_EVERY:
            return None
        self._living_last = t
        self._living_busy = True
        try:
            m = self.living.tick(self.core.call, now=t, status=st)  # type: ignore[union-attr]
        except Exception as exc:  # a bad beat must not stop the seed
            log(f"seed {self.id}: living tick: {exc}")
            return None
        finally:
            self._living_busy = False
        if isinstance(m, dict):
            errs = [f"{k}={m[k]}" for k in
                    ("eval_error", "predict_error", "train_error", "speak_error",
                     "rest_error", "status_error")
                    if m.get(k)]
            if errs:
                log(f"seed {self.id}: living beat {m.get('id')} {m.get('act')} "
                    f"has a failed measurement: " + "; ".join(errs))
            try:
                with self.lock:
                    self._maybe_training_report()
            except Exception as exc:
                log(f"seed {self.id}: training report: {exc}")
        return m

    def _report_holdout_texts(self) -> list[str]:
        """The fixed held-out passages this report measures against.

        Same corpus list and split as scripts/live_loop.py so an app seed and
        a standalone living run can be compared directly after the same state.
        """
        if self._report_holdout is None:
            paths = [ROOT / "data" / "corpus" / n for n in REPORT_CORPUS
                     if (ROOT / "data" / "corpus" / n).is_file()]
            try:
                passages = measure_mod.load_passages([str(p) for p in paths])
                holdout, _ = measure_mod.holdout_split(passages, REPORT_HOLDOUT)
            except Exception:
                holdout = []
            self._report_holdout = holdout
        return self._report_holdout

    def _report_busy(self) -> bool:
        with self._report_lock:
            return bool(self._report_running)

    def _report_progress(self, beat: int, phase: str, **extra) -> None:
        with self._report_lock:
            if self._report_beat == beat:
                self._report_phase = phase
        BUS.emit(self.id, "report", {"phase": phase, "beat": beat, **extra})

    def training_report_view(self) -> dict:
        with self._report_lock:
            running = bool(self._report_running)
            phase = self._report_phase
            beat = int(self._report_beat)
            started = float(self._report_started)
        last = self._report_last if isinstance(self._report_last, dict) else {}
        last_model = last.get("model") if isinstance(last.get("model"), dict) else {}
        last_qa = last.get("web_qa") if isinstance(last.get("web_qa"), dict) else {}
        return {
            "enabled": bool(TRAIN_REPORT_ON),
            "every": int(TRAIN_REPORT_EVERY),
            "running": running,
            "phase": phase,
            "beat": beat,
            "last_beat": int(self._report_last_beat),
            "last_held_out_loss": last.get("held_out_loss"),
            "last_held_out_bpc": last.get("held_out_bpc"),
            "last_answer_loss": last_qa.get("answer_loss"),
            "last_params": last_model.get("params"),
            "last_tokens": last_model.get("tokens"),
            "next_beat": int(self._report_next_beat),
            "living_beat": int(self.living.tick_count),
            "elapsed_s": round(max(0.0, now() - started), 1) if running else 0.0,
        }

    def _maybe_training_report(self) -> dict | None:
        """Start the periodic training report off the tick path.

        The measurements are the same report the standalone living loop
        prints: held-out loss, digested-web answers, model shape and sampled
        speech. The work used to run inside the tick while the seed lock was
        held, which froze every dashboard request for the whole report. The
        worker now measures in the background; the tick loop waits while it
        runs so the model stays still between readings, and the dashboard
        keeps answering.
        """
        if not TRAIN_REPORT_ON or not self.core or not self.core.alive():
            return None
        beat = int(self.living.tick_count)
        with self._report_lock:
            if self._report_running:
                return None
            # Keep one measurement sidecar at a time on a small machine.
            if self._unseen_running:
                return None
            if self._report_next_beat >= 0:
                if beat < self._report_next_beat:
                    return None
            elif self._report_last_beat >= 0 and beat - self._report_last_beat < TRAIN_REPORT_EVERY:
                return None
            self._report_last_beat = beat
            self._report_running = True
            self._report_phase = "start"
            self._report_beat = beat
            self._report_started = time.time()
            core = self.core
            train_dir = self.dir / "training"
            # Snapshot the living facts while the tick still holds the seed
            # lock, so the report describes this exact beat even though the
            # measuring itself runs without that lock.
            snap = SimpleNamespace(
                memories=list(self.living.memories),
                inbox=list(self.living.inbox),
            )
            acts = {a: 0 for a in living_mod.ACTS}
            for mm in list(self.living.moments)[-120:]:
                a = mm.get("act")
                if a in acts:
                    acts[a] += 1
            values = {a: round(float(self.living.values[a]["value"]), 4)
                      for a in living_mod.ACTS}
            trained = {k: int(self.living.token_account.get(k, 0))
                       for k in living_mod.TOKEN_SOURCES}
            memories = len(self.living.memories)
            inbox = len(self.living.inbox)
            t0 = self._report_t0
        BUS.emit(self.id, "report", {"phase": "start", "beat": beat,
                                     "every": int(TRAIN_REPORT_EVERY)})
        thread = threading.Thread(
            target=self._training_report_worker,
            args=(beat, core, train_dir, snap, acts, values, trained,
                  memories, inbox, t0),
            daemon=True, name=f"report-{self.id}")
        self._report_thread = thread
        thread.start()
        return None

    def _measure_training_report(self, call, beat, train_dir, snap, acts, values,
                                 trained, memories, inbox, t0) -> dict:
        self._report_progress(beat, "held_out")
        holdout = self._report_holdout_texts()
        loss, loss_bpc = (None, None)
        if holdout:
            try:
                loss, loss_bpc = measure_mod.mean_loss(call, holdout)
            except Exception:
                loss, loss_bpc = (None, None)
        self._report_progress(beat, "questions")
        train_dir.mkdir(parents=True, exist_ok=True)
        qa_rec = None
        try:
            pairs = measure_mod.load_or_build_qa_eval(
                train_dir / "web-qa-eval.jsonl", snap, REPORT_QA)
            if pairs:
                qa_rec = measure_mod.eval_web_qa(call, pairs, 2)
        except Exception:
            qa_rec = None
        self._report_progress(beat, "speech")
        st = call(cmd="status")
        cx = st.get("cortex") if isinstance(st.get("cortex"), dict) else {}
        px = cx.get("predict") if isinstance(cx.get("predict"), dict) else {}
        model = {k: px.get(k) for k in
                 ("arch", "dim", "layers", "params", "tokens", "passages", "updates",
                  "loss", "loss_recent", "merges", "growth", "window")}
        m_params = int(model.get("params") or 0)
        m_tokens = int(model.get("tokens") or 0)
        rec = {
            "beat": beat,
            "at": now(),
            "elapsed_s": round(now() - t0, 2),
            "source": "app",
            "held_out_loss": None if loss is None else round(loss, 4),
            "held_out_bpc": None if loss_bpc is None else round(loss_bpc, 4),
            # Same number as bpc for ASCII text; named as the standard
            # tokenizer-independent unit so models can be compared by it.
            "held_out_bpb": None if loss_bpc is None else round(loss_bpc, 4),
            "growth": {
                "tokens_per_param": round(m_tokens / m_params, 4) if m_params else None,
                "compute_flops": int(6 * m_params * m_tokens) if m_params and m_tokens else None,
                "bits_per_byte": None if loss_bpc is None else round(loss_bpc, 4),
                "compression_vs_bytes": None if not loss_bpc or loss_bpc <= 0
                else round(8.0 / loss_bpc, 3),
            },
            "model": model,
            "acts": acts,
            "values": values,
            "trained_tokens": trained,
            "memories": memories,
            "inbox": inbox,
            "web_qa": qa_rec,
            "anchor": None,
            "replies": measure_mod.sample_replies(call, REPORT_REPLIES),
        }
        return rec

    def _training_report_worker(self, beat, core, train_dir, snap, acts, values,
                                trained, memories, inbox, t0) -> None:
        ok = False
        rec = None
        side = None
        tmp_dir = None
        try:
            train_dir.mkdir(parents=True, exist_ok=True)
            # Keep the sidecar's working set in RAM when the host has room;
            # a disk bridge here would add per-report I/O for no gain. On a
            # small host use a temporary bridge that is deleted afterwards.
            if available_ram_mb() < 768:
                tmp_dir = tempfile.mkdtemp(prefix="report-", dir=str(train_dir))
            side_call = None
            try:
                side = Core(
                    self.brain_path,
                    int(self.meta.get("seed_value", 1) or 1),
                    self.cortex_file,
                    int(self.meta.get("cortex_max", DEFAULT_CORTEX_MAX)
                        or DEFAULT_CORTEX_MAX),
                    sidecar=True, bridge_dir=tmp_dir,
                    threads=max(1, physical_cores() - 1))
                if not side.alive():
                    raise CoreError("report sidecar did not start: "
                                    + side._stderr_tail())
                side.call(cmd="status", timeout=CORE_TIMEOUT)
                side.call(cmd="config",
                          x_params=int(self.meta.get("x_params", DEFAULT_X)),
                          y_params=int(self.meta.get("y_params", DEFAULT_Y)),
                          xy_params=int(self.meta.get("xy_params", DEFAULT_XY)),
                          timeout=CORE_TIMEOUT)
                side.call(cmd="setparams",
                          params=int(self.meta.get("params", 0) or 0),
                          timeout=CORE_TIMEOUT)

                def side_call(**kw):
                    return side.call(timeout=max(CORE_TIMEOUT, 180.0), **kw)
            except Exception as exc:
                if side is not None:
                    try:
                        side.close()
                    except Exception:
                        pass
                    side = None
                log(f"seed {self.id}: report sidecar unavailable "
                    f"({type(exc).__name__}: {exc}); measuring on the main core")
            try:
                rec = self._measure_training_report(
                    side_call if side_call is not None else core.call,
                    beat, train_dir, snap, acts, values, trained,
                    memories, inbox, t0)
            except Exception as exc:
                if side is None:
                    raise
                # The sidecar failed mid-report; retry on the live core while
                # the tick loop is still paused, so the scores stay exact.
                log(f"seed {self.id}: report sidecar failed "
                    f"({type(exc).__name__}: {exc}); retrying on the main core")
                try:
                    side.close()
                except Exception:
                    pass
                side = None
                rec = self._measure_training_report(
                    core.call, beat, train_dir, snap, acts, values, trained,
                    memories, inbox, t0)
            try:
                with open(train_dir / "curve.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fsutil.atomic_write_json(train_dir / "latest.json", rec)
            except OSError as exc:
                log(f"seed {self.id}: could not write training report: {exc}")
                rec = None
            else:
                ok = True
                self._report_last = rec
                model = rec.get("model") or {}
                qa_rec = rec.get("web_qa")
                log(f"seed {self.id}: report beat={beat} held_out={rec['held_out_loss']} "
                    f"qa={None if not qa_rec else qa_rec.get('answer_loss')} "
                    f"params={model.get('params')} tokens={model.get('tokens')}")
        except Exception as exc:
            log(f"seed {self.id}: training report: {exc}")
        finally:
            if side is not None:
                try:
                    side.close()
                except Exception:
                    pass
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            with self._report_lock:
                self._report_running = False
                self._report_thread = None
                self._report_phase = ""
                # Rest after the measurement before the next one starts. On a
                # small machine a report that takes longer than its beat gap
                # would otherwise run back-to-back and steal CPU forever.
                self._report_next_beat = int(self.living.tick_count) + TRAIN_REPORT_EVERY
            BUS.emit(self.id, "report", {
                "phase": "done" if ok else "failed", "beat": beat,
                "held_out_loss": None if not rec else rec.get("held_out_loss"),
                "answer_loss": None if not rec or not rec.get("web_qa")
                else rec["web_qa"].get("answer_loss"),
                "params": None if not rec else (rec.get("model") or {}).get("params"),
            })

    def contemplate(self) -> dict:
        """One quiet tick of thought between passages."""
        with self.lock:
            if not self.core or not self.core.alive():
                return {}
            r = self.core.call(cmd="contemplate")  # type: ignore[union-attr]
            self.sync_from(r)
            return r

    @staticmethod
    def night_seconds(awake: float, share: float, depth: float) -> float:
        """How long this night lasts, given the day that just ended.

        The share is what makes a newborn rest half its life and a grown
        companion a quarter: solving asleep/(awake+asleep) = share gives
        asleep = awake * share/(1-share). Depth only nudges it, so a hard day
        is a slightly longer night, never a different proportion."""
        share = max(0.10, min(0.60, float(share)))
        seconds = max(0.0, float(awake)) * share / (1.0 - share)
        seconds *= 0.85 + 0.30 * max(0.0, min(1.0, float(depth)))
        return max(NIGHT_MIN, min(NIGHT_MAX, seconds))

    def _begin_sleep(self, st: dict) -> dict:
        """Consolidate, then hold the seed asleep for a visible interval.

        Depth comes from the mean surprise of the episodes consolidated, so a
        day of hard problems earns a longer night. Reading resumes only when
        the interval ends."""
        r = self.sleep()
        # A night is only over when every age-scaled pass has run. A short
        # answer from the engine is a night to repeat, not a night to skip:
        # waking early on half-consolidated weights is what makes a fast pace
        # shallow.
        passes = int(r.get("passes", 0) or 0)
        done = int(r.get("passes_done", passes) or 0)
        self._sleep_pending = bool(passes and done < passes)
        # A core that cannot finish a night must not stall the seed forever:
        # three attempts is a whole night's worth of patience.
        if not self._sleep_pending:
            self._sleep_tries = 0
        depth = max(0.0, min(1.0, float(r.get("sleep_depth", 0.25) or 0.25)))
        # A newborn sleeps half its life and an adult a quarter, so the night
        # is sized from the awake stretch that just ended. The core reports the
        # share, so waking stretches lengthen on their own as it matures.
        share = max(0.10, min(0.60, float(r.get("sleep_share", 0.35) or 0.35)))
        awake = max(0.0, now() - self._awake_since)
        seconds = self.night_seconds(awake, share, depth)
        self._sleep_started = now()
        self._sleep_until = self._sleep_started + seconds
        self._sleep_depth = depth
        self._sleep_passes = int(r.get("passes", 0) or 0)
        self._sleep_blocks = int(r.get("blocks", 2) or 2)
        self._sleep_gap_ms = float(r.get("gap_ms", 0.0) or 0.0)
        self._sleep_share = share
        self._last_sleep_emit = self._sleep_started
        BUS.emit(self.id, "sleeping", {"seconds": round(seconds, 2),
                                       "depth": round(depth, 3),
                                       "share": round(share, 3),
                                       "passes": self._sleep_passes,
                                       "blocks": self._sleep_blocks,
                                       "coined": r.get("coined_symbols", [])})
        # A night is when the body is allowed to change itself: once the
        # consolidation passes are done, the seed may grow an organ it has
        # been missing. The counter is what paces it, not a wall clock.
        if not self._sleep_pending:
            # Only a night that actually consolidated counts as a night, and
            # that is the clock the body's growth is paced by.
            self.meta["organogenesis_nights"] = \
                int(self.meta.get("organogenesis_nights", 0) or 0) + 1
            if self.meta.get("organogenesis", True):
                grown = self.grow_organ()
                if grown.get("ok"):
                    r["organ"] = grown
        out = dict(r)
        out.update({"seconds": round(seconds, 2), "share": round(share, 3),
                    "blocks": self._sleep_blocks, "passes": self._sleep_passes,
                    "passes_done": int(r.get("passes_done", self._sleep_passes) or 0),
                    "night_decay": float(r.get("night_decay", 0.0) or 0.0),
                    "complete": not self._sleep_pending,
                    "gap_ms": round(self._sleep_gap_ms, 1)})
        return out

    def sleep(self) -> dict:
        with self.lock:
            self.start()
            self._apply_config()
            r = self.core.call(cmd="sleep")  # type: ignore[union-attr]
            self.sync_from(r)
            if now() - self._last_lex_write > 10:
                self._last_lex_write = now()
                self.write_lexicon()
            self.meta["last_thought"] = r.get("reply", "")
            if r.get("practice"):
                pr = r["practice"]
                audio = (r.get("senses") or {}).get("audio", {})
                live = self.meta.setdefault("voice", {})
                live.update({
                    "general_frames": int(audio.get("general_frames", 0)),
                    "practice_cycles": int(audio.get("practice_cycles", 0)),
                    "practice_syllables": int(audio.get("practice_syllables", 0)),
                })
                self.meta["practice"] = {
                    "cycles": int(audio.get("practice_cycles", 0)),
                    "syllables": 0,
                    "total_syllables": int(audio.get("practice_syllables", 0)),
                    "pitch": float(audio.get("self_pitch", 0.0)),
                    "glyph": audio.get("glyph", ""),
                    "general_frames": int(audio.get("general_frames", 0)),
                    "at": now(),
                }
            self._absorb_shared_glyphs(r.get("coined_symbols", []))
            # Consolidation can run many times a minute; the expensive extras
            # (invention files, lexicon rewrite) are paced, not the learning.
            if now() - self._last_invent > 45:
                self._last_invent = now()
                inv = self._dream_invent()
                if inv:
                    r["invention"] = inv
            self.save()
            # A night inside a digest is one round of many: the dashboard
            # shows the phase, so it must not stack a toast per round.
            BUS.emit(self.id, "sleep", {"thought": r.get("reply", ""),
                                        "coined": r.get("coined_symbols", []),
                                        "params": r.get("params", 0),
                                        "quiet": bool(self._digesting)})
            return r

    def greet(self) -> dict:
        with self.lock:
            self.start()
            returning = self.note_visit()
            self.sync_bond(returning=returning)
            self.sync_proprio()
            r = self.core.call(cmd="greet")  # type: ignore[union-attr]
            if r.get("held"):
                r["held"] = True
                r["reason"] = "low profile with an unrecognised visitor"
                r["social"] = self.social_view()
                return r
            # Purity: a greeting is shown only when the speaking region spoke
            # it. The composer's greeting frame or a folded spine line is not
            # the seed, and the night's dream text is not speech either.
            src = str(r.get("source", "") or "")
            r["reply"] = (spoken_reply(r.get("reply", ""))
                          if src in PURE_REPLY_SOURCES else "")
            if not r["reply"]:
                r["quiet"] = True
                r["withheld_source"] = src or "none"
                r["source"] = "quiet"
            self.sync_from(r)
            self.meta["last_greeting"] = r.get("reply", "")
            pending = self.meta.pop("pending_invention", None)
            if pending:
                r["invention"] = pending
                self.meta["pending_invention"] = None
            self.save()
            return r

    def lexicon(self, limit: int = 80) -> dict:
        with self.lock:
            self.start()
            return self.core.call(cmd="lexicon", limit=limit)  # type: ignore[union-attr]

    def write_lexicon(self) -> None:
        """Mirror the lexicon to a human-readable file next to the brain."""
        try:
            lex = self.lexicon(limit=2000)  # human-readable mirror, not the source of truth
        except CoreError:
            return
        lines = ["# SeedMind Mentalese lexicon", "# id|glyph|gloss|coined|uses|depth|valence"]
        for e in reversed(lex.get("lexicon", [])):
            gloss = str(e["gloss"]).replace("|", "/")
            lines.append(
                f"{e['id']}|{e['glyph']}|{gloss}|{e['coined']}|{e['uses']}|{e['depth']}|{e['valence']}"
            )
        (self.dir / "mentalese.lex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def log_choice(self, text: str, accepted: bool, source: str, reason: str = "") -> None:
        choice = {
            "t": now(),
            "topic": " ".join(text.split())[:240],
            "accepted": bool(accepted),
            "source": source,
            "reason": reason[:160],
        }
        choices = self.meta.setdefault("choices", [])
        choices.append(choice)
        del choices[:-CHOICE_LOG_CAP]
        BUS.emit(self.id, "choice", choice)

    def _absorb_shared_glyphs(self, symbols: list) -> None:
        if not symbols:
            return
        shared = self.bond.setdefault("shared_glyphs", [])
        added = 0
        for sym in symbols:
            glyph = str(sym.get("glyph", "")).strip()
            if glyph and glyph not in shared:
                shared.append(glyph)
                added += 1
        del shared[:-80]
        if added:
            self.bond["trust"] = min(
                1.0, float(self.bond.get("trust", 0.30)) + 0.004 * added
            )
        self.save_bond()

    def _dream_invent(self) -> dict | None:
        """Sleep-time invention, gated by maturity and the user's toggle."""
        if not self.meta.get("invention", True) or self.invention_level() < 1:
            return None
        try:
            result = self.invent()
        except Exception as exc:  # never let a failed dream break sleep
            log(f"invention {self.id}: {exc}")
            return None
        return result.get("invention") if result.get("ok") else None

    def grow_organ(self) -> dict:
        """Grow one internal organ for itself, unprompted.

        The bottleneck comes from the seed's own measurements; the code is
        synthesized here, judged by the Heart, and kept only if it passes its
        own tests in the sandbox. Nothing is attached on faith."""
        with self.lock:
            self.start()
            self._apply_config()
            try:
                result = organogenesis.grow(self)
            except Exception as exc:  # a failed growth never breaks a night
                log(f"organogenesis {self.id}: {exc}")
                return {"ok": False, "error": str(exc)}
            if result.get("ok"):
                self.save()
                BUS.emit(self.id, "organ", result)
            return result

    def invent(self) -> dict:
        """Conceive, test and save one original artefact, unprompted."""
        with self.lock:
            self.start()
            params = int(self.meta.get("params", 0))
            x = int(self.meta["x_params"])
            xy = int(self.meta["xy_params"])
            lv = invention.level(params, x, xy)
            if lv < 1:
                return {"ok": False, "locked": True, "level": 0,
                        "reason": "invention unlocks at womb exit"}
            if not self.meta.get("invention", True):
                return {"ok": False, "off": True, "level": lv}
            st = self.core.call(cmd="status")  # type: ignore[union-attr]
            self.sync_from(st)
            lex = self.lexicon(limit=200).get("lexicon", [])
            salt = int(now()) ^ (self._tick * 2654435761) ^ int(self.meta.get("coined", 0))
            sp = invention.spark(lex, st.get("cortex", {}), int(st.get("mood_id", 0)),
                                 salt, params)
            verdict = self.judge(sp["concept"])
            if not verdict.get("accepted", False):
                self.log_choice(sp["concept"], False, "invention", "value gate refused")
                return {"ok": False, "refused": True, "spark": sp["glyph"],
                        "reason": "value gate", "harmony": verdict.get("harmony")}
            art = invention.compose(
                sp, lv, lambda code: self.organs.sandbox_run(code, self.judge, sp["concept"])
            )
            if not art.get("ok"):
                # The cerebellum learns from the miss: an action that did not
                # land makes the next one more carefully weighed.
                self.core.call(cmd="outcome", ok=0, err=0.35)  # type: ignore[union-attr]
                self.log_choice(sp["concept"], False, "invention",
                                art.get("reason", "sandbox tests failed"))
                return {"ok": False, "spark": sp["glyph"], **art}
            self.core.call(cmd="outcome", ok=1, err=0.0)  # type: ignore[union-attr]
            stamp = int(now() * 1000)
            name = f"{stamp}-invention.html"
            (self.dir / "creations" / name).write_text(art["html"], encoding="utf-8")
            entry = {
                "id": f"{stamp}-invention",
                "kind": "invention",
                "file": name,
                "created": now(),
                "mood": st.get("mood", ""),
                "title": art["title"],
                "spark": art["spark"],
                "domain": art["domain"],
                "motif": art["motif"],
                "level": lv,
                "level_name": invention.level_name(lv),
                "tests": art["tests"],
                "attempts": art["attempts"],
            }
            if art.get("code"):
                code_name = f"{stamp}-invention.py"
                (self.dir / "creations" / code_name).write_text(art["code"], encoding="utf-8")
                entry["code_file"] = code_name
            # The seed keeps its own desk: the art it made goes to play, the
            # code it wrote to work.
            desk = {"work": [], "play": []}
            routed = self.desk_route(self.dir / "creations" / name, "play")
            if routed:
                desk["play"].append(routed["name"])
            if entry.get("code_file"):
                routed = self.desk_route(self.dir / "creations" / entry["code_file"], "work")
                if routed:
                    desk["work"].append(routed["name"])
            entry["desk"] = desk
            self.meta.setdefault("creations", []).append(entry)
            self.meta["creations"] = self.meta["creations"][-40:]
            self.meta.setdefault("inventions", []).append(entry)
            self.meta["inventions"] = self.meta["inventions"][-40:]
            self.meta["pending_invention"] = entry
            self._bond_project("invention", entry["title"])
            self.log_choice(entry["title"], True, "invention",
                            f"level {lv}, tests {entry['tests']}")
            self.sync_proprio()
            self.save()
            BUS.emit(self.id, "invention", entry)
            BUS.emit(self.id, "creation", entry)
            return {"ok": True, "invention": entry, "sequence": art.get("sequence", [])}

    # -- supervised web study ---------------------------------------------
    def _remember_talk(self, you: str, seed: str, who: str = "tutor") -> None:
        """Keep the last few exchanges for the tutor's snapshot."""
        rows = self.meta.setdefault("tutor_talk", [])
        rows.append({"t": now(), "you": str(you or "")[:240],
                     "seed": str(seed or "")[:240], "who": who})
        del rows[:-8]

    # -------------------------------------------------------------- tutor
    def tutor_turn(self, force: bool = False, st: dict | None = None) -> dict | None:
        """One Socratic turn: the tutor asks, the seed answers in its own voice.

        The exchange is then lived rather than overheard: both sides are filed
        into the cortex under the `dialogue` trunk and fed to the predictive
        core, so the next answer is shaped by the conversation that produced
        this one. The seed still decides whether to accept it - a passage it
        judges dissonant is declined and learned from not at all.
        """
        st = dict(st or self.status())
        if not force and not self.tutor.due(st, self.meta):
            return None
        if not self._tutor_lock.acquire(blocking=False):
            return None
        try:
            stream_stats = self.stream.stats()
            turn = self.tutor.turn(st, self.meta, stream_stats)
            if not turn:
                turn = self.tutor.local_prompt(stream_stats,
                                               self.meta.get("weak_domains") or [])
                if not turn:
                    return None
        finally:
            self._tutor_lock.release()
        text = str(turn.get("text", "")).strip()
        if len(text) < 12:
            return None
        with self.lock:
            self.start()
            r = self.core.call(cmd="perceive", text=text[:1200])  # type: ignore[union-attr]
            self.sync_from(r)
            reply = spoken_reply(str(r.get("reply", "") or ""))
            self._remember_talk(text, reply, "tutor")
            self._learn_dialogue(text, reply)
            event = {"t": now(), "text": text, "reply": reply,
                     "kind": turn.get("kind", "question"),
                     "local": bool(turn.get("local")),
                     "model": turn.get("model", "")}
            self.meta["tutor_last"] = event
            self.save()
            BUS.emit(self.id, "tutor", event)
            return event

    def _learn_dialogue(self, question: str, answer: str) -> None:
        """File one tutor exchange as dialogue, in the mind that just had it.

        The passage carries both sides, so the predictive core learns the
        shape of a question and the shape of an answer to it, and the cortex
        files it under the `dialogue` trunk rather than under whatever domain
        the words happen to look like.
        """
        text = f"tutor: {str(question or '').strip()}\nseed: {str(answer or '').strip()}"
        if len(text.strip()) < 24:
            return
        try:
            r = self.core.call(cmd="nurture", text=text[:1600], domain="dialogue",  # type: ignore[union-attr]
                               weight=DIALOGUE_WEIGHT)
            self.sync_from(r)
            self.meta["dialogue_turns"] = int(self.meta.get("dialogue_turns", 0) or 0) + 1
        except Exception as exc:  # a conversation that cannot be filed is still a conversation
            self.meta["tutor_error"] = f"{type(exc).__name__}: {exc}"[:160]

    def _tutor_step_async(self, st: dict | None = None) -> None:
        """Ask the tutor off the tick path: a slow socket must not stall growth."""
        if not self.tutor.enabled() or self.tutor.paused() or self._tutor_lock.locked():
            return
        if not self.tutor.due(st or {}, self.meta):
            return

        def run() -> None:
            try:
                self.tutor_turn(force=True, st=st)
            except Exception as exc:  # a tutor who fails is a quiet evening
                self.meta["tutor_error"] = f"{type(exc).__name__}: {exc}"[:160]

        threading.Thread(target=run, daemon=True, name=f"tutor-{self.id}").start()

    def tutor_view(self) -> dict:
        view = self.tutor.view()
        # Turns are exchanges actually filed into the mind, so they survive a
        # restart the same way the mind does; the in-memory count is a floor.
        view["turns"] = max(int(self.meta.get("dialogue_turns", 0) or 0),
                            int(view.get("turns") or 0))
        view["last"] = self.meta.get("tutor_last") or self.tutor.last
        view["talk"] = (self.meta.get("tutor_talk") or [])[-6:]
        # The full pool view, keys masked: the dashboard draws the endpoint
        # rows from here, so one request paints the whole panel.
        pool = world_llm.pool() if TUTOR_POOL else None
        view["pool"] = pool.pool() if pool else {"endpoints": [], "healthy": 0}
        return view

    def tutor_apply(self, action: str, payload: dict | None = None) -> dict:
        out = self.tutor.apply(action, payload or {})
        self.save()
        return {**out, "tutor": self.tutor_view()}

    # ------------------------------------------------------------- stream
    def stream_view(self) -> dict:
        stats = self.stream.stats()
        stats["library"] = self.library.stats()
        stats["weak_domains"] = self.meta.get("weak_domains") or self.stream.weak_domains()
        stats["fed_total"] = int(self.meta.get("fed_total", 0) or 0)
        stats["declined_total"] = int(self.meta.get("declined_total", 0) or 0)
        stats["steered"] = list(self.meta.get("steered_topics") or [])
        return stats

    def stream_topic(self, topic: str) -> dict:
        out = self.stream.add_topic(topic)
        self.save()
        return {**out, "stream": self.stream_view()}

    def stream_url(self, url: str) -> dict:
        out = self.stream.add_url(url)
        self.save()
        return {**out, "stream": self.stream_view()}

    def stream_drop_topic(self, topic: str) -> dict:
        out = self.stream.drop_topic(topic)
        self.save()
        return {**out, "stream": self.stream_view()}

    def stream_path(self, path: str) -> dict:
        out = self.stream.add_path(path)
        self.save()
        return {**out, "stream": self.stream_view()}

    def stream_drop_path(self, path: str) -> dict:
        out = self.stream.drop_path(path)
        self.save()
        return {**out, "stream": self.stream_view()}

    def stream_online(self, value=None) -> dict:
        with self.stream.lock:
            self.stream.online = (not self.stream.online) if value is None else bool(value)
        self.save()
        return {"ok": True, "stream": self.stream_view()}

    def ingest_paste(self, title: str, text: str, domain: str = "") -> dict:
        """A pasted or uploaded document enters the training stream at once."""
        entry = None
        try:
            entry = self.library.add(title, text, domain)
        except ValueError as exc:
            return {"ok": False, "reason": str(exc)}
        out = self.stream.ingest_text(text, title=title,
                                      domain=domain or entry.get("domain", ""),
                                      source="pack")
        self.save()
        return {"ok": bool(out.get("ok")), "reason": out.get("reason", ""),
                "pack": entry, "stream": self.stream_view()}

    def ingest_file(self, name: str, raw: bytes) -> dict:
        try:
            text = raw.decode("utf-8", "replace")
        except Exception:
            return {"ok": False, "reason": "that file is not text"}
        return self.ingest_paste(name, text, pathway.classify(text))

    def _crawl_async(self) -> None:
        """Crawl one page off the tick path. A slow socket never stalls growth."""
        if self._stream_busy or not self.stream.online:
            return
        self._stream_busy = True

        def run() -> None:
            try:
                self.stream.poll_web(rounds=2)
            except Exception as exc:  # a failed fetch is a quiet night, never a crash
                self.meta["stream_error"] = f"{type(exc).__name__}: {exc}"[:160]
            finally:
                self._stream_busy = False
                self._last_crawl = now()

        threading.Thread(target=run, daemon=True, name=f"crawl-{self.id}").start()

    def _local_async(self) -> None:
        """Walk the local corpora off the tick path, a slice at a time."""
        if self._stream_busy or not self.stream.paths:
            return
        self._stream_busy = True

        def run() -> None:
            try:
                self.stream.drain_paths(budget=80)
            except Exception as exc:
                self.meta["stream_error"] = f"{type(exc).__name__}: {exc}"[:160]
            finally:
                self._stream_busy = False
                self._last_local = now()

        threading.Thread(target=run, daemon=True, name=f"local-{self.id}").start()

    def _salience(self, doc: dict, source: str) -> float:
        """How much the passage deserves attention: source and freshness, not topic."""
        score = 0.55
        if doc.get("replay"):
            score += 0.10
        if doc.get("source") in ("wikipedia", "arxiv"):
            score += 0.12
        elif doc.get("source") in ("local", "pack"):
            score += 0.08
        if float(doc.get("words", 0) or 0) > 90:
            score += 0.06
        return round(min(1.0, score), 3)

    def evaluate_unseen(self, save: bool = True) -> dict:
        """Score the seed on prompts it was never taught (read-only).

        The probes are never in the stream, and the engine answers them
        through the conversation path with nothing filed back. This is the
        progress number that cannot be earned by repetition.
        """
        with self.lock:
            if not self.core or not self.core.alive():
                return {}
            res = probes_mod.evaluate(self.core, vocab=self._vocab)
            blind = probes_mod.evaluate(self.core, prompts=probes_mod.blind_prompts(),
                                        vocab=self._vocab)
            outside = probes_mod.evaluate_outside(self.core)
            cx = (self.meta.get("cortex") or {}).get("predict") or {}
            res["params"] = int(cx.get("params", 0) or 0)
            res["tokens"] = int(cx.get("tokens", 0) or 0)
            res["arch"] = str(cx.get("arch", "") or "")
            res["talk_pairs"] = int(self.meta.get("talk_pairs", 0) or 0)
            pn = int(res.get("count") or 0)
            bn = int(blind.get("count") or 0)
            p_loss = float(res.get("held_out_loss") or 0.0)
            b_loss = float(blind.get("held_out_loss") or 0.0)
            res["blind_count"] = bn
            res["blind_useful"] = int(blind.get("good") or 0)
            res["blind_ratio"] = round(res["blind_useful"] / bn, 4) if bn else None
            res["blind_held_out_loss"] = blind.get("held_out_loss")
            res["outside_count"] = int(outside.get("count") or 0)
            res["outside_quiet"] = int(outside.get("quiet") or 0)
            res["outside_ratio"] = outside.get("quiet_ratio")
            res["val_loss"] = round(((p_loss * pn + b_loss * bn) / (pn + bn))
                                    if (pn + bn) else 0.0, 4)
            res["blind"] = {k: v for k, v in blind.items() if k != "rows"}
            res["outside"] = {k: v for k, v in outside.items() if k != "rows"}
            summary = {k: v for k, v in res.items() if k not in ("rows", "blind", "outside")}
            hist = self.meta.setdefault("unseen", [])
            hist.append(summary)
            del hist[:-32]
            self.meta["unseen_at"] = float(summary.get("at", 0) or 0)
            if save:
                self.save()
            BUS.emit(self.id, "unseen", summary)
            return res

    def beginner_feed(self) -> bool:
        """Is the speaking region still in its simple-English beginner phase?

        Measured in speaking tokens, not wall-clock days: a phone that reads a
        little each day stays on the simple diet for weeks; a workstation that
        reads fast graduates in hours. Simple Wikipedia is the web's closest
        thing to a child's first reading book.
        """
        cx = (self.meta.get("cortex") or {}).get("predict") or {}
        ptok = int(cx.get("tokens", 0) or 0)
        return ptok < SIMPLE_FEED_TOKENS

    def _unseen_tick(self) -> None:
        """Re-score the unseen probes on a read-only sidecar, off the lock.

        The probes are 138 real decodes. Running them on the live core held
        the seed lock for minutes every ten minutes, so chat, greetings and
        the dashboard froze and training stopped. The sidecar maps the same
        files read-only; the live core keeps learning while it scores.
        """
        if not self.talk_ready():
            return
        last = float(self.meta.get("unseen_at", 0) or 0)
        if now() - last < PROBE_EVERY:
            return
        if self._unseen_running or self._report_busy():
            return
        if not self.core or not self.core.alive():
            return
        self._unseen_running = True
        self.meta["unseen_started"] = now()
        vocab = set(self._vocab)
        cx = ((self.meta.get("cortex") or {}).get("predict") or {})
        meta_snap = {
            "params": int(self.meta.get("params", 0) or 0),
            "x_params": int(self.meta.get("x_params", DEFAULT_X)),
            "y_params": int(self.meta.get("y_params", DEFAULT_Y)),
            "xy_params": int(self.meta.get("xy_params", DEFAULT_XY)),
            "speak_params": int(cx.get("params", 0) or 0),
            "speak_tokens": int(cx.get("tokens", 0) or 0),
            "speak_arch": str(cx.get("arch", "") or ""),
            "talk_pairs": int(self.meta.get("talk_pairs", 0) or 0),
        }
        thread = threading.Thread(target=self._unseen_worker, args=(vocab, meta_snap),
                                  daemon=True, name=f"unseen-{self.id}")
        self._unseen_thread = thread
        thread.start()

    def _unseen_worker(self, vocab: set[str], meta_snap: dict) -> None:
        """Measure the unseen scoreboard on a sidecar, then file the result."""
        side = None
        tmp_dir = None
        ok = False
        summary = None
        try:
            if available_ram_mb() < 768:
                tmp_dir = tempfile.mkdtemp(prefix="unseen-", dir=str(self.dir))
            side = Core(
                self.brain_path,
                int(self.meta.get("seed_value", 1) or 1),
                self.cortex_file,
                int(self.meta.get("cortex_max", DEFAULT_CORTEX_MAX)
                    or DEFAULT_CORTEX_MAX),
                sidecar=True, bridge_dir=tmp_dir, threads=1)
            if not side.alive():
                raise CoreError("unseen sidecar did not start: " + side._stderr_tail())
            side.call(cmd="status", timeout=CORE_TIMEOUT)
            side.call(cmd="config", x_params=meta_snap["x_params"],
                      y_params=meta_snap["y_params"],
                      xy_params=meta_snap["xy_params"], timeout=CORE_TIMEOUT)
            side.call(cmd="setparams", params=meta_snap["params"], timeout=CORE_TIMEOUT)
            res = probes_mod.evaluate(side, vocab=vocab)
            blind = probes_mod.evaluate(side, prompts=probes_mod.blind_prompts(),
                                        vocab=vocab)
            outside = probes_mod.evaluate_outside(side)
            res["params"] = int(meta_snap.get("speak_params", 0) or 0)
            res["tokens"] = int(meta_snap.get("speak_tokens", 0) or 0)
            res["arch"] = str(meta_snap.get("speak_arch", "") or "")
            res["talk_pairs"] = int(meta_snap.get("talk_pairs", 0) or 0)
            pn = int(res.get("count") or 0)
            bn = int(blind.get("count") or 0)
            p_loss = float(res.get("held_out_loss") or 0.0)
            b_loss = float(blind.get("held_out_loss") or 0.0)
            res["blind_count"] = bn
            res["blind_useful"] = int(blind.get("good") or 0)
            res["blind_ratio"] = round(res["blind_useful"] / bn, 4) if bn else None
            res["blind_held_out_loss"] = blind.get("held_out_loss")
            res["outside_count"] = int(outside.get("count") or 0)
            res["outside_quiet"] = int(outside.get("quiet") or 0)
            res["outside_ratio"] = outside.get("quiet_ratio")
            res["val_loss"] = round(((p_loss * pn + b_loss * bn) / (pn + bn))
                                    if (pn + bn) else 0.0, 4)
            res["blind"] = {k: v for k, v in blind.items() if k != "rows"}
            res["outside"] = {k: v for k, v in outside.items() if k != "rows"}
            summary = {k: v for k, v in res.items()
                       if k not in ("rows", "blind", "outside")}
            with self.lock:
                hist = self.meta.setdefault("unseen", [])
                hist.append(summary)
                del hist[:-32]
                self.meta["unseen_at"] = float(summary.get("at", 0) or 0)
                self.meta.pop("unseen_error", None)
                self.meta.pop("unseen_started", None)
                self.save()
            BUS.emit(self.id, "unseen", summary)
            ok = True
        except Exception as exc:
            with self.lock:
                self.meta["unseen_error"] = f"{type(exc).__name__}: {exc}"[:160]
                self.meta["unseen_at"] = now()
                self.meta.pop("unseen_started", None)
        finally:
            if side is not None:
                try:
                    side.close()
                except Exception:
                    pass
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            self._unseen_running = False
            self._unseen_thread = None
        if not ok:
            log(f"seed {self.id}: unseen scoreboard failed: {self.meta.get('unseen_error')}")

    def talk_ready(self) -> bool:
        """Has the speaking region been taught to talk yet?

        The diet has two stages. First talk: the first lesson, dialogue pairs
        from the corpus, and lived exchanges. Then concepts: digested concept
        lines, held in the gate until talk is established, so the speaking
        weights learn to answer before they are asked to hold facts. Once
        crossed the stage never closes.
        """
        if self.meta.get("talk_ready"):
            return True
        pairs = int(self.meta.get("talk_pairs", 0) or 0)
        cortex = self.meta.get("cortex") or {}
        ptok = int(((cortex.get("predict") or {}).get("tokens", 0)) or 0)
        if pairs >= TALK_PAIRS_READY or ptok >= TALK_TOKENS_READY:
            self.meta["talk_ready"] = True
            self.meta["talk_ready_at"] = now()
            BUS.emit(self.id, "diet", {"stage": "concepts", "talk_pairs": pairs})
            return True
        return False

    def _digest_tick(self, drain: bool = False) -> int:
        """Digest a bounded slice of queued reading into concept lines.

        Called with `self.lock` already held (it is an RLock). The concept
        lines of this slice are collected and trained on the speaking region as
        one weighted batch beside replay, so a busy reading tick lands as one
        gentle step instead of one update per line. `drain=True` allows a bigger
        slice when the stream is idle, so a backlog clears without new reading
        arriving.

        While the seed is still in its talk stage the queue is simply held:
        reading keeps reaching the study region, and the concepts cross once
        the speaking region has learned to talk.
        """
        if not self.gate.pending or not self.core or not self.core.alive():
            self.meta["gate"] = self.gate.state()
            return 0
        if not self.talk_ready():
            self.meta["gate"] = self.gate.state()
            return 0
        budget = digest_mod.GATE_DRAIN_BYTES if drain else digest_mod.GATE_TICK_BYTES
        secs = digest_mod.GATE_DRAIN_SECONDS if drain else digest_mod.GATE_TICK_SECONDS
        lines: list[tuple[str, int]] = []

        def learn(text: str, weight: int) -> dict | None:
            lines.append((text, weight))
            return {"ok": True}

        n = self.gate.digest_tick(learn, budget_bytes=budget, seconds=secs)
        self.meta["gate"] = self.gate.state()
        if n and lines:
            # Concept lines carry GATE_WEIGHT each; the replay around them is
            # larger so one new definition never outweighs the speech it joins.
            replay = self._replay_batch(max(CORE_REPLAY_PER_DOC, len(lines) * 12))
            try:
                r = self._batch_learn(lines + replay)
            except Exception as exc:
                self.meta["digest_error"] = f"{type(exc).__name__}: {exc}"[:160]
                r = None
            if r is not None:
                self.sync_from(r, save=False)
        return n

    def _replay_batch(self, count: int) -> list[tuple[str, int]]:
        """A round-robin slice of core lessons, ready to join a live batch."""
        global _CORE_REPLAY_I
        pairs = core_replay_pairs()
        out: list[tuple[str, int]] = []
        if not pairs or count <= 0:
            return out
        for _ in range(count):
            out.append((pairs[_CORE_REPLAY_I % len(pairs)], 1))
            _CORE_REPLAY_I += 1
        return out

    def _batch_learn(self, items: list[tuple[str, int]],
                     epochs: int | None = None) -> dict | None:
        """Teach the speaking region one weighted batch in a single step."""
        if self.core is None or not self.core.alive():
            return None
        lines: list[str] = []
        for text, weight in items:
            clean = " ".join(str(text or "").split())
            if not clean:
                continue
            w = max(1, min(8, int(weight)))
            lines.append(f"{w}\t{clean}")
        if not lines:
            return None
        r = self.core.call(cmd="batch", items="\n".join(lines),
                           epochs=int(epochs or LIVE_BATCH_EPOCHS),
                           timeout=max(CORE_TIMEOUT, 60.0))
        self.sync_from(r, save=False)
        return r

    def _replay_core(self, count: int) -> int:
        """Rehearse a few core lessons so live reading cannot erase them."""
        items = self._replay_batch(count)
        if not items:
            return 0
        try:
            r = self._batch_learn(items)
        except Exception:
            return 0
        return len(items) if r is not None else 0

    def train(self, count: int) -> dict:
        """One training caller at a time, so two readers never race."""
        with self._train_lock:
            self._train_busy = True
            try:
                return self._train_impl(count)
            finally:
                self._train_busy = False

    def _train_impl(self, count: int) -> dict:
        """Read `count` passages from the stream into the engine.

        This is the pre-training loop. The stream decides *what* to read - it
        is already deduplicated and mixed by domain - and the engine decides
        what to keep. Nothing is blocked here except text that is not language.

        The lock is held for one document at a time, never for the whole
        tick: a tick may last TICK_SECONDS, and a message from the companion
        used to wait the whole tick behind the reader. Now it interleaves
        between documents.
        """
        fed = blocked = declined = talked = self_qa = 0
        with self.lock:
            self.start()
            st = self.core.call(cmd="status")  # type: ignore[union-attr]
            self.sync_from(st)
            state = {
                "free_energy": float(st.get("free_energy", 0.2)),
                "params": int(self.meta.get("params", 0)),
            }
            docs = self.stream.take(count, weak=set(self.stream.weak_domains()))
            if not docs and self.stream.paths:
                # The queue is empty but the companion pointed at real files:
                # read them now rather than reporting an empty batch.
                self.stream.drain_paths(budget=120)
                docs = self.stream.take(count, weak=set(self.stream.weak_domains()))
            if not docs:
                # Nothing new to read, but a digest backlog can still drain.
                done = self._digest_tick(drain=True)
                if done:
                    self.save()
                return {"fed": 0, "blocked": 0, "declined": 0, "talked": 0,
                        "self_qa": 0, "empty": True, "digested": done}
        t0 = now()
        for i, doc in enumerate(docs):
            # A tick answers the UI, so it reads for as long as a tick may
            # take and no longer. The rest of the batch waits for the next.
            if fed and now() - t0 > TICK_SECONDS:
                break
            verdict = pathway.filter_doc(doc["text"])
            if verdict["verdict"] == "blocked":
                with self.lock:
                    blocked += 1
                    self.log_choice(doc["text"], False, doc.get("source", "stream"),
                                    verdict["hint"] or "not language")
                continue
            with self.lock:
                self._note_vocab(doc["text"])
                bias = 0.06 if doc.get("source") in ("pack", "local") else 0.03
                if (not self._fe_guard and self.feeding_pace() > 1.0 and fed
                        and state["free_energy"] + FE_GOVERNOR_MARGIN > FE_GOVERNOR_HIGH):
                    self._fe_guard = True
                    self._fe_guard_since = now()
                    BUS.emit(self.id, "governor",
                             {"active": True, "free_energy": round(state["free_energy"], 3),
                              "after": fed, "predicted": True})
                    break
                core = self.core
            # One model, one mouth. Every passage the seed takes in is
            # digested by the same weights that speak: no study mirror, no
            # extracted lessons, no replay crutch. What it reads is what
            # it becomes. The core call runs outside the seed lock so a chat
            # or greeting can step in between documents.
            if core is None:
                break
            r = core.call(cmd="ingest", text=doc["text"], bias=bias,
                          speak=1,
                          salience=self._salience(doc, doc.get("source", "")))
            with self.lock:
                # What it just read is offered to the living loop: it may
                # attend to it again, predict it, or leave it for later.
                try:
                    self.living.offer(doc["text"], kind="read", now=now())
                except Exception:
                    pass
                fed += 1
                self.sync_from(r, save=False)
                self.talk_ready()
                if not r.get("accepted", True):
                    declined += 1
                self.log_choice(doc["text"], bool(r.get("accepted", True)),
                                doc.get("source", "stream"),
                                verdict["hint"] or "own judgment")
                if (not self._fe_guard and self.pace() > 1.0 and i + 1 < len(docs)
                        and float(r.get("free_energy", 0.0) or 0.0) > FE_GOVERNOR_HIGH):
                    self._fe_guard = True
                    self._fe_guard_since = now()
                    BUS.emit(self.id, "governor",
                             {"active": True,
                              "free_energy": round(float(r["free_energy"]), 3),
                              "after": fed})
                    break
        with self.lock:
            self.meta["fed_total"] = int(self.meta.get("fed_total", 0) or 0) + fed
            self.meta["declined_total"] = int(self.meta.get("declined_total", 0) or 0) + declined
            self.meta["weak_domains"] = self.stream.weak_domains()
            digested = 0
            self.save()
        return {"fed": fed, "blocked": blocked, "declined": declined,
                "talked": talked, "self_qa": self_qa, "digested": digested}

    def steer_from_questions(self, st: dict | None = None) -> str | None:
        """Let the seed's own open question become a topic it studies.

        The crawler already has a standing topic list. This is the part that
        belongs to the seed: whatever it is still wondering about, phrased in
        its own words, joins the list. Rate-limited so one question cannot
        flood the queue with near-duplicate pages."""
        if now() - float(self.meta.get("steer_at", 0) or 0) < 120:
            return None
        if st is None:
            with self.lock:
                st = self.core.call(cmd="status") if self.core else {}  # type: ignore[union-attr]
        open_q = [q for q in ((st or {}).get("intentions") or {}).get("list") or []
                  if str(q.get("gloss", "")).strip()]
        if not open_q:
            return None
        pick = open_q[int(now()) % len(open_q)]
        gloss = " ".join(str(pick.get("gloss", "")).split())[:60]
        if len(gloss) < 3:
            return None
        out = self.stream.add_topic(gloss)
        self.meta["steer_at"] = now()
        if out.get("ok"):
            seen = list(self.meta.get("steered_topics") or [])
            self.meta["steered_topics"] = (seen + [gloss])[-20:]
            BUS.emit(self.id, "steered", {"topic": gloss})
            return gloss
        return None

    def train_auto(self, count: int) -> dict:
        """A training tick: keep the queue full, then read from it."""
        if not self.stream.online and not self.stream.paths:
            return {"fed": 0}
        # Simple-English diet for the beginner phase: while the speaking
        # region is still young, the crawler asks Simple Wikipedia - short,
        # plain sentences are the right food for a region that is just
        # starting out. Once it has thought through enough language, the
        # ordinary diet resumes (full Wikipedia, Wikibooks, arXiv, docs).
        self.stream.simple = self.beginner_feed()
        self.steer_from_questions()
        queued = sum(len(q) for q in self.stream.queues.values())
        if queued < count * 3:
            # The queue is running dry: refill it before reading, so a tick
            # never halves its own batch because a fetch was slow.
            if self.stream.paths and now() - self._last_local > 1.0:
                self._local_async()
            if self.stream.online and now() - self._last_crawl > 0.5:
                self._crawl_async()
        return self.train(count)

    def create_body(self) -> dict:
        with self.lock:
            self.start()
            body = self.core.call(cmd="body")  # type: ignore[union-attr]
            toy = self.core.call(cmd="toy")  # type: ignore[union-attr]
            created = now()
            stamp = int(created)
            entries = []
            for kind, html in (("body", body["html"]), ("toy", toy["html"])):
                name = f"{stamp}-{kind}.html"
                (self.dir / "creations" / name).write_text(html, encoding="utf-8")
                entry = {"id": f"{stamp}-{kind}", "kind": kind, "file": name,
                         "created": created, "mood": body.get("mood", "")}
                entries.append(entry)
            self.meta.setdefault("creations", []).extend(entries)
            self.meta["creations"] = self.meta["creations"][-24:]
            self._bond_project("body", "visual body and mini-toy")
            self.save()
            for e in entries:
                BUS.emit(self.id, "creation", e)
            return {"body": body["html"], "toy": toy["html"], "creations": entries,
                    "mood": body.get("mood", "")}

    def creation_html(self, name: str) -> str | None:
        safe = Path(name).name
        path = self.dir / "creations" / safe
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")

    def archive_name(self) -> str:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(self.meta.get("name", "seed"))).strip("-._")
        return f"{slug or 'seed'}-{human_params(int(self.meta.get('params', 0)))}"

    def export_archive(self) -> tuple[str, bytes]:
        """A consistent, portable snapshot of everything the seed has lived.

        The engine memory-maps brain.mmap and cortex.mmap, so copying them
        while it lives is a race against a write. Holding the seed lock stops
        every other path into the core, and quitting it leaves both files
        final; the seed is started again before the response goes out.
        """
        with self.lock:
            self.start()
            self.write_lexicon()   # refresh the human mirror before packing
            self.save_bond()
            self.save()
            self.stop()
            try:
                data = self._pack_archive()
            finally:
                self.start()
                self.sync_proprio()
                self.save()
        return self.archive_name(), data

    def _pack_archive(self) -> bytes:
        root = self.archive_name()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in ARCHIVE_ROOT_FILES:
                src = self.dir / name
                if src.is_file():
                    zf.write(src, f"{root}/{name}")
            cortex = self.cortex_file
            if cortex.is_file():
                # one canonical name, wherever the user parked the cortex
                zf.write(cortex, f"{root}/cortex.mmap")
            for sub in ARCHIVE_DIRS:
                base = self.dir / sub
                if not base.is_dir():
                    continue
                for path in sorted(base.rglob("*")):
                    if not path.is_file() or path.name.startswith("."):
                        continue
                    if path.suffix in (".tmp", ".part"):
                        continue
                    zf.write(path, f"{root}/{sub}/{path.relative_to(base).as_posix()}")
        return buf.getvalue()

    def export_zip(self) -> bytes:
        return self.export_archive()[1]

    # -- autonomous development -------------------------------------------
    def auto_step(self) -> None:
        if self._last_snapshot is None:
            # Cache one real dashboard snapshot before the first long step, so
            # the UI never waits behind a read or training beat on startup.
            try:
                self.snapshot()
            except Exception:
                pass
        if not AUTO_GROW or self.meta.get("paused"):
            return
        # A full disk is worse than a paused seed: the tick stops while there
        # is still room to write the night's consolidation, and starts again by
        # itself as soon as the room comes back.
        if self.disk_low():
            self._note_disk_pause(True)
            return
        self._note_disk_pause(False)
        if self.meta.get("auto_pause_offline", True) and self.offline_idle():
            self._note_offline_pause(True)
            return
        self._note_offline_pause(False)
        self.step()

    # -- auto-pause before the disk fills ---------------------------------
    def free_disk_mb(self) -> int:
        try:
            return int(shutil.disk_usage(self.dir).free / 1048576)
        except OSError:
            return 1 << 30

    def disk_floor_mb(self) -> int:
        try:
            return max(0, int(self.meta.get("min_free_disk_mb", 500)))
        except (TypeError, ValueError):
            return 500

    def disk_low(self) -> bool:
        if not self.meta.get("auto_pause_disk", True):
            return False
        return self.free_disk_mb() < self.disk_floor_mb()

    def _note_disk_pause(self, paused: bool) -> None:
        if paused == self._disk_paused:
            return
        self._disk_paused = paused
        self._disk_since = now() if paused else 0.0
        BUS.emit(self.id, "disk", {"paused": paused, "free_mb": self.free_disk_mb(),
                                   "min_mb": self.disk_floor_mb(), "at": now()})
        if paused:
            log(f"seed {self.id}: paused growth (free disk below "
                f"{self.disk_floor_mb()} MB)")

    # -- auto-pause when offline and idle --------------------------------
    def offline_idle(self) -> bool:
        """True when a tick could only repeat what the seed already knows.

        Offline, with the consolidation debt paid and nothing left in the
        local queue, growth has no material to work on. The seed pauses
        itself rather than spinning, and resumes on the next tick after the
        network returns or new local material is queued.
        """
        if online_now():
            return False
        if self._sleep_pending or self._digesting or self._sleep_until > now():
            return False
        if int(self.stream.stats().get("queue_total", 0) or 0) > 0:
            return False
        # Nothing queued. Is anything local still unread? The drain only
        # returns documents it has never seen, so a zero here means the shelf
        # is genuinely empty. Probing is paced: a paused seed re-checks every
        # few seconds instead of walking the corpus on every tick.
        t = now()
        if t - self._idle_probe_at >= IDLE_PROBE_SECONDS:
            self._idle_probe_at = t
            self._idle_probe_new = self.stream.drain_paths(budget=40)
            if self._idle_probe_new:
                return False
        elif self._idle_probe_new:
            return False
        try:
            st = self.core.call(cmd="status") if self.core else {}
        except Exception:
            return False
        view = self.debt_view(st or {})
        return view["debt_core"] <= view["target"]

    def _note_offline_pause(self, paused: bool) -> None:
        if paused == self._offline_paused:
            return
        self._offline_paused = paused
        self._offline_since = now() if paused else 0.0
        BUS.emit(self.id, "offline", {"paused": paused, "online": online_now(probe=False),
                                      "at": now()})
        if paused:
            log(f"seed {self.id}: paused growth (offline and idle)")

    def step(self) -> None:
        """One developmental tick, whether or not the loop is running.

        Only the short state sections hold the seed lock. Training and the
        living beat run outside it, so a visitor's chat, greeting or state
        request waits for one core command at most instead of a whole
        multi-command beat. Core.call still serializes the engine pipe, so
        the model itself is never changed by two commands at once.
        """
        with self.lock:
            if not self.core or not self.core.alive():
                return
            self._apply_pending_ram()
            # A tick that reads nothing (asleep, or waiting out a night) has
            # read nothing: the counter must not keep an older batch's number.
            self._fed_last = 0
            # A night that has not consolidated yet is retried before another
            # word is read: a sleep is never skipped, only repeated.
            if self._sleep_pending:
                self._sleep_tries += 1
                try:
                    self._begin_sleep(self.core.call(cmd="status"))  # type: ignore[union-attr]
                except Exception:  # the engine is busy or restarting
                    if self._sleep_tries > 3:
                        self._sleep_pending = False
                        self._sleep_tries = 0
                    return
                if self._sleep_pending:
                    if self._sleep_tries > 3:
                        self._sleep_pending = False
                        self._sleep_tries = 0
                    return
            # Sleep is a real interval, not an instant: while it lasts the seed
            # reads nothing and the dashboard shows it resting. It keeps
            # growing, though: an infant builds mostly while asleep, so the
            # night advances the ontogenetic clock without reading a word.
            docs = max(1, int(round(BATCH * self.pace_gain(self.feeding_pace()))))
            if self._sleep_until > now():
                self.core.call(cmd="mature", docs=docs)  # type: ignore[union-attr]
                return
            if self._sleep_until:
                self._wake_notes.append({"at": now(), "passes": self._sleep_passes,
                                         "gap_ms": self._sleep_gap_ms})
                self._awake_since = now()
            self._sleep_until = 0.0
            st = self.core.call(cmd="status")
            self.sync_from(st)
            self._governor(st)
            self._apply_config()
            self._tick += 1
            if self._tick % 4 == 0:
                self.sync_proprio()
            # Graduation opens the desk the first time the seed crosses XY.
            self.graduation_step(st)
            # The autonomic rhythm reads the debt the engine just measured. A
            # digesting tick reads no new passage, but the crawler keeps
            # filling the queue: only feeding stops, and only until the debt
            # is paid.
            if self.digest_tick(st):
                if self._tick % 40 == 20:
                    self._crawl_async()
                if self._tick % 3 == 0:
                    BUS.emit(self.id, "growth", self.snapshot(st))
                return
        try:
            fed = self.train_auto(docs)
        except Exception as exc:
            log(f"auto_step {self.id}: {type(exc).__name__}: {exc}")
            return
        self._fed_last = int(fed.get("fed", 0) or 0)
        if self._fe_guard:
            with self.lock:
                self.settle()
        with self.lock:
            if not self.core or not self.core.alive():
                return
            st = self.core.call(cmd="status")
            self.sync_from(st)
            # The governor reads free energy on every tick, awake or asleep,
            # so a night that calms the mind lifts the throttle by itself.
            self._governor(st)
            if float(st.get("sleep_pressure", 0.0)) >= 0.995:
                try:
                    self._begin_sleep(st)
                except Exception:
                    self._sleep_pending = True
            if self._tick % 3 == 0:
                BUS.emit(self.id, "growth", self.snapshot(st))
            # The crawler and the local walker run off the tick path: they
            # feed the one model more to read. No invention loop, no tutor, no
            # self-policy layer.
            if self._tick % 20 == 10:
                self._crawl_async()
            # A granted ceiling lets a matured mind widen and narrow its own
            # workspace. Without one, the floor is where it stays.
            self.adapt_workspace(st)
            # Score it on prompts it was never taught, now and then, so the
            # unseen number moves with the seed instead of only when asked.
            # It runs on a read-only sidecar, so this only starts it.
            self._unseen_tick()
        # One beat of the living loop: attend, predict, act, learn. It runs on
        # its own cadence and needs no prompt or task list. Its core commands
        # still serialize with chat through the engine lock, never the seed lock.
        self._living_tick(st)

    def _cortex_view(self, st: dict) -> dict:
        view = dict(st.get("cortex", {"awake": False}) or {"awake": False})
        view["budget_bytes"] = int(self.meta.get("cortex_max", DEFAULT_CORTEX_MAX))
        view["dir"] = str(self.cortex_file.parent)
        view["file"] = str(self.cortex_file)
        try:
            view["free_bytes"] = shutil.disk_usage(self.cortex_file.parent).free
        except OSError:
            view["free_bytes"] = 0
        return view

    def _cached_snapshot(self) -> dict:
        """The last real snapshot plus fields that can move while it is busy."""
        out = dict(self._last_snapshot or {})
        out["training_report"] = self.training_report_view()
        out["ticks"] = max(int(out.get("ticks", 0) or 0), int(self._tick))
        out["fed_last_tick"] = int(self._fed_last)
        out["last_thought"] = str(self.meta.get("last_thought", out.get("last_thought", "")))
        out["ram_mb"] = int(self.meta.get("ram_mb", out.get("ram_mb", DEFAULT_RAM_MB))
                           or DEFAULT_RAM_MB)
        out["busy"] = True
        return out

    def snapshot(self, st: dict | None = None) -> dict:
        if st is None:
            if self._last_snapshot is not None:
                # A long read, training step or chat can hold the engine.
                # Never make the dashboard wait behind it: serve the last
                # real snapshot with the live status and RAM setting. The
                # report runs on its own sidecar and does not block the tick.
                if (self._chat_busy or self._train_busy or self._living_busy):
                    return self._cached_snapshot()
                if not self.lock.acquire(blocking=False):
                    return self._cached_snapshot()
                try:
                    st = self.status()
                    out = self._build_snapshot(st)
                finally:
                    self.lock.release()
                self._last_snapshot = out
                return out
            st = self.status()
        out = self._build_snapshot(st)
        self._last_snapshot = out
        return out

    def _build_snapshot(self, st: dict) -> dict:
        stage = int(self.meta.get("stage", 0))
        name, icon, blurb = STAGE_META.get(stage, STAGE_META[0])
        x = max(1, int(self.meta["x_params"]))
        y = max(x + 1, int(self.meta["y_params"]))
        xy = max(y + 1, int(self.meta["xy_params"]))
        params = int(self.meta.get("params", 0))
        progress = max(0.0, min(1.0, params / float(xy)))
        _per = st.get("perception") or {}
        ret_w = int(_per.get("retina_w") or 0) or self.vision_acuity()[0]
        ret_h = int(_per.get("retina_h") or 0) or self.vision_acuity()[1]
        stream_view = self.stream_view()
        # `params` above is the developmental counter (how far the life has
        # come), not a count of weights. The cortex knows its real size; show
        # both so a big counter is never mistaken for a big model.
        _cx = st.get("cortex") if isinstance(st.get("cortex"), dict) else {}

        def _region_weights(region: str) -> int:
            reg = _cx.get(region) if isinstance(_cx, dict) else None
            return int(reg.get("params") or 0) if isinstance(reg, dict) else 0

        weights_speaking = _region_weights("predict")
        weights_study = _region_weights("study")
        weights_total = weights_speaking + weights_study
        out = {
            "id": self.id,
            "name": self.meta.get("name", "seed"),
            "stage": stage,
            "stage_name": name,
            "stage_icon": icon,
            "stage_blurb": blurb,
            "params": params,
            "weights": weights_total,
            "weights_speaking": weights_speaking,
            "weights_study": weights_study,
            "x_params": x,
            "y_params": int(self.meta["y_params"]),
            "xy_params": xy,
            "progress": progress,
            "ram_mb": int(self.meta.get("ram_mb", DEFAULT_RAM_MB)),
            "ram_ceiling_mb": self.available_ram_mb(),
            "workspace": st.get("workspace", {}),
            "pace_ceiling": self.pace_ceiling(),
            "pace_recommended": self.pace_recommended(),
            "feeding_pace": round(self.feeding_pace(), 2),
            "reflections": int(self._reflections),
            "settle_waves": int(self._settles),
            "fed_last_tick": int(self._fed_last),
            "docs_per_tick": max(1, int(round(BATCH * self.pace_gain(self.pace())))),
            "governor": {"active": bool(self._fe_guard),
                         "free_energy": round(float(st.get("free_energy", 0.0) or 0.0), 3),
                         "since": round(self._fe_guard_since, 1),
                         "high": FE_GOVERNOR_HIGH, "clear": FE_GOVERNOR_CLEAR},
            "sleep_pending": bool(self._sleep_pending),
            "library": self.library.stats(),
            "lex_count": int(st.get("lex_count", self.meta.get("lex_count", 0))),
            "coined_count": int(st.get("coined_count", self.meta.get("coined", 0))),
            "rule_count": int(st.get("rule_count", 0)),
            "episode_count": int(st.get("episode_count", 0)),
            "absorbed_docs": int(st.get("absorbed_docs", 0)),
            "absorbed_tokens": int(st.get("absorbed_tokens", 0)),
            "numbers": int(st.get("numbers", 0)),
            "general_pitch": float(st.get("general_pitch", 0.0) or 0.0),
            "general_span": float(st.get("general_span", 0.0) or 0.0),
            "general_cadence": float(st.get("general_cadence", 0.0) or 0.0),
            "general_frames": int(st.get("general_frames", 0) or 0),
            "mood": st.get("mood", "curious"),
            "mood_id": int(st.get("mood_id", 0)),
            "harmony": float(st.get("harmony", 0.5)),
            "free_energy": float(st.get("free_energy", 0.5)),
            "curiosity": float(st.get("curiosity", 0.7)),
            "energy": float(st.get("energy", 0.7)),
            "sleep_pressure": float(st.get("sleep_pressure", 0.0)),
            "sleeping": bool(self._sleep_until > now()),
            "sleep_left": round(max(0.0, self._sleep_until - now()), 2),
            "sleep_total": round(max(0.0, self._sleep_until - self._sleep_started), 2),
            "sleep_depth": round(self._sleep_depth, 3),
            "sleep_passes": self._sleep_passes,
            "sleep_blocks": self._sleep_blocks,
            "sleep_gap_ms": round(self._sleep_gap_ms, 1),
            "sleep_share": round(self._sleep_share, 3),
            "sleep_cycles": int(st.get("sleep_cycles", 0)),
            "wake_cycles": int(st.get("wake_cycles", 0)),
            "ticks": int(st.get("ticks", 0)),
            "dream": st.get("dream", ""),
            "n_neurons": int(st.get("n_neurons", 0)),
            "n_synapses": int(st.get("n_synapses", 0)),
            "branches": int(st.get("branches", 0)),
            "value_stability": float(st.get("value_stability", 0.5)),
            "values": st.get("values", []),
            "anchors": st.get("anchors", {}),
            "tree": st.get("tree", {}),
            "soma": st.get("soma", {}),
            "archive": st.get("archive", {}),
            "rss_kb": int(st.get("rss_kb", 0) or 0),
            "choices": self.meta.get("choices", [])[-40:],
            "milestones": self.meta.get("milestones", [])[-12:],
            "creations": self.meta.get("creations", [])[-12:],
            "last_thought": self.meta.get("last_thought", ""),
            "last_greeting": self.meta.get("last_greeting", ""),
            "auto_grow": AUTO_GROW,
            "paused": bool(self.meta.get("paused", False)),
            "running": bool(AUTO_GROW and not self.meta.get("paused", False)),
            # The seed's own pause: offline, debt paid, nothing queued.
            # The disk guard: free space, the floor the user chose, and
            # whether growth is stopped because of it.
            "disk": {
                "free_mb": self.free_disk_mb(),
                "min_mb": self.disk_floor_mb(),
                "auto": bool(self.meta.get("auto_pause_disk", True)),
                # The condition, not the last tick's memory of it: a paused
                # seed is paused whether or not a tick has run since.
                "paused": self.disk_low(),
                "since": round(max(0.0, now() - self._disk_since), 1)
                if self._disk_since else 0.0,
            },
            "offline": {
                "paused": bool(self._offline_paused),
                "online": bool(online_now(probe=False)),
                "auto": bool(self.meta.get("auto_pause_offline", True)),
                "since": round(max(0.0, now() - self._offline_since), 1)
                if self._offline_since else 0.0,
            },
            # The biology it grew for itself, and how much of it there is.
            "organogenesis": {
                "on": bool(self.meta.get("organogenesis", True)),
                "grown": int(self.meta.get("organs_grown", 0) or 0),
                "nights": int(self.meta.get("organogenesis_nights", 0) or 0),
                "next_in": organogenesis.nights_until_due(self),
                "organs": (self.meta.get("organs_self") or [])[-8:],
            },
            # The training pipeline: throughput, domain mix, sources, dedup.
            "stream": stream_view,
            # The digest gate: how much received text has crossed from the
            # study region into concept lines the speaking region can learn.
            "gate": self.gate.snapshot(),
            # The staged diet: talk first, then concepts from reading.
            "diet": {
                "stage": "concepts" if self.talk_ready() else "talk",
                "talk_ready": self.talk_ready(),
                "talk_pairs": int(self.meta.get("talk_pairs", 0) or 0),
                "talk_pairs_ready": TALK_PAIRS_READY,
                "self_qa": int(self.meta.get("self_qa", 0) or 0),
                "simple_feed": bool(getattr(self.stream, "simple", False)),
            },
            # The unseen scoreboard: the latest run on prompts never trained
            # on (data/probes/unseen.txt). The only honest progress number.
            "unseen": ((self.meta.get("unseen") or [None])[-1]),
            "unseen_runs": len(self.meta.get("unseen") or []),
            "unseen_history": [
                {k: row.get(k) for k in ("at", "good", "clean", "on_topic", "answered",
                                         "held_out_loss", "top1_acc", "arch", "params",
                                         "tokens", "count")}
                for row in (self.meta.get("unseen") or [])[-48:]
                if isinstance(row, dict)
            ],
            # The living curve: loss down, weights up, as the seed learns.
            "learning": list(self.meta.get("learning") or [])[-160:],
            "speaking": {
                "loss": float(_cx.get("predict", {}).get("loss", 0.0) or 0.0)
                if isinstance(_cx.get("predict"), dict) else 0.0,
                "tokens": int(_cx.get("predict", {}).get("tokens", 0) or 0)
                if isinstance(_cx.get("predict"), dict) else 0,
                "vocab": int(_cx.get("predict", {}).get("vocab", 0) or 0)
                if isinstance(_cx.get("predict"), dict) else 0,
                "arch": str(_cx.get("predict", {}).get("arch", "") or "")
                if isinstance(_cx.get("predict"), dict) else "",
                "window": int(_cx.get("predict", {}).get("window", 0) or 0)
                if isinstance(_cx.get("predict"), dict) else 0,
                "growth": int(_cx.get("predict", {}).get("growth", 0) or 0)
                if isinstance(_cx.get("predict"), dict) else 0,
                "ready": bool(_cx.get("predict", {}).get("ready", False))
                if isinstance(_cx.get("predict"), dict) else False,
            },
            # The chocolate drip: answers that have set, gone soft, or been
            # reflowed by falsification. Shown, never spoken from.
            "drip": self.drip.view(),
            "tutor": self.tutor_view(),
            "age": int(st.get("age", 0)),
            "age_name": st.get("age_name", "infant"),
            "phrase_count": int(st.get("phrase_count", 0)),
            "seed_name": st.get("seed_name", ""),
            "syntax": st.get("syntax", {}),
            "amnesia_cycles": int(st.get("amnesia_cycles", 0)),
            "cortex": self._cortex_view(st),
            "cortex_awake": bool(st.get("cortex_awake", 0)),
            # The five systems the engine runs on top of the liquid mind.
            "cognition": {
                "cerebellum": st.get("cerebellum", {}),
                "binding": st.get("binding", {}),
                "working_memory": st.get("working_memory", {}),
                "intentions": st.get("intentions", {}),
                "skills": st.get("skills", {}),
            },
            "proprio": st.get("proprio", {}),
            "senses": st.get("senses", {}),
            "hearing": {
                "infant": round(float(st.get("infant", 0) or 0), 3),
                "infant_frames": int(st.get("infant_frames", 0) or 0),
                "contour": str(st.get("contour") or "speech"),
                "protests": int(st.get("protests", 0) or 0),
                "protest": bool(st.get("protest", 0)),
            },
            "perception": st.get("perception", {}),
            "acuity": {"grid_w": ret_w, "grid_h": ret_h, "wide": self.vision_wide(),
                       "cells": ret_w * ret_h, "ram_mb": self.ram_mb(),
                       "cap_w": acuity.acuity_cap(self.ram_mb())},
            "retina": {"w": ret_w, "h": ret_h, "url": f"/api/seeds/{self.id}/retina",
                       "full": True, "preview_w": min(ret_w, acuity.PREVIEW_MAX_W),
                       "preview_h": min(ret_h, acuity.PREVIEW_MAX_H)},
            "voice": self.voice_view(),
            "practice": self.meta.get("practice", {}),
            "sensors": self.sensor_view(),
            "social": self.social_view(st.get("senses") or {}),
            "bond": self.bond_view(),
            "training_report": self.training_report_view(),
            "digest": self.debt_view(st),
            "desk": self.desk_view(),
            "desk_ready": self.desk_ready(),
            "device_mode": self.device_mode(),
            "auto_graduated_mode": self.auto_graduated_mode(),
            "max_ram_mb": self.max_ram_mb(),
            "adaptive_ram": self.max_ram_mb() > RAM_FLOOR_MB,
            "invention": {
                "level": self.invention_level(),
                "level_name": invention.level_name(self.invention_level()),
                "enabled": bool(self.meta.get("invention", True)),
                "active": self.invention_level() > 0 and bool(self.meta.get("invention", True)),
                "count": len(self.meta.get("inventions", [])),
                "inventions": self.meta.get("inventions", [])[-8:],
                "latest": (self.meta.get("inventions") or [None])[-1],
            },
            "organs": self.organ_view(),
            "entity": self.entity_view(),
            "z_params": int(self.meta.get("z_params", DEFAULT_Z)),
            "pace": self.pace(),
            "busy": False,
        }
        return out


def host_ram_mb() -> int:
    """Total RAM the host offers. The slider's ceiling is this, not a constant."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return max(RAM_FLOOR_MB, int(pages * size // (1024 * 1024)))
    except (ValueError, OSError, AttributeError):
        pass
    return 4096


def available_ram_mb() -> int:
    """RAM the OS says is free right now (falls back to total)."""
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            info[key] = int(rest.split()[0]) // 1024
        if info.get("MemAvailable"):
            return int(info["MemAvailable"])
    except Exception:
        pass
    return host_ram_mb()


def auto_ram_ceiling() -> int:
    """The default ceiling: half of the RAM the host says is free right now.

    It is permission, not an allocation: the seed still starts on the 120 MB
    floor and only widens with what it is carrying. A host with no spare room
    keeps the ceiling at the floor, so adaptive scaling stays off.
    """
    return max(RAM_FLOOR_MB, int(available_ram_mb() * 0.5))


# ----------------------------------------------------------------- manager
class Manager:
    """The shelf of seeds. What is on disk is the truth; memory follows it."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.seeds: dict[str, Seed] = {}
        self.selected = ""
        SEEDS_DIR.mkdir(parents=True, exist_ok=True)
        self._load()

    # -- the shelf's own bookkeeping --------------------------------------
    @property
    def tombstone_path(self) -> Path:
        return SEEDS_DIR / ".deleted.json"

    def _tombstones(self) -> dict:
        try:
            data = json.loads(self.tombstone_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {"ids": [str(x) for x in data.get("ids", [])],
                        "emptied": bool(data.get("emptied"))}
        except Exception:
            pass
        return {"ids": [], "emptied": False}

    def _remember_deleted(self, sid: str, emptied: bool) -> None:
        data = self._tombstones()
        ids = set(data["ids"]) | {sid}
        try:
            fsutil.atomic_write_json(self.tombstone_path,
                                     {"ids": sorted(ids), "emptied": bool(emptied)})
        except Exception as exc:  # pragma: no cover
            log(f"could not record the deletion of {sid}: {exc}")

    def _folders(self) -> list[Path]:
        try:
            return sorted(p for p in SEEDS_DIR.iterdir() if p.is_dir())
        except OSError:
            return []

    @staticmethod
    def _last_seen(seed: Seed) -> float:
        """How recently this seed lived, for choosing what to open on."""
        stamps = []
        for value in (seed.meta.get("last_active"), seed.bond.get("last_seen")):
            try:
                stamps.append(float(value or 0.0))
            except (TypeError, ValueError):
                pass
        stamp = max(stamps) if stamps else 0.0
        if stamp > 0.0:
            return stamp
        # Nothing was ever recorded: fall back to when the files last moved.
        for path in (seed.brain_path, seed.meta_path):
            try:
                stamp = max(stamp, path.stat().st_mtime)
            except OSError:
                pass
        return stamp

    def _load(self) -> None:
        """Open every seed folder on disk, whatever version wrote it.

        A folder is a seed even when its metadata predates this binary or was
        only half written: the schema is lifted onto today's shape and written
        back. A folder is skipped only when the user deleted that seed, so a
        restart can never trade a survivor for a blank replacement."""
        dead = set(self._tombstones()["ids"])
        newest: tuple[float, str] = (0.0, "")
        for path in self._folders():
            sid = path.name
            if sid in dead:
                log(f"seed {sid} was deleted; not reopening it")
                continue
            if not any((path / name).exists() for name in
                       ("seed_meta.json", "brain.mmap", "cortex.mmap", "mentalese.lex",
                        "bond_state.json", "creations", "library")):
                continue
            meta: dict = {}
            meta_path = path / "seed_meta.json"
            if meta_path.is_file():
                try:
                    loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        meta = loaded
                    else:
                        log(f"seed {sid}: seed_meta.json is not an object; rebuilding it")
                except Exception as exc:
                    log(f"seed {sid}: unreadable seed_meta.json ({exc}); rebuilding it")
            try:
                meta, changed = normalize_meta(meta, sid)
                seed = Seed(sid, meta)
            except Exception as exc:  # pragma: no cover
                log(f"seed {sid} could not be opened: {exc}")
                continue
            if changed or not meta_path.is_file():
                try:
                    seed.save()
                    log(f"seed {sid} lifted onto the current schema")
                except Exception as exc:  # pragma: no cover
                    log(f"seed {sid}: could not write the lifted metadata ({exc})")
            self.seeds[sid] = seed
            stamp = self._last_seen(seed)
            if stamp >= newest[0]:
                newest = (stamp, sid)
        self.selected = newest[1]
        if self.seeds:
            log(f"{len(self.seeds)} seed(s) on the shelf, opening {self.selected}")

    def ensure_default(self) -> None:
        """A first seed for a first run - and never a replacement for one.

        A blank Sprout appears only when the shelf has never held anything.
        A folder that exists is a seed, and one the user deleted on purpose
        stays deleted across restarts."""
        with self.lock:
            if self.seeds or self._folders() or self._tombstones()["emptied"]:
                return
            self.create("Sprout")

    def create(self, name: str) -> Seed:
        with self.lock:
            sid = uuid.uuid4().hex[:10]
            meta = seed_meta_defaults(sid, name or "Seed")
            meta["last_active"] = now()
            meta["milestones"] = [{"t": now(), "stage": 0, "params": meta["params"]}]
            seed = Seed(sid, meta)
            seed.save()
            seed.start()
            self.seeds[sid] = seed
            self.selected = sid
            # A new seed is the end of the shelf being empty on purpose.
            if self._tombstones()["emptied"]:
                fsutil.atomic_write_json(self.tombstone_path,
                                         {"ids": self._tombstones()["ids"], "emptied": False})
            log(f"created seed {sid} '{meta['name']}'")
            return seed

    def get(self, sid: str) -> Seed | None:
        with self.lock:
            return self.seeds.get(sid)

    def all(self) -> list[Seed]:
        with self.lock:
            return list(self.seeds.values())

    def rename(self, sid: str, name: str) -> Seed | None:
        seed = self.get(sid)
        if not seed:
            return None
        seed.meta["name"] = (name or "").strip()[:40] or seed.meta["name"]
        seed.save()
        return seed

    def delete(self, sid: str) -> tuple[bool, bool]:
        """Delete a seed for good. -> (was on the shelf, is gone from disk).

        The engine is closed before the folder is touched, the id is
        tombstoned so a straggling write or an older backup cannot bring it
        back, and the removal is verified rather than assumed."""
        with self.lock:
            seed = self.seeds.pop(sid, None)
            if not seed:
                return (False, not (SEEDS_DIR / sid).exists())
            seed.deleted = True
            try:
                seed.close()
            except Exception as exc:  # pragma: no cover
                log(f"seed {sid}: close before delete failed ({exc})")
            gone = seed.wipe()
            self._remember_deleted(sid, emptied=not self.seeds)
            if self.selected == sid:
                self.selected = next(iter(self.seeds), "")
            if gone:
                log(f"deleted seed {sid} and its folder")
            else:  # pragma: no cover
                log(f"seed {sid} is tombstoned but its folder survived")
            BUS.emit(sid, "deleted", {"id": sid})
            return (True, gone)

    def close_all(self) -> None:
        for seed in self.all():
            seed.stop()


MANAGER = Manager()


# ------------------------------------------------------- training log view
def _report_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def _trim_report_row(row: dict) -> dict:
    out = {k: row.get(k) for k in
           ("beat", "at", "elapsed_s", "held_out_loss", "held_out_bpc", "held_out_bpb",
            "growth", "memories", "inbox", "source")}
    m = row.get("model") if isinstance(row.get("model"), dict) else {}
    out["model"] = {k: m.get(k) for k in
                    ("arch", "dim", "layers", "params", "tokens", "passages", "updates",
                     "loss", "loss_recent", "merges", "growth", "window")}
    out["acts"] = row.get("acts") if isinstance(row.get("acts"), dict) else {}
    out["values"] = row.get("values") if isinstance(row.get("values"), dict) else {}
    tt = row.get("trained_tokens") if isinstance(row.get("trained_tokens"), dict) else {}
    out["trained_tokens"] = {k: int(tt.get(k, 0) or 0) for k in living_mod.TOKEN_SOURCES}
    qa = row.get("web_qa")
    if isinstance(qa, dict):
        out["web_qa"] = {
            "n": qa.get("n"), "answered": qa.get("answered"),
            "word_f1": qa.get("word_f1"), "answer_loss": qa.get("answer_loss"),
            "samples": list(qa.get("samples") or [])[:2],
        }
    else:
        out["web_qa"] = None
    rep = row.get("replies")
    out["replies"] = list(rep)[:3] if isinstance(rep, list) else []
    anc = row.get("anchor")
    if isinstance(anc, dict):
        out["anchor"] = {k: anc.get(k) for k in
                         ("best_loss", "best_beat", "saved", "restored", "saves", "restores")}
    else:
        out["anchor"] = None
    return out


def training_log_sources() -> list[dict]:
    """Found report logs: this app's seeds first, then standalone live runs."""
    found: list[dict] = []
    seen: set[str] = set()

    def add(path: Path, label: str) -> None:
        try:
            key = str(path.resolve())
        except OSError:
            return
        if key in seen or not path.is_file():
            return
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return
        seen.add(key)
        found.append({"label": label, "path": _report_rel(path), "mtime": mtime,
                      "_path": path})

    for p in sorted(SEEDS_DIR.glob("*/training/curve.jsonl")):
        name = p.parent.parent.name
        try:
            meta = json.loads((p.parent.parent / "seed_meta.json").read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                name = str(meta.get("name") or name)
        except Exception:
            pass
        add(p, f"{name} — this seed")
    for p in sorted(RUNTIME.glob("*/curve*.jsonl")):
        add(p, f"{p.parent.name} — {p.name}")
    for p in sorted(RUNTIME.glob("*/training/curve*.jsonl")):
        add(p, f"{p.parent.parent.name} — {p.name}")
    found.sort(key=lambda s: s["mtime"], reverse=True)
    return found


def training_log_view(index: int = 0) -> dict:
    sources = training_log_sources()
    public = [{k: v for k, v in s.items() if k != "_path"} for s in sources]
    if not sources:
        return {"ok": True, "sources": [], "index": 0, "total": 0, "rows": []}
    i = max(0, min(len(sources) - 1, int(index)))
    path: Path = sources[i]["_path"]
    rows: list[dict] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and "beat" in row:
                    rows.append(row)
    except OSError:
        rows = []
    return {"ok": True, "sources": public, "index": i, "total": len(rows),
            "rows": [_trim_report_row(r) for r in rows[-160:]]}


# ------------------------------------------------------------ dev loop
def developer_loop() -> None:
    while True:
        started = time.monotonic()
        try:
            for seed in MANAGER.all():
                try:
                    seed.auto_step()
                except Exception as exc:
                    log(f"auto_step {seed.id}: {exc}")
        except Exception as exc:  # pragma: no cover
            log(f"developer loop: {exc}")
        # The interval is a floor on idle time, never a tax on work already
        # done. A 1x tick reads ten passages in 40 ms and still rests 460 ms;
        # a 20x tick that spent 400 ms reading rests the remainder and starts
        # again, which is what makes the fast clock actually fast.
        time.sleep(max(0.0, GROW_TICK_SECONDS - (time.monotonic() - started)))


# ------------------------------------------------------------------ http
class Handler(BaseHTTPRequestHandler):
    server_version = "SeedMind/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # quieter logs
        return

    # -- helpers ----------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _static(self, rel: str) -> None:
        base = WEB.resolve()
        path = (WEB / rel.lstrip("/")).resolve()
        if base not in path.parents and path != base:
            self._json(403, {"error": "forbidden"})
            return
        if not path.is_file():
            self._json(404, {"error": "not found"})
            return
        ctype = MIME.get(path.suffix, "application/octet-stream")
        self._send(200, path.read_bytes(), ctype)

    # -- routing ----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        path = url.path
        query = parse_qs(url.query)
        try:
            if path in ("/", "/index.html"):
                self._static("index.html")
                return
            if path.startswith("/api/"):
                self._api_get(path, query)
                return
            self._static(path)
        except CoreError as exc:
            self._json(503, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/api/seeds/import":
                self._api_import()
                return
            self._api_post(path, self._body())
        except CoreError as exc:
            self._json(503, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_DELETE(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)", path)
        if not m:
            self._json(404, {"error": "not found"})
            return
        found, gone = MANAGER.delete(m.group(1))
        if not found:
            self._json(404, {"ok": False, "error": "not found"})
        else:
            self._json(200 if gone else 500, {"ok": gone, "removed": gone})

    def _api_get(self, path: str, query: dict) -> None:
        if path == "/api/health":
            self._json(200, {"ok": True, "core": str(CORE), "core_built": CORE.is_file(),
                             "port": PORT, "auto_grow": AUTO_GROW,
                             "test_mode": TEST_MODE,
                             "stream": {"domains": list(stream_mod.DOMAINS),
                                        "target_mix": dict(stream_mod.TARGET_MIX)}})
            return
        if path == "/api/training-log":
            raw_i = (query.get("i") or ["0"])[0]
            try:
                idx = int(raw_i)
            except (TypeError, ValueError):
                idx = 0
            self._json(200, training_log_view(idx))
            return
        if path == "/api/host":
            self._json(200, {"ok": True, "ram_ceiling_mb": available_ram_mb(),
                             "ram_total_mb": host_ram_mb(),
                             "ram_floor_mb": RAM_FLOOR_MB})
            return
        if path == "/api/sensors":
            self._json(200, {
                "ok": True,
                "hardware": sensors.probe(force=bool(query.get("force", ["0"])[0] == "1")),
                "permissions": sensors.PERMISSION_LABELS,
                "browser": {"webaudio": True, "mediadevices": True},
            })
            return
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/speech/stream", path)
        if m:
            text = unquote(query.get("text", [""])[0])
            self._speech_stream(m.group(1), text)
            return
        if path == "/api/seeds":
            out = []
            for seed in MANAGER.all():
                stage = int(seed.meta.get("stage", 0))
                name, icon, _ = STAGE_META.get(stage, STAGE_META[0])
                _cxm = seed.meta.get("cortex")
                _cxm = _cxm if isinstance(_cxm, dict) else {}
                out.append({
                    "id": seed.id, "name": seed.meta.get("name", "seed"),
                    "stage": stage, "stage_name": name, "stage_icon": icon,
                    "params": int(seed.meta.get("params", 0)),
                    "weights_speaking": int(((_cxm.get("predict") or {}).get("params") or 0)),
                    "weights_study": int(((_cxm.get("study") or {}).get("params") or 0)),
                    "x_params": int(seed.meta.get("x_params", DEFAULT_X)),
                    "y_params": int(seed.meta.get("y_params", DEFAULT_Y)),
                    "xy_params": int(seed.meta.get("xy_params", DEFAULT_XY)),
                    "pace": seed.pace(),
                    "coined": int(seed.meta.get("coined", 0)),
                    "paused": bool(seed.meta.get("paused", False)),
                    "created": seed.meta.get("created", 0),
                    "last_active": seed.meta.get("last_active", 0),
                })
            self._json(200, {"seeds": out, "selected": MANAGER.selected})
            return
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/library", path)
        if m:
            seed = MANAGER.get(m.group(1))
            if not seed:
                self._json(404, {"error": "no such seed"})
                return
            self._json(200, {"ok": True, "packs": seed.library.entries(),
                             "stats": seed.library.stats()})
            return
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/stream", path)
        if m:
            seed = MANAGER.get(m.group(1))
            if not seed:
                self._json(404, {"error": "no such seed"})
                return
            self._json(200, {"ok": True, "stream": seed.stream_view()})
            return
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/tutor", path)
        if m:
            seed = MANAGER.get(m.group(1))
            if not seed:
                self._json(404, {"error": "no such seed"})
                return
            self._json(200, {"ok": True, "tutor": seed.tutor_view()})
            return
        if path == "/api/llm":
            self._json(200, {"ok": True, **world_llm.pool().pool()})
            return
        if path == "/api/llm/discover":
            self._json(200, world_llm.pool().discover())
            return
        if path == "/api/llm/test":
            self._json(200, {"ok": True, **world_llm.pool().test()})
            return
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/desk(?:/([a-z]+)/([^/]+))?", path)
        if m:
            seed = MANAGER.get(m.group(1))
            if not seed:
                self._json(404, {"error": "no such seed"})
                return
            area, name = m.group(2), m.group(3)
            if not area:
                self._json(200, {"ok": True, "desk": seed.desk_view()})
                return
            path_file = seed.desk_file(area, unquote(name or ""))
            if not path_file:
                self._json(404, {"error": "no such file"})
                return
            suffix = path_file.suffix.lower()
            ctype = MIME.get(suffix, "application/octet-stream")
            extra = {"Cache-Control": "no-store"}
            if suffix in (".html", ".svg"):
                # The desk is the seed's own room: what it writes runs in a
                # sandbox with no reach into the dashboard or the filesystem.
                extra["Content-Security-Policy"] = (
                    "default-src 'none'; style-src 'unsafe-inline'; "
                    "script-src 'unsafe-inline'; img-src data: blob:; font-src data:")
            self._send(200, path_file.read_bytes(), ctype, extra)
            return
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/(state|lexicon|events|export|creations|retina|entity|living)(?:/(.+))?", path)
        if not m:
            self._json(404, {"error": "not found"})
            return
        sid, action, arg = m.group(1), m.group(2), m.group(3)
        seed = MANAGER.get(sid)
        if not seed:
            self._json(404, {"error": "no such seed"})
            return
        if action == "entity":
            self._json(200, {"ok": True, "entity": seed.entity_view()})
            return
        if action == "living":
            self._json(200, {"ok": True, "living": seed.living_view()})
            return
        if action == "retina":
            # The eye itself: the exact pixels the seed perceived, at their
            # native size, as a PNG. Polled only while a browser is watching.
            seed._retina_seen = now()
            got = seed.retina_png()
            if not got:
                self._json(404, {"ok": False, "error": "no retina yet"})
                return
            blob, rw, rh = got
            self._send(200, blob, "image/png",
                       {"Cache-Control": "no-store", "X-Retina-W": str(rw),
                        "X-Retina-H": str(rh)})
            return
        if action == "state":
            snap = seed.snapshot()
            if query.get("greet", ["0"])[0] == "1":
                greeting = seed.greet()
                snap["greeting"] = greeting.get("reply", "")
                if greeting.get("invention"):
                    snap["greeting_invention"] = greeting["invention"]
                    snap["creations"] = seed.meta.get("creations", [])[-12:]
                    snap["invention"] = {
                        "level": seed.invention_level(),
                        "level_name": invention.level_name(seed.invention_level()),
                        "enabled": bool(seed.meta.get("invention", True)),
                        "active": seed.invention_level() > 0
                        and bool(seed.meta.get("invention", True)),
                        "count": len(seed.meta.get("inventions", [])),
                        "latest": greeting["invention"],
                    }
            self._json(200, snap)
            return
        if action == "lexicon":
            self._json(200, seed.lexicon(int(query.get("limit", ["80"])[0])))
            return
        if action == "creations":
            if arg:
                html = seed.creation_html(unquote(arg))
                if html is None:
                    self._json(404, {"error": "no such creation"})
                    return
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8",
                           {"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'"})
                return
            self._json(200, {"creations": seed.meta.get("creations", [])})
            return
        if action == "export":
            name, data = seed.export_archive()
            ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "seed"
            self._send(200, data, "application/zip", {
                "Content-Disposition":
                    f'attachment; filename="{ascii_name}.zip"; '
                    f"filename*=UTF-8''{quote(name)}.zip",
                "Cache-Control": "no-store"})
            return
        if action == "events":
            self._sse(sid)
            return
        self._json(404, {"error": "not found"})

    def _api_import(self) -> None:
        """Take a portable seed archive as raw zip bytes or a form upload."""
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            self._json(400, {"error": "empty body: send the .zip archive"})
            return
        if length > IMPORT_MAX_BYTES:
            self._json(413, {"error": f"archive larger than {IMPORT_MAX_BYTES} bytes"})
            return
        ctype = (self.headers.get("Content-Type") or "").lower()
        raw_zip = ctype.startswith(("application/zip", "application/x-zip-compressed",
                                    "application/octet-stream", "binary/octet-stream", ""))
        if not raw_zip and not ctype.startswith("multipart/form-data"):
            self._json(415, {"error": f"unsupported content type: {ctype or 'none'}"})
            return
        tmp: Path | None = None
        try:
            if raw_zip:
                # Streamed, never held whole: a phone uploads a 60 MB seed and
                # the server's footprint stays where it was.
                fd, name = tempfile.mkstemp(prefix="seedmind-import-", suffix=".zip")
                tmp = Path(name)
                with os.fdopen(fd, "wb") as out:
                    left = length
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        out.write(chunk)
                        left -= len(chunk)
                source: object = tmp.open("rb")
            else:
                raw = self.rfile.read(length)
                blob = _multipart_file(raw, ctype)
                if blob is None:
                    self._json(400, {"error": "no file part in the form upload"})
                    return
                source = blob
            try:
                seed = import_archive(source)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            finally:
                if hasattr(source, "close"):
                    source.close()  # type: ignore[union-attr]
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        snap = seed.snapshot()
        BUS.emit(seed.id, "seeds", {"imported": seed.id})
        self._json(200, {"ok": True, "seed": snap})

    def _api_post(self, path: str, body: dict) -> None:
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/tutor/(enable|pause|prompt|reset|turn)", path)
        if m:
            seed = MANAGER.get(m.group(1))
            if not seed:
                self._json(404, {"error": "no such seed"})
                return
            if m.group(2) == "turn":
                event = seed.tutor_turn(force=True)
                self._json(200 if event else 409,
                           {"ok": bool(event), **(event or {"reason": "no tutor turn"})})
                return
            result = seed.tutor_apply(m.group(2), body)
            self._json(200 if result.get("ok") else 400, result)
            return
        if path.startswith("/api/llm"):
            pool = world_llm.pool()
            action = path.rsplit("/", 1)[-1]
            if action == "llm":
                action = "pool"
            result = pool.apply(action, body)
            self._json(200 if result.get("ok") else 400, result)
            return
        if path == "/api/seeds":
            seed = MANAGER.create(str(body.get("name", "Seed")))
            self._json(200, {"ok": True, "id": seed.id, "name": seed.meta["name"]})
            return
        m = re.fullmatch(
            r"/api/seeds/([0-9a-f]+)/"
            r"(chat|sleep|config|nurture|body|rename|greet|pause|resume|cortexcap|advance|tick|pace|"
            r"rambudget|preset|library|contemplate|stream|"
            r"bond|invention|invent|organs/forge|organs/run|organs/trust|"
            r"sensors|audio|vision|vision_practice|voice|practice|bond_voice|speech|"
            r"speech_frame|speech_stop|"
            r"desk_mode|ram_ceiling|select|offline|grow_organ|entity)",
            path,
        )
        if not m:
            self._json(404, {"error": "not found"})
            return
        sid, action = m.group(1), m.group(2)
        seed = MANAGER.get(sid)
        if not seed:
            self._json(404, {"error": "no such seed"})
            return
        if action == "select":
            # Opening a seed is living with it: the shelf reopens this one
            # next time, not whichever seed happened to tick last.
            MANAGER.selected = sid
            seed.meta["last_active"] = now()
            seed.save()
            self._json(200, {"ok": True, "selected": sid})
            return
        if action == "chat":
            text = str(body.get("text", "")).strip()
            if not text:
                self._json(400, {"error": "text required"})
                return
            rid = str(body.get("rid") or "").strip()
            if rid:
                # The dashboard sends a request id and gets its answer on the
                # chat SSE event. A long read beat never leaves the send
                # button grey; the user can keep typing while it waits.
                seed._chat_busy = True

                def run_chat() -> None:
                    try:
                        r = seed.chat(text[:4000])
                    except Exception as exc:
                        r = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                             "reply": "", "quiet": True, "accepted": True}
                    finally:
                        seed._chat_busy = False
                    ent = r.get("entity") or {}
                    quiet = bool(r.get("quiet") or not r.get("reply"))
                    BUS.emit(sid, "chat", {
                        "rid": rid,
                        "reply": str(r.get("reply") or ""),
                        "quiet": quiet,
                        "accepted": bool(r.get("accepted", True)),
                        "error": str(r.get("error") or ""),
                        "trace": r.get("trace"), "free_energy": r.get("free_energy"),
                        "harmony": r.get("harmony"), "ticks": r.get("ticks"),
                        "spikes": r.get("spikes"), "basin": r.get("basin"),
                        "basin_resonance": r.get("basin_resonance"),
                        "stage": r.get("stage"), "source": r.get("source"),
                        "code": r.get("code") or "", "code_ok": r.get("code_ok"),
                        "code_error": r.get("code_error") or "",
                        "lesion": ent.get("lesion"), "lesion_note": ent.get("lesion_note"),
                        "mood": ent.get("mood"), "goal": ent.get("goal"),
                        "quiet_source": r.get("withheld_source") if quiet else "",
                        "babble": bool(r.get("babble")),
                        "timing_ms": r.get("timing_ms"),
                    })

                threading.Thread(target=run_chat, daemon=True,
                                 name=f"chat-{seed.id}").start()
                self._json(200, {"ok": True, "pending": True, "rid": rid})
                return
            seed._chat_busy = True
            try:
                r = seed.chat(text[:4000])
            finally:
                seed._chat_busy = False
            self._json(200, r)
            return
        if action == "entity":
            result = seed.entity_action(body)
            self._json(200 if result.get("ok", True) else 400, result)
            return
        if action == "sleep":
            # A night is a lived interval: consolidate, then stay asleep long
            # enough for the dashboard to show it resting.
            self._json(200, seed._begin_sleep({}))
            return
        if action == "pace":
            pace = seed.set_pace(body.get("pace", DEFAULT_PACE))
            self._json(200, {"ok": True, "pace": pace, "docs_per_tick": max(
                1, int(round(BATCH * pace)))})
            return
        if action == "greet":
            self._json(200, seed.greet())
            return
        if action == "stream":
            # One control surface for the pipeline: topics, urls, paths,
            # online, and pasted text.
            what = str(body.get("do", "") or "")
            if what == "topic":
                result = seed.stream_topic(str(body.get("value", "")))
            elif what == "url":
                result = seed.stream_url(str(body.get("value", "")))
            elif what == "drop_topic":
                result = seed.stream_drop_topic(str(body.get("value", "")))
            elif what == "path":
                result = seed.stream_path(str(body.get("value", "")))
            elif what == "drop_path":
                result = seed.stream_drop_path(str(body.get("value", "")))
            elif what == "online":
                result = seed.stream_online(body.get("value"))
            elif what == "probe":
                result = seed.evaluate_unseen()
            elif what == "paste":
                result = seed.ingest_paste(str(body.get("title", "pasted")),
                                           str(body.get("text", "")),
                                           str(body.get("domain", "") or ""))
            else:
                self._json(400, {"error": f"unknown stream action: {what}"})
                return
            BUS.emit(sid, "stream", result.get("stream", seed.stream_view()))
            self._json(200, {"ok": bool(result.get("ok", True)), **result})
            return
        if action == "config":
            x = body.get("x_params")
            y = body.get("y_params")
            xy = body.get("xy_params")
            if x is not None:
                seed.meta["x_params"] = max(1_000_000, min(parse_count(x, DEFAULT_X), ARC_CEILING))
            if y is not None:
                seed.meta["y_params"] = max(1_000_000, min(parse_count(y, DEFAULT_Y), ARC_CEILING))
            if xy is not None:
                seed.meta["xy_params"] = max(2_000_000, min(parse_count(xy, DEFAULT_XY), ARC_CEILING))
            z = body.get("z_params")
            if z is not None:
                seed.meta["z_params"] = max(2_000_000, min(parse_count(z, DEFAULT_Z), ARC_CEILING))
            if "min_free_disk_mb" in body:
                seed.meta["min_free_disk_mb"] = max(
                    0, min(1_000_000, parse_count(body.get("min_free_disk_mb"), 500)))
            if "auto_pause_disk" in body:
                seed.meta["auto_pause_disk"] = bool(body.get("auto_pause_disk"))
                if not seed.meta["auto_pause_disk"]:
                    seed._note_disk_pause(False)
            if "auto_pause_offline" in body:
                seed.meta["auto_pause_offline"] = bool(body.get("auto_pause_offline"))
                if not seed.meta["auto_pause_offline"]:
                    seed._note_offline_pause(False)
            if "organogenesis" in body:
                seed.meta["organogenesis"] = bool(body.get("organogenesis"))
            repair_thresholds(seed.meta)
            seed._last_config = None
            seed.save()
            seed._apply_config()
            self._json(200, {"ok": True, "x_params": seed.meta["x_params"],
                             "y_params": seed.meta["y_params"],
                             "xy_params": seed.meta["xy_params"],
                             "z_params": seed.meta.get("z_params", DEFAULT_Z),
                             "min_free_disk_mb": seed.disk_floor_mb(),
                             "auto_pause_disk": bool(seed.meta.get("auto_pause_disk", True))})
            return
        if action == "rambudget":
            result = seed.set_ram(body.get("mb", DEFAULT_RAM_MB),
                                  auto=bool(body.get("auto")))
            BUS.emit(sid, "workspace", result)
            self._json(200, result)
            return
        if action == "ram_ceiling":
            # Permission, not a slider: 0 revokes it and the seed returns to
            # the floor on its next adaptation.
            result = seed.set_max_ram(body.get("mb", 0))
            BUS.emit(sid, "workspace", result)
            self._json(200, result)
            return
        if action == "desk_mode":
            result = seed.set_device_mode(body.get("mode", "auto"))
            BUS.emit(sid, "device", result)
            self._json(200, result)
            return
        if action == "preset":
            ram = body.get("ram_mb", body.get("mb"))
            pace = body.get("pace")
            try:
                pace = None if pace is None else float(pace)
            except (TypeError, ValueError):
                pace = None
            result = seed.set_preset(ram, pace)
            BUS.emit(sid, "workspace", result)
            BUS.emit(sid, "pace", {"pace": result["preset"]["pace"]})
            self._json(200, result)
            return
        if action == "library":
            # A pack is pasted text or a dataset. It enters the training
            # stream the moment it is added; there is no stage tag to set.
            try:
                if body.get("remove"):
                    ok = seed.library.remove(str(body["remove"]))
                    self._json(200 if ok else 404, {"ok": ok,
                                                    "stats": seed.library.stats()})
                    return
                result = seed.ingest_paste(str(body.get("title", "untitled")),
                                           str(body.get("text", "")),
                                           str(body.get("domain", "") or ""))
            except (TypeError, ValueError) as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200 if result.get("ok") else 400, result)
            return
        if action == "nurture":
            # A tick of training, on demand: the same path the background loop
            # takes, so a test and the live seed read identically. Text in the
            # body is learned as written - it is a passage the companion chose.
            text = str(body.get("text", "") or "").strip()
            if text:
                weight = max(1, min(int(body.get("weight", 1) or 1), 8))
                r = seed.nurture(text[:4000], str(body.get("domain", "") or "dialogue"),
                                 weight)
                self._json(200, r)
                return
            count = max(1, min(int(body.get("docs", 1)), 256))
            self._json(200, seed.train(count))
            return
        if action == "cortexcap":
            try:
                result = seed.set_cortex(body.get("max_bytes"), body.get("dir") or None)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            BUS.emit(sid, "cortex", result)
            self._json(200, {**result, "cortex": seed.snapshot().get("cortex", {})})
            return
        if action == "bond":
            view = seed.set_callsign(str(body.get("callsign", "")))
            BUS.emit(sid, "bond", view)
            self._json(200, {"ok": True, "bond": view})
            return
        if action == "sensors":
            view = seed.set_sensors(body)
            BUS.emit(sid, "sensors", view)
            self._json(200, {"ok": True, "sensors": view})
            return
        if action == "practice":
            samples = int(body.get("samples", 12000) or 12000)
            self._json(200, seed.practice(max(2000, min(samples, 16000))))
            return
        if action == "bond_voice":
            if body.get("clear"):
                view = seed.clear_voice()
                self._json(200, {"ok": True, "voice": view})
                return
            pcm = str(body.get("pcm", ""))
            if not pcm:
                self._json(400, {"error": "pcm required to bond a voice"})
                return
            try:
                view = seed.enroll_voice(pcm, int(body.get("rate", 16000) or 16000))
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
                return
            self._json(200, {"ok": True, "voice": view})
            return
        if action == "audio":
            pcm = str(body.get("pcm", ""))
            if not pcm:
                self._json(400, {"error": "pcm required"})
                return
            if not seed.sensor_view()["mic_active"]:
                self._json(409, {"ok": False, "muted": True,
                                 "error": "the microphone is muted or not connected"})
                return
            result = seed.hear(pcm, int(body.get("rate", 16000)))
            self._json(200, result)
            return
        if action == "vision":
            senses = seed.sensor_view()
            if not (senses["cam_active"] or senses.get("screen_active")):
                self._json(409, {"ok": False, "disabled": True,
                                 "error": "the camera and screen are disabled or not connected"})
                return
            result = seed.see(body)
            self._json(200, result)
            return
        if action == "vision_practice":
            self._json(200, seed.vision_practice(int(body.get("cycles", 4) or 4)))
            return
        if action == "voice":
            result = seed.speak_aloud(str(body.get("text", "")))
            if result.get("held"):
                BUS.emit(sid, "voice", {"held": True})
            self._json(200, result)
            return
        if action == "speech":
            self._json(200, seed.speech_begin(str(body.get("text", ""))))
            return
        if action == "speech_frame":
            self._json(200, seed.speech_frame())
            return
        if action == "speech_stop":
            self._json(200, seed.speech_stop())
            return
        if action == "invention":
            seed.meta["invention"] = bool(body.get("enabled", True))
            seed.save()
            seed.sync_proprio()
            lv = seed.invention_level()
            self._json(200, {"ok": True, "invention": {
                "level": lv, "level_name": invention.level_name(lv),
                "enabled": bool(seed.meta["invention"]),
                "active": lv > 0 and bool(seed.meta["invention"]),
                "count": len(seed.meta.get("inventions", [])),
            }})
            return
        if action == "contemplate":
            r = seed.contemplate()
            self._json(200 if r else 409, r or {"ok": False, "error": "core not running"})
            return
        if action == "invent":
            result = seed.invent()
            self._json(200 if result.get("ok") else 409, result)
            return
        if action == "advance":
            if not TEST_MODE:
                self._json(403, {"error": "advance is only available with SEEDMIND_TEST_MODE=1"})
                return
            target = max(1_000_000, int(body.get("params", seed.meta.get("params", 0))))
            seed.start()
            st = seed.core.call(cmd="setparams", params=target)  # type: ignore[union-attr]
            seed.sync_from(st)
            seed.meta["params"] = target
            seed._apply_config()
            seed.save()
            seed.graduation_step(st)
            stage_now = int(seed.meta.get("stage", 0))
            BUS.emit(sid, "stage", {"stage": stage_now,
                                    "name": STAGE_META[stage_now][0],
                                    "params": target})
            self._json(200, seed.snapshot(st))
            return
        if action == "tick":
            if not TEST_MODE:
                self._json(403, {"error": "tick is only available with SEEDMIND_TEST_MODE=1"})
                return
            seed.step()
            self._json(200, {"ok": True, "tick": seed._tick})
            return
        if action == "offline":
            st = seed.core.call(cmd="status") if seed.core else {}
            self._json(200, {
                "idle": seed.offline_idle(),
                "online": online_now(probe=False),
                "auto": bool(seed.meta.get("auto_pause_offline", True)),
                "paused": bool(seed._offline_paused),
                "queue": int(seed.stream.stats().get("queue_total", 0) or 0),
                "digest": seed.debt_view(st or {}),
            })
            return
        if action == "grow_organ":
            result = seed.grow_organ()
            seed.save()
            self._json(200 if result.get("ok") else 409, result)
            return
        if action == "organs/forge":
            purpose = str(body.get("purpose", "")).strip()
            code = str(body.get("code", "") or "")
            lex = seed.lexicon(limit=200).get("lexicon", [])
            params = int(seed.meta.get("params", 0))
            x = int(seed.meta["x_params"])
            z = int(seed.meta.get("z_params", DEFAULT_Z))
            result = seed.organs.forge(purpose, code, lex, params, x, z, seed.judge)
            if result.get("ok"):
                organ_file = (result.get("organ") or {}).get("file")
                if organ_file:
                    routed = seed.desk_route(seed.organs.dir / organ_file, "work")
                    if routed:
                        result["desk"] = routed
            seed.log_choice(
                purpose or "organ",
                bool(result.get("ok")),
                "organ-forge",
                result.get("reason", "forged and tested"),
            )
            BUS.emit(sid, "organ", result)
            self._json(200 if result.get("ok") else 409, result)
            return
        if action == "organs/run":
            name = str(body.get("name", "")).strip()
            text = str(body.get("input", ""))
            params = int(seed.meta.get("params", 0))
            x = int(seed.meta["x_params"])
            z = int(seed.meta.get("z_params", DEFAULT_Z))
            result = seed.organs.run(name, text, params, x, z, seed.judge, ROOT / "data")
            # A native screen organ that saw a layout feeds the same visual
            # path a shared browser tab would, so the seed actually perceives it.
            layout = result.get("layout") or {}
            if result.get("ok") and name == "screen_organ" and layout.get("cells"):
                try:
                    seen = seed.see({
                        "source": "screen",
                        "motion": 0.10 if layout.get("geometry") else 0.0,
                        "salience": min(1.0, 0.25 + 0.15 * float(layout.get("windows", 0))),
                        "cell": layout.get("cells", []),
                        "edge": layout.get("edges", []),
                    })
                    result["perception"] = seen.get("perception", {})
                except Exception:
                    pass
            seed.log_choice(
                f"{name}: {text[:60]}",
                bool(result.get("ok")),
                "organ-run",
                result.get("reason", "ok"),
            )
            BUS.emit(sid, "organ", result)
            self._json(200, result)
            return
        if action == "organs/trust":
            params = int(seed.meta.get("params", 0))
            x = int(seed.meta["x_params"])
            z = int(seed.meta.get("z_params", DEFAULT_Z))
            view = seed.organs.set_trust(body, params, x, z, UPPER_ACADEMY)
            self._json(200, {"ok": True, "organs": view})
            return
        if action == "body":
            self._json(200, seed.create_body())
            return
        if action == "rename":
            MANAGER.rename(sid, str(body.get("name", "")))
            self._json(200, {"ok": True, "name": seed.meta["name"]})
            return
        if action in ("pause", "resume"):
            seed.meta["paused"] = action == "pause"
            seed.save()
            BUS.emit(sid, "paused" if seed.meta["paused"] else "resumed",
                     {"paused": seed.meta["paused"]})
            self._json(200, {"ok": True, "paused": seed.meta["paused"]})
            return
        self._json(404, {"error": "not found"})

    def _speech_stream(self, sid: str, text: str) -> None:
        """Stream the vocal tract in 40 ms frames, paced to real time.

        The frames are pulled one at a time, so a mic frame arriving between two
        of them reaches the engine before the next one is rendered: the tract
        can yield and reshape the rest of the utterance.
        """
        seed = MANAGER.get(sid)
        if not seed:
            self._json(404, {"error": "no such seed"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def send(payload: dict) -> None:
            self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        try:
            meta = seed.speech_begin(text)
            if meta.get("held"):
                send({"held": True, "done": 1})
                return
            send({"begin": 1, "plan": int(meta.get("plan", 0)),
                  "artic": float(meta.get("artic", 0) or 0),
                  "rate": int(meta.get("rate", 16000)),
                  "frame_ms": int(meta.get("frame_ms", 40)),
                  "ipa": str(meta.get("ipa", ""))})
            for i in range(SPEECH_MAX_FRAMES):
                frame = seed.speech_frame()
                frame["i"] = i
                frame["done"] = 0 if frame.get("active") else 1
                send(frame)
                if not frame.get("active"):
                    break
                time.sleep(SM_FRAME_SECONDS)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            try:
                seed.speech_stop()
            except Exception:
                pass

    def _sse(self, sid: str) -> None:
        q = BUS.subscribe(sid)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            seed = MANAGER.get(sid)
            hello = {"kind": "hello", "data": {"seed": sid}, "t": now()}
            self.wfile.write(f"data: {json.dumps(hello)}\n\n".encode("utf-8"))
            self.wfile.flush()
            while True:
                try:
                    item = q.get(timeout=12)
                except queue.Empty:
                    item = {"kind": "heartbeat", "data": {}, "t": now()}
                self.wfile.write(f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            BUS.unsubscribe(sid, q)


def main() -> int:
    args = sys.argv[1:]
    open_browser = "--open" in args
    port = PORT
    for i, a in enumerate(args):
        if a == "--port" and i + 1 < len(args):
            port = int(args[i + 1])
    if not CORE.is_file():
        log("bin/seedmind-core is missing — run `make` or `bash install.sh` first")
        return 1
    try:
        httpd = ThreadingHTTPServer((HOST, port), Handler)
    except OSError as exc:
        log(f"cannot bind {HOST}:{port} — {exc}")
        MANAGER.close_all()
        return 1
    httpd.daemon_threads = True
    url = f"http://{HOST}:{port}"
    MANAGER.ensure_default()
    threading.Thread(target=developer_loop, daemon=True).start()
    log(f"SeedMind living dashboard on {url}")

    def shutdown(*_):
        log("shutting down")

        def run() -> None:
            MANAGER.close_all()
            httpd.shutdown()

        # shutdown() must run off the serve_forever thread.
        threading.Thread(target=run, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    finally:
        MANAGER.close_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
