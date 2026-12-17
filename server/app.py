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
import re
import shutil
import signal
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
from urllib.parse import parse_qs, quote, unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fsutil  # noqa: E402
import invention  # noqa: E402
import organs  # noqa: E402
import parent as parent_mod  # noqa: E402
import retina as retina_mod  # noqa: E402
import pathway  # noqa: E402
import sensors  # noqa: E402
import world_prose  # noqa: E402
import world_room  # noqa: E402
import world_sim  # noqa: E402

PARENT = parent_mod.Parent(pool=world_room.llm_pool())
RETINA_CACHE = retina_mod.Cache()

ROOT = Path(__file__).resolve().parent.parent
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
DIGEST_ROUNDS_MAX = int(os.environ.get("SEEDMIND_DIGEST_ROUNDS", "6"))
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


# ------------------------------------------------------------- core client
class CoreError(RuntimeError):
    pass


class Core:
    """One seedmind-core process speaking JSONL over stdin/stdout."""

    def __init__(self, state_path: Path, seed: int, cortex_path: Path | None = None,
                 cortex_max: int | None = None) -> None:
        self.state_path = state_path
        argv = [str(CORE), "--state", str(state_path), "--seed", str(seed), "--serve"]
        if cortex_path:
            argv += ["--cortex", str(cortex_path)]
        if cortex_max:
            argv += ["--cortex-max", str(int(cortex_max))]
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

    def call(self, **payload) -> dict:
        with self.lock:
            if not self.alive():
                raise CoreError(f"core process is not running: {self._stderr_tail()}")
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            # A wedged core must surface as an error, never as a frozen UI:
            # readline() on a pipe has no timeout of its own.
            watchdog = threading.Timer(CORE_TIMEOUT, self._expire)
            watchdog.daemon = True
            watchdog.start()
            try:
                line = self.proc.stdout.readline()
            finally:
                watchdog.cancel()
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
        "scaffolding": pathway.SANITY_CEILING,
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
        "ram_mb": DEFAULT_RAM_MB,
        "grit_bias": 0.0,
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
                "milestone_stage", "seed_value"):
        try:
            meta[key] = int(meta.get(key) or base[key])
        except (TypeError, ValueError):
            meta[key] = base[key]
            changed = True
    try:
        meta["stage"] = max(0, min(len(STAGE_META) - 1, int(meta.get("stage") or 0)))
    except (TypeError, ValueError):
        meta["stage"] = 0
        changed = True
    try:
        meta["scaffolding"] = max(0.0, min(1.0, float(meta.get("scaffolding", pathway.SANITY_CEILING))))
    except (TypeError, ValueError):
        meta["scaffolding"] = pathway.SANITY_CEILING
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
        return "Hmm."
    return out[0].upper() + out[1:]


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
ARCHIVE_DIRS = ("creations", "library", "organs", "desk")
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
        self.meta = meta
        self.deleted = False          # once true, nothing may write it back
        self.core: Core | None = None
        self.lock = threading.RLock()
        # Saves are serialised per seed and staged under a unique name, so the
        # auto-grow loop and an HTTP handler never fight over one temp file.
        self._save_lock = threading.RLock()
        self._last_config = None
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
        self.world = world_room.WORLD
        # The room is the seed's own place, written down beside its brain: a
        # companion that reopens its eyes tomorrow finds the work it did today.
        self.sim = world_sim.World(self.id, path=self.dir / "world.bin")
        # A reloaded seed opens its eyes at the acuity its mass earned, not at
        # the newborn grid it was created with.
        self.sim.set_params(int(self.meta.get("params", 0) or 0), wide=self.vision_wide())
        self._last_sim = 0.0
        self._sim_seen = {"actions": 0, "moves": 0, "spoken": 0}
        self._last_contour = 0.0
        # The autonomic rhythm: a digest is a phase of life, not a button.
        self._digesting = False
        self._digest_started = 0.0
        self._digest_rounds = 0
        self._digest_count = 0
        self._digest_cooldown_until = 0.0
        self._digest_resume_at = 0.0
        self._digest_debt_before = 0.0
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
        self.meta.setdefault("grit_bias", 0.0)
        migrate_defaults(self.meta)
        self.library = pathway.Library(self.dir / "library")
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
            fsutil.atomic_write_json(self.meta_path, self.meta)

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        if self.deleted:
            return
        with self.lock:
            if self.core and self.core.alive():
                return
            self.core = Core(
                self.brain_path,
                int(self.meta.get("seed_value", 1)),
                self.cortex_file,
                int(self.meta.get("cortex_max", DEFAULT_CORTEX_MAX)),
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

    def stop(self) -> None:
        with self.lock:
            if self.core:
                self.core.close()
                self.core = None

    def close(self) -> None:
        """Release the engine and the world's own clock."""
        self.stop()
        try:
            self.sim.stop()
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
            round(float(self.meta.get("scaffolding", 1.0)), 3),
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
            scaffolding=cfg[3],
            cortex_max=cfg[4],
            ram_mb=cfg[5],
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

    def refresh_scaffolding(self) -> float:
        level = pathway.scaffolding_level(
            int(self.meta.get("params", 0)),
            int(self.meta["x_params"]),
            int(self.meta["y_params"]),
            int(self.meta["xy_params"]),
        )
        self.meta["scaffolding"] = level
        return level

    # -- upbringing ------------------------------------------------------
    def upbringing(self) -> dict:
        """The live warmth / exploration / grit mixture."""
        return pathway.upbringing(
            int(self.meta.get("params", 0)),
            int(self.meta["x_params"]),
            int(self.meta["y_params"]),
            int(self.meta["xy_params"]),
            float(self.meta.get("free_energy", 0.2) or 0.0),
            float(self.meta.get("grit_bias", 0.0) or 0.0),
        )

    def readiness(self) -> float:
        return pathway.readiness(
            int(self.meta.get("params", 0)),
            int(self.meta["y_params"]),
            int(self.meta["xy_params"]),
            float(self.meta.get("free_energy", 0.2) or 0.0),
        )

    def set_grit_bias(self, value) -> dict:
        try:
            bias = float(value)
        except (TypeError, ValueError):
            bias = 0.0
        self.meta["grit_bias"] = round(max(-1.0, min(1.0, bias)), 2)
        self.save()
        return self.upbringing()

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
        with self.lock:
            self.start()
            self._apply_config()
            try:
                st = self.core.call(cmd="rambudget", mb=budget)  # type: ignore[union-attr]
                result["workspace"] = st.get("workspace", {})
            except CoreError:
                result["workspace"] = {}
        return result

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
        companion gives it back. Below graduation the workspace stays where
        the owner put it - a child is not handed a bigger desk because it is
        busy. Nothing is allocated up front: the engine maps lazily and pins
        only what it touches."""
        cap = self.max_ram_mb()
        if cap <= RAM_FLOOR_MB:
            return None
        if int(self.meta.get("params", 0)) < int(self.meta["xy_params"]):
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

    def _end_digest(self, view: dict, cleared: bool) -> None:
        spent = max(0.0, now() - self._digest_started)
        self._digesting = False
        self._digest_cooldown_until = now() + DIGEST_COOLDOWN
        self._digest_last = {
            "at": now(), "rounds": int(self._digest_rounds),
            "seconds": round(spent, 2),
            "debt_before": round(self._digest_debt_before, 3),
            "debt_after": view.get("debt", 0.0),
            "cleared": bool(cleared),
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
            cleared = after["debt_core"] <= after["clears_at"] and fe < DIGEST_FE_CLEAR
            done = cleared or self._digest_rounds >= DIGEST_ROUNDS_MAX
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
                self._end_digest(after, cleared)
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
        self._digest_milestone = view["milestones_pending"]
        BUS.emit(self.id, "digest", {"phase": "start", **view})
        return True

    # -- the companion desk ----------------------------------------------
    def desk_dir(self, area: str = "") -> Path:
        base = self.dir / "desk"
        return (base / area) if area else base

    def init_desk(self) -> dict:
        """Open the desk a graduated seed keeps for itself.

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
        if self._desk_ready:
            return True
        if bool((self.meta.get("desk") or {}).get("ready")):
            self._desk_ready = all(self.desk_dir(a).is_dir() for a in DESK_AREAS)
            return self._desk_ready
        return False

    def desk_route(self, src: Path, area: str) -> dict | None:
        """File what a graduated seed made where it lives: work or play."""
        if not self.auto_graduated_mode():
            return None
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
        """Graduated, and not held back by an owner who asked for growth."""
        if int(self.meta.get("params", 0)) < int(self.meta["xy_params"]):
            return False
        return self.device_mode() != "grow"

    def set_device_mode(self, mode) -> dict:
        want = str(mode or "auto").lower()
        if want not in ("auto", "companion", "grow"):
            want = "auto"
        self.meta["device_mode"] = want
        self.save()
        return {"ok": True, "device_mode": want,
                "auto_graduated_mode": self.auto_graduated_mode(),
                "taper": round(self.synthetic_taper(), 3)}

    def synthetic_taper(self) -> float:
        """How much of the synthetic feed still runs, once graduated.

        A companion does not stop reading; it stops being fed. The taper walks
        from a quarter of the old feed down to a tenth over forty ticks, so the
        shift is a settling, not a switch."""
        if not self.auto_graduated_mode():
            return 1.0
        if not self._graduated_tick:
            self._graduated_tick = max(1, self._tick)
        age = max(0, self._tick - self._graduated_tick)
        u = min(1.0, age / float(max(1, GRADUATE_TAPER_TICKS)))
        return GRADUATE_TAPER_FROM + (GRADUATE_TAPER_TO - GRADUATE_TAPER_FROM) * u

    def graduation_step(self, st: dict) -> None:
        """Open the desk and start the taper the moment the seed graduates."""
        if not self.auto_graduated_mode():
            return
        if not self.desk_ready():
            self.init_desk()

    # -- actions ----------------------------------------------------------
    def status(self) -> dict:
        with self.lock:
            self.start()
            self.refresh_scaffolding()
            self._apply_config()
            st = self.core.call(cmd="status")  # type: ignore[union-attr]
            self.sync_from(st)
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

    def chat(self, text: str) -> dict:
        self.wake_for_companion()
        with self.lock:
            self.start()
            self.refresh_scaffolding()
            self._apply_config()
            self.sync_proprio()
            self.sync_bond()
            r = self.core.call(cmd="perceive", text=text)  # type: ignore[union-attr]
            # The engine already speaks in words; this is the boundary that
            # makes sure no invented symbol ever opens a sentence.
            r["reply"] = spoken_reply(r.get("reply", ""))
            self.sync_from(r)
            self._bond_after_chat(bool(r["accepted"]))
            self._remember_talk(text, r.get("reply", ""), "visitor")
            self.log_choice(text, bool(r["accepted"]), "conversation", r.get("thought", ""))
            if not r["accepted"]:
                BUS.emit(self.id, "choice", {"topic": text[:80], "accepted": False,
                                             "reason": "declined in conversation"})
            return r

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
            r["reply"] = spoken_reply(r.get("reply", ""))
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
            # A graduated seed keeps its own desk: the art it made goes to
            # play, the code it wrote to work.
            if self.auto_graduated_mode():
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
    def web_mode(self) -> str:
        """offline | supervised | open. Offline is the default, not an error."""
        params = int(self.meta.get("params", 0))
        if params < UPPER_ACADEMY:
            return "offline"
        if not self.organs.data["trust"].get("external"):
            return "offline"
        # Freedom tracks graduation, not the organ lock: a seed whose Z sits
        # above its XY graduates into open study on time.
        xy = int(self.meta.get("xy_params", DEFAULT_XY))
        return "open" if params >= xy else "supervised"

    def _web_query(self) -> str:
        """A topic from the seed's own mind: the symbols it uses most."""
        try:
            lex = self.lexicon(limit=400).get("lexicon", [])
        except CoreError:
            lex = []
        coined = [e for e in lex
                  if e.get("coined") and 2 < len(str(e.get("gloss", ""))) <= 32]
        coined.sort(key=lambda e: (-int(e.get("uses", 0) or 0), str(e.get("gloss", ""))))
        words = [str(e["gloss"]).strip() for e in coined[:2]]
        if not words:
            focus = list(self.meta.get("last_focus") or [])
            words = [str(w) for w in focus[:2] if str(w).strip()]
        return " ".join(w for w in words if w)[:80]

    def web_view(self) -> dict:
        last = self.meta.get("web_study") or {}
        mode = self.web_mode()
        return {
            "mode": mode,
            "query": last.get("query", ""),
            "last": last.get("title", ""),
            "source": last.get("source", ""),
            "url": last.get("url", ""),
            "read": int(last.get("read", 0) or 0),
            "declined": int(last.get("declined", 0) or 0),
            "t": last.get("t", 0),
            "count": int(self.meta.get("web_count", 0) or 0),
            "offline_fixtures": bool(self.web.offline),
            "external_trust": bool(self.organs.data["trust"].get("external")),
            "upper_academy": UPPER_ACADEMY,
            "error": self.web.last_error if mode != "offline" else "",
        }

    def web_study(self, query: str | None = None) -> dict:
        """One supervised read: fetch, filter, judge, feed, log.

        Below the upper academy nothing is fetched at all. Between the upper
        academy and graduation every snippet must pass the Academy's readiness
        filter and the Heart's value gate before it becomes experience.
        """
        with self.lock:
            mode = self.web_mode()
            if mode == "offline":
                params = int(self.meta.get("params", 0))
                reason = (f"web study begins at the upper academy ({UPPER_ACADEMY} params)"
                          if params < UPPER_ACADEMY else "external trust scope is off")
                return {"ok": False, "blocked": True, "mode": mode, "reason": reason,
                        "web": self.web_view()}
            self.start()
            query = (query or "").strip()[:120] or self._web_query()
            snippets = self.web.fetch(query, limit=2)
            if not snippets:
                return {"ok": False, "mode": mode, "reason": self.web.last_error or "nothing fetched",
                        "query": query, "web": self.web_view()}
            read = declined = 0
            accepted_title = accepted_source = accepted_url = ""
            for snip in snippets:
                text = str(snip.get("text", ""))[:2000]
                if not text.strip():
                    continue
                stage = int(self.meta.get("stage", 0))
                scaf = self.refresh_scaffolding()
                if mode == "supervised":
                    # The academy is the responsible adult here: it gates what a
                    # young mind can carry, and it screens out material it would
                    # not put in front of a student. The seed's own judgment is
                    # what decides after graduation.
                    verdict = pathway.filter_doc(text, stage, scaf, self.readiness())
                    score, cats = pathway.risk_score(text)
                    if verdict["verdict"] in ("blocked", "held") or score >= 3:
                        declined += 1
                        hint = verdict["hint"] or pathway.hint_for(cats)
                        self.log_choice(f"{snip['title']}: {text}", False, "web",
                                        "academy supervision: " + (hint or "not yet"))
                        continue
                judged = self.judge(text)
                if not judged.get("accepted", False):
                    declined += 1
                    self.log_choice(f"{snip['title']}: {text}", False, "web",
                                    "value gate: free energy too high")
                    continue
                r = self.core.call(cmd="nurture", text=text)  # type: ignore[union-attr]
                self.sync_from(r)
                read += 1
                if not accepted_title:
                    accepted_title = str(snip.get("title", ""))
                    accepted_source = str(snip.get("source", ""))
                    accepted_url = str(snip.get("url", ""))
                self.log_choice(f"{snip.get('title', '')}: {text}", bool(r["accepted"]), "web",
                                "own judgment" if mode == "open" else "supervised study")
            self.meta["web_study"] = {
                "t": now(), "query": query, "title": accepted_title,
                "source": accepted_source, "url": accepted_url,
                "read": read, "declined": declined, "mode": mode,
            }
            self.meta["web_count"] = int(self.meta.get("web_count", 0) or 0) + read
            self.save()
            BUS.emit(self.id, "web", self.web_view())
            return {"ok": read > 0, "mode": mode, "query": query, "read": read,
                    "declined": declined, "title": accepted_title,
                    "source": accepted_source, "url": accepted_url,
                    "web": self.web_view()}

    def _remember_talk(self, you: str, seed: str, who: str = "parent") -> None:
        """Keep the last few exchanges for the parent's snapshot."""
        rows = self.meta.setdefault("talk", [])
        rows.append({"t": now(), "you": str(you or "")[:240],
                     "seed": str(seed or "")[:240], "who": who})
        del rows[:-8]

    def parent_turn(self, force: bool = False, st: dict | None = None) -> dict | None:
        """One turn from the caregiver, if one is connected and the seed is awake.

        The reply is an experience like any other: it is ingested as a passage
        spoken to the seed, judged by the seed's own free energy, and answered
        in the seed's own voice. No prompt of the parent's ever reaches the
        engine's mouth."""
        st = dict(st or self.status())
        # The caregiver sees the body's room too: what is in reach, who is
        # there, and what the seed's own hands have changed in it.
        try:
            st["room"] = self.room_brief()
        except Exception:
            st.setdefault("room", {})
        if not force and not PARENT.due(st, self.meta):
            return None
        # One turn at a time per seed, and never while the seed's own lock is
        # held: a slow socket is the parent's problem, not the child's.
        if not self._parent_lock.acquire(blocking=False):
            return None
        try:
            turn = PARENT.turn(st, self.meta)
        finally:
            self._parent_lock.release()
        if not turn:
            return None
        text = str(turn.get("text", ""))
        with self.lock:
            ok, why = pathway.sanitize(text)
            if not ok:
                self.meta["parent_last"] = {"t": now(), "text": text, "error": why}
                return None
            r = self.core.call(cmd="ingest", text=text, bias=0.18, salience=1.0)  # type: ignore[union-attr]
            self.sync_from(r)
            reply = spoken_reply(str(r.get("reply", "") or ""))
            self._remember_talk(text, reply, "parent")
            self.log_choice(text, bool(r.get("accepted")), "parent",
                            "own judgment" if r.get("accepted") else "declined")
            event = {"t": now(), "text": text, "reply": reply,
                     "model": turn.get("model", ""),
                     "snapshot_tokens": turn.get("snapshot_tokens", 0)}
            self.meta["parent_last"] = event
            self.save()
            BUS.emit(self.id, "parent", event)
            return event

    def _parent_step_async(self, st: dict | None = None) -> None:
        """Ask the caregiver off the tick path: a slow socket must not stall growth."""
        if not PARENT.enabled() or self._parent_lock.locked():
            return
        if not PARENT.due(st or {}, self.meta):
            return

        def run() -> None:
            try:
                self.parent_turn(force=True, st=st)
            except Exception as exc:  # a parent that fails is a quiet evening
                self.meta["parent_error"] = f"{type(exc).__name__}: {exc}"[:160]

        threading.Thread(target=run, daemon=True, name=f"parent-{self.id}").start()

    def _web_step_async(self, st: dict | None = None) -> None:
        """Study off the tick path: a slow fetch must never stall development."""
        if self._web_busy or self.web_mode() == "offline":
            return
        # Curiosity comes from the live core status, not from meta: the seed
        # only opens a book when its own mind is leaning forward.
        if float((st or {}).get("curiosity", 0.0) or 0.0) < 0.20:
            return
        self._web_busy = True

        def run() -> None:
            try:
                self.web_study()
            except Exception as exc:  # a failed read is a quiet night, never a crash
                self.meta["web_error"] = f"{type(exc).__name__}: {exc}"[:160]
            finally:
                self._web_busy = False

        threading.Thread(target=run, daemon=True, name=f"web-{self.id}").start()

    # ------------------------------------------------------------- world
    def world_state(self, st: dict | None = None) -> dict:
        st = st or {}
        return {
            "params": int(self.meta.get("params", 0)),
            "x_params": int(self.meta["x_params"]),
            "y_params": int(self.meta["y_params"]),
            "xy_params": int(self.meta["xy_params"]),
            "lex_count": int(self.meta.get("lex_count", 0)),
            "curiosity": float(st.get("curiosity", self.meta.get("curiosity", 0.5)) or 0.0),
            "free_energy": float(st.get("free_energy", self.meta.get("free_energy", 0.2)) or 0.0),
            "focus": list(st.get("focus") or []),
        }

    def world_view(self, st: dict | None = None) -> dict:
        state = self.world_state(st)
        view = self.world.view(state)
        view["visits"] = int(self.meta.get("world_visits", 0))
        view["focused"] = int(self.meta.get("world_focus", 0))
        view["absorbed"] = int(self.meta.get("world_absorb", 0))
        view["home"] = self.meta.get("world_home", "nursery")
        view["context"] = world_prose.room_context(
            view["home"], state["params"], state["x_params"],
            state["y_params"], state["xy_params"],
            self.meta.get("intention_theme"), int(self.meta.get("stage", 0)))
        view["llm"] = world_room.llm_pool().stats()
        view["parent"] = {**PARENT.brief(),
                          "pool": world_room.llm_pool().stats(),
                          "last": self.meta.get("parent_last") or PARENT.last}
        view["streams"] = list(world_prose.STREAMS)
        view["latest"] = self.world.latest_by_stream()
        view["sim"] = self.sim_view(st)
        view["focus_arbitration"] = self.world.last_focus
        return view

    def world_region(self, region: str, limit: int = 24) -> dict:
        """One region's interior: what it holds, and how this seed met it.

        The explorer shows the passages themselves, not a count, and separates
        the ones the seed walked to on purpose from the ones that went past it
        in the background.
        """
        with self.lock:
            self.start()
            st = self.core.call(cmd="status") if self.core else {}  # type: ignore[union-attr]
            if st:
                self.sync_from(st)
            state = self.world_state(st or {})
            view = self.world.region_entries(region, limit, state)
            if view["unlocked"] and view["discovered"] < 3:
                # Opening a region should show the region, not an empty room:
                # the world composes from the shipped corpora, never the net.
                self.world.harvest(view["id"], 6)
                view = self.world.region_entries(region, limit, state)
            recent, focused, absorbed = [], 0, 0
            for c in self.meta.get("choices", []):
                if str(c.get("source") or "") != "world:" + view["id"]:
                    continue
                is_focus = "focus" in str(c.get("reason") or "")
                focused += 1 if is_focus else 0
                absorbed += 0 if is_focus else 1
                recent.append({"topic": c.get("topic", ""), "t": c.get("t", 0.0),
                               "accepted": bool(c.get("accepted")),
                               "reason": c.get("reason", ""),
                               "mode": "focus" if is_focus else "absorb"})
            view["recent"] = list(reversed(recent))[:12]
            view["visited"] = focused
            view["absorbed"] = absorbed
            view["home"] = self.meta.get("world_home", "nursery") == view["id"]
            return view

    def world_online(self, value=None) -> dict:
        if value is not None:
            self.world.set_online(bool(value))
            self.meta["world_online"] = bool(value)
            self.save()
        return self.world_view()

    def world_visit(self, region: str | None = None) -> dict:
        """Walk to one region on purpose and take one passage from it.

        The region must already be open; the passage still passes the same
        filter and the same judgment as anything else the seed meets.
        """
        with self.lock:
            self.start()
            st = self.core.call(cmd="status")  # type: ignore[union-attr]
            self.sync_from(st)
            state = self.world_state(st)
            open_ids = world_room.unlocked_ids(state["params"], state["x_params"],
                                               state["y_params"], state["xy_params"])
            region = region if region in open_ids else (open_ids[-1] if open_ids else None)
            if not region:
                return {"ok": False, "reason": "no region is open yet", "world": self.world_view(st)}
            doc = None
            for _ in range(3):
                doc = self.world.take({**state, "curiosity": 0.9}, self.meta.get("feed_window", []))
                if doc and doc["region"] == region:
                    break
                doc = None
                self.world.harvest(region, 3)
            if doc is None:
                return {"ok": False, "reason": "nothing new in that region yet",
                        "world": self.world_view(st)}
            pathway.remember(self.meta.setdefault("feed_window", []),
                             pathway.fingerprint(doc["text"]))
            verdict = pathway.filter_doc(doc["text"], int(self.meta.get("stage", 0)),
                                         self.refresh_scaffolding(), self.readiness(),
                                         custom=True)
            if verdict["verdict"] in ("blocked", "held"):
                self.log_choice(doc["text"], False, "world:" + region,
                                verdict["hint"] or "held")
                self.save()
                return {"ok": False, "reason": verdict["hint"] or "held",
                        "world": self.world_view(st)}
            r = self._ingest(doc, "world:" + region, bias=0.10)
            self.save()
            return {"ok": True, "passage": {k: doc[k] for k in ("title", "region", "kind", "depth")},
                    "mode": r.get("mode"), "reply": r.get("reply", ""),
                    "world": self.world_view(st)}

    def _salience(self, doc: dict, source: str) -> float:
        """How strongly the seed chose this passage, 0..1.

        A passage the seed picked out of the world carries the foreground score
        that won it; a passage the companion handed over is the strongest
        foreground there is; anything else arrived with no claim on attention.
        """
        if source == "feed" or doc.get("direct"):
            return 1.0
        focus = doc.get("focus") or {}
        try:
            score = float(focus.get("score"))
        except (TypeError, ValueError):
            return 0.5
        return max(0.05, min(1.0, (score - 0.35) / 0.45))

    def _ingest(self, doc: dict, source: str, bias: float = 0.0) -> dict:
        """Read one passage; the engine decides focus vs background."""
        text = doc["text"]
        r = self.core.call(cmd="ingest", text=text, bias=bias,
                           salience=self._salience(doc, source))  # type: ignore[union-attr]
        self.sync_from(r)
        if r.get("mode") == "focus":
            self.meta["world_focus"] = int(self.meta.get("world_focus", 0)) + 1
        else:
            self.meta["world_absorb"] = int(self.meta.get("world_absorb", 0)) + 1
        self.meta["world_visits"] = int(self.meta.get("world_visits", 0)) + 1
        self.meta["world_home"] = doc.get("region", self.meta.get("world_home", "nursery"))
        self.log_choice(text, bool(r.get("accepted", r.get("mode") == "absorb")), source,
                        "conscious focus" if r.get("mode") == "focus" else "background absorption")
        return r

    # -- the physical world ------------------------------------------------
    def vision_wide(self) -> bool:
        """Does this machine run the wide eye?

        The workspace budget is the only input: 512 MB or more grows the
        256x192 retina, a phone-sized budget keeps 128x96. Capacity, never a
        stage and never the graduation slider."""
        try:
            mb = int(self.meta.get("ram_mb", DEFAULT_RAM_MB))
        except (TypeError, ValueError):
            mb = DEFAULT_RAM_MB
        return mb >= world_sim.VISION_WIDE_RAM_MB

    def ram_mb(self) -> int:
        try:
            return int(self.meta.get("ram_mb", DEFAULT_RAM_MB) or DEFAULT_RAM_MB)
        except (TypeError, ValueError):
            return DEFAULT_RAM_MB

    def vision_acuity(self) -> tuple[int, int]:
        """The eye this seed has grown into right now: a read-out of mass,
        capped only by the workspace ceiling. The engine computes the same
        numbers from the same two inputs, so the two cannot disagree."""
        return world_sim.acuity_for(int(self.meta.get("params", 0) or 0), self.ram_mb())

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

    def sim_step(self, st: dict | None = None, force: bool = False) -> dict:
        """One lived moment in the world, off the feeding path.

        The seed is shown what its eyes would receive, hears the room and its
        people, decides what to do with its own agency, and then feels the
        consequences of what it chose. The world never tells it what to do.
        """
        if not self.sim:
            return {}
        if not force and now() - self._last_sim < SIM_EVERY:
            return {}
        self._last_sim = now()
        if not self.core or not self.core.alive() or self.meta.get("paused"):
            return {}
        stage = int(self.meta.get("stage", 0))
        self.sim.stage = stage
        self.sim.set_params(int(self.meta.get("params", 0)), ram_mb=self.ram_mb())
        # The room as the eye needs it: numbers, not a picture. The engine
        # rasterises its own retina at whatever size it has grown into, and
        # writes it out only while a browser is watching.
        scene = self.sim.scene()
        # A household face is a known face. Without this the seed reads the
        # people it lives beside as intruders and grows wary of its own room.
        self.core.call(cmd="scene", source="camera",
                       trust=1 if scene.get("known") else 0,
                       dump=str(self.retina_path()) if self._watching_retina() else "",
                       **scene)
        # The room tone is a steady state, not news: re-hearing the same hum
        # every step would keep the liquid state stirred for no information.
        # The ear samples the room now and then and listens to a person when
        # one is actually speaking.
        self._sim_hear = (getattr(self, "_sim_hear", 0) + 1)
        if self._sim_hear % 5 == 1:
            heard = self.sim.hear()
            r = self.core.call(cmd="audio", pcm=heard["pcm"], rate=world_sim.SAMPLE_RATE,
                               source="general")
            self.sync_from(r)
            voice = heard.get("voice")
            if voice and self._sim_hear % 2 == 1:
                r = self.core.call(cmd="audio", pcm=voice["pcm"],
                                   rate=world_sim.SAMPLE_RATE, source="general")
                self.sync_from(r)
        nobj, nexits = self.sim.available()
        choice = self.core.call(cmd="world_action", objects=nobj, exits=nexits)
        action = str(choice.get("action", "rest"))
        target = choice.get("target", -1)
        try:
            conf = float(choice.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        out = self.sim.apply(action, int(target if target is not None else -1), conf)
        if out.get("felt") and int(out["felt"].get("kind", 0) or 0) > 0:
            felt = dict(out["felt"])
            r = self.core.call(cmd="touch", **felt)
            self.sync_from(r)
            self.sim.last_touch = {k: v for k, v in felt.items() if k != "kind"}
        if out.get("speech"):
            # Overheard speech is background, not a lesson: it goes in below
            # the focus threshold unless the seed itself leans toward it.
            r = self.core.call(cmd="ingest", text=str(out["speech"])[:600],
                               bias=-0.15, salience=0.35)
            self.sync_from(r)
        self._sim_seen = dict(self.sim.view(stage).get("counts", {}))
        return out

    def sim_view(self, st: dict | None = None) -> dict:
        stage = int(self.meta.get("stage", 0))
        self.sim.stage = stage
        self.sim.set_params(int(self.meta.get("params", 0)))
        view = self.sim.view(stage)
        view["seen"] = dict(self._sim_seen)
        return view

    def room_brief(self) -> dict:
        """The room, small enough to sit in a caregiver's snapshot."""
        view = self.sim_view()
        return {"name": view.get("name", ""), "location": view.get("location", ""),
                "things": len(view.get("things") or []),
                "people": len(view.get("residents") or []),
                "deltas": list(view.get("deltas") or [])[-3:],
                "persisted": bool(view.get("persisted"))}

    def world_step(self, st: dict) -> None:
        """Keep the world rolling and let the seed hear one contour, off-tick."""
        state = self.world_state(st)
        self.world.refresh(state)
        heard = self.world.prosody.get("clips", 0) + self.world.prosody.get("sketches", 0)
        if now() - self._last_contour >= CONTOUR_EVERY and heard < 4000:
            self._last_contour = now()
            self.world.listen_async(self._feed_general_audio)
        # The room the seed is standing in, on its own clock.
        try:
            self.sim_step(st)
        except Exception:
            pass

    def _feed_general_audio(self, pcm: bytes, rate: int) -> dict:
        """Hand a clip's PCM to the general audio stream (never the bond).

        The JSONL bridge reads one line at a time, so a long clip is sent as
        one-second frames; a single oversized line would be truncated and the
        protocol would lose its place.
        """
        chunk = 2 * rate
        out = {"prosody_rich": 0.0, "general_frames": 0}
        r: dict = {}
        for i in range(0, len(pcm), chunk):
            piece = pcm[i:i + chunk]
            b64 = base64.b64encode(piece).decode("ascii")
            r = self.core.call(cmd="audio", pcm=b64, rate=rate, source="general")  # type: ignore[union-attr]
            audio = r.get("audio") or {}
            out["prosody_rich"] = float(audio.get("prosody_rich", 0.0) or 0.0)
            out["general_frames"] = int(audio.get("general_frames", 0) or 0)
        self.sync_from(r)
        return out

    def feed(self, kind: str, count: int) -> dict:
        docs = pathway.WOMB_DOCS if kind == "womb" else pathway.PATHWAY_DOCS
        if not docs:
            return {"fed": 0}
        fed = 0
        blocked = 0
        declined = 0
        with self.lock:
            self.start()
            for _ in range(count):
                key = "cursor_" + kind
                idx = int(self.meta.get(key, 0)) % len(docs)
                self.meta[key] = idx + 1
                doc = docs[idx]
                stage = int(self.meta.get("stage", 0))
                scaf = self.refresh_scaffolding()
                verdict = pathway.filter_doc(doc["text"], stage, scaf)
                if verdict["verdict"] == "blocked":
                    blocked += 1
                    self.log_choice(doc["text"], False, kind, verdict["hint"] or "blocked")
                    continue
                r = self.core.call(cmd="nurture", text=doc["text"])  # type: ignore[union-attr]
                fed += 1
                self.sync_from(r)
                reason = verdict["hint"] or (
                    "own judgment" if stage >= 3
                    else "academy readiness" if stage == 2
                    else ("scaffolded" if scaf > 0 else "")
                )
                if not r["accepted"]:
                    declined += 1
                self.log_choice(doc["text"], bool(r["accepted"]), kind, reason)
            self.save()
        return {"fed": fed, "blocked": blocked, "declined": declined}

    def feed_auto(self, count: int) -> dict:
        """Read whatever the seed is drawn to next.

        The passage comes from its own live state - free energy, curiosity and
        the glyphs it is holding in focus (pathway.choose). Nothing here steers
        it toward a topic, and the 250-passage window guarantees it never
        rereads the same experience back to back.
        """
        fed = blocked = declined = held = 0
        with self.lock:
            self.start()
            st = self.core.call(cmd="status")  # type: ignore[union-attr]
            self.sync_from(st)
            window = self.meta.setdefault("feed_window", [])
            state = {
                "params": int(self.meta.get("params", 0)),
                "x_params": int(self.meta["x_params"]),
                "y_params": int(self.meta["y_params"]),
                "xy_params": int(self.meta["xy_params"]),
                "lex_count": int(self.meta.get("lex_count", 0)),
                "curiosity": float(st.get("curiosity", 0.5)),
                "free_energy": float(st.get("free_energy", 0.2)),
                "focus": list(st.get("focus") or []),
                # The questions it is carrying, with where each one lives in
                # the ball, so the pathway can steer by its own geometry.
                "intentions": [
                    it for it in ((st.get("intentions") or {}).get("list") or [])
                    if not it.get("resolved")
                ],
            }
            for i in range(count):
                # The upbringing wave sets how far this passage reaches and the
                # readiness gate caps what the academy will carry today.
                wave = self.upbringing()
                state["stage"] = int(self.meta.get("stage", 0))
                # A fresh seed per passage: a fixed one would replay the same
                # candidate sequence every call and defeat the dedup window.
                guided = pathway.choose(state, window,
                                        rng_seed=(int(self.meta.get("seed_value") or 0)
                                                  ^ (self._tick << 16) ^ (i << 8)
                                                  ^ int(now() * 1e6)),
                                        level_shift=wave["level_shift"],
                                        library=self.library)
                # A pack the companion wrote is read as written, and before
                # anything the world would offer instead.
                if guided.get("custom"):
                    doc = guided
                else:
                    # The living world supplies most of what the seed meets, and
                    # the guided pathway keeps every third passage. Composed room
                    # prose reuses its banks; without the corpus in the mix the
                    # seed meets no word it has not already interned.
                    doc = None
                    if self.meta.get("world", True) and (i % 3) != 2:
                        doc = self.world.take(state, window)
                    doc = doc or guided
                pathway.remember(window, pathway.fingerprint(doc["text"]))
                stage = int(self.meta.get("stage", 0))
                scaf = self.refresh_scaffolding()
                verdict = pathway.filter_doc(doc["text"], stage, scaf, self.readiness(),
                                             custom=bool(doc.get("custom")))
                source = ("world:" + doc["region"]) if doc.get("region") else doc.get("source", "auto")
                if verdict["verdict"] in ("blocked", "held"):
                    if verdict["verdict"] == "blocked":
                        blocked += 1
                    else:
                        held += 1
                    self.log_choice(doc["text"], False, source, verdict["hint"] or "held")
                    continue
                # The engine decides whether this passage deserves a spike or
                # only the background stream; a dialogue inside the seed's depth
                # band leans it toward attention, never forces it.
                bias = 0.0
                if doc.get("dialogue"):
                    bias += 0.06
                carry = world_room.depth_for(state["params"], state["x_params"],
                                             state["y_params"], state["xy_params"])
                if abs(float(doc.get("depth", 0.0)) - carry) < 0.15:
                    bias += 0.04
                # Leave room for the passage about to be read. Free energy
                # only reveals itself after the fact, so a governor that waits
                # for the crossing always overshoots it by one step; stopping a
                # step early keeps the peak under the ceiling instead of just
                # past it.
                if (not self._fe_guard and self.feeding_pace() > 1.0 and fed
                        and state["free_energy"] + FE_GOVERNOR_MARGIN > FE_GOVERNOR_HIGH):
                    self._fe_guard = True
                    self._fe_guard_since = now()
                    BUS.emit(self.id, "governor",
                             {"active": True, "free_energy": round(state["free_energy"], 3),
                              "after": fed, "predicted": True})
                    break
                r = self.core.call(cmd="ingest", text=doc["text"], bias=bias,
                                   salience=self._salience(doc, source))  # type: ignore[union-attr]
                fed += 1
                # One write per batch, not per passage: at 20x a tick reads a
                # few hundred passages, and fsyncing meta each time cost more
                # than the whole engine put together.
                self.sync_from(r, save=False)
                state.update(params=int(r.get("params", state["params"])),
                             lex_count=int(r.get("lex_count", state["lex_count"])),
                             curiosity=float(r.get("curiosity", state["curiosity"])),
                             free_energy=float(r.get("free_energy", state["free_energy"])))
                if i % 10 == 9:
                    state["focus"] = list(self.core.call(cmd="status").get("focus") or [])
                if r.get("mode") == "focus":
                    self.meta["world_focus"] = int(self.meta.get("world_focus", 0)) + 1
                else:
                    self.meta["world_absorb"] = int(self.meta.get("world_absorb", 0)) + 1
                self.meta["world_visits"] = int(self.meta.get("world_visits", 0)) + 1
                if doc.get("region"):
                    self.meta["world_home"] = doc["region"]
                reason = verdict["hint"] or (
                    "own judgment" if stage >= 3
                    else "academy readiness" if stage == 2
                    else ("scaffolded" if scaf > 0 else "")
                )
                if r.get("mode") != "focus":
                    reason = (reason + " / background absorption").strip(" /")
                elif not r.get("accepted", True):
                    declined += 1
                self.log_choice(doc["text"], bool(r.get("accepted", r.get("mode") == "absorb")),
                                source, reason)
                # Entropy governor. The moment free energy crosses its ceiling
                # the rest of the batch waits: a wide tick must never outrun
                # what consolidation can carry. The next tick runs at 1x until
                # a night brings free energy back down.
                if (not self._fe_guard and self.pace() > 1.0 and i + 1 < count
                        and float(r.get("free_energy", 0.0) or 0.0) > FE_GOVERNOR_HIGH):
                    self._fe_guard = True
                    self._fe_guard_since = now()
                    BUS.emit(self.id, "governor",
                             {"active": True, "free_energy": round(float(r["free_energy"]), 3),
                              "after": fed})
                    break
            self.save()
        return {"fed": fed, "blocked": blocked, "declined": declined, "held": held,
                "level": pathway.curriculum_level(state["params"], state["x_params"],
                                                  state["y_params"], state["xy_params"],
                                                  state["lex_count"]),
                "readiness": round(self.readiness(), 3),
                "upbringing": self.upbringing(),
                "source": doc.get("source", "auto") if fed else None}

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
        if not AUTO_GROW or self.meta.get("paused"):
            return
        self.step()

    def step(self) -> None:
        """One developmental tick, whether or not the loop is running."""
        with self.lock:
            if not self.core or not self.core.alive():
                return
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
            self.refresh_scaffolding()
            self._apply_config()
            stage = int(self.meta.get("stage", 0))
            self._tick += 1
            if self._tick % 4 == 0:
                self.sync_proprio()
            # Graduation opens the desk and starts the taper on its own, the
            # moment the seed crosses XY: nothing here waits for a click.
            self.graduation_step(st)
            # The autonomic rhythm reads the debt the engine just measured. A
            # digesting tick reads no corpus, but the room and the open web
            # keep living: only feeding stops, and only until the debt is paid.
            if self.digest_tick(st):
                self.world_step(st)
                if self._tick % 40 == 20:
                    self._web_step_async(st)
                if self._tick % 3 == 0:
                    BUS.emit(self.id, "growth", self.snapshot(st))
                return
            if self.auto_graduated_mode():
                # A companion is not fed; it reads what it is drawn to. The
                # taper walks the synthetic feed down to a quiet trickle.
                docs = max(1, int(round(docs * self.synthetic_taper())))
            elif stage >= 3:
                docs = max(1, docs // 4)
            fed = self.feed_auto(docs)
            self._fed_last = int(fed.get("fed", 0) or 0)
            # Between passages the mind keeps moving on its own. One wave per
            # ten passages read, however wide the batch: at 10x a tick reads a
            # couple of hundred passages, and a single wave would let the
            # reading outrun the thinking and drift toward entropy.
            waves = max(1, int(round(int(fed.get("fed", 0) or 0) / REFLECT_EVERY)))
            for _ in range(waves):
                self.contemplate()
                self._reflections += 1
            if self._fe_guard:
                self.settle()
            # Phonetic self-practice rides along on every tick. It never blocks
            # a feeding tick and never runs while the user is speaking.
            if not self.sensor_view()["mic_active"]:
                self.practice(12000, reps=max(1, int(round(self.pace()))))
            # The visual cortex also practises on its own, and its cycles scale
            # with the clock for the same reason the voice's samples do: at 20x
            # the seed sees twenty times as much, so it must imagine twenty
            # times as many shapes or the eye falls behind the mind.
            if (self._tick % 5 == 0 and (self.meta.get("cortex") or {}).get("awake")
                    and not self.sensor_view()["cam_active"]):
                cycles = max(2, min(64, int(round(2 * self.pace()))))
                self.core.call(cmd="vision_practice", cycles=cycles)  # type: ignore[union-attr]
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
            if self._tick % 96 == 0:
                self._dream_invent()
            # The upper academy studies the open web on its own curiosity, one
            # filtered read at a time, never on the tick path.
            if self._tick % 40 == 20:
                self._web_step_async(st)
            # The caregiver speaks on its own clock, off the tick path, and
            # only while the seed is awake: a sleeping child is not tutored.
            if self._tick % 2 == 0:
                self._parent_step_async(st)
            # The living world keeps rolling in the background and the seed
            # hears one prosody contour now and then: both off the tick path.
            self.world_step(st)
            # A granted ceiling lets a matured mind widen and narrow its own
            # workspace. Without one, the floor is where it stays.
            self.adapt_workspace(st)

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

    def snapshot(self, st: dict | None = None) -> dict:
        if st is None:
            st = self.status()
        stage = int(self.meta.get("stage", 0))
        name, icon, blurb = STAGE_META.get(stage, STAGE_META[0])
        x = max(1, int(self.meta["x_params"]))
        y = max(x + 1, int(self.meta["y_params"]))
        xy = max(y + 1, int(self.meta["xy_params"]))
        params = int(self.meta.get("params", 0))
        progress = max(0.0, min(1.0, (params - 0) / float(xy)))
        _per = st.get("perception") or {}
        ret_w = int(_per.get("retina_w") or 0) or self.vision_acuity()[0]
        ret_h = int(_per.get("retina_h") or 0) or self.vision_acuity()[1]
        return {
            "id": self.id,
            "name": self.meta.get("name", "seed"),
            "stage": stage,
            "stage_name": name,
            "stage_icon": icon,
            "stage_blurb": blurb,
            "params": params,
            "x_params": x,
            "y_params": int(self.meta["y_params"]),
            "xy_params": xy,
            "progress": progress,
            "x_progress": max(0.0, min(1.0, params / float(x))),
            "scaffolding": float(self.meta.get("scaffolding", pathway.SANITY_CEILING)),
            "readiness": round(self.readiness(), 3),
            "upbringing": self.upbringing(),
            "grit_bias": float(self.meta.get("grit_bias", 0.0)),
            "ram_mb": int(self.meta.get("ram_mb", DEFAULT_RAM_MB)),
            "ram_ceiling_mb": self.available_ram_mb(),
            "workspace": st.get("workspace", {}),
            "pace_ceiling": self.pace_ceiling(),
            "pace_recommended": self.pace_recommended(),
            "feeding_pace": round(self.feeding_pace(), 2),
            "reflections": int(self._reflections),
            "settle_waves": int(self._settles),
            "fed_last_tick": int(self._fed_last),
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
            "pathway": pathway.corpus_stats(),
            "web": self.web_view(),
            "world": self.world_view(st),
            "horizon": {
                "cortex": MILESTONE_CORTEX,
                "speech": MILESTONE_SPEECH,
                "web": MILESTONE_WEB,
                "forge": int(self.meta.get("z_params", DEFAULT_Z)),
                "graduation": xy,
            },
            "age": int(st.get("age", 0)),
            "age_name": st.get("age_name", "infant"),
            "phrase_count": int(st.get("phrase_count", 0)),
            "seed_name": st.get("seed_name", ""),
            "syntax": st.get("syntax", {}),
            "amnesia_cycles": int(st.get("amnesia_cycles", 0)),
            "cortex": self._cortex_view(st),
            "cortex_awake": bool(st.get("cortex_awake", 0)),
            # The five systems the engine runs on top of the liquid mind. They
            # are reported exactly as the engine measured them.
            "cognition": {
                "cerebellum": st.get("cerebellum", {}),
                "binding": st.get("binding", {}),
                "working_memory": st.get("working_memory", {}),
                "intentions": st.get("intentions", {}),
                "skills": st.get("skills", {}),
            },
            "proprio": st.get("proprio", {}),
            "senses": st.get("senses", {}),
            # What the ear decided about the last sounds it heard: a coo in the
            # 420-560 Hz register is not adult speech, and the dashboard shows
            # the difference rather than folding one into the other.
            "hearing": {
                "infant": round(float(st.get("infant", 0) or 0), 3),
                "infant_frames": int(st.get("infant_frames", 0) or 0),
                "contour": str(st.get("contour") or "speech"),
                "protests": int(st.get("protests", 0) or 0),
                "protest": bool(st.get("protest", 0)),
            },
            "perception": st.get("perception", {}),
            # The eye, at its true size, and where the browser can fetch the
            # pixels it is made of. `preview_*` is the radar only; the retina
            # itself is never downsampled for the dashboard.
            "acuity": {"grid_w": ret_w, "grid_h": ret_h, "wide": self.vision_wide(),
                       "cells": ret_w * ret_h, "ram_mb": self.ram_mb(),
                       "cap_w": world_sim.acuity_cap(self.ram_mb())},
            "retina": {"w": ret_w, "h": ret_h, "url": f"/api/seeds/{self.id}/retina",
                       "full": True, "preview_w": min(ret_w, world_sim.PREVIEW_MAX_W),
                       "preview_h": min(ret_h, world_sim.PREVIEW_MAX_H)},
            "voice": self.voice_view(),
            "practice": self.meta.get("practice", {}),
            "sensors": self.sensor_view(),
            "social": self.social_view(st.get("senses") or {}),
            "bond": self.bond_view(),
            # The autonomic rhythm, the desk it keeps, and how much of the
            # synthetic feed is still running now that it is a companion.
            "digest": self.debt_view(st),
            "desk": self.desk_view(),
            "desk_ready": self.desk_ready(),
            "device_mode": self.device_mode(),
            "auto_graduated_mode": self.auto_graduated_mode(),
            "synthetic_taper": round(self.synthetic_taper(), 3),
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
            "z_params": int(self.meta.get("z_params", DEFAULT_Z)),
            "pace": self.pace(),
            "curriculum_level": pathway.curriculum_level(
                int(self.meta.get("params", 0)), x, int(self.meta["y_params"]), xy,
                int(self.meta.get("lex_count", 0))),
            "feed_window": len(self.meta.get("feed_window", [])),
            "feed_window_unique": len(set(self.meta.get("feed_window", []))),
            "dedup_window": pathway.DEDUP_WINDOW,
        }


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
                             "pathway": pathway.corpus_stats()})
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
                out.append({
                    "id": seed.id, "name": seed.meta.get("name", "seed"),
                    "stage": stage, "stage_name": name, "stage_icon": icon,
                    "params": int(seed.meta.get("params", 0)),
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
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/world/sim", path)
        if m:
            seed = MANAGER.get(m.group(1))
            if not seed:
                self._json(404, {"error": "no such seed"})
                return
            self._json(200, {"ok": True, "sim": seed.sim_view()})
            return
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/world/regions/([a-z_]+)", path)
        if m:
            seed = MANAGER.get(m.group(1))
            if not seed:
                self._json(404, {"error": "no such seed"})
                return
            self._json(200, seed.world_region(m.group(2), int(query.get("limit", ["24"])[0])))
            return
        if path == "/api/world/parent":
            self._json(200, {"ok": True, **PARENT.view(),
                             "pool": world_room.llm_pool().stats()})
            return
        if path == "/api/world/llm":
            self._json(200, {"ok": True, **world_room.llm_pool().pool()})
            return
        if path == "/api/world/llm/discover":
            self._json(200, world_room.llm_pool().discover())
            return
        if path == "/api/world/llm/test":
            self._json(200, {"ok": True, **world_room.llm_pool().test()})
            return
        m = re.fullmatch(r"/api/world/regions/([a-z_]+)", path)
        if m:
            seeds = MANAGER.all()
            want = (query.get("seed", [""])[0] or "").strip()
            seed = MANAGER.get(want) if want else (seeds[0] if seeds else None)
            if not seed:
                self._json(404, {"error": "no seed yet"})
                return
            self._json(200, seed.world_region(m.group(1), int(query.get("limit", ["24"])[0])))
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
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/(state|lexicon|events|export|creations|retina)(?:/(.+))?", path)
        if not m:
            self._json(404, {"error": "not found"})
            return
        sid, action, arg = m.group(1), m.group(2), m.group(3)
        seed = MANAGER.get(sid)
        if not seed:
            self._json(404, {"error": "no such seed"})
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
        if path.startswith("/api/world/parent"):
            action = path.rsplit("/", 1)[-1]
            if action == "parent":
                action = "prompt"
            result = PARENT.apply(action, body)
            self._json(200 if result.get("ok") else 400, result)
            return
        if path.startswith("/api/world/llm"):
            pool = world_room.llm_pool()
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
            r"rambudget|preset|upbringing|library|contemplate|web|"
            r"bond|invention|invent|organs/forge|organs/run|organs/trust|"
            r"sensors|audio|vision|vision_practice|voice|practice|bond_voice|speech|"
            r"speech_frame|speech_stop|world|world_online|world_sim|"
            r"desk_mode|ram_ceiling|select|parent)",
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
        if action == "parent":
            event = seed.parent_turn(force=True)
            if not event:
                self._json(200, {"ok": False, "reason": "no caregiver is connected",
                                 "parent": PARENT.view()})
                return
            self._json(200, {"ok": True, **event})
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
            r = seed.chat(text[:4000])
            self._json(200, r)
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
        if action == "world":
            self._json(200, seed.world_visit(body.get("region")))
            return
        if action == "world_sim":
            lived = seed.sim_step(force=True)
            view = seed.sim_view()
            BUS.emit(sid, "world", {"sim": view})
            self._json(200, {"ok": True, "lived": lived, "sim": view})
            return
        if action == "world_online":
            view = seed.world_online(body.get("online"))
            BUS.emit(sid, "world", view)
            self._json(200, {"ok": True, "world": view})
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
            repair_thresholds(seed.meta)
            seed._last_config = None
            seed.save()
            seed.refresh_scaffolding()
            seed._apply_config()
            self._json(200, {"ok": True, "x_params": seed.meta["x_params"],
                             "y_params": seed.meta["y_params"],
                             "xy_params": seed.meta["xy_params"],
                             "z_params": seed.meta.get("z_params", DEFAULT_Z),
                             "scaffolding": seed.meta["scaffolding"],
                             "upbringing": seed.upbringing()})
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
        if action == "upbringing":
            view = seed.set_grit_bias(body.get("bias", 0.0))
            self._json(200, {"ok": True, "upbringing": view,
                             "grit_bias": seed.meta["grit_bias"]})
            return
        if action == "library":
            try:
                if body.get("remove"):
                    ok = seed.library.remove(str(body["remove"]))
                    self._json(200 if ok else 404, {"ok": ok,
                                                    "stats": seed.library.stats()})
                    return
                entry = seed.library.add(str(body.get("title", "")),
                                         str(body.get("text", "")),
                                         int(body.get("stage", 0)))
            except (TypeError, ValueError) as exc:
                self._json(400, {"error": str(exc)})
                return
            seed.save()
            self._json(200, {"ok": True, "pack": entry, "stats": seed.library.stats()})
            return
        if action == "nurture":
            kind = str(body.get("source", "womb"))
            count = max(1, min(int(body.get("docs", 1)), 64))
            if kind == "auto":
                self._json(200, seed.feed_auto(count))
            else:
                self._json(200, seed.feed(kind, count))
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
        if action == "web":
            r = seed.web_study(str(body.get("query") or ""))
            self._json(200 if r.get("ok") else 409, r)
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
            seed.refresh_scaffolding()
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
            if seed:
                seed.refresh_scaffolding()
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
