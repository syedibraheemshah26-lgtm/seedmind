"""A small physical world the seed actually lives in.

The Living World already supplies prose; this supplies a place. Rooms have a
temperature, a light level and an acoustic signature. Things have mass,
hardness, roughness, moisture, charge and temperature, and those numbers obey
real laws: heat flows toward the room, water evaporates faster when it is warm,
a plant only grows where there is both water and light, a thing wears where it
is used. Nothing here is drawn. What the seed receives is what a body would
receive: a coarse luminance grid from its eyes, a harmonic contour from its
ears, and four physical quantities from its hands.

The seed decides what to do; this module only says what happened.
"""
from __future__ import annotations

import base64
import json
import math
import random
import struct
import threading
import time
from pathlib import Path

GRID_W = 4
GRID_H = 3
CELLS = GRID_W * GRID_H
# The finest eye a body can grow into. Acuity is continuous and capped only by
# the workspace ceiling, so the widest eye a workstation grows is 1600x1200.
GRID_MAX_W = 1600
GRID_MAX_H = 1200
# The Python preview (the dashboard radar, the legacy frame path) never
# renders wider than this: the engine rasterises the real retina in C.
PREVIEW_MAX_W = 256
PREVIEW_MAX_H = 192
# Kept for callers that still ask "is this a wide machine?"; the ceiling below
# is what actually decides how wide the eye may grow.
VISION_WIDE_RAM_MB = 512
SAMPLE_RATE = 16000

# One day of world time, and where a fresh world starts in it: mid-morning,
# so the first frame is not a dark room.
DAY_LENGTH = 240.0
DAY_ORIGIN = 0.35


# The anchors the dashboard names, and the widths they stand for. Between two
# anchors the width moves in log2 of the mass, so growth reads as doubling
# without ever jumping a whole tier. Kept in lockstep with sm_vision_acuity().
ACUITY_P = (0.0, 1.0e6, 5.0e10, 2.0e12, 2.5e13, 1.0e14, 1.0e15)
ACUITY_W = (4.0, 4.0, 64.0, 256.0, 512.0, 1024.0, 1600.0)


def acuity_cap(ram_mb: int) -> int:
    """The widest retina a workspace of this size may allocate.

    A policy, not a measurement: an eco phone (the 120 MB floor) keeps 320
    wide, a workstation 1600. The engine allocates exactly this much and the
    server names the same eye, so the two cannot disagree.
    """
    mb = int(ram_mb or 0) or 120
    if mb < 256:
        return 320
    if mb < 512:
        return 512
    if mb < 1024:
        return 768
    if mb < 2048:
        return 1024
    if mb < 4096:
        return 1280
    return GRID_MAX_W


def acuity_for(params: int, ram_mb: int = 0) -> tuple[int, int]:
    """The retina this seed's eyes have grown into.

    The same read-out the engine makes (`sm_vision_acuity`): continuous in
    mass, capped only by the workspace ceiling, and exactly 4:3 at every step
    because the width is kept a multiple of four.

        1M -> 4      50B -> 64      2T -> 256     25T -> 512
      100T -> 1024   1P -> 1600

    Graduation is never consulted, so stretching the XY slider cannot leave a
    grown seed with a blurry eye.
    """
    p = float(max(0, int(params or 0)))
    lw = 2.0
    if p >= ACUITY_P[1]:
        i = 1
        while i + 1 < len(ACUITY_P) and p > ACUITY_P[i + 1]:
            i += 1
        if i + 1 >= len(ACUITY_P):
            i = len(ACUITY_P) - 2
        span = math.log10(ACUITY_P[i + 1]) - math.log10(ACUITY_P[i])
        t = (math.log10(p) - math.log10(ACUITY_P[i])) / span if span else 0.0
        t = min(1.0, max(0.0, t))
        lw = math.log2(ACUITY_W[i]) + t * (math.log2(ACUITY_W[i + 1]) - math.log2(ACUITY_W[i]))
    w = int(2.0 ** lw + 0.5)
    w = (w // 4) * 4
    w = max(GRID_W, min(w, acuity_cap(ram_mb), GRID_MAX_W))
    return (w, w // 4 * 3)

# Rooms unlock as the seed grows: a womb has no observatory.
LOCATIONS = {
    "home": {
        "name": "Home",
        "blurb": "a warm room with a lamp, a rug and a low table",
        "stage": 0,
        "hz": 196.0,
        "light": 0.62,
        "temp": 21.0,
        "echo": 0.25,
        "exits": ("garden", "workshop"),
        "sky": 0.35,
    },
    "garden": {
        "name": "Garden",
        "blurb": "soil, a watering can, a young tree and open air",
        "stage": 0,
        "hz": 262.0,
        "light": 0.88,
        "temp": 16.0,
        "echo": 0.10,
        "exits": ("home", "commons"),
        "sky": 1.0,
    },
    "workshop": {
        "name": "Workshop",
        "blurb": "a bench, a vice, timber and the smell of oil",
        "stage": 1,
        "hz": 147.0,
        "light": 0.55,
        "temp": 18.0,
        "echo": 0.35,
        "exits": ("home", "library"),
        "sky": 0.2,
    },
    "library": {
        "name": "Library",
        "blurb": "shelves, a reading lamp and a very quiet floor",
        "stage": 1,
        "hz": 174.0,
        "light": 0.48,
        "temp": 20.0,
        "echo": 0.55,
        "exits": ("workshop", "commons"),
        "sky": 0.15,
    },
    "commons": {
        "name": "Commons",
        "blurb": "a long table, other people, and the sound of work",
        "stage": 2,
        "hz": 220.0,
        "light": 0.70,
        "temp": 22.0,
        "echo": 0.40,
        "exits": ("garden", "library"),
        "sky": 0.6,
    },
    "observatory": {
        "name": "Observatory",
        "blurb": "a cold dome, a lens and the whole sky above it",
        "stage": 2,
        "hz": 98.0,
        "light": 0.22,
        "temp": 8.0,
        "echo": 0.70,
        "exits": ("library",),
        "sky": 1.0,
    },
}

# What a thing is made of. These are the numbers touch actually feels.
KINDS = {
    "lamp": {"mass": 0.8, "hardness": 0.55, "roughness": 0.25, "temp": 34.0, "moisture": 0.0},
    "rug": {"mass": 2.4, "hardness": 0.10, "roughness": 0.85, "temp": 20.0, "moisture": 0.05},
    "table": {"mass": 12.0, "hardness": 0.80, "roughness": 0.45, "temp": 20.0, "moisture": 0.08},
    "cup": {"mass": 0.25, "hardness": 0.65, "roughness": 0.15, "temp": 24.0, "moisture": 0.30},
    "soil": {"mass": 6.0, "hardness": 0.15, "roughness": 0.95, "temp": 15.0, "moisture": 0.55},
    "can": {"mass": 1.6, "hardness": 0.70, "roughness": 0.20, "temp": 16.0, "moisture": 0.90},
    "tree": {"mass": 22.0, "hardness": 0.85, "roughness": 0.80, "temp": 16.0, "moisture": 0.60},
    "bench": {"mass": 30.0, "hardness": 0.90, "roughness": 0.55, "temp": 18.0, "moisture": 0.05},
    "vice": {"mass": 18.0, "hardness": 0.98, "roughness": 0.35, "temp": 18.0, "moisture": 0.0},
    "timber": {"mass": 4.0, "hardness": 0.75, "roughness": 0.70, "temp": 18.0, "moisture": 0.12},
    "book": {"mass": 0.6, "hardness": 0.30, "roughness": 0.60, "temp": 20.0, "moisture": 0.04},
    "lens": {"mass": 3.2, "hardness": 0.92, "roughness": 0.05, "temp": 8.0, "moisture": 0.0},
    "stone": {"mass": 9.0, "hardness": 0.95, "roughness": 0.85, "temp": 12.0, "moisture": 0.10},
}

# Things that live in each room, and where they sit in the 4x3 field of view.
SPAWNS = {
    "home": (("lamp", 0.18, 0.30), ("rug", 0.50, 0.78), ("table", 0.72, 0.62),
             ("cup", 0.66, 0.52)),
    "garden": (("soil", 0.30, 0.80), ("can", 0.16, 0.62), ("tree", 0.72, 0.40),
               ("stone", 0.55, 0.86)),
    "workshop": (("bench", 0.50, 0.55), ("vice", 0.34, 0.44), ("timber", 0.66, 0.48)),
    "library": (("book", 0.40, 0.50), ("book", 0.62, 0.52), ("table", 0.50, 0.70)),
    "commons": (("table", 0.50, 0.60), ("cup", 0.30, 0.50), ("cup", 0.68, 0.52)),
    "observatory": (("lens", 0.50, 0.42), ("stone", 0.22, 0.72)),
}

# Residents. Each has a voice of its own and a trade of its own; what they say
# is composed from what they are actually doing to the thing in front of them.
RESIDENTS = {
    "home": (("Ada", "keeper", 246.0, 0.9),),
    "garden": (("Bram", "gardener", 174.0, 0.7),),
    "workshop": (("Chen", "joiner", 138.0, 1.1),),
    "library": (("Dara", "reader", 208.0, 0.6),),
    "commons": (("Eli", "steward", 196.0, 1.0), ("Faye", "trader", 262.0, 1.2)),
    "observatory": (("Gus", "watcher", 110.0, 0.5),),
}

ACTIONS = ("rest", "move", "inspect", "touch", "use", "converse",
           "combine", "split", "observe")

# The world is written down, not re-imagined at every boot. A version names the
# layout of that file so an older world.bin is simply ignored, never misread.
WORLD_MAGIC = b"SMWD"
WORLD_VERSION = 1
KIND_ORDER = tuple(KINDS)
LOC_ORDER = tuple(LOCATIONS)


def _face_id(name: str) -> int:
    """A stable id for a face, so the seed can recognise it again tomorrow."""
    h = 2166136261
    for ch in name:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h or 1


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


class Thing:
    """One physical object. Every field below is a measurement, not a label."""

    def __init__(self, kind: str, x: float, y: float, rng: random.Random):
        spec = KINDS.get(kind, KINDS["stone"])
        self.kind = kind
        self.x = x
        self.y = y
        self.mass = float(spec["mass"]) * rng.uniform(0.9, 1.1)
        self.hardness = float(spec["hardness"])
        self.roughness = float(spec["roughness"])
        self.temp = float(spec["temp"])
        self.moisture = float(spec["moisture"])
        self.charge = 0.0
        self.wear = 0.0
        self.growth = 0.0
        self.built = 0.0
        self.uses = 0

    @property
    def label(self) -> str:
        return self.kind

    def thermal(self, ambient: float, dt: float) -> None:
        """Newton cooling. A heavy thing changes temperature slowly."""
        tau = 40.0 + 12.0 * self.mass
        self.temp += (ambient - self.temp) * (1.0 - math.exp(-dt / tau))

    def evaporate(self, dt: float) -> None:
        """Warm air takes water away; a wet thing dries faster when it is warm."""
        warm = _clamp((self.temp - 5.0) / 35.0)
        self.moisture = max(0.0, self.moisture - dt * (0.004 + 0.02 * warm))

    def photosynthesise(self, light: float, dt: float) -> None:
        if self.kind not in ("tree", "soil"):
            return
        water = _clamp(self.moisture)
        self.growth = _clamp(self.growth + dt * 0.010 * water * light)

    def warm_by(self, degrees: float) -> None:
        self.temp += degrees / (1.0 + 0.12 * self.mass)

    def wet_by(self, amount: float) -> None:
        self.moisture = _clamp(self.moisture + amount / (1.0 + 0.05 * self.mass))

    def wear_by(self, amount: float) -> None:
        self.wear = _clamp(self.wear + amount / (1.0 + 0.05 * self.hardness * 10.0))

    def luminance(self, light: float) -> float:
        albedo = 0.30 + 0.55 * (1.0 - self.hardness)
        if self.kind == "lamp":
            return _clamp(0.55 + 0.45 * light)
        if self.kind == "tree":
            return _clamp(0.18 + 0.45 * self.growth + 0.15 * light)
        return _clamp(albedo * (0.35 + 0.65 * light))

    def record(self) -> tuple:
        """The fixed-width row this thing occupies in world.bin."""
        return (KIND_ORDER.index(self.kind), self.x, self.y, self.mass,
                self.hardness, self.roughness, self.temp, self.moisture,
                self.charge, self.wear, self.growth, self.built, self.uses)

    @classmethod
    def from_record(cls, row: tuple) -> "Thing":
        kind = KIND_ORDER[int(row[0]) % len(KIND_ORDER)]
        t = cls.__new__(cls)
        t.kind = kind
        (t.x, t.y, t.mass, t.hardness, t.roughness, t.temp, t.moisture,
         t.charge, t.wear, t.growth, t.built, t.uses) = row[1:]
        return t

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "mass": round(self.mass, 2),
            "hardness": round(self.hardness, 2),
            "roughness": round(self.roughness, 2),
            "temp": round(self.temp, 1),
            "moisture": round(self.moisture, 3),
            "wear": round(self.wear, 3),
            "growth": round(self.growth, 3),
            "built": round(self.built, 3),
            "uses": self.uses,
        }


class Resident:
    def __init__(self, name: str, role: str, hz: float, cadence: float):
        self.name = name
        self.role = role
        # Everyone who lives in these rooms is known to the seed by sight: a
        # face it grew up beside is not an unrecognised face.
        self.known = True
        self.hz = hz
        self.cadence = cadence
        self.busy = 0.4
        self.last_line = ""

    def speak(self, thing: Thing | None, rng: random.Random) -> str:
        """A line composed from the physical state of the thing in hand.

        The resident reports what they can see and feel - the temperature of
        the metal, how wet the soil still is, how far the work has got - so
        the same person says different things as the world changes.
        """
        if thing is None:
            lines = (
                f"{self.name}: the room is quiet enough to hear the walls.",
                f"{self.name}: I am between jobs, and glad of it.",
                f"{self.name}: nothing here needs me for a moment.",
            )
            return rng.choice(lines)
        temp = thing.temp
        warm = "cold" if temp < 12 else "cool" if temp < 19 else "warm" if temp < 28 else "hot"
        wet = thing.moisture
        if wet > 0.65:
            water = "still soaked"
        elif wet > 0.3:
            water = "damp through"
        elif wet > 0.08:
            water = "nearly dry"
        else:
            water = "bone dry"
        if thing.kind in ("tree", "soil"):
            progress = f"the {thing.kind} has come on to {int(round(thing.growth * 100))} parts in a hundred"
        elif thing.built > 0.02:
            progress = f"the {thing.kind} is {int(round(thing.built * 100))} parts made"
        elif thing.wear > 0.02:
            progress = f"the {thing.kind} is wearing where it is used"
        else:
            progress = f"the {thing.kind} is {warm} and {water}"
        openers = (
            f"{self.name}: {progress}.",
            f"{self.name}: feel that - the {thing.kind} is {warm}.",
            f"{self.name}: {water}, and {warm} to the hand.",
            f"{self.name}: I would {rng.choice(('rest', 'work', 'wait'))} before I move the {thing.kind}.",
        )
        return rng.choice(openers)


def pooled_frame(frame: dict, pw: int = 16, ph: int = 12) -> dict:
    """A frame small enough for the dashboard, keeping the true eye's shape.

    The engine reads every cell; the browser only needs to show them. A grown
    eye is pooled to 16x12 for transport, with `grid_w`/`grid_h` still naming
    the eye that produced it, so a 256x192 seed costs a poll what a 16x12 one
    does.
    """
    gw, gh = int(frame.get("grid_w") or 0), int(frame.get("grid_h") or 0)
    cell, edge = frame.get("cell") or [], frame.get("edge") or []
    if gw <= 0 or gh <= 0 or gw * gh <= pw * ph or len(cell) < gw * gh:
        return frame

    def pool(src, top: bool) -> list[float]:
        out = []
        for py in range(ph):
            y0, y1 = py * gh // ph, max(py * gh // ph + 1, (py + 1) * gh // ph)
            for px in range(pw):
                x0, x1 = px * gw // pw, max(px * gw // pw + 1, (px + 1) * gw // pw)
                acc = n = 0
                hi = 0.0
                for y in range(y0, min(y1, gh)):
                    row = y * gw
                    for x in range(x0, min(x1, gw)):
                        v = src[row + x]
                        acc += v
                        n += 1
                        if v > hi:
                            hi = v
                mean = acc / n if n else 0.0
                out.append(round(0.5 * mean + 0.5 * hi if top else mean, 4))
        return out

    out = dict(frame)
    out["pool_w"], out["pool_h"] = pw, ph
    out["cell"], out["edge"] = pool(cell, False), pool(edge, True)
    return out


class World:
    """One seed's place. Physics runs on its own clock; perception is read."""

    def __init__(self, seed: str = "seed", rng_seed: int | None = None, clock: bool = True,
                 path=None):
        self.seed = seed
        self.rng = random.Random(rng_seed if rng_seed is not None else hash(seed) & 0xFFFF)
        self.lock = threading.RLock()
        self.now = 0.0
        self.location = "home"
        self.things: dict[str, list[Thing]] = {}
        self.residents: dict[str, list[Resident]] = {}
        for loc, spawns in SPAWNS.items():
            self.things[loc] = [Thing(k, x, y, self.rng) for (k, x, y) in spawns]
        for loc, people in RESIDENTS.items():
            self.residents[loc] = [Resident(*p) for p in people]
        self.stage = 0
        self.grid_w, self.grid_h = GRID_W, GRID_H
        self.wide = False
        self.last_grid: list[float] | None = None
        self.motion = 0.0
        self.activity = 0.25
        self.log: list[dict] = []
        self.actions = 0
        self.moves = 0
        self.touches = 0
        self.spoken = 0
        self.last_action = {"action": "rest", "target": None, "confidence": 0.0,
                            "at": 0.0, "felt": {}, "note": ""}
        self.last_vision: dict = {}
        self.last_touch: dict = {}
        self.last_voice: dict = {}
        # What the seed's own actions have changed for good. The world file
        # carries the last few so a caregiver reading a snapshot after a
        # restart still sees what the body did, not a blank slate.
        self.deltas: list[dict] = []
        self.path = None
        self._last_save = 0.0
        if path:
            self.path = Path(path)
            # A world that has never been written is written now, so the room
            # the seed wakes in is the room it wakes in tomorrow.
            if not self.load():
                self.save()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._clock = clock
        if clock:
            self.start()

    # -- clock ------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"world-{self.seed}",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self) -> None:
        last = time.time()
        while not self._stop.is_set():
            time.sleep(0.5)
            step = time.time() - last
            last = time.time()
            self.advance(min(step, 2.0))

    # -- what the world remembers -----------------------------------------
    # A row is one thing: kind index, then twelve measured numbers.
    _ROW = struct.Struct("<B11fI")
    _HEAD = struct.Struct("<4sHHdIB")
    _TAIL = b"\nSMWDJ"

    def save(self) -> bool:
        """Write the world down. Called after every action, never on a timer.

        The file is small (a few kilobytes) and replaced atomically, so a
        reader never sees half a world."""
        if not self.path:
            return False
        with self.lock:
            try:
                rows = []
                rooms = []
                for loc in LOC_ORDER:
                    things = self.things.get(loc, [])
                    rooms.append((LOC_ORDER.index(loc), len(things)))
                    rows.extend(t.record() for t in things)
                head = self._HEAD.pack(WORLD_MAGIC, WORLD_VERSION, len(rooms),
                                       float(self.now),
                                       LOC_ORDER.index(self.location)
                                       if self.location in LOC_ORDER else 0,
                                       len(rows))
                blob = head + b"".join(self._ROW.pack(*r) for r in rows)
                blob += b"".join(struct.pack("<BH", r[0], r[1]) for r in rooms)
                blob += self._TAIL + json.dumps({
                    "seed": self.seed,
                    "stage": int(self.stage),
                    "counts": {"actions": self.actions, "moves": self.moves,
                               "touches": self.touches, "spoken": self.spoken},
                    "deltas": self.deltas[-8:],
                }).encode("utf-8")
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_name(self.path.name + ".tmp")
                tmp.write_bytes(blob)
                tmp.replace(self.path)
                self._last_save = time.time()
                return True
            except (OSError, struct.error):
                return False

    def load(self) -> bool:
        """Read the world back. A file this build cannot read is not fatal:
        the seed simply wakes into a freshly made room."""
        if not self.path or not self.path.is_file():
            return False
        try:
            blob = self.path.read_bytes()
        except OSError:
            return False
        cut = blob.find(self._TAIL)
        body, tail = (blob[:cut], blob[cut + len(self._TAIL):]) if cut >= 0 else (blob, b"")
        try:
            magic, version, n_rooms, now, here, n_rows = self._HEAD.unpack_from(body, 0)
            if magic != WORLD_MAGIC or version != WORLD_VERSION:
                return False
            off = self._HEAD.size
            rows = []
            for _ in range(n_rows):
                rows.append(self._ROW.unpack_from(body, off))
                off += self._ROW.size
            rooms = []
            for _ in range(n_rooms):
                rooms.append(struct.unpack_from("<BH", body, off))
                off += 3
        except (struct.error, ValueError):
            return False
        with self.lock:
            fresh = {}
            for loc, count in rooms:
                if loc >= len(LOC_ORDER):
                    continue
                fresh[LOC_ORDER[loc]] = [Thing.from_record(r) for r in rows[:count]]
                rows = rows[count:]
            for loc in LOC_ORDER:
                fresh.setdefault(loc, [])
            self.things = fresh
            self.now = float(now)
            if 0 <= here < len(LOC_ORDER):
                self.location = LOC_ORDER[here]
            self.last_grid = None
            self.last_vision = {}
            try:
                extra = json.loads(tail.decode("utf-8")) if tail else {}
            except (ValueError, UnicodeDecodeError):
                extra = {}
            self.stage = int(extra.get("stage", self.stage) or 0)
            counts = extra.get("counts") or {}
            self.actions = int(counts.get("actions", 0) or 0)
            self.moves = int(counts.get("moves", 0) or 0)
            self.touches = int(counts.get("touches", 0) or 0)
            self.spoken = int(counts.get("spoken", 0) or 0)
            self.deltas = [d for d in (extra.get("deltas") or []) if isinstance(d, dict)][-8:]
        return True

    def _delta(self, kind: str, field: str, before: float, after: float) -> None:
        """One permanent change, in the units it happened in."""
        if abs(after - before) < 1e-4:
            return
        self.deltas.append({"kind": kind, "field": field,
                            "from": round(before, 3), "to": round(after, 3),
                            "at": round(self.now, 1)})
        del self.deltas[:-8]

    # -- physics ----------------------------------------------------------
    def scene(self) -> dict:
        """The room as the eye needs it: numbers, not a picture.

        The engine rasterises this itself (hard edges, horizon, shadows, a
        light cone), so a 1600x1200 look costs a few milliseconds of C. The
        parallel arrays are what the JSON bridge carries; nothing image-like
        ever crosses it.
        """
        with self.lock:
            room = LOCATIONS[self.location]
            light = self.room_light()
            things = self.things[self.location]
            people: list[float] = []
            names: list[str] = []
            for i, p in enumerate(self.residents[self.location][:4]):
                people += [round(0.24 + 0.20 * i, 3), 0.60, 0.85]
                names.append(p.name)
            return {
                "light": round(light, 3),
                "sky": round(float(room.get("sky", 0.3)), 3),
                "kinds": ",".join(t.kind for t in things),
                "xs": [round(t.x, 3) for t in things],
                "ys": [round(t.y, 3) for t in things],
                "sizes": [round(0.28 + 0.30 * (1.0 - t.hardness), 3) for t in things],
                "lums": [round(t.luminance(light), 3) for t in things],
                "wet": [round(t.moisture, 3) for t in things],
                "wear": [round(t.wear, 3) for t in things],
                "grow": [round(t.growth, 3) for t in things],
                "built": [round(t.built, 3) for t in things],
                "people": people,
                "presence": 1.0 if names else 0.35,
                "face": _face_id(names[0]) if names else 0,
                "known": bool(names),
                "motion": round(self.motion, 4),
                "activity": round(self.activity, 3),
            }

    def set_acuity(self, w: int, h: int) -> None:
        """The eye the seed has grown into. A different eye is not a moved scene."""
        with self.lock:
            w = max(GRID_W, min(GRID_MAX_W, int(w)))
            h = max(GRID_H, min(GRID_MAX_H, int(h)))
            if (w, h) == (self.grid_w, self.grid_h):
                return
            self.grid_w, self.grid_h = w, h
            self.last_grid = None
            self.last_vision = {}

    def set_params(self, params: int, ram_mb: int | None = None,
                   wide: bool | None = None) -> None:
        """Let mass and the workspace decide the acuity, exactly as the engine
        does. A capacity read-out, never a stage, and it never touches a
        slider."""
        if ram_mb is not None:
            self.ram_mb = int(ram_mb or 0)
        elif not hasattr(self, "ram_mb"):
            self.ram_mb = 0
        if wide is not None:
            self.wide = bool(wide)
        self.set_acuity(*acuity_for(int(params or 0), getattr(self, "ram_mb", 0)))

    def climate(self) -> dict:
        """The day's rhythm and the weather over it, from the clock alone.

        Deterministic on purpose: two slow waves, no dice, so a room is lit the
        same way on every replay of the same hour.
        """
        day = ((self.now + DAY_ORIGIN * DAY_LENGTH) % DAY_LENGTH) / DAY_LENGTH
        sun = math.sin(2.0 * math.pi * (day - 0.25))       # -1 at midnight, +1 at noon
        daylight = _clamp(0.10 + 0.90 * (sun + 1.0) / 2.0)
        # Two slow waves that never reach either extreme: weather, not a
        # switch. The span is what keeps the sky gentle.
        cloud = _clamp(0.45 + 0.22 * math.sin(self.now / 97.0)
                       + 0.14 * math.sin(self.now / 31.0 + 1.7))
        rain = _clamp((cloud - 0.62) * 2.6)
        label = ("night" if daylight < 0.25 else "dawn" if daylight < 0.50
                 else "day" if daylight < 0.80 else "bright")
        return {"day": round(day, 4), "daylight": round(daylight, 3),
                "cloud": round(cloud, 3), "rain": round(rain, 3), "label": label}

    def room_light(self, loc: str | None = None) -> float:
        """A room's light now: its own lamp, plus the sky it can see."""
        room = LOCATIONS[loc or self.location]
        cl = self.climate()
        sky = float(room.get("sky", 0.3))
        return _clamp(room["light"] * ((1.0 - sky) + sky * cl["daylight"])
                      * (1.0 - 0.30 * cl["cloud"]))

    def room_temp(self, loc: str | None = None) -> float:
        """A room's air now: the day warms it, cloud cools it."""
        room = LOCATIONS[loc or self.location]
        cl = self.climate()
        return room["temp"] + 2.5 * (cl["daylight"] - 0.5) - 1.2 * cl["cloud"]

    def advance(self, dt: float) -> None:
        """One step of the world's own time. Laws, not events."""
        with self.lock:
            self.now += dt
            rain = self.climate()["rain"]
            for loc, things in self.things.items():
                room = LOCATIONS[loc]
                temp = self.room_temp(loc)
                light = self.room_light(loc)
                for t in things:
                    t.thermal(temp, dt)
                    t.evaporate(dt)
                    t.photosynthesise(light, dt)
                    if rain > 0.0 and room.get("sky", 0.0) > 0.5:
                        # Gentle weather waters what is open to it, never a flood.
                        t.moisture = _clamp(t.moisture + 0.02 * rain * dt)
                    t.charge *= math.exp(-dt / 30.0)
            for people in self.residents.values():
                for p in people:
                    p.busy = _clamp(p.busy + (self.rng.random() - 0.5) * 0.15)
            self.activity = _clamp(0.85 * self.activity + 0.15 *
                                   (0.15 + 0.6 * len(self.residents[self.location])))

    def exits(self) -> list[str]:
        """Only the ways out that this seed's development has opened."""
        with self.lock:
            room = LOCATIONS[self.location]
            return [e for e in room["exits"] if int(LOCATIONS[e]["stage"]) <= int(self.stage)]

    def available(self) -> tuple[int, int]:
        with self.lock:
            return len(self.things[self.location]), len(self.exits())

    def unlocked(self, stage: int) -> list[str]:
        return [k for k, v in LOCATIONS.items() if int(v["stage"]) <= int(stage)]

    def _move(self, index: int) -> str:
        exits = self.exits()
        if not exits:
            return self.location
        dest = exits[max(0, min(len(exits) - 1, index))]
        self.location = dest
        self.moves += 1
        return dest

    def apply(self, action: str, target: int | None, confidence: float = 0.0) -> dict:
        """Carry out the seed's choice and return what its body felt.

        The physics decides the consequences; the seed only chose the action.
        """
        with self.lock:
            out: dict = {"action": action, "target": target, "felt": {},
                         "speech": "", "moved_to": "", "note": ""}
            things = self.things[self.location]
            self.actions += 1
            if action == "move":
                dest = self._move(int(target or 0))
                out["moved_to"] = dest
                out["note"] = f"moved to the {LOCATIONS[dest]['name']}"
            elif action in ("touch", "inspect", "use") and things:
                idx = int(target or 0) % len(things)
                t = things[idx]
                t.uses += 1
                if action == "use":
                    self._use(t, out)
                elif action == "touch":
                    t.wear_by(0.02)
                load = t.mass / (t.mass + 4.0)
                out["felt"] = {
                    "object": idx,
                    "name": t.kind,
                    "resistance": round(t.hardness, 3),
                    "roughness": round(t.roughness, 3),
                    "warmth": round(_clamp((t.temp - 5.0) / 40.0), 3),
                    "load": round(load, 3),
                    "kind": {"touch": 1, "inspect": 1, "use": 3}.get(action, 1),
                }
                # Handling, looking over and using all put a hand on a thing.
                self.touches += 1
                out["note"] = f"{action} {t.kind}"
            elif action == "combine" and len(things) >= 2:
                idx = int(target or 0) % len(things)
                out["note"] = self._combine(idx)
                self.touches += 1
            elif action == "split" and things:
                idx = int(target or 0) % len(things)
                out["note"] = self._split(idx)
                self.touches += 1
            elif action == "observe" and things:
                idx = int(target or 0) % len(things)
                t = things[idx]
                t.uses += 1
                light = self.room_light()
                out["felt"] = {
                    "object": idx, "name": t.kind,
                    "resistance": round(t.hardness, 3),
                    "roughness": round(t.roughness, 3),
                    "warmth": round(_clamp((t.temp - 5.0) / 40.0), 3),
                    "load": round(t.mass / (t.mass + 4.0), 3),
                    "kind": 0,   # watched, not handled: no hand on it
                    "luminance": round(t.luminance(light), 3),
                    "edge": round(_clamp(1.0 - t.hardness), 3),
                }
                out["note"] = f"watched the {t.kind}"
            elif action == "converse":
                people = self.residents[self.location]
                if people:
                    p = people[int(target or 0) % len(people)]
                    thing = things[int(target or 0) % len(things)] if things else None
                    line = p.speak(thing, self.rng)
                    p.last_line = line
                    self.spoken += 1
                    out["speech"] = line
                    out["note"] = f"spoke with {p.name}"
                else:
                    out["note"] = "listened to the room"
            else:
                out["note"] = "rested"
            self.last_action = {
                "action": action,
                "target": target,
                "confidence": round(float(confidence), 3),
                "at": round(self.now, 2),
                "felt": out["felt"],
                "note": out["note"],
            }
            self.log.append(dict(self.last_action))
            if len(self.log) > 40:
                del self.log[:-40]
            # Every action the seed takes is written down; the clock alone is
            # not. The file is a kilobyte, so a body that acts once every few
            # seconds costs the disk nothing.
            self.save()
            return out

    def _combine(self, idx: int) -> str:
        """Join two things into one. The mass adds, the harder surface wins.

        Nothing here is scripted by kind: what comes out is decided by the
        numbers the two things already had.
        """
        things = self.things[self.location]
        a = things[idx]
        b = min((o for o in things if o is not a),
                key=lambda o: (o.x - a.x) ** 2 + (o.y - a.y) ** 2)
        mass = a.mass + b.mass
        hardness = max(a.hardness, b.hardness)
        merged = Thing.__new__(Thing)
        merged.kind = a.kind if a.hardness >= b.hardness else b.kind
        merged.x = (a.x * a.mass + b.x * b.mass) / max(mass, 1e-6)
        merged.y = (a.y * a.mass + b.y * b.mass) / max(mass, 1e-6)
        merged.mass = mass
        merged.hardness = hardness
        merged.roughness = _clamp((a.roughness + b.roughness) * 0.5 + 0.08)
        merged.temp = (a.temp * a.mass + b.temp * b.mass) / max(mass, 1e-6)
        merged.moisture = (a.moisture * a.mass + b.moisture * b.mass) / max(mass, 1e-6)
        merged.charge = a.charge + b.charge
        merged.wear = max(a.wear, b.wear)
        merged.growth = 0.0
        merged.built = _clamp(a.built + b.built)
        merged.uses = a.uses + b.uses
        things.remove(b)
        things[idx if idx < len(things) else 0] = merged
        self._delta(merged.kind, "mass", max(a.mass, b.mass), mass)
        return f"joined the {a.kind} and the {b.kind}"

    def _split(self, idx: int) -> str:
        """Divide one thing in two. Each half keeps half the mass and is a
        little rougher where it was cut."""
        things = self.things[self.location]
        a = things[idx]
        half = Thing.__new__(Thing)
        half.kind = a.kind
        half.x = _clamp(a.x + 0.06)
        half.y = _clamp(a.y + 0.05)
        half.mass = a.mass * 0.5
        half.hardness = a.hardness
        half.roughness = _clamp(a.roughness + 0.12)
        half.temp = a.temp
        half.moisture = a.moisture
        half.charge = a.charge * 0.5
        half.wear = a.wear
        half.growth = 0.0
        half.built = a.built
        half.uses = 0
        before = a.mass
        a.mass *= 0.5
        a.roughness = _clamp(a.roughness + 0.12)
        things.append(half)
        self._delta(a.kind, "mass", before, a.mass)
        return f"divided the {a.kind} in two"

    def _use(self, t: Thing, out: dict) -> None:
        """Use a thing on the thing that makes physical sense of it."""
        things = self.things[self.location]
        before = {"temp": t.temp, "moisture": t.moisture, "wear": t.wear,
                  "built": t.built}
        if t.kind == "can":
            wet = [o for o in things if o.kind in ("soil", "tree")]
            for o in wet:
                o.wet_by(0.45)
                t.moisture = max(0.0, t.moisture - 0.25)
            out["note"] = "poured water on the soil" if wet else "poured water on the ground"
        elif t.kind == "lamp":
            for o in things:
                if o is not t:
                    o.warm_by(1.5)
            t.temp = min(60.0, t.temp + 1.0)
            out["note"] = "held the lamp close"
        elif t.kind == "timber":
            t.built = _clamp(t.built + 0.12)
            t.wear_by(0.05)
            out["note"] = "worked the timber"
        elif t.kind == "vice":
            hard = [o for o in things if o is not t and o.hardness > 0.7]
            for o in hard:
                o.wear_by(0.02)
            out["note"] = "clamped the work in the vice"
        elif t.kind == "book":
            out["note"] = "opened the book"
        elif t.kind == "lens":
            out["note"] = "turned the lens to the sky"
        else:
            t.wear_by(0.04)
            out["note"] = f"used the {t.kind}"
        for field in ("temp", "moisture", "wear", "built"):
            self._delta(t.kind, field, before[field], getattr(t, field))

    # -- perception -------------------------------------------------------
    def light_field(self, w: int | None = None, h: int | None = None) -> dict:
        """A cheap preview of the room, for the radar and the legacy frame path.

        The real retina is rasterised by the engine (`cmd:"scene"`), which is
        the only thing fast enough for 1600x1200. Python never renders wider
        than PREVIEW_MAX_W here: a poll must stay a millisecond, not a second.
        """
        with self.lock:
            gw = int(w or min(self.grid_w, 64))
            gh = int(h or min(self.grid_h, 48))
            cells = gw * gh
            light = self.room_light()
            cl = self.climate()
            # A dark room is not a black frame: the eye still sees the faint
            # shape of what is there, which is how the room reads at night.
            cell = [0.05 + 0.04 * light] * cells
            edge = [0.0] * cells
            # The room is measured in room units, not cells, so the same thing
            # lands in the same place on a finer eye. Each thing only touches
            # the cells inside its reach, which keeps a 256x192 eye cheap.
            ux = GRID_W / float(gw)
            uy = GRID_H / float(gh)
            for t in self.things[self.location]:
                lum = t.luminance(light)
                size = _clamp(0.28 + 0.30 * (1.0 - t.hardness))
                reach = 1.4 + size
                gx = _clamp(t.x, 0.0, 0.999) * (gw - 1)
                gy = _clamp(t.y, 0.0, 0.999) * (gh - 1)
                x0 = max(0, int(gx - reach / ux))
                x1 = min(gw - 1, int(gx + reach / ux) + 1)
                y0 = max(0, int(gy - reach / uy))
                y1 = min(gh - 1, int(gy + reach / uy) + 1)
                dx2 = [((gxi - gx) * ux) ** 2 for gxi in range(x0, x1 + 1)]
                for gyi in range(y0, y1 + 1):
                    dy2 = ((gyi - gy) * uy) ** 2
                    base = gyi * gw
                    for k, gxi in enumerate(range(x0, x1 + 1)):
                        d = math.sqrt(dx2[k] + dy2)
                        w = 1.0 - d / reach
                        if w > 0.0:
                            i = base + gxi
                            cell[i] = _clamp(cell[i] + lum * w * 0.75)
            for gyi in range(gh):
                base = gyi * gw
                row = cell[base:base + gw]
                down = cell[base + gw:base + 2 * gw] if gyi + 1 < gh else row
                for gxi in range(gw):
                    v = row[gxi]
                    right = row[gxi + 1] if gxi + 1 < gw else v
                    edge[base + gxi] = _clamp(abs(v - right) + abs(v - down[gxi]))
            present = self.residents[self.location]
            known = next((p for p in present if p.known), None)
            return {
                "motion": round(self.motion, 4),
                "presence": 1.0 if present else 0.35,
                "known": known.name if known else "",
                "face": _face_id(known.name) if known else 0,
                "salience": round(_clamp(0.55 * (sum(edge) / cells)
                                         + 0.45 * self.motion + 0.1), 4),
                "cell": [round(c, 4) for c in cell],
                "edge": [round(e, 4) for e in edge],
                "light": round(light, 3),
                "grid_w": gw,
                "grid_h": gh,
                "climate": cl,
            }

    def vision(self) -> dict:
        """One look at the preview grid: the light field, plus what moved.

        The engine's own retina is drawn from `scene()`; this path remains for
        clients that still send a coarse frame, and for the tests that read the
        room without an engine."""
        with self.lock:
            frame = self.light_field(min(self.grid_w, PREVIEW_MAX_W),
                                     min(self.grid_h, PREVIEW_MAX_H))
            cells = len(frame["cell"])
            if self.last_grid is None or len(self.last_grid) != cells:
                # The first frame, or a different eye: nothing was there to move.
                diff = 0.0
            else:
                diff = sum(abs(frame["cell"][i] - self.last_grid[i])
                           for i in range(cells)) / cells
            self.motion = _clamp(0.6 * self.motion + 0.4 * (diff * 6.0 + 0.05 * self.activity))
            self.last_grid = frame["cell"]
            frame["motion"] = round(self.motion, 4)
            frame["salience"] = round(_clamp(0.55 * (sum(frame["edge"]) / cells)
                                            + 0.45 * self.motion + 0.1), 4)
            self.last_vision = frame
            return frame

    def ambience_pcm(self, seconds: float = 0.18) -> bytes:
        """The room's own sound: a harmonic stack on the room's frequency."""
        with self.lock:
            room = LOCATIONS[self.location]
            base = room["hz"] * (0.98 + 0.04 * self.activity)
            echo = room["echo"]
            n = int(SAMPLE_RATE * seconds)
            out = bytearray(n * 2)
            for i in range(n):
                t = i / SAMPLE_RATE
                s = (0.55 * math.sin(2 * math.pi * base * t)
                     + 0.22 * math.sin(2 * math.pi * base * 2.0 * t)
                     + 0.10 * math.sin(2 * math.pi * base * 3.0 * t)
                     + 0.06 * echo * math.sin(2 * math.pi * base * 0.5 * t))
                env = min(1.0, t * 30.0) * math.exp(-t * 3.5)
                v = int(max(-1.0, min(1.0, s * env * (0.25 + 0.5 * self.activity))) * 26000)
                struct.pack_into("<h", out, i * 2, v)
            return bytes(out)

    def voice_pcm(self, hz: float, cadence: float, seconds: float = 0.22) -> bytes:
        """A resident's voice as a pitch contour, not as a recording."""
        n = int(SAMPLE_RATE * seconds)
        out = bytearray(n * 2)
        phase = 0.0
        for i in range(n):
            t = i / SAMPLE_RATE
            # The contour falls across the phrase and pulses at the cadence.
            f = hz * (1.06 - 0.12 * (t / max(seconds, 1e-6))) * \
                (1.0 + 0.03 * math.sin(2 * math.pi * cadence * t))
            phase += 2 * math.pi * f / SAMPLE_RATE
            syll = 0.55 + 0.45 * math.sin(2 * math.pi * cadence * t) ** 2
            env = min(1.0, t * 25.0) * math.exp(-t * 2.2) * syll
            s = (0.60 * math.sin(phase) + 0.25 * math.sin(2 * phase)
                 + 0.12 * math.sin(3 * phase) + 0.05 * math.sin(5 * phase))
            v = int(max(-1.0, min(1.0, s * env * 0.55)) * 26000)
            struct.pack_into("<h", out, i * 2, v)
        return bytes(out)

    def hear(self) -> dict:
        """Ambience plus, when someone is speaking, their own contour."""
        with self.lock:
            room = LOCATIONS[self.location]
            people = self.residents[self.location]
            clip = self.ambience_pcm()
            voice = None
            if people:
                p = people[0]
                voice = {
                    "name": p.name,
                    "hz": round(p.hz * (1.06 - 0.06 * p.busy), 1),
                    "cadence": round(p.cadence, 2),
                    "pcm": base64.b64encode(
                        self.voice_pcm(p.hz, p.cadence)).decode("ascii"),
                }
            heard = {
                "hz": round(room["hz"] * (0.98 + 0.04 * self.activity), 1),
                "echo": room["echo"],
                "activity": round(self.activity, 3),
                "pcm": base64.b64encode(clip).decode("ascii"),
                "voice": voice,
            }
            self.last_voice = {k: v for k, v in heard.items() if k != "pcm"}
            return heard

    def touch_of(self, index: int) -> dict:
        with self.lock:
            things = self.things[self.location]
            if not things:
                return {}
            t = things[int(index) % len(things)]
            return {
                "object": int(index) % len(things),
                "name": t.kind,
                "resistance": round(t.hardness, 3),
                "roughness": round(t.roughness, 3),
                "warmth": round(_clamp((t.temp - 5.0) / 40.0), 3),
                "load": round(t.mass / (t.mass + 4.0), 3),
            }

    # -- telemetry --------------------------------------------------------
    def view(self, stage: int = 0) -> dict:
        with self.lock:
            room = LOCATIONS[self.location]
            open_rooms = self.unlocked(stage)
            # The radar is 16x12; rendering it from a 64x48 field costs a
            # millisecond and looks the same as rendering it from the retina.
            pw = min(self.grid_w, 64)
            ph = min(self.grid_h, 48)
            stale = (self.last_vision or {}).get("grid_w") != pw
            return {
                "location": self.location,
                "name": room["name"],
                "blurb": room["blurb"],
                "hz": room["hz"],
                "light": round(self.room_light(), 3),
                "temp": round(self.room_temp(), 1),
                "climate": self.climate(),
                "acuity": {"grid_w": self.grid_w, "grid_h": self.grid_h},
                # The eye itself, and the preview the radar draws: two
                # different numbers, never confused on the dashboard.
                "retina": {"w": self.grid_w, "h": self.grid_h,
                           "preview_w": min(self.grid_w, PREVIEW_MAX_W),
                           "preview_h": min(self.grid_h, PREVIEW_MAX_H)},
                "echo": room["echo"],
                "exits": [{"id": e, "name": LOCATIONS[e]["name"]} for e in room["exits"]
                          if e in open_rooms],
                "locked_exits": [{"id": e, "name": LOCATIONS[e]["name"],
                                  "stage": LOCATIONS[e]["stage"]}
                                 for e in room["exits"] if e not in open_rooms],
                "locations": [
                    {"id": k, "name": v["name"], "blurb": v["blurb"], "stage": v["stage"],
                     "unlocked": k in open_rooms, "current": k == self.location}
                    for k, v in LOCATIONS.items()
                ],
                "things": [t.as_dict() for t in self.things[self.location]],
                "residents": [{"name": p.name, "role": p.role, "hz": p.hz,
                               "busy": round(p.busy, 2), "line": p.last_line}
                              for p in self.residents[self.location]],
                "activity": round(self.activity, 3),
                "vision": pooled_frame(self.light_field(pw, ph)
                                       if (not self.last_vision or stale)
                                       else self.last_vision),
                "voice": self.last_voice,
                "touch": self.last_touch,
                "action": self.last_action,
                "log": list(self.log[-12:]),
                "counts": {"actions": self.actions, "moves": self.moves,
                           "touches": self.touches, "spoken": self.spoken},
                "clock": round(self.now, 1),
                # What the body has changed for good, newest last, and whether
                # the place is written down at all.
                "deltas": list(self.deltas[-6:]),
                "persisted": bool(self.path and self.path.is_file()),
                "world_file": str(self.path) if self.path else "",
            }
