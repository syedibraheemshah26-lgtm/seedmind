"""Sensor discovery and permission resolution for SeedMind.

Probing must never crash and must never block the dashboard: every command is
best-effort with a short timeout, and absence of hardware is a normal answer,
not an error. Results are cached briefly because the UI polls them.
"""

from __future__ import annotations

import glob
import math
import os
import platform
import shutil
import struct
import subprocess
import time

PERM_AUTO = 0
PERM_ALWAYS = 1
PERM_REVOKED = 2

PERMISSION_LABELS = {
    PERM_AUTO: "auto",
    PERM_ALWAYS: "always",
    PERM_REVOKED: "revoked",
}

_CACHE: dict = {"at": 0.0, "data": None}
CACHE_TTL = 10.0

# ---------------------------------------------------------------- voiceprints
# A timbre fingerprint is the same 16-band harmonic shape the C engine uses, so
# the server can tell the companion from a visitor before any audio reaches it.
BAND_COUNT = 16
BAND_MIN_HZ = 70.0
BAND_MAX_HZ = 6000.0
BOND_MATCH = 0.88          # cosine similarity that counts as "the companion"
SAME_SPEAKER = 0.92        # stability needed while enrolling
VOICE_MIN_RMS = 0.010      # below this a frame is silence, not a voice
_BAND_HZ = [
    BAND_MIN_HZ * (BAND_MAX_HZ / BAND_MIN_HZ) ** (i / (BAND_COUNT - 1))
    for i in range(BAND_COUNT)
]


def samples(pcm: bytes) -> list[int]:
    """Little-endian int16 PCM as a list. Never raises on odd lengths."""
    if not pcm:
        return []
    usable = len(pcm) - (len(pcm) % 2)
    if usable <= 0:
        return []
    out = list(struct.unpack("<%dh" % (usable // 2), pcm[:usable]))
    return out


def energy(pcm: bytes) -> float:
    """Root-mean-square of a PCM frame, normalised to 0..1."""
    values = samples(pcm)
    if not values:
        return 0.0
    total = 0.0
    for v in values:
        f = v / 32768.0
        total += f * f
    return math.sqrt(total / len(values))


def voiceprint(pcm: bytes, rate: int = 16000) -> list[float] | None:
    """16 log-spaced harmonic bands of the centre of a frame, normalised.

    This is the personal timbre shape: formants and vocal tract, not words.
    Returns None for silence or unusable input.
    """
    values = samples(pcm)
    n = len(values)
    if n < 512 or rate < 4000:
        return None
    win = 1024 if n >= 1024 else n
    start = (n - win) // 2
    mean = sum(values[start:start + win]) / win
    window = [
        (values[start + i] - mean) / 32768.0 * (0.5 - 0.5 * math.cos(2 * math.pi * i / (win - 1)))
        for i in range(win)
    ]
    bands = []
    for hz in _BAND_HZ:
        coeff = 2.0 * math.cos(2.0 * math.pi * hz / rate)
        s1 = s2 = 0.0
        for x in window:
            s0 = x + coeff * s1 - s2
            s2 = s1
            s1 = s0
        power = s1 * s1 + s2 * s2 - coeff * s1 * s2
        bands.append(math.sqrt(max(power, 0.0) / win))
    total = sum(bands)
    if total <= 1e-9:
        return None
    return [b / total for b in bands]


def similarity(a, b) -> float:
    """Cosine similarity of two fingerprints, 0..1 (0 when either is missing)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / math.sqrt(na * nb)))


def mean_print(prints) -> list[float] | None:
    """Average several fingerprints of the same speaker into one anchor."""
    rows = [p for p in prints if p]
    if not rows:
        return None
    count = len(rows[0])
    avg = [sum(row[i] for row in rows) / len(rows) for i in range(count)]
    total = sum(avg)
    if total <= 1e-9:
        return None
    return [v / total for v in avg]


def classify(frame, bond, threshold: float = BOND_MATCH) -> str:
    """Who is speaking: the bonded companion, a visitor, or an unbound live mic.

    "general" is reserved for training audio (self-practice, background) and is
    never produced here.
    """
    if not bond:
        return "mic"
    return "bond" if similarity(frame, bond) >= threshold else "visitor"


def _run(argv: list[str], timeout: float = 2.0) -> str:
    try:
        out = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            text=True,
            check=False,
        )
        return out.stdout or ""
    except Exception:
        return ""


def _env_override() -> dict | None:
    """Deterministic escape hatch for tests, containers and headless servers."""
    raw = os.environ.get("SEEDMIND_SENSORS", "").strip().lower()
    mic_env = os.environ.get("SEEDMIND_SENSOR_MIC", "").strip().lower()
    cam_env = os.environ.get("SEEDMIND_SENSOR_CAM", "").strip().lower()
    if not (raw or mic_env or cam_env):
        return None
    if raw in ("off", "none", "0", "absent"):
        mic, cam = False, False
    elif raw in ("on", "all", "1", "present"):
        mic, cam = True, True
    else:
        parts = {p.strip() for p in raw.split(",") if p.strip()}
        mic, cam = ("mic" in parts or "audio" in parts), ("cam" in parts or "video" in parts)
    if mic_env in ("0", "off", "false"):
        mic = False
    elif mic_env in ("1", "on", "true"):
        mic = True
    if cam_env in ("0", "off", "false"):
        cam = False
    elif cam_env in ("1", "on", "true"):
        cam = True
    return {
        "backend": "override",
        "mic_connected": mic,
        "cam_connected": cam,
        "mic_devices": ["override"] if mic else [],
        "cam_devices": ["override"] if cam else [],
        "mic_source": "SEEDMIND_SENSORS",
        "cam_source": "SEEDMIND_SENSORS",
    }


def _linux_audio() -> tuple[bool, list[str]]:
    devices: list[str] = []
    try:
        if os.path.isdir("/dev/snd"):
            devices = sorted(os.path.basename(p) for p in glob.glob("/dev/snd/pcm*"))
    except Exception:
        devices = []
    if not devices and shutil.which("arecord"):
        text = _run(["arecord", "-l"])
        for line in text.splitlines():
            if line.lower().startswith("card ") or "capture" in line.lower():
                devices.append(line.strip()[:60])
    return bool(devices), devices[:6]


def _linux_video() -> tuple[bool, list[str]]:
    devices: list[str] = []
    try:
        devices = sorted(glob.glob("/dev/video*"))
    except Exception:
        devices = []
    if not devices:
        try:
            for entry in sorted(os.listdir("/sys/class/video4linux")):
                devices.append(f"/dev/{entry}")
        except Exception:
            pass
    return bool(devices), [os.path.basename(d) for d in devices[:6]]


def _mac_audio() -> tuple[bool, list[str]]:
    text = _run(["system_profiler", "SPAudioDataType"], timeout=3.0)
    names = [ln.strip() for ln in text.splitlines() if "Input" in ln or "Microphone" in ln]
    return bool(names), names[:6]


def _mac_video() -> tuple[bool, list[str]]:
    text = _run(["system_profiler", "SPCameraDataType"], timeout=3.0)
    names = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.endswith(":")]
    return bool(names), names[:6]


def _windows_audio() -> tuple[bool, list[str]]:
    ps = shutil.which("powershell") or shutil.which("pwsh")
    if not ps:
        return False, []
    text = _run([ps, "-NoProfile", "-Command",
                 "Get-CimInstance Win32_SoundDevice | Select-Object -ExpandProperty Name"],
                timeout=3.0)
    names = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return bool(names), names[:6]


def _windows_video() -> tuple[bool, list[str]]:
    ps = shutil.which("powershell") or shutil.which("pwsh")
    if not ps:
        return False, []
    text = _run([ps, "-NoProfile", "-Command",
                 "Get-CimInstance Win32_PnPEntity | Where-Object {$_.PNPClass -eq 'Camera' -or "
                 "$_.PNPClass -eq 'Image'} | Select-Object -ExpandProperty Name"],
                timeout=3.0)
    names = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return bool(names), names[:6]


def _termux_audio() -> tuple[bool, list[str]]:
    if shutil.which("termux-microphone-record"):
        return True, ["termux-microphone-record"]
    return False, []


def _termux_video() -> tuple[bool, list[str]]:
    if shutil.which("termux-camera-info"):
        text = _run(["termux-camera-info"], timeout=2.0)
        names = [ln.strip() for ln in text.splitlines() if ln.strip()][:6]
        return True, names or ["termux-camera"]
    return False, []


def probe(force: bool = False) -> dict:
    """Return what hardware is actually attached. Never raises."""
    now = time.time()
    if not force and _CACHE["data"] is not None and now - _CACHE["at"] < CACHE_TTL:
        return dict(_CACHE["data"])

    started = time.time()
    override = _env_override()
    if override:
        data = dict(override)
    else:
        system = platform.system().lower()
        termux = bool(os.environ.get("TERMUX_VERSION")) or "com.termux" in os.environ.get(
            "PREFIX", ""
        )
        data = {"backend": "termux" if termux else system or "unknown"}
        try:
            if termux:
                mic, mic_dev = _termux_audio()
                cam, cam_dev = _termux_video()
            elif system == "linux":
                mic, mic_dev = _linux_audio()
                cam, cam_dev = _linux_video()
            elif system == "darwin":
                mic, mic_dev = _mac_audio()
                cam, cam_dev = _mac_video()
            elif system == "windows":
                mic, mic_dev = _windows_audio()
                cam, cam_dev = _windows_video()
            else:
                mic, mic_dev, cam, cam_dev = False, [], False, []
        except Exception:
            mic, mic_dev, cam, cam_dev = False, [], False, []
        data.update({
            "mic_connected": bool(mic),
            "cam_connected": bool(cam),
            "mic_devices": mic_dev,
            "cam_devices": cam_dev,
            "mic_source": "native",
            "cam_source": "native",
        })
    data["probe_ms"] = round((time.time() - started) * 1000.0, 1)
    _CACHE["at"], _CACHE["data"] = now, dict(data)
    return data


def resolve(permission: int, connected: bool, browser_live: bool = False) -> bool:
    """A sense is active only when permission allows it *and* something feeds it."""
    if int(permission) == PERM_REVOKED:
        return False
    return bool(connected or browser_live)


def status(meta: dict) -> dict:
    """Merge hardware probe, stored permissions and browser capture state."""
    settings = (meta or {}).get("sensors") or {}
    mic_perm = int(settings.get("mic_permission", PERM_AUTO))
    cam_perm = int(settings.get("cam_permission", PERM_AUTO))
    mic_live = bool(settings.get("mic_live"))
    cam_live = bool(settings.get("cam_live"))
    screen_live = bool(settings.get("screen_live"))
    hardware = probe()
    # A live browser capture is itself a working sensor, even when the OS probe
    # cannot see the device (containers, remote sessions, Termux).
    mic_connected = bool(hardware.get("mic_connected")) or mic_live
    cam_connected = bool(hardware.get("cam_connected")) or cam_live
    # A shared screen is the same visual sense, so it answers to the same
    # camera permission: auto and always allow it, revoked closes both.
    screen_active = resolve(cam_perm, screen_live)
    return {
        "hardware": hardware,
        "mic_connected": mic_connected,
        "cam_connected": cam_connected,
        "mic_permission": mic_perm,
        "cam_permission": cam_perm,
        "mic_permission_label": PERMISSION_LABELS.get(mic_perm, "auto"),
        "cam_permission_label": PERMISSION_LABELS.get(cam_perm, "auto"),
        "mic_live": mic_live,
        "cam_live": cam_live,
        "screen_live": screen_live,
        "screen_active": screen_active,
        "mic_active": resolve(mic_perm, mic_connected),
        "cam_active": resolve(cam_perm, cam_connected) or screen_active,
    }


# ---------------------------------------------------------------- telemetry
# The seed decides its own stance; these words only name the number it
# published, so the dashboard can label a continuous value without inventing
# a mode of its own.
STANCE_WORDS = ("open", "low voice", "waiting", "hidden")


def _f(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def telemetry(social: dict, audio: dict, vision: dict) -> dict:
    """Continuous social state plus the perception line the seed composed.

    Every field is a measurement. There is no mode to set: restraint is a
    float in [0, 1] derived by the engine from free energy, prosody tension,
    visitor pressure and bond resonance.
    """
    social = social or {}
    audio = audio or {}
    vision = vision or {}
    restraint = max(0.0, min(1.0, _f(social.get("restraint"))))
    stance = int(_f(social.get("stance")))
    stance = max(0, min(len(STANCE_WORDS) - 1, stance))
    return {
        "restraint": round(restraint, 3),
        "openness": round(1.0 - restraint, 3),
        "free_energy": round(_f(social.get("free_energy")), 3),
        "bond_resonance": round(_f(social.get("bond_resonance")), 3),
        "prosody_tension": round(_f(social.get("prosody_tension")), 3),
        "stance": stance,
        "stance_word": STANCE_WORDS[stance],
        "voice_gain": round(_f(social.get("voice_gain"), 1.0), 3),
        "wait_quiet": bool(_f(social.get("wait_quiet"))),
        "hold": bool(_f(social.get("hold"))),
        "reflection": str(social.get("reflection") or ""),
        "audio": {
            "pitch": round(_f(audio.get("pitch")), 1),
            "phase": round(_f(audio.get("phase")), 3),
            "attention": round(_f(audio.get("attention")), 3),
            "tension": round(_f(audio.get("tension")), 3),
            "energy": round(_f(audio.get("energy")), 3),
        },
        "vision": {
            "motion": round(_f(vision.get("motion")), 3),
            "bond_match": round(_f(vision.get("match")), 3),
            "pressure": round(_f(vision.get("pressure")), 3),
        },
    }
