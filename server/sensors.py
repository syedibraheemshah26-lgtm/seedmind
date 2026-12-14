"""Sensor discovery and permission resolution for SeedMind.

Probing must never crash and must never block the dashboard: every command is
best-effort with a short timeout, and absence of hardware is a normal answer,
not an error. Results are cached briefly because the UI polls them.
"""

from __future__ import annotations

import glob
import os
import platform
import shutil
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
    hardware = probe()
    # A live browser capture is itself a working sensor, even when the OS probe
    # cannot see the device (containers, remote sessions, Termux).
    mic_connected = bool(hardware.get("mic_connected")) or mic_live
    cam_connected = bool(hardware.get("cam_connected")) or cam_live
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
        "mic_active": resolve(mic_perm, mic_connected),
        "cam_active": resolve(cam_perm, cam_connected),
    }
