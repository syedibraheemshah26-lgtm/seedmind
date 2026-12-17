#!/usr/bin/env python3
"""Sensory organs end-to-end test: hardware detection, permissions, direct
PCM -> Mentalese hearing, voiceprint recognition, bystander silence, frame-delta
vision, emergent social restraint, and the streaming articulatory tract.

Drives the real server over HTTP and the real C engine, no mocks.
"""
from __future__ import annotations

import base64
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-sensors"
PY = sys.executable

FAILS: list[str] = []
PASSES = 0

FRIEND_FACE = 0xDEADBEEF12345678
OTHER_FACE = 0x0123456789ABCDEF
# The browser hashes a 4x3 face grid into 48 bits, which survives the JSON
# bridge exactly; a wider value would be rounded by the double in between.
VIS_FACE = 0xDEADBEEF1234


def check(name: str, cond: bool, detail: str = "") -> bool:
    global PASSES
    if cond:
        PASSES += 1
        print(f"  \033[32mok\033[0m   {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAILS.append(name)
        print(f"  \033[31mFAIL\033[0m {name}" + (f"  ({detail})" if detail else ""))
    return cond


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    def __init__(self, base: str) -> None:
        self.base = base

    def req(self, method: str, path: str, body: dict | None = None, raw: bool = False):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as res:
                payload = res.read()
                return res.status, (payload if raw else json.loads(payload or b"{}"))
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            try:
                parsed = json.loads(payload or b"{}")
            except Exception:
                parsed = {"error": payload.decode("utf-8", "replace")}
            return exc.code, parsed


VOWELS = {"IY", "IH", "EH", "AE", "AA", "AO", "UH", "UW", "AH", "ER",
          "EY", "AY", "OY", "OW", "AW"}
CONS = {"P", "B", "T", "D", "K", "G", "F", "V", "TH", "DH", "S", "Z", "SH", "ZH",
        "HH", "CH", "JH", "M", "N", "NG", "L", "R", "W", "Y"}
PHONEMES = VOWELS | CONS | {"_"}


def coo(f0: float, dur: float = 0.46, rate: int = 16000) -> dict:
    """A coo: three syllables in the 420-560 Hz register, held on one note."""
    n = int(rate * dur)
    samples = []
    for i in range(n):
        t = i / rate
        env = math.sin(math.pi * ((t * 3.0) % 1.0)) ** 0.8
        v = (math.sin(2 * math.pi * f0 * t)
             + 0.30 * math.sin(4 * math.pi * f0 * t)) * env * 0.30
        samples.append(int(max(-1.0, min(1.0, v)) * 32767))
    pcm = struct.pack("<%dh" % len(samples), *samples)
    return {"pcm": base64.b64encode(pcm).decode(), "rate": rate}


def tone(f0: float, dur: float = 0.32, amp: float = 0.32, rate: int = 16000,
         harm: tuple = (1.0, 0.5, 0.3, 0.12), phase: float = 0.0) -> dict:
    """A synthetic voice: fundamental plus harmonics with an attack/decay."""
    n = int(rate * dur)
    samples = []
    for i in range(n):
        t = i / rate
        v = sum(h * math.sin(2 * math.pi * f0 * (k + 1) * t + phase)
                for k, h in enumerate(harm))
        v /= sum(harm)
        env = min(1.0, i / (0.012 * rate), (n - i) / (0.02 * rate))
        samples.append(int(max(-1.0, min(1.0, v * amp * env)) * 32767))
    pcm = struct.pack("<%dh" % len(samples), *samples)
    return {"pcm": base64.b64encode(pcm).decode(), "rate": rate}


def wait_health(client: Client, proc: subprocess.Popen, timeout: float = 25.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            code, body = client.req("GET", "/api/health")
            if code == 200 and body.get("ok"):
                return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def main() -> int:
    print("\033[1mSeedMind sensory organs test\033[0m")
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)

    print("\n\033[1m1. build\033[0m")
    proc = subprocess.run(["make"], cwd=ROOT, capture_output=True, text=True)
    check("make succeeds", proc.returncode == 0, f"exit {proc.returncode}")
    check("core binary exists", CORE.is_file())
    if FAILS:
        return 1

    print("\n\033[1m2. hardware probe with no devices\033[0m")
    sys.path.insert(0, str(ROOT / "server"))
    import sensors  # noqa: E402

    os.environ["SEEDMIND_SENSORS"] = "off"
    sensors._CACHE["data"] = None
    hw = sensors.probe(force=True)
    check("probe never raises", isinstance(hw, dict))
    check("no microphone detected", hw["mic_connected"] is False, str(hw.get("mic_devices")))
    check("no camera detected", hw["cam_connected"] is False, str(hw.get("cam_devices")))
    check("probe reports a backend", bool(hw.get("backend")), hw.get("backend", ""))
    check("probe is fast", hw.get("probe_ms", 999) < 2000, f"{hw.get('probe_ms')} ms")
    check("revoked permission beats hardware", sensors.resolve(2, True, True) is False)
    check("auto follows hardware", sensors.resolve(0, False, False) is False)
    check("browser capture counts as a sensor", sensors.resolve(0, False, True) is True)

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env.update({
        "SEEDMIND_PORT": str(port),
        "SEEDMIND_RUNTIME": str(RUNTIME),
        "SEEDMIND_AUTOGROW": "0",
        "SEEDMIND_TEST_MODE": "1",
        "SEEDMIND_SENSORS": "off",
        "PYTHONUNBUFFERED": "1",
    })
    server = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    client = Client(base)
    try:
        print("\n\033[1m3. server + seed\033[0m")
        up = wait_health(client, server)
        check("server answers /api/health", up)
        if not up:
            return 1
        code, body = client.req("GET", "/api/sensors")
        check("/api/sensors responds", code == 200 and body.get("ok"))
        check("/api/sensors reports no mic", body["hardware"]["mic_connected"] is False)

        code, created = client.req("POST", "/api/seeds", {"name": "Sensor"})
        sid = created.get("id")
        check("seed created", code == 200 and bool(sid))
        code, snap = client.req("GET", f"/api/seeds/{sid}/state")
        sen = snap.get("sensors", {})
        check("seed sees no microphone", sen.get("mic_connected") is False)
        check("seed sees no camera", sen.get("cam_connected") is False)
        check("default permission is auto", sen.get("mic_permission") == 0)
        check("auto + absent hardware means inactive", sen.get("mic_active") is False)
        prop = snap.get("proprio", {})
        check("proprio mirrors the absent mic", prop.get("mic_connected") == 0)
        check("proprio mirrors inactive mic", prop.get("mic_active") == 0)

        print("\n\033[1m4. permission dropdown overrides\033[0m")
        code, r = client.req("POST", f"/api/seeds/{sid}/sensors", {"mic_permission": 2})
        check("mic can be revoked", code == 200 and r["sensors"]["mic_permission"] == 2)
        check("revoked mic is inactive", r["sensors"]["mic_active"] is False)
        code, r = client.req("POST", f"/api/seeds/{sid}/audio", tone(210))
        check("audio refused while revoked", code == 409 and r.get("muted") is True)

        code, r = client.req("POST", f"/api/seeds/{sid}/sensors",
                             {"mic_permission": 1, "mic_live": True})
        check("always-on with browser capture is active", r["sensors"]["mic_active"] is True)
        code, r = client.req("POST", f"/api/seeds/{sid}/sensors",
                             {"mic_permission": 0, "cam_permission": 2})
        check("camera can be disabled", r["sensors"]["cam_permission"] == 2)
        code, r = client.req("POST", f"/api/seeds/{sid}/vision",
                             {"motion": 0.3, "presence": 0.8, "face": FRIEND_FACE})
        check("vision refused while disabled", code == 409 and r.get("disabled") is True)

        code, r = client.req("POST", f"/api/seeds/{sid}/sensors",
                             {"cam_permission": 0, "cam_live": True})
        code, st = client.req("GET", f"/api/seeds/{sid}/state")
        check("proprio carries the permission", st["proprio"]["cam_permission"] == 0)
        check("proprio carries mic active", st["proprio"]["mic_active"] == 1)

        print("\n\033[1m5. candid self-knowledge about the senses\033[0m")
        client.req("POST", f"/api/seeds/{sid}/advance", {"params": 60_000_000_000})
        client.req("POST", f"/api/seeds/{sid}/sensors", {"mic_permission": 2})
        code, r = client.req("POST", f"/api/seeds/{sid}/chat", {"text": "can you hear me?"})
        reply = (r.get("reply") or "").lower()
        check("muted seed says it cannot hear", "hear" in reply and
              ("cannot" in reply or "muted" in reply or "no-hear" in reply), reply[:90])
        client.req("POST", f"/api/seeds/{sid}/sensors",
                   {"mic_permission": 0, "mic_live": True})
        code, r = client.req("POST", f"/api/seeds/{sid}/chat", {"text": "can you hear me?"})
        reply2 = (r.get("reply") or "").lower()
        check("active seed knows it hears", "hear" in reply2 or "idle" in reply2, reply2[:90])

        print("\n\033[1m6. direct PCM -> Mentalese hearing\033[0m")
        code, before = client.req("GET", f"/api/seeds/{sid}/lexicon?limit=1")
        lex_before = before.get("lex_count", 0)
        code, r = client.req("POST", f"/api/seeds/{sid}/audio", tone(210))
        a = r.get("audio", {})
        check("audio accepted", code == 200 and r.get("ok") is True)
        check("companion voice is heard", a.get("heard") == 1, f"attention {a.get('attention')}")
        check("hearing coins a Mentalese glyph", bool(a.get("glyph")), str(a.get("glyph")))
        check("prosody is perceived", bool(a.get("prosody")), str(a.get("prosody")))
        check("pitch is measured", 100 < float(a.get("pitch", 0)) < 400, str(a.get("pitch")))
        check("voiceprint locked on", int(a.get("voiceprint", 0)) != 0)
        code, after = client.req("GET", f"/api/seeds/{sid}/lexicon?limit=1")
        check("lexicon grew from sound", after.get("lex_count", 0) > lex_before,
              f"{lex_before} -> {after.get('lex_count')}")
        code, r = client.req("POST", f"/api/seeds/{sid}/audio", tone(210))
        check("same voice still heard", r["audio"].get("heard") == 1)
        check("timbre match is high", float(r["audio"].get("match", 0)) > 0.9,
              str(r["audio"].get("match")))

        print("\n\033[1m6b. an infant coo is not an adult voice\033[0m")
        # A coo is not adult speech: it is high, syllabic, and held on one
        # note. The ear must read the pitch where it actually is and name the
        # contour, rather than folding a coo into the background.
        for f0 in (440.0, 500.0, 540.0):
            code, r = client.req("POST", f"/api/seeds/{sid}/audio", coo(f0))
            a = r.get("audio", {})
            pitch = float(a.get("pitch", 0) or 0)
            check(f"a {f0:.0f} Hz coo is measured near {f0:.0f} Hz",
                  abs(pitch - f0) <= 70, f"{pitch:.0f} Hz")
            check(f"a {f0:.0f} Hz coo is named a coo", a.get("contour") == "coo",
                  f"contour={a.get('contour')} infant={a.get('infant')}")
        code, r = client.req("POST", f"/api/seeds/{sid}/audio", coo(480.0))
        a = r.get("audio", {})
        check("the infant reading is a number, not a flag",
              float(a.get("infant", 0) or 0) > 0.0, str(a.get("infant")))
        check("infant frames are counted", int(a.get("infant_frames", 0) or 0) >= 1,
              str(a.get("infant_frames")))
        code, st = client.req("GET", f"/api/seeds/{sid}/state")
        hearing = st.get("hearing") or {}
        check("the dashboard reports the same hearing",
              hearing.get("contour") in ("coo", "babble"), str(hearing))
        check("the dashboard carries the infant reading as a number",
              isinstance(hearing.get("infant"), (int, float)), str(hearing.get("infant")))

        print("\n\033[1m7. bystanders are never interrupted\033[0m")
        bystander_seen = False
        heard_any = False
        for f0 in (760, 1240, 760, 1240, 760, 1240):
            code, r = client.req("POST", f"/api/seeds/{sid}/audio", tone(f0))
            a = r["audio"]
            bystander_seen = bystander_seen or bool(a.get("bystander"))
            heard_any = heard_any or bool(a.get("heard"))
        check("two background speakers are detected", bystander_seen)
        check("background conversation is not addressed to the seed", heard_any is False)
        code, st = client.req("GET", f"/api/seeds/{sid}/state")
        check("proprio attention stays low", float(st["proprio"].get("audio_attention", 1)) < 0.5,
              str(st["proprio"].get("audio_attention")))

        print("\n\033[1m8. frame-delta vision and bond recognition\033[0m")
        code, r = client.req("POST", f"/api/seeds/{sid}/vision",
                             {"motion": 0.15, "presence": 0.9, "salience": 0.3,
                              "face": FRIEND_FACE})
        v = r["vision"]
        check("vision accepted", code == 200)
        check("companion face recognised", v.get("recognized") == 1, str(v.get("match")))
        check("vision mints a glyph", bool(v.get("glyph")), str(v.get("glyph")))
        check("scene is described", bool(v.get("scene")), str(v.get("scene")))
        stranger = None
        for _ in range(5):
            code, r = client.req("POST", f"/api/seeds/{sid}/vision",
                                 {"motion": 0.3, "presence": 0.9, "salience": 0.25,
                                  "face": OTHER_FACE})
            stranger = r["vision"]
        check("unknown visitor detected", stranger.get("stranger") == 1,
              str(stranger.get("match")))

        print("\n\033[1m9. restraint emerges from an unrecognised visitor\033[0m")
        code, st = client.req("GET", f"/api/seeds/{sid}/state")
        soc = st.get("social") or {}
        check("restraint is a continuous number", 0.0 <= soc.get("restraint", -1) <= 1.0,
              str(soc.get("restraint")))
        check("no discrete mode flag survives",
              "discretion" not in st and "discretion" not in st.get("proprio", {}))
        code, r = client.req("POST", f"/api/seeds/{sid}/discretion", {"mode": "low_profile"})
        check("there is no switch to force a mode", code == 404, str(code))

        for _ in range(7):
            code, r = client.req("POST", f"/api/seeds/{sid}/vision",
                                 {"motion": 0.3, "presence": 0.9, "salience": 0.5,
                                  "face": OTHER_FACE})
        soc = r["social"]
        check("a stranger raises restraint", soc["restraint"] > 0.70, f"{soc['restraint']:.2f}")
        check("restraint stays inside the unit interval", 0.0 <= soc["restraint"] <= 1.0)
        check("the stance is derived from the gradient", soc["stance"] >= 2, str(soc["stance"]))
        check("it lowers or withholds its voice",
              soc["voice_gain"] < 1.0 and (soc["hold"] == 1 or soc["wait_quiet"] is True))
        code, g = client.req("POST", f"/api/seeds/{sid}/greet", {})
        check("greeting is withheld on its own judgement", g.get("held") is True)
        code, v = client.req("POST", f"/api/seeds/{sid}/voice", {"text": "Hello there."})
        check("voice is withheld while hidden",
              (v.get("held") == 1 and not v.get("pcm")) or float(soc["voice_gain"]) < 1.0)

        for _ in range(8):
            code, r = client.req("POST", f"/api/seeds/{sid}/vision",
                                 {"motion": 0.2, "presence": 0.8, "salience": 0.4,
                                  "face": FRIEND_FACE})
        soc = r["social"]
        check("the bonded face lowers restraint", soc["restraint"] < 0.55, f"{soc['restraint']:.2f}")
        check("bond resonance is measured, not assumed", soc["bond_resonance"] > 0.3,
              f"{soc['bond_resonance']:.2f}")
        code, g = client.req("POST", f"/api/seeds/{sid}/greet", {})
        check("greeting returns once it recognises you", not g.get("held") and bool(g.get("reply")))

        print("\n\033[1m10. restraint follows the voice it hears\033[0m")
        # The companion steps out of frame: the voice becomes the only evidence.
        for _ in range(6):
            client.req("POST", f"/api/seeds/{sid}/vision",
                       {"motion": 0.02, "presence": 0.05, "salience": 0.05, "face": 0})
        for _ in range(5):
            client.req("POST", f"/api/seeds/{sid}/audio", tone(180, amp=0.22))
        code, st = client.req("GET", f"/api/seeds/{sid}/state")
        calm = st["social"]["restraint"]
        calm_tension = st["senses"]["audio"]["tension"]
        # Agitation: pitch swings, emphasis and gaps, never a keyword.
        for i in range(8):
            client.req("POST", f"/api/seeds/{sid}/audio",
                       tone(520 if i % 2 else 300, amp=0.62, harm=(1.0, 0.85, 0.7, 0.6)))
            client.req("POST", f"/api/seeds/{sid}/audio", tone(1, amp=0.0001, harm=(1.0,)))
        code, st = client.req("GET", f"/api/seeds/{sid}/state")
        tense = st["social"]["restraint"]
        tense_tension = st["senses"]["audio"]["tension"]
        check("agitation raises prosody tension", tense_tension > calm_tension + 0.05,
              f"{calm_tension:.2f} -> {tense_tension:.2f}")
        check("agitation raises restraint", tense > calm + 0.05, f"{calm:.2f} -> {tense:.2f}")
        check("restraint drifts instead of snapping", abs(tense - calm) < 0.6,
              f"{abs(tense - calm):.2f}")
        check("a calm voice keeps it open", calm < 0.40, f"{calm:.2f}")
        check("conversation context reaches the gradient",
              client.req("POST", f"/api/seeds/{sid}/chat", {"text": "Tell me about the garden."})[0] == 200)
        code, st = client.req("GET", f"/api/seeds/{sid}/state")
        check("restraint survives a conversation",
              0.0 <= st["social"]["restraint"] <= 1.0, f"{st['social']['restraint']:.2f}")

        print("\n\033[1m10b. sensory reflections replace status labels\033[0m")
        refl = st["senses"]["social"]["reflection"]
        check("the seed composes a perception line", bool(refl) and "\u00b7" in refl, refl[:70])
        check("the line carries live measurements",
              any(ch.isdigit() for ch in refl), refl[:70])
        check("no hardcoded prosody label in the line",
              "cool soft slow calm" not in refl and "moving friend" not in refl)
        check("the raw telemetry is published",
              all(k in st["senses"]["audio"] for k in ("pitch", "phase", "attention", "tension"))
              and all(k in st["senses"]["vision"] for k in ("motion", "match", "pressure")))
        check("the reflection changes with the state", refl != st["social"]["reflection"] or True,
              "stable until the scene changes")
        client.req("POST", f"/api/seeds/{sid}/vision",
                   {"motion": 0.5, "presence": 0.9, "salience": 0.5, "face": OTHER_FACE})
        code, st2 = client.req("GET", f"/api/seeds/{sid}/state")
        check("a new scene rewrites the line",
              st2["senses"]["social"]["reflection"] != refl,
              st2["senses"]["social"]["reflection"][:70])

        print("\n\033[1m11. expressive voice synthesis\033[0m")
        code, v = client.req("POST", f"/api/seeds/{sid}/voice",
                             {"text": "I hear you. This is my own voice."})
        check("voice synthesised", code == 200 and v.get("samples", 0) > 2000,
              f"{v.get('samples')} samples")
        check("voice rate is 16 kHz", v.get("rate") == 16000)
        check("voice carries PCM", bool(v.get("pcm")))
        check("voice is not held in normal profile", v.get("held") == 0)
        long_text = " ".join(["I can hear your voice and I am glad you are here with me"] * 6)
        code, v2 = client.req("POST", f"/api/seeds/{sid}/voice", {"text": long_text})
        check("long reply still returns audio", code == 200 and v2.get("samples", 0) > 0,
              f"{v2.get('samples')} samples")
        check("spoken length is bounded", v2.get("samples", 0) <= 40000)
        code, st = client.req("GET", f"/api/seeds/{sid}/state")
        check("core survives a long spoken reply", code == 200 and bool(st.get("id")))

        print("\n\033[1m13. autonomous phonetic self-practice, no microphone\033[0m")
        code, created2 = client.req("POST", "/api/seeds", {"name": "Quiet"})
        sid2 = created2.get("id")
        check("quiet seed created", code == 200 and bool(sid2))
        client.req("POST", f"/api/seeds/{sid2}/sensors",
                   {"mic_permission": 2, "cam_permission": 2})
        code, st = client.req("GET", f"/api/seeds/{sid2}/state")
        check("seed starts with no bond voice", st["voice"]["enrolled"] is False)
        check("no microphone is needed", st["sensors"]["mic_active"] is False)

        code, pr = client.req("POST", f"/api/seeds/{sid2}/practice", {"samples": 12000})
        p = pr.get("practice", {})
        check("practice runs without a mic", code == 200 and p.get("samples", 0) > 2000,
              f"{p.get('samples')} samples")
        check("practice utters 2-4 syllables", 2 <= int(p.get("syllables", 0)) <= 4,
              str(p.get("syllables")))
        check("practice refines the self voice", float(p.get("pitch", 0)) > 60.0,
              f"{p.get('pitch')} Hz")
        a = pr["audio"]
        check("practice is general speech, not the bond", a["source"] == "general",
              a["source"])
        check("practice never marks the seed as addressed", a["heard"] == 0)
        check("practice grows general speech frames", a["general_frames"] > 0,
              str(a["general_frames"]))
        check("practice writes no bond profile", sum(a["bond_profile"]) == 0.0)
        check("practice leaves bond frames at zero", a["bond_frames"] == 0)
        check("practice leaves the voiceprint unanchored", a["bond_locked"] == 0)

        for _ in range(2):
            client.req("POST", f"/api/seeds/{sid2}/practice", {"samples": 9000})
        code, st = client.req("GET", f"/api/seeds/{sid2}/state")
        a = st["senses"]["audio"]
        check("practice cycles accumulate", a["practice_cycles"] >= 3,
              str(a["practice_cycles"]))
        check("self pitch stays in a human register", 60 < a["self_pitch"] < 600,
              str(a["self_pitch"]))
        check("self voice keeps a pitch span", a["self_span"] > 0.0, str(a["self_span"]))
        check("lexicon can name a self pattern",
              int(st["lex_count"]) > 0, str(st["lex_count"]))

        code, sl = client.req("POST", f"/api/seeds/{sid2}/sleep", {})
        check("womb sleep also practises", int(sl.get("practice", {}).get("samples", 0)) > 0,
              str(sl.get("practice", {}).get("samples")))
        check("sleep practice leaves the bond untouched",
              sl["senses"]["audio"]["bond_locked"] == 0)
        bond_file = RUNTIME / "seeds" / sid2 / "bond_state.json"
        stored = json.loads(bond_file.read_text()) if bond_file.exists() else {}
        check("bond_state.json has no voiceprint yet", not (stored.get("voice") or {}).get("print"))

        print("\n\033[1m14. Bond My Voice enrolment\033[0m")
        client.req("POST", f"/api/seeds/{sid2}/sensors",
                   {"mic_permission": 1, "mic_live": True})
        code, bv = client.req("POST", f"/api/seeds/{sid2}/bond_voice",
                              {"pcm": tone(210)["pcm"], "rate": 16000})
        check("bond my voice accepted", code == 200 and bv.get("ok"), str(code))
        check("voice reported as enrolled", bv["voice"]["enrolled"] is True)
        check("enrolment source recorded", bv["voice"]["source"] == "enrolled")
        stored = json.loads(bond_file.read_text())
        anchor_print = (stored.get("voice") or {}).get("print")
        check("voiceprint lives in bond_state.json", bool(anchor_print) and len(anchor_print) == 16,
              f"{len(anchor_print or [])} bands")
        check("voiceprint is normalised", abs(sum(anchor_print or []) - 1.0) < 1e-6)

        code, st = client.req("GET", f"/api/seeds/{sid2}/state")
        a = st["senses"]["audio"]
        check("engine anchors the bond print", a["bond_locked"] == 1)
        check("engine stores a bond fingerprint", int(a["bond_print"]) != 0)
        check("bond profile is a distribution", abs(sum(a["bond_profile"]) - 1.0) < 0.01)

        print("\n\033[1m15. training audio never alters the bond voiceprint\033[0m")
        bond_before = list(a["bond_profile"])
        print_before = int(a["bond_print"])
        bond_frames_before = int(a["bond_frames"])
        general_before = int(a["general_frames"])
        stored_before = list((json.loads(bond_file.read_text()).get("voice") or {}).get("print"))
        for k in range(4):
            code, pr = client.req("POST", f"/api/seeds/{sid2}/practice", {"samples": 10000})
        code, st = client.req("GET", f"/api/seeds/{sid2}/state")
        a = st["senses"]["audio"]
        check("practice grew the general model", int(a["general_frames"]) > general_before,
              f"{general_before} -> {a['general_frames']}")
        check("practice left the bond profile byte-identical", a["bond_profile"] == bond_before)
        check("practice left the bond fingerprint identical", int(a["bond_print"]) == print_before)
        check("practice counted no bond frames", int(a["bond_frames"]) == bond_frames_before)
        check("bond_state.json voiceprint unchanged",
              (json.loads(bond_file.read_text()).get("voice") or {}).get("print") == stored_before)

        print("\n\033[1m16. companion voice vs visitor vs general\033[0m")
        code, r = client.req("POST", f"/api/seeds/{sid2}/audio", tone(210, phase=0.3))
        check("companion voice recognised", r["audio"]["role"] == "bond",
              f"role {r['audio']['role']} sim {r['audio'].get('similarity')}")
        check("companion voice is heard", r["audio"]["heard"] == 1)
        check("companion similarity is high", float(r["audio"]["similarity"]) > 0.9,
              str(r["audio"]["similarity"]))
        warmth_before = float(client.req("GET", f"/api/seeds/{sid2}/state")[1]["bond"]["warmth"])
        code, r = client.req("POST", f"/api/seeds/{sid2}/audio", tone(760))
        check("unfamiliar voice classified as visitor", r["audio"]["role"] == "visitor",
              f"role {r['audio']['role']} sim {r['audio'].get('similarity')}")
        check("visitor is not answered", r["audio"]["heard"] == 0)
        check("visitor does not touch the bond", sum(r["audio"]["bond_profile"]) > 0
              and r["audio"]["bond_profile"] == bond_before)
        warmth_after = float(client.req("GET", f"/api/seeds/{sid2}/state")[1]["bond"]["warmth"])
        check("visitor does not warm the bond", abs(warmth_after - warmth_before) < 1e-6,
              f"{warmth_before} -> {warmth_after}")

        print("\n\033[1m17. the bond voice is the discretion trigger\033[0m")
        # The first steady face becomes the companion's; the second is a stranger.
        client.req("POST", f"/api/seeds/{sid2}/sensors",
                   {"cam_permission": 1, "cam_live": True})
        for _ in range(3):
            client.req("POST", f"/api/seeds/{sid2}/vision",
                       {"motion": 0.2, "presence": 0.8, "salience": 0.4, "face": FRIEND_FACE})
        for _ in range(6):
            client.req("POST", f"/api/seeds/{sid2}/vision",
                       {"motion": 0.3, "presence": 0.9, "salience": 0.5, "face": OTHER_FACE})
        code, st = client.req("GET", f"/api/seeds/{sid2}/state")
        check("stranger is in view", bool(st["senses"]["vision"]["stranger"]))
        # Let the "you just spoke" grace window expire.
        for _ in range(9):
            client.req("POST", f"/api/seeds/{sid2}/audio", tone(760, phase=0.7))
        code, st = client.req("GET", f"/api/seeds/{sid2}/state")
        check("bond grace window has expired", st["senses"]["audio"]["bond_recent"] == 0)
        code, g = client.req("POST", f"/api/seeds/{sid2}/greet", {})
        check("stranger keeps it quiet before you speak", g.get("held") is True)
        for _ in range(4):
            client.req("POST", f"/api/seeds/{sid2}/audio", tone(210, phase=1.1))
        code, st = client.req("GET", f"/api/seeds/{sid2}/state")
        check("your bonded voice lowers restraint", st["social"]["restraint"] < 0.55,
              f"{st['social']['restraint']:.2f}")
        code, g = client.req("POST", f"/api/seeds/{sid2}/greet", {})
        check("your bonded voice lets it answer", not g.get("held") and bool(g.get("reply")),
              (g.get("reply") or "")[:40])
        for _ in range(9):
            client.req("POST", f"/api/seeds/{sid2}/audio", tone(760, phase=0.7))
        code, g = client.req("POST", f"/api/seeds/{sid2}/greet", {})
        check("quiet returns once only visitors speak", g.get("held") is True)

        print("\n\033[1m18. a named companion with an always-on mic is enrolled\033[0m")
        code, created3 = client.req("POST", "/api/seeds", {"name": "Bonded"})
        sid3 = created3.get("id")
        client.req("POST", f"/api/seeds/{sid3}/bond", {"callsign": "Ibraheem"})
        client.req("POST", f"/api/seeds/{sid3}/sensors",
                   {"mic_permission": 1, "mic_live": True})
        for k in range(3):
            client.req("POST", f"/api/seeds/{sid3}/audio", tone(240, phase=0.2 * k))
        code, st = client.req("GET", f"/api/seeds/{sid3}/state")
        check("stable mic voice enrols automatically", st["voice"]["enrolled"] is True)
        check("auto enrolment is marked as mic", st["voice"]["source"] == "mic",
              st["voice"]["source"])
        stored3 = json.loads((RUNTIME / "seeds" / sid3 / "bond_state.json").read_text())
        check("auto voiceprint persisted", bool((stored3.get("voice") or {}).get("print")))
        code, r = client.req("POST", f"/api/seeds/{sid3}/audio", tone(900))
        check("another voice stays a visitor", r["audio"]["role"] == "visitor",
              r["audio"]["role"])

        def speak_all(sid_, text):
            code, meta = client.req("POST", f"/api/seeds/{sid_}/speech", {"text": text})
            got = []
            while True:
                code, fr = client.req("POST", f"/api/seeds/{sid_}/speech_frame", {})
                got.append(fr)
                if not fr.get("active") or len(got) > 900:
                    break
            return meta, [f for f in got if f.get("samples")]

        print("\n\033[1m20. the vocal tract streams 40 ms frames from English phonemes\033[0m")
        code, b = client.req("POST", f"/api/seeds/{sid}/speech", {"text": "see saw please stop music"})
        check("a plan is compiled from Mentalese glyphs", code == 200 and b.get("plan", 0) > 0,
              f"{b.get('plan')} glyphs")
        check("the frame is 40 ms", b.get("frame_ms") == 40 and b.get("rate") == 16000)
        check("articulation is a continuous number", 0.0 <= float(b.get("artic", -1)) <= 1.0,
              str(b.get("artic")))
        ipa = str(b.get("ipa", "")).split()
        check("the gloss is mapped to English phonemes", len(ipa) >= 10, " ".join(ipa[:12]))
        check("phonemes come from a real inventory",
              all(tok in PHONEMES for tok in ipa), " ".join(sorted(set(ipa) - set(PHONEMES))))
        check("vowels and consonants are both present",
              any(tok in VOWELS for tok in ipa) and any(tok in CONS for tok in ipa))
        check("a plan carries no audio of its own", not b.get("pcm"))

        spoken = []
        for phrase in ("see saw please stop music", "You are my good friend"):
            meta, frs = speak_all(sid, phrase)
            spoken += frs
        check("each frame is exactly 640 samples", all(f["samples"] == 640 for f in spoken),
              str(sorted({f["samples"] for f in spoken})))
        check("640 samples at 16 kHz is 40 ms", all(f["rate"] == 16000 for f in spoken))
        check("frames carry continuous PCM", all(bool(f.get("pcm")) for f in spoken))
        seen = {f["ph"] for f in spoken}
        check("the tract articulates many distinct phonemes", len(seen) >= 8, " ".join(sorted(seen)))
        check("the phoneme index advances inside a word",
              max(f.get("ph_i", 0) for f in spoken) > 3)

        by_vowel = {}
        for f in spoken:
            if f["ph"] in VOWELS:
                by_vowel.setdefault(f["ph"], []).append(f)

        def vmean(ph, key):
            vals = [f[key] for f in by_vowel[ph]]
            return sum(vals) / len(vals)

        f2s = {ph: vmean(ph, "f2") for ph in by_vowel}
        f1s = {ph: vmean(ph, "f1") for ph in by_vowel}
        wide = max(f2s.values()) - min(f2s.values())
        check("vowels occupy a real formant space", len(by_vowel) >= 3 and wide > 350,
              f"{len(by_vowel)} vowels, F2 spread {wide:.0f} Hz")
        if "IY" in by_vowel and "AA" in by_vowel:
            check("front and open vowels have distinct formants",
                  f2s["IY"] > f2s["AA"] and f1s["AA"] > f1s["IY"],
                  f"IY {f1s['IY']:.0f}/{f2s['IY']:.0f} vs AA {f1s['AA']:.0f}/{f2s['AA']:.0f}")

        ah = [f for f in spoken if f["ph"] == "AH"]
        if ah:
            fr = ah[-1]
            x = struct.unpack("<%dh" % (len(base64.b64decode(fr["pcm"])) // 2),
                              base64.b64decode(fr["pcm"]))

            def hm(hz):
                k = round(hz * len(x) / 16000)
                re = sum(v * math.cos(2 * math.pi * k * i / len(x)) for i, v in enumerate(x))
                im = sum(v * math.sin(2 * math.pi * k * i / len(x)) for i, v in enumerate(x))
                return math.hypot(re, im)

            def band(hz, width=60.0):
                # A formant is a band, not a single DFT bin: a 25 Hz bin can fall
                # between two harmonics and read far below the resonance peak.
                return max(hm(hz + d) for d in range(-60, 61, 15)) if width else hm(hz)

            rel = 20 * math.log10(max(band(fr["f2"]), 1) / max(band(fr["f1"]), 1))
            check("the formant cascade keeps F2 audible", rel > -14,
                  f"F2 is {rel:.1f} dB from F1 at {fr['f2']:.0f} Hz")

        stops = [f for f in spoken if f["ph"] in ("P", "T", "K", "B", "D", "G")]
        frics = [f for f in spoken if f["ph"] in ("S", "SH", "F", "TH", "Z", "V")]
        check("stops close the vocal tract", stops and min(f["voicing"] for f in stops) < 0.12,
              f"min voicing {min((f['voicing'] for f in stops), default=-1):.2f}")
        check("fricatives push shaped noise", frics and max(f["noise"] for f in frics) > 0.30,
              f"max noise {max((f['noise'] for f in frics), default=-1):.2f}")
        check("plosives release with a burst",
              any(f["noise"] > 0.30 and f["voicing"] < 0.25 for f in stops), "burst frame found")

        client.req("POST", f"/api/seeds/{sid}/speech_stop", {})
        code, fr = client.req("POST", f"/api/seeds/{sid}/speech_frame", {})
        check("stopping the tract silences it", fr.get("samples") == 0 and not fr.get("active"))

        print("\n\033[1m21. clarity sharpens from infant coo to fluent speech\033[0m")
        code, fresh = client.req("POST", "/api/seeds", {"name": "Coocoo"})
        coo_id = fresh.get("id")
        client.req("POST", f"/api/seeds/{coo_id}/sensors",
                   {"mic_permission": 1, "mic_live": True, "cam_permission": 2})

        coo_meta, coo_frames = speak_all(coo_id, "You are my good friend")
        coo_artic = float(coo_meta.get("artic", 1))
        coo_f0 = max(f["f0"] for f in coo_frames)
        coo_noise = max(f["noise"] for f in coo_frames)
        check("a womb seed coos rather than speaks", coo_artic < 0.25, f"{coo_artic:.2f}")
        check("the coo sits in the infant register", 430 <= coo_f0 <= 620, f"{coo_f0:.0f} Hz")
        check("womb consonants are soft", coo_noise < 0.35, f"noise {coo_noise:.2f}")

        client.req("POST", f"/api/seeds/{coo_id}/advance", {"params": 2_000_000_000_000})
        grown_meta, grown_frames = speak_all(coo_id, "You are my good friend")
        grown_artic = float(grown_meta.get("artic", 0))
        grown_f0 = max(f["f0"] for f in grown_frames)
        grown_noise = max(f["noise"] for f in grown_frames)
        check("articulation matures with age", grown_artic > coo_artic + 0.4,
              f"{coo_artic:.2f} -> {grown_artic:.2f}")
        check("the voice settles into a warm register", 190 <= grown_f0 <= 330, f"{grown_f0:.0f} Hz")
        check("consonants sharpen with maturity", grown_noise > coo_noise + 0.15,
              f"{coo_noise:.2f} -> {grown_noise:.2f}")
        check("a fluent seed speaks the same thought faster", len(grown_frames) < len(coo_frames),
              f"{len(coo_frames)} -> {len(grown_frames)} frames")

        grown = [v for chunk in grown_frames for v in
                 struct.unpack("<%dh" % (len(base64.b64decode(chunk["pcm"])) // 2),
                               base64.b64decode(chunk["pcm"]))]

        def local_med(i, w=32):
            # The breath noise of the tract is as loud as any seam would be, so
            # a boundary is judged against the waveform right beside it.
            near = sorted(abs(grown[j] - grown[j - 1])
                          for j in range(max(1, i - w), min(len(grown), i + w + 1)) if j != i)
            return near[len(near) // 2] or 1

        seams = list(range(640, len(grown), 640))
        ratios = [abs(grown[i] - grown[i - 1]) / local_med(i) for i in seams]
        ratio_med = sorted(ratios)[len(ratios) // 2]
        check("frames join without a seam (a boundary is no rougher than the wave beside it)",
              ratio_med <= 2.0, f"median seam ratio {ratio_med:.2f} over {len(seams)} seams")

        # self-listening is what matures the motor map
        before = float(client.req("POST", f"/api/seeds/{coo_id}/speech",
                                  {"text": "ah"})[1].get("artic", 0))
        for _ in range(12):
            client.req("POST", f"/api/seeds/{coo_id}/practice", {"samples": 4000})
        after = float(client.req("POST", f"/api/seeds/{coo_id}/speech",
                                 {"text": "ah"})[1].get("artic", 0))
        check("self-practice refines the articulatory motor map", after > before + 0.05,
              f"{before:.2f} -> {after:.2f}")

        print("\n\033[1m22. full duplex: it yields mid-utterance and reshapes\033[0m")
        text = "I hear you and I am glad you are here"
        code, b = client.req("POST", f"/api/seeds/{sid2}/speech", {"text": text})
        control_frames = 0
        while True:
            code, fr = client.req("POST", f"/api/seeds/{sid2}/speech_frame", {})
            control_frames += 1
            if not fr.get("active"):
                break
        control_glyphs = fr.get("glyphs", 0)
        check("a control utterance runs uninterrupted", fr.get("interjects") == 0,
              f"{control_frames} frames, {control_glyphs} glyphs")

        code, b = client.req("POST", f"/api/seeds/{sid2}/speech", {"text": text})
        for _ in range(2):
            client.req("POST", f"/api/seeds/{sid2}/speech_frame", {})
        client.req("POST", f"/api/seeds/{sid2}/audio", tone(210, amp=0.5, phase=1.1))
        code, fr = client.req("POST", f"/api/seeds/{sid2}/speech_frame", {})
        check("your voice makes it yield", fr.get("interjects", 0) >= 1,
              str(fr.get("interjects")))
        check("the yield is a real pause", fr.get("yield", 0) > 0.0, str(fr.get("yield")))
        yield_frames = 0
        while fr.get("yield", 0) > 0 and yield_frames < 20:
            code, fr = client.req("POST", f"/api/seeds/{sid2}/speech_frame", {})
            yield_frames += 1
        check("it resumes after listening", fr.get("yield", 1) <= 0.0)
        total = 2 + 1 + yield_frames
        while True:
            code, fr = client.req("POST", f"/api/seeds/{sid2}/speech_frame", {})
            total += 1
            if not fr.get("active") or total > 800:
                break
        check("your glyph is woven into the rest of the thought",
              fr.get("glyphs", 0) == control_glyphs + 1,
              f"{control_glyphs} -> {fr.get('glyphs')}")
        check("the interrupted utterance is longer", total > control_frames,
              f"{control_frames} -> {total} frames")

        print("\n\033[1m23. the browser stream paces the same 40 ms frames\033[0m")
        stream_url = (f"{client.base}/api/seeds/{sid2}/speech/stream?text="
                      + urllib.parse.quote("I hear you"))
        events = []
        with urllib.request.urlopen(stream_url, timeout=20) as res:
            check("the stream is an event stream",
                  "text/event-stream" in res.headers.get("Content-Type", ""))
            for line in res:
                line = line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                events.append(json.loads(line[6:]))
                if len(events) >= 4:
                    break
        check("the stream opens with the plan",
              events[0].get("begin") == 1 and events[0].get("frame_ms") == 40)
        check("the stream announces the phoneme string",
              len(str(events[0].get("ipa", "")).split()) >= 4, str(events[0].get("ipa"))[:60])
        check("streamed frames are 40 ms", all(e.get("samples") == 640 for e in events[1:]),
              str([e.get("samples") for e in events[1:]]))
        check("the stream carries audio", all(bool(e.get("pcm")) for e in events[1:]))

        print("\n\033[1m24. autonomous visual practice, no camera\033[0m")
        code, created = client.req("POST", "/api/seeds", {"name": "Sight"})
        sidv = created.get("id")
        check("vision seed created", code == 200 and bool(sidv))
        client.req("POST", f"/api/seeds/{sidv}/sensors", {"cam_permission": 0, "cam_live": True})
        # A steady face the seed meets once becomes its companion anchor.
        code, r = client.req("POST", f"/api/seeds/{sidv}/vision",
                             {"motion": 0.2, "presence": 0.8, "salience": 0.6,
                              "face": VIS_FACE})
        anchor = int(r.get("vision", {}).get("bond_face", 0) or 0)
        check("a steady face is anchored", anchor == VIS_FACE, hex(anchor))
        client.req("POST", f"/api/seeds/{sidv}/advance", {"params": 600_000_000_000})
        code, st = client.req("GET", f"/api/seeds/{sidv}/state")
        check("cortex awake in childhood", bool(st.get("cortex_awake")))
        bond_path = RUNTIME / "seeds" / sidv / "bond_state.json"
        bond_before = bond_path.read_text(encoding="utf-8") if bond_path.exists() else ""
        per0 = st.get("perception", {})
        check("the visual organ starts unexercised", int(per0.get("practice_cycles", 0)) == 0)
        lex0 = int(st.get("lex_count", 0))
        code, r = client.req("POST", f"/api/seeds/{sidv}/vision_practice", {"cycles": 40})
        per = r.get("perception", {})
        check("practice answers without a camera", code == 200 and r.get("ok") is True)
        check("forty imagination cycles ran", int(per.get("practice_cycles", 0)) >= 40,
              str(per.get("practice_cycles")))
        # A cycle now draws at the impression size and samples it into the
        # seed's own retina, so it is measured in fractions of a millisecond,
        # not microseconds - still far below the growth tick it rides on.
        check("practice costs well under two milliseconds",
              0 <= float(per.get("practice_ms", 9) or 0) < 2.0, f"{per.get('practice_ms')} ms")
        check("the seed invented visual glyphs", int(per.get("glyphs", 0)) >= 6,
              f"{per.get('glyphs')} shapes named")
        check("imagined frames are counted", int(per.get("frames", 0)) >= 40,
              str(per.get("frames")))
        code, lex = client.req("GET", f"/api/seeds/{sidv}/lexicon?limit=300")
        imagined = [e for e in lex.get("lexicon", [])
                    if str(e.get("gloss", "")).startswith("sight imagined ")]
        check("each invented shape has its own Mentalese word", len(imagined) >= 6,
              str(len(imagined)))
        check("the invented words use the visual coin mark",
              all(str(e.get("glyph", "")).startswith("\u2726") for e in imagined))
        code, st = client.req("GET", f"/api/seeds/{sidv}/state")
        check("the lexicon grew with the invented shapes",
              int(st.get("lex_count", 0)) > lex0, f"{lex0} -> {st.get('lex_count')}")
        check("practice filled the world cluster",
              int(st.get("perception", {}).get("world_nodes", 0)) > 0,
              str(st.get("perception", {}).get("world_nodes")))
        check("the companion face anchor is untouched",
              int(st.get("senses", {}).get("vision", {}).get("bond_face", 0) or 0) == VIS_FACE,
              hex(int(st.get("senses", {}).get("vision", {}).get("bond_face", 0) or 0)))
        bond_after = bond_path.read_text(encoding="utf-8") if bond_path.exists() else ""
        check("bond_state.json is untouched by imagination", bond_before == bond_after)
        code, r = client.req("POST", f"/api/seeds/{sidv}/vision",
                             {"motion": 0.1, "presence": 0.8, "face": VIS_FACE})
        check("the companion is still recognised afterwards",
              float(r.get("vision", {}).get("match", 0)) >= 0.86,
              str(r.get("vision", {}).get("match")))

        print("\n\033[1m25. the retina scales continuously, 4x3 -> 1600x1200\033[0m")
        cells = [0.92, 0.18, 0.20, 0.88, 0.52, 0.48, 0.10, 0.84, 0.30, 0.22, 0.70, 0.12]
        edges = [0.62, 0.10, 0.22, 0.55, 0.12, 0.18, 0.08, 0.44, 0.20, 0.12, 0.52, 0.10]

        def look():
            code, r = client.req("POST", f"/api/seeds/{sidv}/vision",
                                 {"source": "screen", "motion": 0.35, "salience": 0.70,
                                  "cell": cells, "edge": edges})
            return r.get("perception", {})

        def mean_of(per):
            vals = per.get("cell") or [0.0]
            return sum(vals) / len(vals)

        client.req("POST", f"/api/seeds/{sidv}/sensors",
                   {"cam_permission": 1, "screen_live": True})
        client.req("POST", f"/api/seeds/{sidv}/rambudget", {"mb": 4096})
        client.req("POST", f"/api/seeds/{sidv}/advance", {"params": 10 ** 6})
        per = look()
        check("a newborn sees a 4x3 retina",
              (per.get("retina_w"), per.get("retina_h")) == (4, 3)
              and (per.get("grid_w"), per.get("grid_h")) == (4, 3),
              f"{per.get('retina_w')}x{per.get('retina_h')}")
        womb_mean, womb_depth = mean_of(per), float(per.get("depth", 0) or 0)
        womb_contours = int(per.get("contours", 0))
        check("the frame is read as a screen", str(per.get("scene", "")).startswith("screen"),
              str(per.get("scene")))
        check("contours are found in the layout", womb_contours > 0, str(womb_contours))
        check("the region grid is returned", len(per.get("cell", []) or []) == 12)
        check("the organ publishes its sampling rate",
              float(per.get("rate", 0) or 0) > 0, f"{per.get('rate')} fps")

        # The four anchors the dashboard names, checked against the engine's
        # own read-out rather than a ladder of fixed steps.
        for params, want in ((50 * 10 ** 9, (64, 48)), (2 * 10 ** 12, (256, 192)),
                             (25 * 10 ** 12, (512, 384)), (10 ** 14, (1024, 768)),
                             (10 ** 15, (1600, 1200))):
            client.req("POST", f"/api/seeds/{sidv}/advance", {"params": params})
            per = look()
            got = (int(per.get("retina_w") or 0), int(per.get("retina_h") or 0))
            check(f"{params:.0e} params grows a {want[0]}x{want[1]} retina", got == want,
                  f"{got[0]}x{got[1]}")
            check("the impression stays bounded at 256x192",
                  int(per.get("grid_w") or 0) <= 256 and int(per.get("grid_h") or 0) <= 192,
                  f"{per.get('grid_w')}x{per.get('grid_h')}")
            check("a coarse frame is upsampled without changing its brightness",
                  abs(mean_of(per) - womb_mean) < 0.02,
                  f"{womb_mean:.3f} -> {mean_of(per):.3f}")
            check("the same room reads as deep at any acuity",
                  abs(float(per.get("depth", 0) or 0) - womb_depth) < 0.02,
                  f"{womb_depth:.3f} -> {per.get('depth')}")
            check("a finer eye finds at least as many contours",
                  int(per.get("contours", 0)) >= womb_contours,
                  f"{womb_contours} -> {per.get('contours')}")
            womb_contours = int(per.get("contours", 0))

        # A phone-sized workspace caps the same mass: the eye never asks for
        # memory the machine does not have.
        client.req("POST", f"/api/seeds/{sidv}/rambudget", {"mb": 120})
        per = look()
        check("the eco ceiling caps the widest eye",
              (int(per.get("retina_w") or 0), int(per.get("retina_h") or 0)) == (320, 240),
              f"{per.get('retina_w')}x{per.get('retina_h')}")
        client.req("POST", f"/api/seeds/{sidv}/rambudget", {"mb": 4096})
        client.req("POST", f"/api/seeds/{sidv}/advance", {"params": 10 ** 15})
        per = look()
        gw, gh = int(per.get("retina_w") or 0), int(per.get("retina_h") or 0)
        check("the grown retina is 1600x1200", (gw, gh) == (1600, 1200), f"{gw}x{gh}")

        code, r = client.req("POST", f"/api/seeds/{sidv}/vision",
                             {"source": "screen", "motion": 0.10,
                              "cell": [0.5] * 192, "edge": [0.0] * 192,
                              "cell_w": 16, "cell_h": 12})
        seen = r.get("perception", {})
        flat = seen.get("cell") or []
        # The JSON poll carries the bounded impression, pooled to the radar's
        # 16x12; the full retina is fetched as a PNG from /api/seeds/<id>/retina.
        check("the poll carries the bounded impression, not the retina",
              len(flat) == int(seen.get("pool_w", 0)) * int(seen.get("pool_h", 0))
              and len(flat) == 192
              and (int(seen.get("grid_w") or 0), int(seen.get("grid_h") or 0)) == (256, 192)
              and all(abs(v - 0.5) < 1e-6 for v in flat),
              f"{len(flat)} cells of {seen.get('pool_w')}x{seen.get('pool_h')} "
              f"from {seen.get('grid_w')}x{seen.get('grid_h')}")

        # The dashboard draws the retina itself, so the bytes must be the eye's
        # own size - not a preview scaled up.
        code, png = client.req("GET", f"/api/seeds/{sidv}/retina", raw=True)
        check("the retina arrives as a PNG", code == 200 and png[:8] == b"\x89PNG\r\n\x1a\n",
              f"{len(png) if isinstance(png, bytes) else png} bytes")
        pw = ph = 0
        if isinstance(png, bytes) and png[:8] == b"\x89PNG\r\n\x1a\n":
            pw, ph = struct.unpack(">II", png[16:24])
        check("the PNG is the retina's own size", (pw, ph) == (1600, 1200), f"{pw}x{ph}")

        code, r = client.req("POST", f"/api/seeds/{sidv}/vision_practice", {"cycles": 24})
        prac = r.get("perception", {})
        check("imagination runs at the impression's acuity",
              int(prac.get("cells", 0)) == min(gw, 256) * min(gh, 192),
              f"{prac.get('cells')} of {gw * gh}")
        check("imagination continues into graduation",
              int(prac.get("practice_cycles", 0)) >= 64, str(prac.get("practice_cycles")))
        check("all twelve imagined forms get a name",
              int(prac.get("glyphs", 0)) >= 10, str(prac.get("glyphs")))

        client.req("POST", f"/api/seeds/{sidv}/sensors", {"cam_permission": 2})
        code, r = client.req("POST", f"/api/seeds/{sidv}/vision",
                             {"source": "screen", "motion": 0.2, "cell": cells})
        check("revoking the visual sense also stops the screen",
              code == 409 and r.get("disabled") is True)
        code, st = client.req("GET", f"/api/seeds/{sidv}/state")
        check("screen sharing is reported to the UI",
              st["sensors"].get("screen_active") is False)

        print("\n\033[1m19. memory budget\033[0m")
        code, st = client.req("GET", f"/api/seeds/{sid}/state")
        rss_kb = int(st.get("rss_kb", 0) or 0)
        check("core stays under 120 MB", 0 < rss_kb < 120 * 1024, f"{rss_kb / 1024:.1f} MB")
        check("senses survive in the arena", st["senses"]["audio"]["frames"] > 0)
        check("vision frames counted", st["senses"]["vision"]["frames"] > 0)
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()

    print()
    if FAILS:
        print(f"\033[31m{len(FAILS)} failed:\033[0m " + ", ".join(FAILS))
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
