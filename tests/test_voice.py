#!/usr/bin/env python3
"""Natural voice-tract growth test.

A voice should sound like a body, not like a buzzer. This test drives the real
C engine and checks four physical claims:

1. the tract grows: a short infant tube rings every formant higher and its
   fundamental falls as the seed matures;
2. the source is physiological: the glottal waveform is an LF flow, so its
   harmonics roll off and it never jumps like an impulse train;
3. the cadence is human: words take real time, pauses sit between them, and the
   syllable rate lands in conversational range;
4. the dictionary is broad enough that ordinary sentences are pronounced, not
   spelled out letter by letter.
"""
from __future__ import annotations

import base64
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-voice"

FAILS: list[str] = []
PASSES = 0


def check(name: str, cond: bool, detail: str = "") -> bool:
    global PASSES
    if cond:
        PASSES += 1
        print(f"  \033[32mok\033[0m   {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAILS.append(name)
        print(f"  \033[31mFAIL\033[0m {name}" + (f"  ({detail})" if detail else ""))
    return cond


class Core:
    """The real engine, driven over the JSONL bridge the server uses."""

    def __init__(self, state: Path) -> None:
        self.proc = subprocess.Popen(
            [str(CORE), "--state", str(state), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )

    def call(self, **kw) -> dict:
        self.proc.stdin.write(json.dumps(kw) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self) -> None:
        try:
            self.proc.stdin.write('{"cmd":"quit"}\n')
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def speak(core: Core, text: str) -> tuple[dict, dict, int]:
    """Begin an utterance, pull every 40 ms frame, and report the totals."""
    begin = core.call(cmd="voice_begin", text=text)
    samples = 0
    last: dict = {}
    while True:
        frame = core.call(cmd="voice_frame")
        samples += int(frame.get("samples", 0) or 0)
        last = frame
        if not frame.get("active"):
            break
    return begin, last, samples


def goertzel(pcm: list[int], hz: float, rate: int) -> float:
    w = 2.0 * math.pi * hz / rate
    c = 2.0 * math.cos(w)
    s1 = s2 = 0.0
    for v in pcm:
        s0 = v + c * s1 - s2
        s2 = s1
        s1 = s0
    return math.sqrt(max(0.0, s1 * s1 + s2 * s2 - c * s1 * s2)) / max(1, len(pcm))


SENTENCE = "I can hear your voice, and I am glad you are here with me."
AGES = [(1_000_000, "infant"), (150_000_000_000, "child"), (3_000_000_000_000, "adult")]


def main() -> int:
    print("\033[1mSeedMind natural voice test\033[0m")
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)

    print("\n\033[1m1. build\033[0m")
    proc = subprocess.run(["make"], cwd=ROOT, capture_output=True, text=True)
    check("make succeeds", proc.returncode == 0, f"exit {proc.returncode}")
    check("no compiler warnings", "warning:" not in proc.stderr, proc.stderr[:120])
    if FAILS:
        return 1

    core = Core(RUNTIME / "voice.mmap")
    try:
        print("\n\033[1m2. the tract grows with the body\033[0m")
        measured = {}
        for params, age in AGES:
            core.call(cmd="setparams", params=params)
            begin, last, samples = speak(core, SENTENCE)
            measured[age] = {
                "begin": begin, "last": last, "samples": samples,
                "scale": float(begin.get("scale", 0)),
                "f0": float(begin.get("f0_base", 0)),
                "formants": [float(v) for v in begin.get("formants", [])],
                "chest": float(begin.get("chest_gain", 0)),
            }
            check(f"{age} has a tract scale", 0.9 <= measured[age]["scale"] <= 1.4,
                  f"{measured[age]['scale']:.2f}")

        check("the infant tract is the shortest",
              measured["infant"]["scale"] > measured["child"]["scale"] > measured["adult"]["scale"],
              f"{measured['infant']['scale']:.2f} > {measured['child']['scale']:.2f} > "
              f"{measured['adult']['scale']:.2f}")
        check("the adult tract is a grown one",
              abs(measured["adult"]["scale"] - 1.0) < 0.02,
              f"{measured['adult']['scale']:.3f}")

        for age in ("infant", "child", "adult"):
            f = measured[age]["formants"]
            check(f"{age} reports four formants", len(f) == 4 and all(v > 100 for v in f),
                  ", ".join(f"{v:.0f}" for v in f))
        check("formants fall as the tract lengthens",
              measured["infant"]["formants"][0] > measured["adult"]["formants"][0],
              f"F1 {measured['infant']['formants'][0]:.0f} Hz -> "
              f"{measured['adult']['formants'][0]:.0f} Hz")
        check("every formant falls together",
              all(measured["infant"]["formants"][i] > measured["adult"]["formants"][i]
                  for i in range(4)),
              "F1-F4")

        check("the infant fundamental sits in the 420-480 Hz band",
              420 <= measured["infant"]["f0"] <= 480, f"{measured['infant']['f0']:.0f} Hz")
        check("the child fundamental sits in the 290-340 Hz band",
              290 <= measured["child"]["f0"] <= 340, f"{measured['child']['f0']:.0f} Hz")
        check("the adult fundamental sits in the 210-245 Hz band",
              210 <= measured["adult"]["f0"] <= 245, f"{measured['adult']['f0']:.0f} Hz")
        check("the fundamental falls with age",
              measured["infant"]["f0"] > measured["child"]["f0"] > measured["adult"]["f0"],
              f"{measured['infant']['f0']:.0f} > {measured['child']['f0']:.0f} > "
              f"{measured['adult']['f0']:.0f}")
        check("a grown chest rings more than an infant's",
              measured["adult"]["chest"] > measured["infant"]["chest"] * 2.0,
              f"{measured['adult']['chest']:.2f} vs {measured['infant']['chest']:.2f}")

        print("\n\033[1m3. the glottal source is physiological\033[0m")
        glottal = core.call(cmd="glottal", hz=220, ms=300)
        check("the source is the LF flow", glottal.get("model") == "lf", glottal.get("model", ""))
        rate = int(glottal.get("rate", 16000))
        raw = base64.b64decode(glottal.get("pcm", ""))
        pcm = list(struct.unpack("<%dh" % (len(raw) // 2), raw))
        check("the source renders audio", len(pcm) > 2000, f"{len(pcm)} samples")
        h = [goertzel(pcm, 220.0 * k, rate) for k in (1, 2, 3, 4, 5)]
        check("harmonics roll off like a voice",
              h[0] > h[1] > h[2] > h[3] > h[4],
              " ".join(f"{v:.0f}" for v in h))
        tilt = 20.0 * math.log10(max(h[1], 1e-9) / max(h[0], 1e-9))
        check("the spectral tilt is gentle, not a buzzer",
              -12.0 < tilt < -0.5, f"H2/H1 {tilt:.1f} dB")
        peak = max(abs(v) for v in pcm) or 1
        step = max(abs(pcm[i] - pcm[i - 1]) for i in range(1, len(pcm)))
        check("the closure is smooth, not an impulse", step / peak < 0.60,
              f"max step {100.0 * step / peak:.0f}% of peak")

        print("\n\033[1m4. the cadence is human\033[0m")
        adult = measured["adult"]
        words = int(adult["last"].get("words", 0) or 0)
        spoken = float(adult["last"].get("spoken_ms", 0) or 0)
        syll = int(adult["last"].get("syllables", 0) or 0)
        check("every word was spoken", words == len(SENTENCE.replace(",", "").replace(".", "").split()),
              f"{words} words")
        check("the utterance takes real time", spoken > 0 and adult["samples"] > 0,
              f"{spoken:.0f} ms")
        per_word = spoken / max(1, words)
        check("words take at least 220 ms each", per_word >= 220.0, f"{per_word:.0f} ms/word")
        rate_syl = syll / max(0.001, spoken / 1000.0)
        check("the syllable rate is conversational", 2.3 <= rate_syl <= 3.6,
              f"{rate_syl:.2f} syllables/s ({syll} in {spoken / 1000.0:.2f}s)")
        gap = float(adult["begin"].get("word_gap_ms", 0) or 0)
        check("word pauses are 90-140 ms", 90.0 <= gap <= 140.0, f"{gap:.0f} ms")
        clause = float(adult["begin"].get("clause_gap_ms", 0) or 0)
        check("clause pauses are 250-350 ms", 250.0 <= clause <= 350.0, f"{clause:.0f} ms")
        check("pauses were actually taken",
              int(adult["last"].get("word_gaps", 0) or 0) >= words - 3
              and int(adult["last"].get("clause_gaps", 0) or 0) >= 2,
              f"{adult['last'].get('word_gaps')} word, {adult['last'].get('clause_gaps')} clause")
        plan_ms = float(adult["begin"].get("plan_ms", 0) or 0)
        check("the plan estimate matches the render",
              abs(plan_ms - spoken) < 0.35 * max(1.0, spoken),
              f"plan {plan_ms:.0f} ms vs {spoken:.0f} ms")
        check("the infant speaks slower than the adult",
              measured["infant"]["samples"] > adult["samples"],
              f"{measured['infant']['samples']} vs {adult['samples']} samples")

        print("\n\033[1m5. the dictionary is broad enough to talk\033[0m")
        lex = int(adult["begin"].get("lex_words", 0) or 0)
        check("the pronunciation lexicon has 300+ words", lex >= 300, f"{lex} words")
        begin = core.call(cmd="voice_begin",
                          text="the morning light was warm and the water was calm")
        check("an ordinary sentence plans every word", int(begin.get("plan", 0)) == 10,
              f"{begin.get('plan')} glyphs")
        ipa = begin.get("ipa", "")
        check("the tract reports its phoneme plan", len(ipa.split()) > 20, ipa[:60])
        core.call(cmd="voice_stop")
    finally:
        core.close()

    print("\n" + "-" * 62)
    if FAILS:
        print(f"\033[31m{len(FAILS)} check(s) failed: {', '.join(FAILS)}\033[0m")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
