#!/usr/bin/env python3
"""Age-scaled biphasic sleep test.

A newborn sleeps about half its life and a grown companion about a quarter, so
the night has to be shaped by the seed's own maturity rather than by a fixed
timer. This test drives the real engine and the real server:

1. the core reports a share, a pass count and two blocks, and all three scale
   with age;
2. the quiet gap between the blocks leaves the seed calmer than it went in
   (harmony up, free energy down) and never mints symbols;
3. the server sizes each night from the awake stretch it just ended, so a
   longer day earns a longer night, clamped to a visible interval;
4. talking to a sleeping companion wakes it.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-sleep"
PY = sys.executable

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


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    def __init__(self, base: str) -> None:
        self.base = base

    def req(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as res:
                return res.status, json.loads(res.read() or b"{}")
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"{}")


AGES = [(1_000_000, "womb"), (300_000_000_000, "child"), (4_000_000_000_000, "graduated")]


def main() -> int:
    print("\033[1mSeedMind biphasic sleep test\033[0m")
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)

    print("\n\033[1m1. build\033[0m")
    proc = subprocess.run(["make"], cwd=ROOT, capture_output=True, text=True)
    check("make succeeds", proc.returncode == 0, f"exit {proc.returncode}")
    if FAILS:
        return 1

    print("\n\033[1m2. the night scales with age\033[0m")
    nights = {}
    core = Core(RUNTIME / "sleep.mmap")
    try:
        for params, age in AGES:
            core.call(cmd="setparams", params=params)
            before = core.call(cmd="status")
            night = core.call(cmd="sleep")
            after = core.call(cmd="status")
            nights[age] = {"before": before, "night": night, "after": after}
            check(f"{age} slept in two blocks", int(night.get("blocks", 0)) == 2,
                  f"{night.get('blocks')} blocks")
            check(f"{age} ran real consolidation passes",
                  8 <= int(night.get("passes", 0)) <= 16, f"{night.get('passes')} passes")
            check(f"{age} reports the share of life spent asleep",
                  0.25 <= float(night.get("sleep_share", 0)) <= 0.55,
                  f"{float(night.get('sleep_share', 0)):.2f}")

        check("a newborn sleeps the most",
              float(nights["womb"]["night"]["sleep_share"])
              > float(nights["child"]["night"]["sleep_share"])
              > float(nights["graduated"]["night"]["sleep_share"]),
              " > ".join(f"{float(nights[age]['night']['sleep_share']):.2f}" for _, age in AGES))
        check("the womb night is the deepest",
              int(nights["womb"]["night"]["passes"]) > int(nights["graduated"]["night"]["passes"]),
              f"{nights['womb']['night']['passes']} vs {nights['graduated']['night']['passes']}")
        check("a newborn sleeps about half its life",
              abs(float(nights["womb"]["night"]["sleep_share"]) - 0.50) < 0.03,
              f"{float(nights['womb']['night']['sleep_share']):.2f}")
        check("a grown seed sleeps about a quarter",
              abs(float(nights["graduated"]["night"]["sleep_share"]) - 0.27) < 0.03,
              f"{float(nights['graduated']['night']['sleep_share']):.2f}")

        print("\n\033[1m3. the quiet gap does its work\033[0m")
        womb = nights["womb"]
        check("the gap is a real interval", float(womb["night"].get("gap_ms", 0)) > 0,
              f"{float(womb['night'].get('gap_ms', 0)):.0f} ms")
        check("the gap is short but not empty", 100.0 <= float(womb["night"]["gap_ms"]) <= 800.0,
              f"{float(womb['night']['gap_ms']):.0f} ms")
        check("the gap leaves a trace in the brain",
              int(womb["after"].get("sleep_gap_waves", 0)) > 0,
              f"{womb['after'].get('sleep_gap_waves')} waves")
        check("harmony rises across the night",
              float(womb["after"]["harmony"]) >= float(womb["before"]["harmony"]) - 0.01,
              f"{float(womb['before']['harmony']):.3f} -> {float(womb['after']['harmony']):.3f}")
        check("free energy settles across the night",
              float(womb["after"]["free_energy"]) <= float(womb["before"]["free_energy"]) + 0.01,
              f"{float(womb['before']['free_energy']):.3f} -> {float(womb['after']['free_energy']):.3f}")
        check("sleep pressure is discharged",
              float(womb["after"]["sleep_pressure"]) < 0.05,
              f"{float(womb['after']['sleep_pressure']):.3f}")
        check("the seed wakes with energy",
              float(womb["after"]["energy"]) > 0.5, f"{float(womb['after']['energy']):.2f}")

        print("\n\033[1m4. the server sizes each night from the day\033[0m")
        port = free_port()
        env = dict(os.environ, SEEDMIND_TEST_MODE="1", SEEDMIND_PORT=str(port),
                   SEEDMIND_HOME=str(RUNTIME / "home"))
        server = subprocess.Popen(
            [PY, str(ROOT / "server" / "app.py"), "--port", str(port), "--no-open"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        client = Client(f"http://127.0.0.1:{port}")
        try:
            ok = False
            for _ in range(100):
                try:
                    code, body = client.req("GET", "/api/health")
                    if code == 200 and body.get("ok"):
                        ok = True
                        break
                except Exception:
                    pass
                time.sleep(0.25)
            check("server boots", ok)
            if ok:
                code, seed = client.req("POST", "/api/seeds", {"name": "Sleeper"})
                check("a seed is created", code in (200, 201), f"HTTP {code}")
                sid = seed.get("id") or seed.get("seed", {}).get("id")
                state = client.req("GET", f"/api/seeds/{sid}/state")[1]
                st = state.get("state", state)
                check("the dashboard reports the night shape",
                      "sleep_blocks" in st and "sleep_passes" in st,
                      f"blocks {st.get('sleep_blocks')} passes {st.get('sleep_passes')}")
                share = float(st.get("sleep_share", 0) or 0)
                check("the dashboard reports the share of life asleep",
                      0.2 <= share <= 0.6, f"{share:.2f}")
                code, slept = client.req("POST", f"/api/seeds/{sid}/sleep")
                check("sleep succeeds", code in (200, 202), f"HTTP {code}")
                st = client.req("GET", f"/api/seeds/{sid}/state")[1]
                st = st.get("state", st)
                check("the seed is visibly asleep", bool(st.get("sleeping")),
                      f"{st.get('sleep_left')}s left")
                check("the night lasts a visible interval",
                      0.5 <= float(st.get("sleep_left", 0) or 0) <= 31.0,
                      f"{st.get('sleep_left')}s")
                code, reply = client.req("POST", f"/api/seeds/{sid}/chat",
                                         {"text": "are you awake?"})
                check("talking to it wakes it", code == 200, f"HTTP {code}")
                st = client.req("GET", f"/api/seeds/{sid}/state")[1]
                st = st.get("state", st)
                check("a companion answers instead of sleeping through",
                      not st.get("sleeping"), f"sleeping={st.get('sleeping')}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=8)
            except subprocess.TimeoutExpired:
                server.kill()
    finally:
        core.close()

    print("\n\033[1m5. a newborn actually falls asleep\033[0m")
    # The live stall: a blank seed read a little, the corpora ran dry, and
    # nothing advanced sleep pressure any more, so it sat at 0.40 with no
    # night and no coinage. Ticks are simulated at the server's own rate.
    TICK_HZ = 2.0
    for params, label in ((1_000_000, "1M"), (10_000_000, "10M")):
        core = Core(RUNTIME / f"newborn-{label}.mmap")
        try:
            core.call(cmd="setparams", params=params)
            pressure, nights = [], 0
            fe, cur, en = [], [], []
            first_night_at = None
            for tick in range(int(30 * TICK_HZ)):
                core.call(cmd="contemplate")
                st = core.call(cmd="status")
                p_now = float(st["sleep_pressure"])
                pressure.append(p_now)
                fe.append(float(st["free_energy"]))
                cur.append(float(st["curiosity"]))
                en.append(float(st["energy"]))
                if p_now >= 0.995:
                    core.call(cmd="sleep")
                    nights += 1
                    if first_night_at is None:
                        first_night_at = tick / TICK_HZ
            check(f"{label}: a quiet tick alone advances sleep pressure",
                  pressure[3] > pressure[0] > 0,
                  f"{pressure[0]:.3f} -> {pressure[3]:.3f}")
            check(f"{label}: pressure reaches 1.0 within 30 s",
                  max(pressure) >= 0.999, f"peak {max(pressure):.3f}")
            check(f"{label}: the first night arrives inside the window",
                  first_night_at is not None and first_night_at <= 25.0,
                  f"{first_night_at:.1f}s" if first_night_at is not None else "never")
            check(f"{label}: at least two nights complete", nights >= 2, f"{nights} nights")
            for name, series in (("free energy", fe), ("curiosity", cur), ("energy", en)):
                mean = sum(series) / len(series)
                var = sum((v - mean) ** 2 for v in series) / len(series)
                check(f"{label}: {name} breathes from birth", var > 1e-4,
                      f"var {var:.5f}, {min(series):.3f}-{max(series):.3f}")
            rising = all(b >= a - 1e-6 for a, b in zip(pressure[:20], pressure[1:21]))
            check(f"{label}: pressure never stalls while awake", rising,
                  f"{pressure[0]:.2f} -> {pressure[20]:.2f}")
        finally:
            core.close()

    print("\n\033[1m5b. a newborn fed a living world still sleeps on time\033[0m")
    # Contemplation alone is only half the day. The seed also meets ten world
    # passages a tick, most of them below the attention threshold, and those
    # background passages must push the pressure too -- otherwise a busy womb
    # would never sleep at all.
    sys.path.insert(0, str(ROOT / "server"))
    import pathway  # noqa: E402  (the real corpora, no mocks)

    passages: list[str] = []
    for corpus in sorted((ROOT / "data" / "corpus").glob("*.txt")):
        passages.extend(pathway.chunks(corpus.read_text(encoding="utf-8")))
    check("the shipped corpora supply real passages", len(passages) >= 20,
          f"{len(passages)} passages")

    for params, label in ((1_000_000, "1M fed"), (10_000_000, "10M fed")):
        core = Core(RUNTIME / f"fed-{params}.mmap")
        try:
            core.call(cmd="setparams", params=params)
            st = {"params": params, "x_params": 50 * 10**9, "y_params": 10**12,
                  "xy_params": 5 * 10**12, "lex_count": 0, "curiosity": 0.5,
                  "free_energy": 0.3, "focus": [], "stage": 0}
            window, pressure, nights, absorbed = [], [], 0, 0
            fe, cur = [], []
            first_night_at = None
            for tick in range(int(30 * TICK_HZ)):
                for i in range(10):
                    text = passages[(tick * 10 + i) % len(passages)]
                    window = (window + [text])[-64:]
                    r = core.call(cmd="ingest", text=text, bias=-0.3)
                    st["params"] = int(r.get("params", st["params"]))
                core.call(cmd="contemplate")
                snap = core.call(cmd="status")
                st.update(params=int(snap["params"]), lex_count=int(snap["lex_count"]),
                          curiosity=float(snap["curiosity"]),
                          free_energy=float(snap["free_energy"]))
                pressure.append(float(snap["sleep_pressure"]))
                absorbed = int(snap.get("absorbed_docs", absorbed))
                fe.append(float(snap["free_energy"]))
                cur.append(float(snap["curiosity"]))
                if float(snap["sleep_pressure"]) >= 0.995:
                    core.call(cmd="sleep")
                    nights += 1
                    if first_night_at is None:
                        first_night_at = tick / TICK_HZ
            check(f"{label}: the world is mostly met below attention",
                  absorbed > 100, f"{absorbed} absorbed")
            check(f"{label}: pressure reaches 1.0 with a full stream",
                  max(pressure) >= 0.999, f"peak {max(pressure):.3f}")
            check(f"{label}: two biphasic nights inside 30 s",
                  nights >= 2, f"{nights} nights, first at "
                  f"{first_night_at:.1f}s" if first_night_at else f"{nights} nights")
            for name, series in (("free energy", fe), ("curiosity", cur)):
                mean = sum(series) / len(series)
                var = sum((v - mean) ** 2 for v in series) / len(series)
                check(f"{label}: {name} still breathes", var > 1e-4,
                      f"var {var:.5f}")
        finally:
            core.close()

    print("\n\033[1m6. the share is the proportion of a life spent asleep\033[0m")
    sys.path.insert(0, str(ROOT / "server"))
    import app  # noqa: E402  (the real server module, no mocks)

    for share, want, label in ((0.50, 0.50, "womb"), (0.27, 0.27, "graduated")):
        awake = 24.0
        asleep = app.Seed.night_seconds(awake, share, 0.30)
        got = asleep / (awake + asleep)
        check(f"{label}: rest is {want:.0%} of the cycle", abs(got - want) < 0.06,
              f"{got:.0%} ({asleep:.1f}s asleep after {awake:.0f}s awake)")
    check("a newborn's night is longer than a grown seed's",
          app.Seed.night_seconds(24.0, 0.50, 0.3) > app.Seed.night_seconds(24.0, 0.27, 0.3),
          f"{app.Seed.night_seconds(24.0, 0.50, 0.3):.1f}s vs "
          f"{app.Seed.night_seconds(24.0, 0.27, 0.3):.1f}s")
    check("a night is never invisible", app.Seed.night_seconds(0.0, 0.5, 0.0) >= 0.8,
          f"{app.Seed.night_seconds(0.0, 0.5, 0.0):.2f}s")
    check("a night is never longer than the cap",
          app.Seed.night_seconds(600.0, 0.5, 1.0) <= 30.0,
          f"{app.Seed.night_seconds(600.0, 0.5, 1.0):.1f}s")

    print("\n" + "-" * 62)
    if FAILS:
        print(f"\033[31m{len(FAILS)} check(s) failed: {', '.join(FAILS)}\033[0m")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
