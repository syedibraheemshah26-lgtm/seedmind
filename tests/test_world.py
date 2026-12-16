#!/usr/bin/env python3
"""Living World, subconscious reading and heard prosody, end to end.

Drives the real world module, the real C engine and the real server over HTTP.
Nothing is mocked: passages are composed or read from the shipped corpora, the
engine decides focus vs background on its own, and the seed hears synthesised
human contours through its general audio stream.
"""
from __future__ import annotations

import json
import os
import random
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
RUNTIME = ROOT / "runtime" / "test-world"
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


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    def __init__(self, base: str) -> None:
        self.base = base

    def req(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as res:
                return res.status, json.loads(res.read() or b"{}")
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            try:
                parsed = json.loads(payload or b"{}")
            except Exception:
                parsed = {"error": payload.decode("utf-8", "replace")}
            return exc.code, parsed


class Core:
    """The real engine, driven the way the server drives it."""

    def __init__(self, state: Path) -> None:
        self.proc = subprocess.Popen(
            [str(CORE), "--state", str(state), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )

    def call(self, **kw) -> dict:
        assert self.proc.stdin and self.proc.stdout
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
    print("\033[1mSeedMind living world test\033[0m")
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)

    print("\n\033[1m1. build\033[0m")
    proc = subprocess.run(["make"], cwd=ROOT, capture_output=True, text=True)
    check("make succeeds", proc.returncode == 0, f"exit {proc.returncode}")
    check("core binary exists", CORE.is_file())
    if FAILS:
        return 1

    print("\n\033[1m2. the world opens with the seed\033[0m")
    os.environ["SEEDMIND_RUNTIME"] = str(RUNTIME)
    sys.path.insert(0, str(ROOT / "server"))
    import world_room  # noqa: E402

    x, y, xy = 50_000_000, 500_000_000, 1_500_000_000
    check("a womb seed lives only in the nursery",
          world_room.unlocked_ids(1_000_000, x, y, xy) == ["nursery"],
          str(world_room.unlocked_ids(1_000_000, x, y, xy)))
    check("childhood opens the backyard",
          "backyard" in world_room.unlocked_ids(x + 1, x, y, xy))
    check("the academy opens the open world",
          "open_world" in world_room.unlocked_ids(y + 1, x, y, xy))
    check("graduation opens everything",
          len(world_room.unlocked_ids(xy, x, y, xy)) == 4)
    # The gate is a sanity check, not a censor: even in the womb it refuses
    # only what is not language, and the curve never exceeds the ceiling.
    check("screening starts at the sanity ceiling, not at a censor",
          abs(world_room.screening(1_000_000, x, y, xy) - world_room.SANITY_CEILING) < 1e-6
          and world_room.SANITY_CEILING < 0.15,
          f"{world_room.screening(1_000_000, x, y, xy):.3f}")
    check("screening fades to nothing by graduation",
          world_room.screening(xy, x, y, xy) < 0.02,
          f"{world_room.screening(xy, x, y, xy):.3f}")
    check("the depth it carries rises with growth",
          world_room.depth_for(1_000_000, x, y, xy) <
          world_room.depth_for(xy, x, y, xy))
    nxt = world_room.next_unlock(1_000_000, x, y, xy)
    check("the next region is named with its distance",
          bool(nxt) and str(nxt.get("name", "")).startswith("Backyard")
          and nxt.get("need", 0) > 0, str(nxt))

    print("\n\033[1m3. composed and corpus passages\033[0m")
    rng = random.Random(11)
    texts = [world_room.synthesize("nursery", rng)["text"] for _ in range(200)]
    check("200 composed passages are all different", len(set(texts)) == 200,
          f"{len(set(texts))}/200 unique")
    check("composed passages read like prose", all(60 <= len(t) <= 2600 for t in texts[:50]))
    for region in ("nursery", "backyard", "open_world"):
        doc = world_room.synthesize(region, random.Random(3))
        lo, hi = world_room.REGION_BY_ID[region]["depth"]
        check(f"{region} passage sits inside its depth band",
              lo - 1e-6 <= doc["depth"] <= hi + 1e-6,
              f"{doc['depth']} in {lo}..{hi}")

    room = world_room.WorldRoom(root=RUNTIME / "world-unit")
    room.set_online(False)
    added = room.harvest("nursery", 30)
    check("a region can be stocked", added >= 20, f"{added} passages")
    corpus = [e for e in room.entries if e["source"] == "corpus"]
    check("the shipped corpora feed the world", len(corpus) > 0, f"{len(corpus)} corpus passages")
    if corpus:
        check("corpus passages are real human prose", len(corpus[0]["text"]) > 120,
              corpus[0]["text"][:48])
    doc = room.take({"params": 1_000_000, "curiosity": 0.5, "free_energy": 0.2}, [])
    check("the seed can take a passage from the world", bool(doc) and bool(doc["text"]))
    window = [e["fp"] for e in room.entries]
    again = room.take({"params": 1_000_000}, window)
    check("nothing is offered twice inside the dedup window",
          again is None or again["fp"] not in window,
          "fresh" if again else "nothing left")
    check("the world reports its regions", len(room.view({"params": 1_000_000,
                                                          "x_params": x, "y_params": y,
                                                          "xy_params": xy})["regions"]) == 4)

    print("\n\033[1m4. heard prosody\033[0m")
    pcm_a = world_room.sketch_pcm(21)
    pcm_b = world_room.sketch_pcm(22)
    check("a contour is synthesised", len(pcm_a) == 16000 * 2.4 * 2, f"{len(pcm_a)} bytes")
    check("contours differ from each other", pcm_a != pcm_b)
    shape = world_room.analyse_prosody(pcm_a, 16000)
    check("pitch is found in the human range", 70 <= shape["pitch"] <= 400,
          f"{shape['pitch']} Hz")
    check("pitch span is measured", shape["span"] > 0.5, f"{shape['span']} st")
    check("cadence is measured", shape["cadence"] > 0.2, f"{shape['cadence']}/s")
    check("silence has no pitch", world_room.analyse_prosody(b"\x00" * 32000, 16000)["pitch"] == 0.0)

    print("\n\033[1m5. the engine decides: attention or background\033[0m")
    core = Core(RUNTIME / "world.brain")
    try:
        novel = ("The heron waited at the harbour wall until the tide turned, then walked "
                 "the shallows for shrimp while the ferry unloaded crates of oranges.")
        r = core.call(cmd="ingest", text=novel)
        check("a new passage earns attention", r.get("mode") == "focus",
              f"mode {r.get('mode')} drive {r.get('drive')}")
        check("attention produces a reply", bool(r.get("reply")))
        r2 = core.call(cmd="ingest", text=novel)
        check("the same passage the second time is background", r2.get("mode") == "absorb",
              f"mode {r2.get('mode')} novelty {r2.get('novelty')}")
        st = core.call(cmd="status")
        check("subconscious reading is counted", int(st.get("absorbed_docs", 0)) >= 1,
              f"{st.get('absorbed_docs')} docs, {st.get('absorbed_tokens')} tokens")
        before = int(st.get("absorbed_tokens", 0))
        core.call(cmd="absorb", text="Masons test a brick by tapping it and listening for a ring.")
        st2 = core.call(cmd="status")
        check("absorbed tokens keep accruing",
              int(st2.get("absorbed_tokens", 0)) > before,
              f"{before} -> {st2.get('absorbed_tokens')}")
        r3 = core.call(cmd="ingest",
                       text="The kiln runs at 1200 degrees, the clay dries for 3 days, "
                            "and 7 crates fit on the cart.")
        total = int(core.call(cmd="status").get("numbers", 0))
        check("numbers are understood as magnitude", total >= 3, f"numbers {total}")
        lex = core.call(cmd="lexicon", limit=400)
        numeric = [e for e in lex.get("lexicon", []) if float(e.get("num", -1)) >= 0]
        check("the lexicon holds number senses", len(numeric) >= 1, f"{len(numeric)} entries")

        print("\n\033[1m6. heard prosody reaches the seed\033[0m")
        frames = 0
        for i in range(3):
            piece = world_room.sketch_pcm(40 + i)
            r = core.call(cmd="audio", pcm=__import__("base64").b64encode(piece[:32000]).decode(),
                          rate=16000, source="general")
            frames = int(r["audio"].get("general_frames", 0))
        check("the general stream hears the contours", frames >= 3, f"{frames} frames")
        st = core.call(cmd="status")
        check("the seed learned a pitch centre from them",
              float(st.get("general_pitch", 0)) > 0, f"{st.get('general_pitch')} Hz")
        check("the bond voiceprint stayed untouched", int(st.get("bond_frames", 0)) == 0)
    finally:
        core.close()

    print("\n\033[1m7. the server drives the world\033[0m")
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env.update({
        "SEEDMIND_PORT": str(port),
        "SEEDMIND_RUNTIME": str(RUNTIME / "server"),
        "SEEDMIND_AUTOGROW": "0",
        "SEEDMIND_TEST_MODE": "1",
        "SEEDMIND_SENSORS": "off",
        "SEEDMIND_WEB_FIXTURES": "1",
        "PYTHONUNBUFFERED": "1",
    })
    server = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    client = Client(base)
    try:
        up = wait_health(client, server)
        check("server answers /api/health", up)
        if not up:
            return 1
        code, created = client.req("POST", "/api/seeds", {"name": "Wanderer"})
        sid = created.get("id")
        check("seed created", code == 200 and bool(sid))

        code, snap = client.req("GET", f"/api/seeds/{sid}/state")
        world = snap.get("world", {})
        check("state carries the living world", code == 200 and bool(world.get("regions")))
        check("a womb seed sees only the nursery",
              [r["id"] for r in world["regions"] if r["unlocked"]] == ["nursery"],
              str([r["id"] for r in world["regions"] if r["unlocked"]]))
        check("the world starts with nothing held", int(world.get("entries", 0)) == 0)
        check("external sources start off", world.get("online") is False)

        code, r = client.req("POST", f"/api/seeds/{sid}/world", {})
        check("a deliberate visit reads one passage", code == 200 and r.get("ok") is True,
              str(r.get("reason", ""))[:60])
        check("the visit names what it met", bool(r.get("passage", {}).get("title")),
              r.get("passage", {}).get("title", "")[:40])
        code, snap = client.req("GET", f"/api/seeds/{sid}/state")
        check("the visit is counted", int(snap["world"].get("visits", 0)) >= 1,
              f"{snap['world'].get('visits')} visits")
        check("the passage appears in the choice log",
              any(str(c.get("source", "")).startswith("world:")
                  for c in snap.get("choices", [])),
              str([c.get("source") for c in snap.get("choices", [])][-3:]))

        code, r = client.req("POST", f"/api/seeds/{sid}/world_online", {"online": True})
        check("external sources can be turned on", code == 200 and r["world"]["online"] is True)
        client.req("POST", f"/api/seeds/{sid}/world_online", {"online": False})
        code, snap = client.req("GET", f"/api/seeds/{sid}/state")
        check("external sources can be turned off", snap["world"]["online"] is False)

        for _ in range(4):
            client.req("POST", f"/api/seeds/{sid}/nurture", {"source": "auto", "docs": 8})
        code, snap = client.req("GET", f"/api/seeds/{sid}/state")
        world = snap["world"]
        check("the world stocks itself as the seed lives", int(world.get("entries", 0)) > 40,
              f"{world.get('entries')} passages")
        check("most of what it meets comes from the world",
              int(world.get("visits", 0)) >= 20, f"{world.get('visits')} encounters")
        check("attention and background are both counted",
              int(world.get("focused", 0)) + int(world.get("absorbed", 0)) >= 20,
              f"{world.get('focused')} focused, {world.get('absorbed')} absorbed")
        check("every encounter was classified",
              int(world.get("focused", 0)) + int(world.get("absorbed", 0))
              == int(world.get("visits", 0)),
              f"{world.get('focused')} + {world.get('absorbed')} vs {world.get('visits')}")
        check("the dedup window stays distinct",
              int(snap.get("feed_window", 0)) == int(snap.get("feed_window_unique", 0)),
              f"{snap.get('feed_window_unique')}/{snap.get('feed_window')}")
        check("the world stays small on disk", float(world.get("disk_mb", 99)) < 40,
              f"{world.get('disk_mb')} MB")
        check("engine RAM stays under 100 MB",
              0 < int(snap.get("rss_kb", 0)) < 100 * 1024,
              f"{int(snap.get('rss_kb', 0)) / 1024:.1f} MB")
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except Exception:
            server.kill()

    print("\n\033[1m8. the seed hears a contour while it lives\033[0m")
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env.update({
        "SEEDMIND_PORT": str(port),
        "SEEDMIND_RUNTIME": str(RUNTIME / "server-live"),
        "SEEDMIND_AUTOGROW": "1",
        "SEEDMIND_TICK": "0.05",
        "SEEDMIND_TEST_MODE": "1",
        "SEEDMIND_SENSORS": "off",
        "SEEDMIND_WEB_FIXTURES": "1",
        "PYTHONUNBUFFERED": "1",
    })
    server = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    client = Client(base)
    try:
        up = wait_health(client, server)
        check("server answers /api/health", up)
        if not up:
            return 1
        code, created = client.req("POST", "/api/seeds", {"name": "Listener"})
        sid = created.get("id")
        deadline = time.time() + 30
        heard = 0
        frames = 0
        while time.time() < deadline:
            code, snap = client.req("GET", f"/api/seeds/{sid}/state")
            pros = snap.get("world", {}).get("prosody", {})
            heard = int(pros.get("clips", 0)) + int(pros.get("sketches", 0))
            frames = int(snap.get("general_frames", 0) or 0)
            if heard >= 1 and frames > 0:
                break
            time.sleep(0.5)
        check("the seed hears a contour while it lives", heard >= 1, f"{heard} contours")
        check("the heard contour reaches its ear", frames > 0, f"{frames} frames")
        check("the learned pitch is reported", float(snap.get("general_pitch", 0) or 0) > 0,
              f"{snap.get('general_pitch')} Hz")
        check("hearing never touches the bond", int(snap.get("proprio", {})
                                                    .get("bond_resonance", 0) or 0) == 0)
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
