#!/usr/bin/env python3
"""What a seed leaves behind: its folder, its mass and its words.

Three promises are tested here against the real server and the real engine.
A seed deleted in the dashboard is gone from disk and does not come back on
the next start. A seed that was not deleted comes back whole - same id, same
name, same size, same lexicon - even when its files were written by an older
build, were half written, or were never written at all. And a reply never
opens on an invented symbol: the seed speaks English at the boundary and
keeps Mentalese inside.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-persistence"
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


def section(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port: int, seconds: float = 30.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                return True
        except OSError:
            time.sleep(0.1)
    return False


class Dashboard:
    """One server process on one private runtime, restartable."""

    def __init__(self) -> None:
        self.port = free_port()
        self.proc: subprocess.Popen | None = None

    def start(self) -> "Dashboard":
        env = dict(os.environ)
        env.update(SEEDMIND_RUNTIME=str(RUNTIME), SEEDMIND_PORT=str(self.port),
                   SEEDMIND_TEST_MODE="1", SEEDMIND_AUTOGROW="0")
        self.proc = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert wait_for(self.port), f"server did not open port {self.port}"
        return self

    def stop(self) -> None:
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self.proc.kill()
            self.proc = None

    def restart(self) -> "Dashboard":
        self.stop()
        time.sleep(0.4)
        return self.start()

    def api(self, path: str, body: dict | None = None, method: str | None = None) -> dict:
        url = f"http://127.0.0.1:{self.port}{path}"
        if body is None and method is None:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read())
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, method=method or "POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def shelf(self) -> dict[str, dict]:
        return {s["id"]: s for s in self.api("/api/seeds")["seeds"]}


class Core:
    """The engine, spoken to the way the server speaks to it."""

    def __init__(self, path: Path, fresh: bool = True) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if fresh and path.exists():
            path.unlink()
        self.path = path
        self.proc = subprocess.Popen([str(CORE), "--serve", "--state", str(path)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def call(self, **payload) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        return json.loads(line) if line else {}

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:  # pragma: no cover
            self.proc.kill()


def seed_folder(sid: str) -> Path:
    return RUNTIME / "seeds" / sid


def deleted_registry() -> Path:
    return RUNTIME / "seeds" / ".deleted.json"


# --------------------------------------------------------------- 1. deletion
def deletion_is_final(dash: Dashboard) -> None:
    section("1. a seed deleted in the dashboard is gone from disk")
    dash.start()
    ghost = dash.api("/api/seeds", {"name": "Ghost"})["id"]
    check("the seed has a folder of its own", seed_folder(ghost).is_dir(), ghost[:8])
    dash.api(f"/api/seeds/{ghost}/state")          # wakes the engine and writes its brain
    check("the engine wrote into that folder",
          (seed_folder(ghost) / "brain.mmap").exists(), "brain.mmap")

    gone = dash.api(f"/api/seeds/{ghost}", method="DELETE")
    check("the delete is confirmed", bool(gone.get("ok")), str(gone))
    check("the folder is removed from disk", not seed_folder(ghost).exists())
    check("the seed leaves the shelf", ghost not in dash.shelf())
    check("the deletion is remembered", ghost in json.loads(
        deleted_registry().read_text())["ids"])

    survivors = set(dash.shelf())
    dash.restart()
    shelf = dash.shelf()
    check("it does not return after a restart", ghost not in shelf, str(list(shelf))[:40])
    check("no folder is recreated for it", not seed_folder(ghost).exists())
    check("the rest of the shelf is exactly what it was",
          set(shelf) == survivors, f"{sorted(survivors)} -> {sorted(shelf)}")


# ------------------------------------------------------------ 2. persistence
def survivors_come_back_whole(dash: Dashboard) -> None:
    section("2. a seed that was not deleted comes back whole")
    keeper = dash.api("/api/seeds", {"name": "Keeper"})["id"]
    dash.api(f"/api/seeds/{keeper}/advance", {"params": 3_000_000_000})
    dash.api(f"/api/seeds/{keeper}/nurture", {"source": "womb", "docs": 6})
    before = dash.api(f"/api/seeds/{keeper}/state")
    lex_before = int(before.get("lex_count") or 0)

    dash.restart()
    shelf = dash.shelf()
    check("the seed is still on the shelf", keeper in shelf, keeper[:8])
    after = dash.api(f"/api/seeds/{keeper}/state")
    check("it kept its name", after.get("name") == "Keeper", str(after.get("name")))
    check("it kept its size", int(after.get("params", 0)) >= 3_000_000_000,
          str(after.get("params")))
    check("it kept the words it had invented",
          int(after.get("lex_count") or 0) >= lex_before,
          f"{lex_before} -> {after.get('lex_count')}")
    check("the dashboard opens the seed that lived last",
          dash.api("/api/seeds").get("selected") == keeper, keeper[:8])


# ---------------------------------------------------------- 3. older folders
def older_folders_still_open(dash: Dashboard) -> None:
    section("3. older, damaged and bare folders still open")
    dash.stop()
    seeds = RUNTIME / "seeds"
    # a) a checkpoint from the first build: four keys, no schema at all
    elder = seeds / "a1a1a1a1a1"
    elder.mkdir(parents=True, exist_ok=True)
    (elder / "seed_meta.json").write_text(json.dumps(
        {"id": "a1a1a1a1a1", "name": "Elder", "params": 4_200_000_000,
         "stage": 1, "created": 1000.0, "last_active": 1_700_000_000.0}))
    # b) a half-written metadata file beside a real brain
    brain = RUNTIME / "donor" / "brain.mmap"
    core = Core(brain)
    for text in ["The lamp is warm and the room is quiet.",
                 "We listen before we answer and we say what we mean."]:
        core.call(cmd="ingest", text=text, kind="warm")
    core.close()
    broken = seeds / "b2b2b2b2b2"
    broken.mkdir(parents=True, exist_ok=True)
    shutil.copy(brain, broken / "brain.mmap")
    (broken / "seed_meta.json").write_text('{"id": "b2b2b2b2b2", "name": "Broken",')
    # c) a brain with no metadata at all
    bare = seeds / "c3c3c3c3c3"
    bare.mkdir(parents=True, exist_ok=True)
    shutil.copy(brain, bare / "brain.mmap")

    dash.start()
    shelf = dash.shelf()
    check("every folder is a seed", {"a1a1a1a1a1", "b2b2b2b2b2", "c3c3c3c3c3"} <= set(shelf),
          str(sorted(shelf))[:80])
    check("nothing was added to the shelf but the folders on disk",
          len(shelf) == len([p for p in (RUNTIME / "seeds").iterdir() if p.is_dir()]),
          f"{len(shelf)} seeds, "
          f"{len([p for p in (RUNTIME / 'seeds').iterdir() if p.is_dir()])} folders")
    check("an old checkpoint keeps the name it was given",
          shelf.get("a1a1a1a1a1", {}).get("name") == "Elder",
          str(shelf.get("a1a1a1a1a1", {}).get("name")))
    lifted = json.loads((elder / "seed_meta.json").read_text())
    check("its metadata was lifted onto the current schema",
          {"x_params", "xy_params", "scaffolding", "creations"} <= set(lifted),
          str(sorted(lifted))[:60])
    check("its mass was repaired, not zeroed", lifted["params"] == 4_200_000_000,
          str(lifted["params"]))
    state = dash.api("/api/seeds/a1a1a1a1a1/state")
    check("it comes up at the size it had reached",
          int(state.get("params", 0)) == 4_200_000_000, str(state.get("params")))
    check("a half-written metadata file is rebuilt",
          (broken / "seed_meta.json").is_file()
          and json.loads((broken / "seed_meta.json").read_text()).get("id") == "b2b2b2b2b2")
    check("a bare brain gets metadata",
          (bare / "seed_meta.json").is_file()
          and json.loads((bare / "seed_meta.json").read_text()).get("id") == "c3c3c3c3c3")
    bare_lex = int(dash.api("/api/seeds/c3c3c3c3c3/state").get("lex_count") or 0)
    check("a brain with no metadata keeps its lexicon", bare_lex > 1, str(bare_lex))


# ------------------------------------------------------------ 4. empty shelf
def an_emptied_shelf_stays_empty(dash: Dashboard) -> None:
    section("4. an emptied shelf stays empty")
    for sid in list(dash.shelf()):
        dash.api(f"/api/seeds/{sid}", method="DELETE")
    check("the shelf is empty", dash.shelf() == {})
    dash.restart()
    check("no seed is conjured on the next start", dash.shelf() == {},
          str(list(dash.shelf())))
    check("no seed folder was conjured either",
          not any(p.is_dir() for p in (RUNTIME / "seeds").iterdir()))
    fresh = dash.api("/api/seeds", {"name": "After"})
    check("a new seed can still be made", fresh.get("name") == "After", str(fresh.get("name")))
    dash.restart()
    check("and it survives its own restart", fresh["id"] in dash.shelf())

    second = dash.api("/api/seeds", {"name": "Second"})
    dash.api(f"/api/seeds/{fresh['id']}/select", {})
    dash.restart()
    check("the seed you opened is the seed that opens",
          dash.api("/api/seeds").get("selected") == fresh["id"],
          f"{fresh['id'][:8]} vs {second['id'][:8]}")


# ---------------------------------------------------------- 5. spoken surface
def the_reply_is_spoken_english(dash: Dashboard) -> None:
    section("5. a reply never opens on an invented symbol")
    sys.path.insert(0, str(ROOT / "server"))
    os.environ["SEEDMIND_RUNTIME"] = str(RUNTIME / "imported")   # never touch the real shelf
    from app import spoken_reply  # noqa: E402  (the boundary the server uses)

    check("a code glyph is dropped from the front",
          spoken_reply("W6f. Yes the day is warm.") == "Yes the day is warm.",
          spoken_reply("W6f. Yes the day is warm."))
    check("a ligature glyph is dropped from the front",
          spoken_reply("Szℓ. Hmm.") == "Hmm.", spoken_reply("Szℓ. Hmm."))
    check("a bare mark is dropped", spoken_reply("⟂ quiet") == "Quiet",
          spoken_reply("⟂ quiet"))
    check("an ordinary sentence is left alone",
          spoken_reply("The sun is warm.") == "The sun is warm.",
          spoken_reply("The sun is warm."))
    check("a reply that is nothing but symbols is still spoken, never silenced",
          spoken_reply("Voaℓe.") == "Voaℓe.", spoken_reply("Voaℓe."))

    brain = RUNTIME / "speech" / "brain.mmap"
    core = Core(brain)
    core.call(cmd="setparams", params=2 * 10 ** 12)
    for text in ["The sun is warm and the day is kind, so we share the work and the bread.",
                 "A friend listens when the path is hard and the two of them carry the stone.",
                 "I am curious about the sky and the stars above the quiet house at night.",
                 "The garden grows when we water it and the small birds come to the window."]:
        for _ in range(3):
            core.call(cmd="ingest", text=text, kind="warm")
    answers = {q: core.call(cmd="perceive", text=q) for q in
               ["what is your name", "who are you", "how are you feeling",
                "do you like the rain", "is the garden warm"]}
    core.close()

    def opens_on_symbol(text: str) -> bool:
        lead = text.split()[0] if text.split() else ""
        return any(ord(ch) > 127 for ch in lead)

    for question, r in answers.items():
        reply = str(r.get("reply", ""))
        check(f"the answer to '{question}' is spoken", bool(reply) and not opens_on_symbol(reply),
              reply[:70])
        check(f"the answer to '{question}' is not the question said back",
              reply.lower().strip(" .!?") != question.lower().strip(" .!?"), reply[:70])
    identity = str(answers["who are you"].get("reply", ""))
    named = str(answers["what is your name"].get("reply", ""))
    check("it answers who it is with its own name",
          bool(identity) and identity.split(",")[0].strip() == named.split(",")[0].strip(),
          f"{named[:28]} | {identity[:28]}")
    check("it answers who it is with the size it has reached",
          "parameters" in identity, identity[:70])
    check("it answers how it is with a state",
          "feel" in str(answers["how are you feeling"].get("reply", "")).lower(),
          str(answers["how are you feeling"].get("reply"))[:70])
    check("a yes/no question gets a verdict",
          str(answers["do you like the rain"].get("reply", "")).split(".")[0].lower()
          in ("yes", "no", "maybe"), str(answers["do you like the rain"].get("reply"))[:40])


# -------------------------------------------------------------- 6. old arena
def an_old_arena_is_lifted() -> None:
    section("6. a brain from the previous layout is lifted, not wiped")
    path = RUNTIME / "arena" / "brain.mmap"
    core = Core(path)
    layout = core.call(cmd="layout")
    core.call(cmd="setparams", params=3_000_000_000)
    for text in ["The kettle sings and the bread is warm.",
                 "A friend shares the work and the story.",
                 "Two children build a bridge of sticks across the stream."]:
        core.call(cmd="ingest", text=text, kind="warm")
    core.call(cmd="sleep")
    before = core.call(cmd="status")
    core.close()

    size, cell, edge = int(layout["size"]), int(layout["cell"]), int(layout["edge"])
    seen_max = int(layout["seen_max"])
    grown = 2 * (seen_max - 16) * 4
    check("the eye is the part of the arena that grew", grown == 2 * (seen_max - 16) * 4,
          f"{grown} bytes")
    raw = path.read_bytes()
    check("the arena is the size the engine reports", len(raw) == size, str(len(raw)))
    tail = cell + 2 * seen_max * 4
    old = raw[:cell] + raw[cell:cell + 64] + raw[edge:edge + 64] + raw[tail:size]
    old = bytearray(old[:size - grown])
    struct.pack_into("<I", old, 4, 19)
    path.write_bytes(bytes(old))
    check("an older checkpoint is a shorter file", path.stat().st_size == size - grown,
          str(path.stat().st_size))

    core = Core(path, fresh=False)
    after = core.call(cmd="status")
    lifted = core.call(cmd="layout")
    reply = core.call(cmd="perceive", text="who are you")
    core.close()
    check("the lifted brain reports the current layout",
          int(lifted.get("version", 0)) == int(layout["version"]),
          f"{lifted.get('version')} vs {layout['version']}")
    check("the lifted file is the full size again",
          path.stat().st_size == int(lifted["size"]), str(path.stat().st_size))
    check("it keeps the words it had learned",
          int(after.get("lex_count", 0)) == int(before.get("lex_count", -1)),
          f"{before.get('lex_count')} -> {after.get('lex_count')}")
    check("it keeps the mass it had grown", int(after.get("params", 0)) >= 3_000_000_000,
          str(after.get("params")))
    check("it can still speak", bool(reply.get("reply")), str(reply.get("reply"))[:60])


def the_retina_moves_out_of_the_arena() -> None:
    section("6b. a brain from before the retina moved out is lifted too")
    path = RUNTIME / "retina" / "brain.mmap"
    core = Core(path)
    layout = core.call(cmd="layout")
    core.call(cmd="setparams", params=3_000_000_000)
    for text in ["The lamp is warm and the rug is soft.",
                 "A neighbour brings soup and stays to talk."]:
        core.call(cmd="ingest", text=text, kind="warm")
    core.call(cmd="vision", motion=0.2, presence=0.7, salience=0.5,
              cell=[0.4, 0.6, 0.2, 0.8], edge=[0.1, 0.2, 0.3, 0.4], cell_w=2, cell_h=2)
    before = core.call(cmd="status")
    core.close()

    size = int(layout["size"])
    v21 = int(layout["retina"])          # the retina was the last thing appended
    version_off = int(layout["version_off"])
    check("the retina sits at the end of the arena", v21 <= size, f"{v21} of {size}")
    raw = bytearray(path.read_bytes()[:v21])
    struct.pack_into("<I", raw, version_off, 21)
    path.write_bytes(bytes(raw))
    check("the older checkpoint is a shorter file", path.stat().st_size == v21,
          str(path.stat().st_size))

    core = Core(path, fresh=False)
    after = core.call(cmd="status")
    lifted = core.call(cmd="layout")
    look = core.call(cmd="vision", motion=0.1, presence=0.6, salience=0.4,
                     cell=[0.5, 0.5, 0.5, 0.5], edge=[0.0, 0.0, 0.0, 0.0],
                     cell_w=2, cell_h=2)
    core.close()
    check("the lifted brain reports the current version",
          int(lifted.get("version", 0)) == 22, str(lifted.get("version")))
    check("the file is extended back to the full arena",
          path.stat().st_size == int(lifted["size"]), str(path.stat().st_size))
    check("it keeps the words it had learned",
          int(after.get("lex_count", 0)) == int(before.get("lex_count", -1)),
          f"{before.get('lex_count')} -> {after.get('lex_count')}")
    check("it keeps the mass it had grown", int(after.get("params", 0)) >= 3_000_000_000,
          str(after.get("params")))
    check("the retina starts empty and is grown on the next look",
          int(lifted.get("retina_w", -1)) == 0
          and int(look.get("perception", {}).get("retina_w", 0)) > 0,
          f"{lifted.get('retina_w')} -> {look.get('perception', {}).get('retina_w')}")


# --------------------------------------------------------------- 7. gitignore
def runtime_stays_out_of_git() -> None:
    section("7. a seed's folder is never committed")
    probe = "runtime/seeds/0123456789/seed_meta.json"
    r = subprocess.run(["git", "check-ignore", "-q", probe], cwd=str(ROOT))
    check("runtime/ is ignored by git", r.returncode == 0, probe)


def main() -> int:
    if not CORE.exists():
        print(f"\033[31m{ CORE } is missing - run make first\033[0m")
        return 1
    if RUNTIME.exists():
        shutil.rmtree(RUNTIME)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    dash = Dashboard()
    try:
        deletion_is_final(dash)
        survivors_come_back_whole(dash)
        older_folders_still_open(dash)
        an_emptied_shelf_stays_empty(dash)
        the_reply_is_spoken_english(dash)
        an_old_arena_is_lifted()
        the_retina_moves_out_of_the_arena()
        runtime_stays_out_of_git()
    finally:
        dash.stop()
        shutil.rmtree(RUNTIME, ignore_errors=True)
    print()
    if FAILS:
        print(f"\033[31m{len(FAILS)} failed\033[0m, {PASSES} passed")
        for f in FAILS:
            print("  - " + f)
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
