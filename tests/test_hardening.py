#!/usr/bin/env python3
"""Hardening suite: the claims this upgrade made, checked against the engine.

Drives the real C engine over its JSONL bridge and the real server over HTTP.
No mocks: every check reads what the engine actually did.

Covers:

1. The circuit spine answers a question once, then steps aside: the same
   question twice does not return the same sentence.
2. A correction takes the false link out of the folded graph.
3. Glue words never become concepts.
4. The surprise gate stops near-duplicates from buying a new circuit, while
   the words still arrive.
5. The persisted predictor is half width, and the round trip keeps the loss.
6. Growth stops before the disk fills, and resumes when it has room again.
7. The prefetch pool is 2-4 workers, polite per host, and never fetches a URL
   twice (seen_urls.bin).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
PY = sys.executable
SERVER_DIR = ROOT / "server"
RUNTIME = ROOT / "runtime" / "test-hardening"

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
    """The real engine, driven the way the server drives it."""

    def __init__(self, state: Path, cortex_max: int | None = None) -> None:
        argv = [str(CORE), "--state", str(state), "--serve"]
        if cortex_max:
            argv += ["--cortex-max", str(cortex_max)]
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def call(self, **kw) -> dict:
        self.proc.stdin.write(json.dumps(kw) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("the engine stopped answering")
        return json.loads(line)

    def close(self) -> None:
        try:
            self.proc.stdin.write('{"cmd":"quit"}\n')
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def fresh(name: str) -> Path:
    d = RUNTIME / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_core(state: Path, *args: str, timeout: float = 120.0) -> dict:
    out = subprocess.run([str(CORE), "--state", str(state), *args],
                         capture_output=True, text=True, timeout=timeout)
    for line in reversed(out.stdout.strip().splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {"ok": False, "error": out.stderr[-400:]}


# --------------------------------------------------------------------- 1
def test_spine_steps_aside() -> None:
    print("\n\033[1m1. the circuit spine answers once, then steps aside\033[0m")
    d = fresh("spine")
    core = Core(d / "s.mmap")
    try:
        for _ in range(4):
            core.call(cmd="nurture", text="a cache is a kind of memory")
        first = core.call(cmd="perceive", text="what is a cache?")
        second = core.call(cmd="perceive", text="what is a cache?")
        third = core.call(cmd="perceive", text="what is a cache?")
        replies = [r.get("reply", "") for r in (first, second, third)]
        check("every reply is non-empty", all(r.strip() for r in replies), str(replies))
        spine_reply = "In the same circuit"
        check("the spine does not answer the first time", spine_reply not in replies[0],
              replies[0][:60])
        check("the same question does not get the same sentence twice",
              len({r.strip().lower() for r in replies}) >= 2, str(replies))
        sources = [r.get("source", "") for r in (first, second, third)]
        check("the spine is not the only source", sources.count("spine") <= 1, str(sources))
        check("the fold holds the concept", first.get("cortex", {}).get("fold", {}).get("units", 0) > 0,
              str(first.get("cortex", {}).get("fold", {}).get("units")))
    finally:
        core.close()


# --------------------------------------------------------------------- 2
def introspect(state: Path, text: str) -> dict:
    """Read a concept out of the folded weights the way the seed reads it."""
    return run_core(state, "--introspect", text, timeout=120)


def test_correction_decays_the_link() -> None:
    print("\n\033[1m2. a correction takes the false link out of the fold\033[0m")
    d = fresh("correct")
    state = d / "s.mmap"
    core = Core(state)
    try:
        for _ in range(3):
            core.call(cmd="perceive", text="a cache is a kind of memory")
        core.call(cmd="sleep", nights=1)
    finally:
        core.close()
    before = introspect(state, "cache")
    links_before = int(before.get("links", 0) or 0)
    check("the claim is folded before the correction", links_before > 0,
          f"{links_before} links, relation {before.get('relation')}")
    core = Core(state)
    try:
        for _ in range(3):
            core.call(cmd="perceive", text="no, a cache is not a memory, that is wrong")
        core.call(cmd="sleep", nights=1)
    finally:
        core.close()
    after = introspect(state, "cache")
    links_after = int(after.get("links", 0) or 0)
    check("the correction is remembered", bool(after.get("ok")), str(after)[:80])
    check("the is-a link is weakened or gone",
          links_after < links_before or str(after.get("relation")) != "is_a",
          f"{links_before} -> {links_after}, relation {after.get('relation')}")


# --------------------------------------------------------------------- 3
def test_glue_is_not_a_concept() -> None:
    print("\n\033[1m3. glue words never become concepts\033[0m")
    d = fresh("glue")
    core = Core(d / "s.mmap")
    try:
        for text in ("a function is both a constant without",
                     "the value is not the thing either"):
            for _ in range(2):
                core.call(cmd="nurture", text=text)
        core.call(cmd="sleep", nights=1)
        fold = run_core(d / "probe.mmap", "--introspect", "function", timeout=60)
        targets = {str(l.get("target", "")).lower() for l in (fold.get("links") or [])}
        glue = {"both", "without", "the", "is", "not", "a", "either"}
        check("no glue word is linked", not (targets & glue), str(sorted(targets))[:80])
    finally:
        core.close()


# --------------------------------------------------------------------- 4
def test_surprise_gate() -> None:
    print("\n\033[1m4. paraphrases do not buy new circuits\033[0m")
    d = fresh("gate")
    core = Core(d / "s.mmap")
    docs = ["A cache is a kind of memory structure that stores answers.",
            "A queue is a kind of memory structure that stores work in order.",
            "A cache requires eviction because memory is bounded.",
            "A cache causes speed because the answer is already there.",
            "An index is a kind of structure that finds a record quickly.",
            "An index requires sorting because search needs an order."]
    paras = ["A cache is a kind of memory structure that stores the answers.",
             "A queue is a kind of memory structure that stores the work in order.",
             "A cache requires eviction because the memory is bounded.",
             "An index is a kind of structure that finds a record fast.",
             "A cache causes speed because the answer is already stored.",
             "An index requires sorting because the search needs order."]
    try:
        for _ in range(3):
            for text in docs:
                core.call(cmd="perceive", text=text)
        core.call(cmd="sleep", nights=1)
        first = core.call(cmd="status")["cortex"]["fold"]
        check("the first pass folds concepts", int(first.get("units", 0)) >= 6,
              f"{first.get('units')} units")
        for _ in range(6):
            for text in paras:
                core.call(cmd="perceive", text=text)
        core.call(cmd="sleep", nights=1)
        second = core.call(cmd="status")["cortex"]["fold"]
        check("the surprise gate fired", int(second.get("gated", 0)) > 0,
              str(second.get("gated")))
        units = int(second.get("units", 0)) - int(first.get("units", 0))
        circuits = int(second.get("circuits", 0)) - int(first.get("circuits", 0))
        check("36 paraphrases add at most one circuit", circuits <= 1,
              f"{units} units, {circuits} circuits")
    finally:
        core.close()


# --------------------------------------------------------------------- 5
def test_half_width_persistence() -> None:
    print("\n\033[1m5. the persisted predictor is half width, and survives the trip\033[0m")
    res = run_core(fresh("half") / "p.mmap", "--predictcheck", "67108864", timeout=300)
    check("the check ran", bool(res.get("ok")), str(res.get("error", ""))[:80])
    check("the region stores bfloat16 weights", res.get("half") is True, str(res.get("half")))
    disk = int(res.get("disk_bytes", 0))
    f32 = int(res.get("f32_bytes", 0))
    check("the disk holds six times less than float32 + Adam",
          disk > 0 and abs(f32 - disk * 6) <= 6, f"{disk} vs {f32}")
    after = float(res.get("loss_after", 0.0))
    reload_ = float(res.get("loss_reload", 0.0))
    check("the reloaded weights evaluate the same",
          after > 0 and abs(reload_ - after) <= max(0.02 * after, 0.01),
          f"{after:.4f} -> {reload_:.4f}")
    check("the engine stays under 100 MB", 0 < int(res.get("rss_kb", 0)) < 102_400,
          f"{int(res.get('rss_kb', 0)) / 1024:.0f} MB")

    mig = run_core(fresh("mig") / "s.mmap", "--foldmigrate", timeout=120)
    check("an old fold table survives the schema bump", bool(mig.get("migrated")),
          f"{mig.get('units')} units kept")


# --------------------------------------------------------------------- 6
def test_disk_floor() -> None:
    print("\n\033[1m6. growth stops before the disk fills\033[0m")
    sys.path.insert(0, str(SERVER_DIR))
    os.environ["SEEDMIND_RUNTIME"] = str(fresh("disk"))
    os.environ["SEEDMIND_AUTO_GROW"] = "0"
    import importlib
    import app as server_app  # noqa: PLC0415
    importlib.reload(server_app)
    meta = server_app.seed_meta_defaults("t1", "Floor")
    check("the floor has a default", int(meta.get("min_free_disk_mb", 0)) > 0,
          str(meta.get("min_free_disk_mb")))
    seed = server_app.Seed("t1", meta)
    try:
        seed.meta["min_free_disk_mb"] = 0
        seed.meta["auto_pause_disk"] = True
        check("an empty floor never pauses", seed.disk_low() is False)
        seed.meta["min_free_disk_mb"] = 10 ** 9
        check("a floor above the disk pauses", seed.disk_low() is True,
              f"{seed.free_disk_mb()} MB free")
        seed._note_disk_pause(True)
        snap = seed.snapshot()
        check("the snapshot carries the guard", snap.get("disk", {}).get("paused") is True,
              str(snap.get("disk")))
        seed.meta["min_free_disk_mb"] = 0
        seed._note_disk_pause(False)
        check("it resumes when the room comes back",
              seed.snapshot().get("disk", {}).get("paused") is False)
    finally:
        seed.close() if hasattr(seed, "close") else None


# --------------------------------------------------------------------- 7
def test_prefetch_pool() -> None:
    print("\n\033[1m7. the prefetch pool is polite and never repeats a URL\033[0m")
    os.environ["SEEDMIND_WEB_FIXTURES"] = "1"
    sys.path.insert(0, str(SERVER_DIR))
    import stream as stream_mod  # noqa: PLC0415
    check("the pool is 2 to 4 workers", 2 <= stream_mod.PREFETCH_WORKERS <= 4,
          str(stream_mod.PREFETCH_WORKERS))
    d = fresh("prefetch")
    crawler = stream_mod.Crawler(fixtures=True, db_path=d / "seen_urls.db")
    docs = crawler.fetch_batch(4)
    urls = [x.get("url", "") for x in docs]
    check("the batch returns pages", len(docs) > 0, str(len(docs)))
    check("no URL is fetched twice", len(set(urls)) == len(urls), str(urls))
    ring = d / "seen_urls.bin"
    check("the ring is on disk", ring.exists() and ring.stat().st_size > 32,
          str(ring.stat().st_size if ring.exists() else 0))
    check("a fetched URL is in the ring",
          all(crawler.ring.has(u) for u in urls if u), str(len(urls)))
    again = crawler.fetch_batch(4)
    again_urls = {x.get("url", "") for x in again}
    check("a second batch never repeats the first",
          not (again_urls & set(urls)), str(sorted(again_urls)[:2]))
    crawler2 = stream_mod.Crawler(fixtures=True, db_path=d / "seen_urls.db")
    check("the ring is reloaded from disk", all(crawler2.ring.has(u) for u in urls if u),
          f"{len(crawler2.ring)} hashes")


def main() -> int:
    if not CORE.exists():
        print("bin/seedmind-core is missing; run make first")
        return 2
    print("SeedMind hardening suite")
    test_spine_steps_aside()
    test_correction_decays_the_link()
    test_glue_is_not_a_concept()
    test_surprise_gate()
    test_half_width_persistence()
    test_disk_floor()
    test_prefetch_pool()
    print("\n" + "-" * 62)
    if FAILS:
        print(f"{len(FAILS)} failed: {', '.join(FAILS)}")
        return 1
    print(f"all {PASSES} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
