#!/usr/bin/env python3
"""Live server test for the self/entity bridge (needs bin/seedmind-core).

Starts a throwaway server on a free port with a throwaway runtime and checks
the things the unit tests cannot: chat passes through the self, the lesion
switch gates real speech without losing intent, a reach-out lands in the
outbox and gets credited when answered, and everything survives a restart.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
CORE = ROOT / "bin" / "seedmind-core"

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
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def call(base: str, method: str, path: str, body=None, timeout: float = 30.0):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def start(port: int, runtime: Path):
    env = dict(os.environ)
    env.update({"SEEDMIND_RUNTIME": str(runtime), "SEEDMIND_PORT": str(port),
                "SEEDMIND_AUTOGROW": "0", "SEEDMIND_TEST_MODE": "1"})
    log = open(runtime.parent / f"entity-live-{port}.log", "ab")
    proc = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], cwd=str(ROOT), env=env,
                            stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        if proc.poll() is not None:
            break
        try:
            call(base, "GET", "/api/health", timeout=1.0)
            return proc, base, log
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            time.sleep(0.2)
    proc.terminate()
    raise RuntimeError("server did not become healthy")


def main() -> int:
    if not CORE.is_file():
        print("bin/seedmind-core missing: run `make SIMD_NATIVE=0` first")
        return 2
    tmp = Path(tempfile.mkdtemp(prefix="seedmind-entity-live-"))
    runtime = tmp / "runtime"
    runtime.mkdir()
    port = free_port()
    proc = log = None
    print("\033[1mSeedMind self — live bridge\033[0m")
    try:
        proc, base, log = start(port, runtime)
        sid = call(base, "POST", "/api/seeds", {"name": "Vesper"})["id"]
        r = call(base, "POST", f"/api/seeds/{sid}/chat", {"text": "hello Vesper, I am home"})
        ent = r.get("entity") or {}
        check("chat returns a reply through the self", isinstance(r.get("reply"), str) and bool(r["reply"]))
        check("the reply is booked as a decision with a mood",
              ent.get("decision") == 1 and bool(ent.get("mood")) and ent.get("lesion") == "none",
              f"mood {ent.get('mood')}, goal {ent.get('goal')}")

        call(base, "POST", f"/api/seeds/{sid}/entity", {"op": "lesion", "mode": "mute"})
        r2 = call(base, "POST", f"/api/seeds/{sid}/chat", {"text": "can you answer me?"})
        e2 = r2.get("entity") or {}
        check("a mute mouth sends nothing", r2.get("reply") == "" and e2.get("lesion") == "mute",
              e2.get("lesion_note", ""))
        view = call(base, "GET", f"/api/seeds/{sid}/entity")["entity"]
        last = view["decisions"][-1]
        check("the intention to answer is still recorded while mute",
              last.get("kind") == "reply" and last.get("action") == "reply" and last.get("lesion") == "mute")
        check("the failed delivery is recorded on that intention",
              (last.get("actual") or {}).get("delivered") is False)

        call(base, "POST", f"/api/seeds/{sid}/entity", {"op": "lesion", "mode": "jumble"})
        r3 = call(base, "POST", f"/api/seeds/{sid}/chat", {"text": "try speaking again"})
        check("a lesioned mouth still returns words (jumbled) and labels itself",
              r3.get("reply") != "" and (r3.get("entity") or {}).get("lesion") == "jumble",
              repr(r3.get("reply", ""))[:60])
        call(base, "POST", f"/api/seeds/{sid}/entity", {"op": "lesion", "mode": "none"})

        reach = call(base, "POST", f"/api/seeds/{sid}/entity", {"op": "reach"})
        msg = reach.get("message") or {}
        check("it can be asked to speak first, in its own voice",
              bool(reach.get("ok")) and bool(msg.get("text")), f"source {msg.get('source')}, {repr(msg.get('text', ''))[:60]}")
        view = call(base, "GET", f"/api/seeds/{sid}/entity")["entity"]
        rec = view["decisions"][-1]
        check("the reach-out is a recorded choice with a reason",
              rec.get("action") == "reach_out" and "quiet" in rec.get("reason", "")
              and rec.get("actual") is None, rec.get("reason", "")[:80])
        check("the outbox holds it and the self waits for an answer",
              view["reach_count"] == 1 and len(view["outbox"]) == 1 and view["outbox"][0]["id"] == 1)

        r4 = call(base, "POST", f"/api/seeds/{sid}/chat", {"text": "I just saw your message"})
        check("answering credits the reach-out", bool((r4.get("entity") or {}).get("answered_reach")))
        view = call(base, "GET", f"/api/seeds/{sid}/entity")["entity"]
        done = next(d for d in reversed(view["decisions"]) if d.get("action") == "reach_out")
        check("answered is counted and stored on the choice",
              view["reach_answered"] == 1 and (done.get("actual") or {}).get("reward", 0) > 0,
              f"reward {done.get('actual', {}).get('reward')}")
        before = {"tick": view["tick"], "reach_count": view["reach_count"],
                  "reach_answered": view["reach_answered"], "outbox": len(view["outbox"])}

        proc.terminate()
        proc.wait(timeout=15)
        log.close()
        proc, base, log = start(port, runtime)
        after = call(base, "GET", f"/api/seeds/{sid}/entity")["entity"]
        now_v = {"tick": after["tick"], "reach_count": after["reach_count"],
                 "reach_answered": after["reach_answered"], "outbox": len(after["outbox"])}
        check("the self survives a server restart",
              all(now_v[k] == before[k] for k in before) and after["outbox"][0]["text"] == msg["text"],
              f"{before} -> {now_v}")
        r5 = call(base, "POST", f"/api/seeds/{sid}/chat", {"text": "welcome back"})
        check("the seed still speaks after the restart", bool(r5.get("reply")))
    except Exception as exc:
        check("live bridge test ran without exception", False, f"{type(exc).__name__}: {exc}")
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log is not None:
            try:
                log.close()
            except OSError:
                pass
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    if FAILS:
        print(f"\033[31m{len(FAILS)} failed:\033[0m " + "; ".join(FAILS))
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
