#!/usr/bin/env python3
"""The optional AI Socratic and technical tutor.

The tutor is a voice on the far side of a model endpoint. This suite pins the
restored controls and the wiring behind them:

1. The default prompt is short, plain, Socratic, and asks for one question.
2. The dashboard carries the controls: enable, pause, the prompt box, save,
   reset, and speak now, and every one of them calls a real endpoint.
3. The prompt and both switches persist in the seed's own tutor.json and
   survive a restart, and reset returns to the default.
4. A turn works with no endpoint at all (the seed asks itself a question),
   and the exchange is then *lived*: filed under the `dialogue` trunk and fed
   to the predictive core.
5. The telemetry the tutor reads is compact - roughly 120-150 tokens - and
   carries the numbers a question can be aimed at.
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
RUNTIME = ROOT / "runtime" / "test-tutor"
PY = sys.executable
sys.path.insert(0, str(ROOT / "server"))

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


def req(base: str, method: str, path: str, body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(
        base + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as res:
            return res.status, json.loads(res.read() or b"{}")
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        try:
            return exc.code, json.loads(payload or b"{}")
        except Exception:
            return exc.code, {"error": payload.decode("utf-8", "replace")}


def boot(port: int) -> tuple[subprocess.Popen, str]:
    env = dict(os.environ)
    env.update(SEEDMIND_RUNTIME=str(RUNTIME / "srv"), SEEDMIND_PORT=str(port),
               SEEDMIND_TEST_MODE="1", SEEDMIND_OFFLINE="1", SEEDMIND_AUTOGROW="0")
    proc = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("the server exited during boot")
        try:
            code, _ = req(base, "GET", "/api/health")
            if code == 200:
                return proc, base
        except Exception:
            pass
        time.sleep(0.2)
    raise RuntimeError("the server never became healthy")


def stop(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()


def main() -> int:
    print("\033[1mSeedMind tutor test\033[0m")
    import tutor as tutor_mod

    print("\n\033[1m1. the default prompt\033[0m")
    prompt = tutor_mod.DEFAULT_TUTOR_PROMPT
    words = prompt.split()
    check("it is short enough to leave room for the snapshot", len(words) <= 90,
          f"{len(words)} words")
    check("it asks for one question at a time",
          "one question or one task per turn" in prompt.lower()
          and "stop after" in prompt)
    check("it is Socratic and technical", "Socratic" in prompt and "technical" in prompt)
    check("it is aimed by the live telemetry",
          "telemetry" in prompt and "weakest domain" in prompt)
    check("it asks for plain words, not metaphor",
          "plain words" in prompt and "no metaphor" in prompt)
    check("it monitors the held-out and blind training measures",
          "held-out" in prompt and "blind" in prompt and "outside quiet" in prompt)
    check("it is told never to invent scores",
          "Never invent scores" in prompt)

    print("\n\033[1m2. the snapshot the tutor reads\033[0m")
    snapshot = tutor_mod.Tutor().snapshot(
        {"stage_name": "pathway", "params": 52_000_000, "mood": "curious",
         "free_energy": 0.42,
         "cortex": {"nodes": 48_213, "branches": 412,
                    "predict": {"loss": 5.86, "vocab": 4836, "tokens": 57_231},
                    "trunk_map": [
                        {"label": "language", "words": 1204},
                        {"label": "code", "words": 880},
                        {"label": "facts", "words": 990},
                        {"label": "dialogue", "words": 64},
                        {"label": "values", "words": 0},
                    ]}},
        {"weak_domains": ["mathematics", "code"],
         "unseen": [{"held_out_loss": 1.23, "blind_useful": 20, "blind_count": 30,
                     "outside_quiet": 8, "outside_count": 15}],
         "tutor_talk": [{"you": "What is a cache?", "seed": "It keeps copies."}]},
        {"topics": ["memory caches", "erosion"]},
    )
    tokens = int(len(snapshot.split()) * 1.35)
    check("it fits the 120-150 token budget", len(snapshot) <= tutor_mod.TELEMETRY_CHARS
          and tokens <= 160, f"{len(snapshot)} chars, about {tokens} tokens")
    check("it carries the size and the stage", "52.0M" in snapshot and "pathway" in snapshot)
    check("it names the domains that hold words, busiest first",
          snapshot.index("language=") < snapshot.index("code=")
          and "values=" not in snapshot)
    check("it carries the predictive loss", "loss=5.86" in snapshot)
    check("it names the weakest domains", "weak=mathematics,code" in snapshot)
    check("it carries the held-out training measures",
          "held-out: held_out=1.23 blind=20/30 outside_quiet=8/15" in snapshot)
    check("it carries the last exchanges", "q: What is a cache?" in snapshot)

    print("\n\033[1m3. the dashboard carries the controls\033[0m")
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    for ident in ("tutor-on", "tutor-pause", "tutor-prompt", "tutor-save",
                  "tutor-reset", "tutor-turn"):
        check(f"#{ident} exists", f'id="{ident}"' in html)
    check("the checkbox says what it does",
          "Let the tutor speak to this seed" in html)
    check("the prompt box is labelled as the model's, not the seed's",
          "instructions for the model, never for the seed" in html)
    check("the buttons are named as asked",
          ">Save prompt<" in html and ">Reset to Default<" in html and ">Speak now<" in html)
    for action in ("enable", "pause", "prompt", "reset", "turn"):
        check(f"the page calls /tutor/{action}",
              f"/tutor/${{action}}" in js or f'tutorAction("{action}"' in js)
    check("the panel is painted from the seed's state", "renderTutor(snap.tutor)" in js)
    check("a tutor turn lands in the conversation", 'kind === "tutor"' in js
          and 'role: "tutor"' in js)
    check("the prompt box is never overwritten while it is being typed in",
          "document.activeElement !== prompt" in js)
    check("the endpoint rows are painted from the same state", "renderPool(snap.tutor.pool)" in js)

    print("\n\033[1m4. it persists, and a turn is lived\033[0m")
    shutil.rmtree(RUNTIME, ignore_errors=True)
    port = free_port()
    proc, base = boot(port)
    sid = ""
    try:
        check("the server boots", True, f"port {port}")
        _, made = req(base, "POST", "/api/seeds", {"name": "Tutor"})
        sid = made["id"]
        _, first = req(base, "GET", f"/api/seeds/{sid}/tutor")
        t = first["tutor"]
        check("the seed starts with the tutor on and unpaused",
              t["enabled"] is True and t["paused"] is False)
        check("it starts on the default prompt", t["custom"] is False
              and t["prompt"] == tutor_mod.DEFAULT_TUTOR_PROMPT)
        check("the endpoint rows come with the tutor view",
              isinstance((t.get("pool") or {}).get("endpoints"), list))

        req(base, "POST", f"/api/seeds/{sid}/tutor/prompt", {"text": "Ask about pointers."})
        req(base, "POST", f"/api/seeds/{sid}/tutor/pause", {"value": True})
        _, off = req(base, "POST", f"/api/seeds/{sid}/tutor/enable", {"value": False})
        check("the switches answer with the whole view",
              off["tutor"]["paused"] is True and off["tutor"]["enabled"] is False)
        cfg_file = next((p for p in (RUNTIME / "srv").rglob("tutor.json")), None)
        check("the config lives in the seed's own tutor.json", cfg_file is not None,
              str(cfg_file))
        if cfg_file:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            check("the prompt is what was typed",
                  cfg.get("tutor_prompt") == "Ask about pointers.")
            check("the switches are written down",
                  cfg.get("tutor_enabled") is False and cfg.get("tutor_paused") is True)
        stop(proc)
        proc, base = boot(port)
        _, again = req(base, "GET", f"/api/seeds/{sid}/tutor")
        t = again["tutor"]
        check("the prompt survives a restart", t["prompt"] == "Ask about pointers.")
        check("the switches survive a restart",
              t["enabled"] is False and t["paused"] is True)
        _, reset = req(base, "POST", f"/api/seeds/{sid}/tutor/reset", {})
        check("reset returns to the default",
              reset["tutor"]["custom"] is False
              and reset["tutor"]["prompt"] == tutor_mod.DEFAULT_TUTOR_PROMPT)
        req(base, "POST", f"/api/seeds/{sid}/tutor/enable", {"value": True})

        for line in ("A cache stores copies of data so later reads are fast.",
                     "A hash table maps keys to buckets and keeps lookups constant.",
                     "Erosion moves soil downhill and leaves a valley behind."):
            req(base, "POST", f"/api/seeds/{sid}/nurture", {"text": line})
        _, before = req(base, "GET", f"/api/seeds/{sid}/state")
        tokens_before = before["cortex"]["predict"]["tokens"]
        turns_before = int(before["tutor"].get("turns") or 0)
        code, turn = req(base, "POST", f"/api/seeds/{sid}/tutor/turn", {})
        check("speak now asks the seed a question", code == 200 and bool(turn.get("text")),
              str(turn.get("text", ""))[:70])
        check("the seed answers in its own voice", bool(turn.get("reply")),
              str(turn.get("reply", ""))[:70])
        check("with no endpoint the question is its own", turn.get("local") is True)
        _, after = req(base, "GET", f"/api/seeds/{sid}/state")
        check("the turn is counted", int(after["tutor"].get("turns") or 0) == turns_before + 1,
              f"{turns_before} -> {after['tutor'].get('turns')}")
        check("the exchange is filed under the dialogue trunk",
              any(t["label"] == "dialogue" and t["words"] > 0
                  for t in after["cortex"]["trunk_map"]),
              ", ".join(f"{t['label']}={t['words']}" for t in after["cortex"]["trunk_map"]
                        if t["words"]))
        check("the exchange trains the predictive core",
              after["cortex"]["predict"]["tokens"] > tokens_before,
              f"{tokens_before} -> {after['cortex']['predict']['tokens']} tokens")
        check("the exchange is remembered for the next turn",
              any(str(r.get("you", "")).strip() for r in (after["tutor"].get("talk") or [])))
        check("the dialogue trunk is grown, not innate",
              all(t["innate"] is False for t in after["cortex"]["trunk_map"]
                  if t["label"] == "dialogue"))

        print("\n\033[1m5. the pause really pauses\033[0m")
        req(base, "POST", f"/api/seeds/{sid}/tutor/pause", {"value": True})
        _, paused = req(base, "GET", f"/api/seeds/{sid}/state")
        check("a paused tutor is not due", paused["tutor"]["paused"] is True)
        req(base, "POST", f"/api/seeds/{sid}/tutor/pause", {"value": False})
        _, live = req(base, "GET", f"/api/seeds/{sid}/state")
        check("and it can be woken again", live["tutor"]["paused"] is False)
        check("the state carries the tutor for the panel", "tutor" in live
              and "prompt" in live["tutor"])
    finally:
        stop(proc)
        shutil.rmtree(RUNTIME, ignore_errors=True)

    print("\n" + "-" * 62)
    if FAILS:
        print(f"\033[31m{len(FAILS)} check(s) failed: {', '.join(FAILS)}\033[0m")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
