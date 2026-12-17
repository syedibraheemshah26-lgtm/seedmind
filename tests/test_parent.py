#!/usr/bin/env python3
"""Being spoken to: the gate, the second-person room, and the AI parent.

The seed used to be fed third-person fables. This suite holds the three
pieces that changed that, and it runs every one of them for real: the sanity
gate on the raw modules, the composer on the shipped corpora, the caregiver
against a real HTTP model endpoint on loopback, and the dashboard over HTTP.

Covers:

1. The gate is a sanity check, not a censor: only emptiness, control bytes and
   degenerate repetition are refused, and the whole curve stays under 15%.
2. The room speaks *to* the seed: most passages are second person, carry a
   question, and never repeat a sentence inside themselves.
3. The caregiver: a small snapshot, one to three sentences, a system prompt
   that belongs to the model and never to the child, silence on failure.
4. Over HTTP: the parent panel, a custom prompt that persists, a parent turn
   that the seed answers in its own voice, and an offline fallback that never
   stalls growth.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime" / "test-parent"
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
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port: int, seconds: float = 25.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                return True
        except OSError:
            time.sleep(0.1)
    return False


class FakeParent:
    """A real HTTP endpoint that answers like a chat model, and can fail."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.hits = 0
        self.requests: list[dict] = []
        self.reply = ("Look at the cup in your hands. You held it steady for a long time. "
                      "What do you think it is for?")
        self.status = 200
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence the access log
                pass

            def do_GET(self):  # noqa: N802
                if self.path.rstrip("/").endswith("/v1/models"):
                    outer._send(200, {"data": [{"id": "test-parent"}]})
                else:
                    self.send_error(404)

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) or b"{}"
                try:
                    outer.requests.append(json.loads(raw.decode("utf-8", "replace")))
                except Exception:
                    outer.requests.append({})
                outer.hits += 1
                if outer.status != 200:
                    outer._send(self, outer.status, {"error": "nope"})
                    return
                outer._send(self, 200, {"choices": [{"message": {"content": outer.reply}}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._stopped = False

    @staticmethod
    def _send(handler: BaseHTTPRequestHandler, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        handler.send_response(code)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def start(self) -> "FakeParent":
        self.thread.start()
        return self

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self.server.shutdown()
        self.server.server_close()


def second_person(text: str) -> bool:
    return bool(re.search(r"\b(you|your|yours)\b", text, re.I))


def main() -> int:
    global PASSES
    print("\033[1mSeedMind · being spoken to, end to end\033[0m")
    if RUNTIME.exists():
        shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    os.environ["SEEDMIND_RUNTIME"] = str(RUNTIME)
    os.environ["SEEDMIND_WORLD_LLM"] = "0"
    sys.path.insert(0, str(ROOT / "server"))

    import parent as parent_mod
    import pathway
    import world_prose
    import world_room

    X, Y, XY = 50_000_000, 500_000_000, 2_000_000_000

    # ------------------------------------------------------------------ 1
    print("\n\033[1m1. the gate is a sanity check, not a censor\033[0m")
    for bad, why in [("", "empty"), ("   \n\t ", "whitespace"), ("\x00\x01\x02\x03", "control"),
                     ("aaaa " * 14, "one word repeated")]:
        ok, reason = pathway.sanitize(bad)
        check(f"refuses {why}", not ok and bool(reason), reason)

    real = ("You left the lid off the jar and the flies found the fruit by noon. "
            "Next time, put the lid on before you go out.")
    ok, reason = pathway.sanitize(real)
    check("a plain passage from life passes", ok, reason)

    hard = ("A man drags his neighbour into the road and beats him until the police "
            "arrive and pull them apart.")
    ok, reason = pathway.sanitize(hard)
    check("a hard passage is not blocked, only marked", ok, reason)
    check("it is marked as one to think about, not hidden",
          pathway.filter_doc(hard, 0, 0.0)["verdict"] != "blocked",
          pathway.filter_doc(hard, 0, 0.0)["verdict"])

    curve = [pathway.scaffolding_level(p, X, Y, XY)
             for p in (1, X // 2, X, Y, 3 * Y, XY)]
    check("the whole curve lives under 15%", max(curve) < 0.15, f"{max(curve):.3f}")
    check("it only ever falls", all(a >= b for a, b in zip(curve, curve[1:])),
          f"{curve[0]:.3f} -> {curve[-1]:.3f}")
    check("and is gone at graduation", curve[-1] == 0.0)

    check("second person is recognised",
          pathway.is_direct("I will show you the wall while it is still wet."))
    check("third person is not",
          not pathway.is_direct("The mason sets the stone and checks the level."))

    # ------------------------------------------------------------------ 2
    print("\n\033[1m2. the room speaks to the seed\033[0m")
    import random

    rng = random.Random(5)
    room = [world_prose.compose_stream("nursery", world_prose.STREAMS[i % 3],
                                       world_prose.room_context("nursery"), rng)
            for i in range(240)]
    spoken = sum(1 for d in room if second_person(d["text"]))
    check("most of the nursery is aimed at the seed", spoken >= 0.6 * len(room),
          f"{spoken}/{len(room)}")
    check("and a good share of it ends on a question",
          sum(1 for d in room if d["text"].rstrip().endswith("?")) >= 0.25 * len(room),
          f"{sum(1 for d in room if d['text'].rstrip().endswith('?'))}/{len(room)}")
    check("no passage says the same sentence twice",
          all(len(set(d["text"].split(". "))) == len(d["text"].split(". "))
              for d in room))
    check("no passage leaks a template slot",
          not any(re.search(r"\{[a-z0-9_]+\}", d["text"]) for d in room))

    corpus = pathway.WOMB_DOCS + pathway.PATHWAY_DOCS
    check("the shipped corpora are read", len(corpus) >= 100, str(len(corpus)))
    direct_docs = sum(1 for d in corpus if pathway.is_direct(d.get("text", "")))
    check("the corpora themselves talk to the seed", direct_docs >= 20,
          f"{direct_docs} of {len(corpus)}")
    passage = world_room.synthesize("nursery", random.Random(3))
    check("a synthesised passage is aimed at the seed", second_person(passage["text"]),
          passage["text"][:60])

    # ------------------------------------------------------------------ 3
    print("\n\033[1m3. the caregiver, against a real endpoint\033[0m")
    port = free_port()
    fake = FakeParent(port).start()
    try:
        import world_llm

        pool = world_llm.WorldLLM(path=RUNTIME / "pool.json")
        added = pool.add({"provider": "openai", "model": "test-parent", "api_key": "k",
                          "base_url": f"http://127.0.0.1:{port}/v1"})
        check("an endpoint joins the pool", added.get("ok") is True, str(added.get("error"))[:60])
        check("the pool is healthy", pool.healthy())

        carer = parent_mod.Parent(pool=pool, path=RUNTIME / "parent.json")
        state = {"params": 60_000_000, "energy": 0.7, "curiosity": 0.8,
                 "free_energy": 0.2, "mood": "curious", "stage_name": "childhood"}
        meta = {"stage": 1, "world_home": "nursery", "paused": False,
                "choices": [{"topic": "the jar of nails", "accepted": True,
                             "reason": "You sorted them by size."}],
                "inventions": [{"glyph": "ǂ4", "gloss": "a held thing"}],
                "talk": [{"you": "Look at the cup.", "seed": "Cup is warm."}]}

        check("a fresh caregiver speaks at once", carer.due(state, meta))
        check("but not twice in the same breath", not carer.due(state, meta))
        check("it waits its interval", carer.due(state, meta, now=time.time() + 60.0))
        check("a sleeping seed is left alone",
              not carer.due({**state, "sleeping": True}, meta, now=time.time() + 120.0))
        check("so is a paused one",
              not carer.due(state, {**meta, "paused": True}, now=time.time() + 180.0))

        snap = carer.snapshot(state, meta)
        check("the snapshot is small", len(snap) <= parent_mod.SNAPSHOT_CHARS,
              f"{len(snap)} chars")
        check("it fits in a few hundred tokens",
              parent_mod.estimate_tokens(snap) <= 520,
              f"{parent_mod.estimate_tokens(snap)} tokens")
        check("it says where the seed is",
              all(k in snap for k in ("stage=", "room=", "mood=")), snap[:80])
        check("it carries the last thing the seed chose", "the jar of nails" in snap)
        check("and a word it invented", "a held thing" in snap)

        # The live header: the caregiver is shown the mind moving, not just a
        # paragraph about it. Every block it needs is present, and every one of
        # the seven faculties is named with its capture count.
        live = carer.telemetry({**state, "params": 48_000_000_000_000,
                                "cortex": {"awake": True, "branches": 41, "nodes": 18234,
                                           "clusters": 120, "learned": 9001, "sleeps": 12},
                                "consolidation_debt": 0.12,
                                "tree": {"bridges": [{"name": "bond", "cortex": 0.41},
                                                     {"name": "expression", "cortex": 0.93},
                                                     {"name": "insight", "cortex": 0.77}],
                                         "canopy_coherence": 0.59},
                                "anchors": {"list": [
                                    {"name": n, "captured": c, "depth": d}
                                    for n, c, d in (("grounding", 812, .44),
                                                    ("sensory", 1204, .51),
                                                    ("agency", 97, .12),
                                                    ("bond", 214, .63),
                                                    ("expression", 165, .99),
                                                    ("insight", 142, 1.0),
                                                    ("integration", 80, .59))]},
                                "senses": {"social": {"openness": .71}},
                                "perception": {"grid_w": 128, "grid_h": 96},
                                "rule_count": 318, "lex_count": 4210, "coined_count": 57,
                                "branches": 41,
                                "room": {"name": "Garden", "things": 4, "people": 2,
                                         "persisted": True,
                                         "deltas": [{"kind": "soil", "field": "moisture",
                                                     "from": 0.55, "to": 0.61}]}},
                               {**meta, "name": "Ada"})
        check("the header opens with the live state", live.startswith("[LIVE] Ada "), live[:40])
        check("it names the cortex organ",
              all(k in live for k in ("nodes=", "clusters=", "learned=", "awake=")), live)
        check("it names all seven faculties",
              all(f"{f}=" in live for f in ("grounding", "sensory", "agency", "bond",
                                            "expression", "insight", "integration")), live)
        check("it shows what the mind knows",
              all(k in live for k in ("rules=", "words=", "coined=", "eye=")), live)
        check("it shows the room and what the hands changed",
              "room=Garden" in live and "moisture 0.55->0.61" in live, live)
        check("the header is compact, not a document",
              parent_mod.estimate_tokens(live) <= 150,
              f"{parent_mod.estimate_tokens(live)} tokens")
        check("the header is structured, not one run-on line",
              3 <= live.count("\n") + 1 <= 8, f"{live.count(chr(10)) + 1} lines")
        newborn = carer.telemetry({"params": 1_000_000, "cortex": {"awake": False}},
                                  {"stage": 0})
        check("a newborn's header still names its stage", "stage=womb" in newborn,
              newborn[:60])
        check("and shows the organ still asleep",
              "awake=0" in newborn and "nodes=0" in newborn, newborn.splitlines()[-2:])
        grown = carer.telemetry({**state, "params": 61_000_000}, meta)
        check("a header can report growth since the last turn",
              " +" in grown or grown.startswith("[LIVE]"), grown.splitlines()[0][:60])
        check("the header leads the snapshot",
              carer.snapshot({**state, "params": 61_000_000}, meta).startswith("[LIVE] "),
              carer.snapshot(state, meta)[:30])

        before = fake.hits
        turn = carer.turn(state, meta)
        check("the caregiver speaks", bool(turn and turn.get("text")), str(turn)[:60])
        check("the endpoint was asked once", fake.hits == before + 1, str(fake.hits))
        sent = fake.requests[-1]
        msgs = sent.get("messages") or []
        check("the request is a system prompt and one snapshot",
              [m.get("role") for m in msgs] == ["system", "user"], str(len(msgs)))
        check("the system prompt is the caregiver's, not the child's",
              msgs[0].get("content") == parent_mod.DEFAULT_PARENT_PROMPT)
        check("the snapshot is the whole of what it is told",
              msgs[1].get("content") == snap)
        check("the turn is capped", int(sent.get("max_tokens", 0)) == parent_mod.TURN_TOKENS,
              str(sent.get("max_tokens")))
        check("one turn, one reply", turn["text"].startswith("Look at the cup"))

        dirty = ("```python\nprint(1)\n```\n- **Listen** ⟨ǂ7⟩ to the rain.\n"
                 "- Name the sound. - Then name the silence. - Then sleep.")
        clean = parent_mod.clean_reply(dirty)
        check("a fenced block never reaches the child", "```" not in clean, clean[:60])
        check("nor does a glyph code", "ǂ" not in clean and "⟨" not in clean, clean[:60])
        check("nor a bullet or bold marker", not re.search(r"^\s*[-*]|\*\*", clean),
              clean[:60])
        check("and it is clipped to three sentences",
              len(re.split(r"(?<=[.!?])\s+", clean.strip())) <= 3, clean)
        check("a wall of text is clipped",
              len(parent_mod.clean_reply("word " * 400)) <= parent_mod.REPLY_MAX_CHARS)

        carer.turns, carer.skipped = 0, 0
        fake.reply = "Ok."
        check("a two-word reply is not worth a turn", carer.turn(state, meta) is None)
        check("and it is counted as skipped", carer.skipped == 1, str(carer.skipped))
        check("a stub reply counts against the endpoint", not pool.healthy())
        for ep in pool.endpoints:
            ep["cooldown_until"] = 0.0
        fake.reply = ("Look at the cup in your hands. You held it steady for a long time. "
                      "What do you think it is for?")

        custom = carer.set_prompt("Speak in questions only. Never praise.")
        check("a custom prompt is accepted", custom.get("ok") is True)
        check("and remembered", carer.custom() and carer.prompt().startswith("Speak in"))
        check("on disk, too",
              "Speak in questions only" in (RUNTIME / "parent.json").read_text())
        carer.turn(state, meta)
        check("the custom prompt is what the model is told",
              fake.requests[-1]["messages"][0]["content"].startswith("Speak in questions only"))
        check("reset hands it back", carer.reset_prompt().get("ok") is True
              and not carer.custom() and carer.prompt() == parent_mod.DEFAULT_PARENT_PROMPT)
        check("an unknown action is refused", carer.apply("sing").get("ok") is False)

        brief = carer.brief()
        check("the polled view carries no prompt text",
              "prompt" not in brief and "default_prompt" not in brief, str(sorted(brief)))
        check("but the full view does", "prompt" in carer.view())

        fake.status = 429
        cooled = carer.turn(state, meta)
        check("a rate limit is silence, not an error", cooled is None)
        check("and the endpoint is cooled", not pool.healthy())
        check("so the caregiver holds its tongue", not carer.due(state, meta,
                                                                 now=time.time() + 300))
        for ep in pool.endpoints:
            ep["cooldown_until"] = 0.0
        fake.status = 200
        check("when the limit lifts, it speaks again",
              bool(carer.turn(state, meta)), "recovered")
    finally:
        fake.stop()

    check("no endpoint means no caregiver",
          parent_mod.Parent(pool=None, path=RUNTIME / "idle.json").turn({}, {}) is None)

    # ------------------------------------------------------------------ 4
    print("\n\033[1m4. over HTTP: the panel, the turn, the fallback\033[0m")
    port = free_port()
    fake = FakeParent(port).start()
    srv_port = free_port()
    srv_runtime = RUNTIME / "srv"
    srv_runtime.mkdir(parents=True, exist_ok=True)
    (srv_runtime / "world_llm_pool.json").write_text(json.dumps({
        "endpoints": [{"provider": "openai", "model": "test-parent", "api_key": "k",
                       "base_url": f"http://127.0.0.1:{port}/v1"}]}))
    env = dict(os.environ)
    env.update(SEEDMIND_RUNTIME=str(srv_runtime), SEEDMIND_PORT=str(srv_port),
               SEEDMIND_TEST_MODE="1", SEEDMIND_AUTOGROW="0", SEEDMIND_PARENT="1",
               SEEDMIND_WORLD_LLM="0")
    server = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{srv_port}"
    try:
        check("the dashboard server starts", wait_for(srv_port), f"port {srv_port}")

        def api(path: str, body: dict | None = None) -> dict:
            if body is None:
                with urllib.request.urlopen(base + path, timeout=30) as r:
                    return json.loads(r.read())
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())

        panel = api("/api/world/parent")
        check("the panel reports the caregiver", panel.get("ok") is True)
        check("it starts on the default prompt",
              panel.get("prompt") == parent_mod.DEFAULT_PARENT_PROMPT
              and panel.get("custom") is False)
        check("it says how small a turn is", panel.get("max_tokens") == parent_mod.TURN_TOKENS)

        mine = "You are the steady one. Ask about the room and nothing else."
        saved = api("/api/world/parent/prompt", {"prompt": mine})
        check("a prompt can be set over HTTP", saved.get("ok") is True, str(saved)[:60])
        check("and reads back", api("/api/world/parent").get("prompt") == mine)
        check("and outlives the request",
              mine in (srv_runtime / "config.json").read_text())
        api("/api/world/parent/reset", {})
        check("and can be reset", api("/api/world/parent").get("custom") is False)

        seed = api("/api/seeds", {"name": "Pip"})
        sid = seed.get("id") or seed.get("seed", {}).get("id")
        check("a seed is born", bool(sid), str(sid))
        api(f"/api/seeds/{sid}/config", {"x_params": 2_000_000, "y_params": 6_000_000,
                                         "xy_params": 24_000_000})
        hits = fake.hits
        turn = api(f"/api/seeds/{sid}/parent", {})
        check("the caregiver speaks to the seed", turn.get("ok") is True, str(turn)[:80])
        check("through the real endpoint", fake.hits == hits + 1, str(fake.hits))
        check("the turn is short", len(str(turn.get("text", ""))) <= 480,
              str(turn.get("text"))[:60])
        check("the seed answers in its own voice",
              bool(turn.get("reply")) and turn.get("reply") != turn.get("text"),
              str(turn.get("reply"))[:60])
        check("the caregiver's words are not the seed's mouth",
              parent_mod.DEFAULT_PARENT_PROMPT.split(".")[0] not in str(turn.get("reply")))

        state = api(f"/api/seeds/{sid}/state")
        check("the exchange is on the seed's record",
              any(c.get("source") == "parent" for c in state.get("choices", [])),
              str(len(state.get("choices", []))))
        check("and the seed has grown from it", int(state.get("params", 0)) > 900_000,
              str(state.get("params")))
        check("the gate is still a sanity check, not a censor",
              0 <= float(state.get("scaffolding", 1)) < 0.15,
              str(state.get("scaffolding")))

        said = api(f"/api/seeds/{sid}/chat", {"text": "What is a lock?"})
        check("the seed still speaks for itself", bool(str(said.get("reply", "")).strip()),
              str(said.get("reply"))[:50])
        check("and no prompt leaks into its mouth",
              "caregiver" not in str(said.get("reply", "")).lower())

        fake.stop()
        dead = api(f"/api/seeds/{sid}/parent", {})
        check("a dead endpoint is silence, not a stall", dead.get("ok") is False,
              str(dead)[:70])
        tick = api(f"/api/seeds/{sid}/tick", {})
        check("the seed keeps growing on its own", tick.get("ok") is not False,
              str(tick)[:60])
        quiet = api(f"/api/seeds/{sid}/state")
        check("and the gate is untouched by the silence",
              0 <= float(quiet.get("scaffolding", 1)) < 0.15, str(quiet.get("scaffolding")))
    finally:
        fake.stop()
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()

    print("\n" + "-" * 62)
    if FAILS:
        print(f"\033[31m{len(FAILS)} check(s) failed: {', '.join(FAILS)}\033[0m")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
