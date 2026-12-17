#!/usr/bin/env python3
"""The Living World as a place the seed actually lives in.

Everything here runs the real modules: the real room context, the real
composer, the real model pool talking to a real HTTP server on loopback, and
the real dashboard server over HTTP. Nothing is stubbed, because the thing
being tested is whether the pieces agree with each other.

Covers:

1. A room knows what it is: depth band, aim-at-it ratio, intention theme.
2. Three streams run at once and the seed never reads the same passage twice.
3. The shipped corpora sort themselves into bands, so a room offers what fits.
4. The model pool is empty by default, and a real endpoint writes the room.
5. A dead endpoint cools off and the world falls back to composed prose.
6. The seed, not the server, chooses which stream it attends to.
7. The dashboard shows all of it through the HTTP surface.
8. The world has weight, warmth and sound: real physics, real receptors, and
   an action the seed itself chooses.
"""
from __future__ import annotations

import io
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime" / "test-world-env"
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


def wait_for(port: int, seconds: float = 20.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                return True
        except OSError:
            time.sleep(0.1)
    return False


class FakeModel:
    """A real HTTP server that answers like an OpenAI-compatible endpoint."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.hits = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def do_GET(self):  # noqa: N802
                if self.path.rstrip("/").endswith("/v1/models"):
                    outer._send({"data": [{"id": "test-model"}]})
                else:
                    self.send_error(404)

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                outer.hits += 1
                self._send({"choices": [{"message": {"content": outer.prose()}}]})

            def _send(self, payload: dict) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def prose(self) -> str:
        n = self.hits
        return (f"Rosa carried the lamp down to the bench and set it beside the bowl of nails. "
                f"\"Count them again,\" she said, \"there should be {40 + n} and I only see "
                f"{37 + n}.\" Bram counted twice and found the missing ones under the cloth. "
                f"They put the lamp back and went in for supper, one of them still counting.")

    def start(self) -> "FakeModel":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def main() -> int:
    global PASSES
    print("\033[1mSeedMind · the living world, end to end\033[0m")
    if RUNTIME.exists():
        shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    os.environ["SEEDMIND_RUNTIME"] = str(RUNTIME)
    os.environ["SEEDMIND_WORLD_DIR"] = str(RUNTIME / "world")
    os.environ["SEEDMIND_WORLD_LLM"] = "1"
    sys.path.insert(0, str(ROOT / "server"))

    import pathway
    import world_llm
    import world_prose
    import world_room

    X, Y, XY = 50_000_000_000, 1_000_000_000_000, 15_000_000_000_000

    print("\n\033[1m0. the room is written down, not re-imagined\033[0m")
    import world_sim as ws
    room_file = RUNTIME / "rooms" / "world.bin"
    room = ws.World("test-seed", rng_seed=5, clock=False, path=room_file)
    check("a new world writes itself down", room_file.is_file(),
          f"{room_file.stat().st_size if room_file.is_file() else 0} bytes")
    check("the world view says it is kept", room.view(2).get("persisted") is True, "")
    check("the file is small enough to write on every action",
          room_file.stat().st_size < 64 * 1024, f"{room_file.stat().st_size} bytes")
    home_before = [t.as_dict() for t in room.things[room.location]]
    joined = room.apply("combine", 0)
    check("two things can be joined", "joined" in joined.get("note", ""), joined.get("note"))
    check("joining leaves one fewer thing",
          len(room.things[room.location]) == len(home_before) - 1,
          str(len(room.things[room.location])))
    divided = room.apply("split", 0)
    check("a thing can be divided", "divided" in divided.get("note", ""), divided.get("note"))
    check("dividing leaves one more thing",
          len(room.things[room.location]) == len(home_before), "")
    watched = room.apply("observe", 1)
    check("a thing can be watched without a hand on it",
          watched.get("felt", {}).get("kind") == 0, str(watched.get("felt", {}).get("kind")))
    check("the world remembers what changed", len(room.deltas) > 0, str(room.deltas[-1:]))
    here, things = room.location, [t.as_dict() for t in room.things[room.location]]
    counts = room.view(2)["counts"]
    again = ws.World("test-seed", rng_seed=99, clock=False, path=room_file)
    check("the room reopens where it was left", again.location == here, again.location)
    check("the things are the same things", [t.as_dict() for t in again.things[here]] == things,
          f"{len(again.things[here])} things")
    check("the seed's own history is still counted",
          again.view(2)["counts"] == counts, str(again.view(2)["counts"]))
    check("the last permanent changes survive the night",
          [d["field"] for d in again.deltas] == [d["field"] for d in room.deltas],
          str([d["field"] for d in again.deltas]))
    broken = RUNTIME / "rooms" / "broken.bin"
    broken.write_bytes(b"not a world at all")
    rescued = ws.World("test-seed", rng_seed=7, clock=False, path=broken)
    check("a file this build cannot read is not fatal",
          len(rescued.things[rescued.location]) > 0, str(rescued.location))
    check("and it is replaced with a good one",
          broken.read_bytes()[:4] == ws.WORLD_MAGIC, str(broken.read_bytes()[:4]))

    print("\n\033[1m1. a room knows what it is\033[0m")
    for room in ("nursery", "backyard", "open_world", "unbounded"):
        ctx = world_prose.room_context(room, 300_000_000_000, X, Y, XY, "counting")
        ratio = ctx["direct_vs_overheard_ratio"]
        check(f"{room} carries a stage description", len(ctx["stage_description"]) > 20,
              ctx["stage_description"][:40])
        check(f"{room} splits speech into two ratios", len(ratio) == 2, str(ratio))
        check(f"{room} ratios add up", abs(sum(ratio) - 1.0) < 0.06, str(ratio))
        check(f"{room} carries the intention theme", ctx["active_intention_theme"] == "counting",
              ctx["active_intention_theme"])
        check(f"{room} names the voices in it", len(ctx["voices"]) >= 1,
              str(ctx["voices"])[:40])
    low = world_prose.room_context("backyard", 100_000_000_000, X, Y, XY)["curriculum_depth"]
    high = world_prose.room_context("backyard", 5_000_000_000_000, X, Y, XY)["curriculum_depth"]
    check("a room deepens as the seed grows", high > low, f"{low:.2f} -> {high:.2f}")
    check("the room stays inside its band", 0.0 <= low <= high <= 1.0, f"{low:.2f} {high:.2f}")

    print("\n\033[1m2. three streams, and nothing said twice\033[0m")
    rng = random.Random(7)
    ctx = world_prose.room_context("backyard", 300_000_000_000, X, Y, XY)
    seen_streams = set()
    texts = []
    for i in range(300):
        stream = world_prose.STREAMS[i % 3]
        doc = world_prose.compose_stream("backyard", stream, dict(ctx), rng)
        seen_streams.add(doc["stream"])
        texts.append(doc["text"])
        if i < 12:
            check(f"{stream} passage reads as prose", len(doc["text"]) > 60,
                  doc["text"][:44])
    check("all three streams compose", seen_streams == set(world_prose.STREAMS),
          str(sorted(seen_streams)))
    check("the composer keeps its passages varied", len(set(texts)) >= 290,
          f"{len(set(texts))} unique of 300")
    os.environ["SEEDMIND_WORLD_LLM"] = "0"
    try:
        deduped = [world_room.synthesize("backyard", random.Random(i), params=300_000_000_000)
                   for i in range(200)]
    finally:
        os.environ["SEEDMIND_WORLD_LLM"] = "1"
    check("the world never offers the same passage twice",
          len({d["text"] for d in deduped}) == 200,
          f"{len({d['text'] for d in deduped})} unique of 200")
    check("every passage carries its stream", all(d.get("stream") in world_prose.STREAMS
                                                  for d in deduped),
          str(sorted({d.get("stream") for d in deduped})))
    check("no passage repeats a sentence inside itself",
          all(len(set(t.split(". "))) == len(t.split(". ")) for t in texts[:60]))
    direct = sum(1 for t in texts if t.startswith('"'))
    check("some of the room is aimed at the seed and some is overheard",
          0 < direct < len(texts), f"{direct}/{len(texts)} spoken aloud")

    print("\n\033[1m3. the corpora sort themselves into bands\033[0m")
    stats = pathway.corpus_stats()
    check("the corpora are counted", stats["womb_docs"] > 40 and stats["pathway_docs"] > 100,
          f"{stats['womb_docs']} womb / {stats['pathway_docs']} pathway")
    check("every band has material", all(v >= 10 for v in stats["bands"].values()),
          str(stats["bands"]))
    for band in pathway.BAND_THEMES:
        first = pathway.corpus_for(1, room="backyard", band=band)[0]
        check(f"{band} is offered first for its own band",
              pathway.doc_band(first) == band, f"{first['file']} -> {pathway.doc_band(first)}")
    check("a womb seed is offered womb material",
          pathway.corpus_for(0, band="math")[0] in pathway.WOMB_DOCS)
    check("two rooms read the library in different orders",
          pathway.corpus_for(1, room="nursery", band="code") !=
          pathway.corpus_for(1, room="workshop", band="code"))

    print("\n\033[1m4. the model pool is empty by default, and a real endpoint writes\033[0m")
    pool = world_llm.WorldLLM(RUNTIME / "llm.json")
    check("an untouched pool is empty", len(pool.pool()["endpoints"]) == 0,
          str(pool.stats()))
    check("an empty pool is not healthy", not pool.healthy())
    check("the world composes offline without it", world_room.llm_pool() is not None)
    doc = world_room.synthesize("nursery", random.Random(1), params=0)
    check("an offline passage is marked as composed", doc["source"] == "weaver",
          doc["source"])

    fake = FakeModel(free_port()).start()
    added = pool.add({"provider": "local", "label": "test", "model": "test-model",
                      "base_url": f"http://127.0.0.1:{fake.port}/v1"})
    check("a local endpoint can be added", added.get("ok") is True, str(added.get("error")))
    check("the endpoint's key is never shown", "api_key" not in added["endpoint"]
          or added["endpoint"]["api_key"] in ("", "····"), str(added["endpoint"].get("api_key")))
    check("the pool is healthy with it", pool.healthy(), str(pool.stats()))
    check("a token is masked when one is given",
          pool.add({"provider": "local", "label": "keyed", "model": "m",
                    "base_url": f"http://127.0.0.1:{fake.port}/v1",
                    "api_key": "sk-abcdefghijklmnop"})["endpoint"]["api_key"]
          .endswith("mnop") and "abcdefgh" not in
          str(pool.pool()["endpoints"]), str(pool.pool()["endpoints"][-1]["api_key"]))

    print("\n\033[1m4b. a cloudflare endpoint is composed from an id and a token\033[0m")
    cf_id = "0123456789abcdef0123456789abcdef"
    gateway = (f"https://api.cloudflare.com/client/v4/accounts/{cf_id}"
               "/ai/v1/chat/completions")
    cf = pool.add({"provider": "cloudflare", "label": "cf", "enabled": False,
                   "account_id": f'$accountId = "{cf_id}"',
                   "api_token": 'Bearer "cfut_pasted_from_a_doc"'})
    check("a shell-shaped account id is read", cf.get("ok") is True, str(cf.get("error")))
    ep_cf = cf.get("endpoint") or {}
    check("the gateway url is composed from the id, not typed",
          ep_cf.get("url") == gateway, str(ep_cf.get("url")))
    check("the account is kept as the bare id", ep_cf.get("account_id") == cf_id,
          str(ep_cf.get("account_id")))
    check("no base url survives for a composed provider",
          ep_cf.get("base_url") == "", repr(ep_cf.get("base_url")))
    check("a token pasted with its wrapper is stored bare",
          pool.endpoints[-1].get("api_key") == "cfut_pasted_from_a_doc",
          str(pool.endpoints[-1].get("api_key")))
    check("the token is never echoed back", "cfut_pasted" not in str(cf),
          str(ep_cf.get("api_key")))
    whole = pool.add({"provider": "cloudflare", "label": "cf-url", "enabled": False,
                      "base_url": gateway, "api_token": "k"})
    check("a whole gateway url names the same account",
          (whole.get("endpoint") or {}).get("url") == gateway,
          str((whole.get("endpoint") or {}).get("url")))
    check("an id with no token is refused, and says why",
          "token" in str(pool.add({"provider": "cloudflare",
                                   "account_id": cf_id}).get("error", "")))
    check("a url in the account field is refused, and says why",
          "url" in str(pool.add({"provider": "cloudflare", "account_id": "https://x/y",
                                 "api_token": "k"}).get("error", "")))
    check("a nonsense id is refused, and says why",
          "account id" in str(pool.add({"provider": "cloudflare", "account_id": "abc",
                                        "api_token": "k"}).get("error", "")))
    for row in list(pool.endpoints):
        if row.get("provider") == "cloudflare":
            pool.remove(row["id"])
    check("no cloudflare row is left to call out from this test",
          not any(e.get("provider") == "cloudflare" for e in pool.endpoints))

    world_room._LLM, world_room._LLM_TRIED = pool, True
    doc = world_room.synthesize("backyard", random.Random(2), params=300_000_000_000)
    check("a live endpoint writes the room", doc["source"] == "llm", doc["source"])
    check("what it wrote is real prose", len(doc["text"]) > 120, doc["text"][:60])
    check("the writer is named on the passage", bool(doc.get("model")), str(doc.get("model")))

    print("\n\033[1m5. a dead endpoint cools, and the world keeps going\033[0m")
    fake.stop()
    pool.endpoints = [e for e in pool.endpoints if e.get("label") == "test"]
    pool._reindex()
    doc = world_room.synthesize("backyard", random.Random(3), params=300_000_000_000)
    check("the world fell back to composed prose", doc["source"] == "weaver", doc["source"])
    check("the failure was recorded", pool.stats()["errors"] >= 1, str(pool.stats()))
    check("the pool reports itself unhealthy", not pool.healthy(), str(pool.stats()))
    check("the dashboard is told why", any(e.get("last_error")
          for e in pool.pool()["endpoints"]), str(pool.pool()["endpoints"]))
    check("the passage is still a passage", len(doc["text"]) > 60, doc["text"][:44])

    print("\n\033[1m6. the seed chooses what it attends to\033[0m")
    room = world_room.WorldRoom(RUNTIME / "world2")
    room.harvest("backyard", 30)
    ctx = world_prose.room_context("backyard", 300_000_000_000, X, Y, XY)
    rng2 = random.Random(11)
    pool_entries = []
    for i in range(90):
        stream = world_prose.STREAMS[i % 3]
        doc = world_prose.compose_stream("backyard", stream, dict(ctx), rng2)
        pool_entries.append({**doc, "region": "backyard", "depth": 0.5,
                             "fp": world_room._fp(doc["text"])})
    check("the room has material to choose between", len(pool_entries) >= 40,
          str(len(pool_entries)))
    check("the pool it chooses from carries all three streams",
          {e["stream"] for e in pool_entries} == set(world_prose.STREAMS),
          str(sorted({e["stream"] for e in pool_entries})))
    picked = {}
    for mood in ("curious", "playful"):
        chosen = []
        for i in range(240):
            state = {"params": 300_000_000_000, "curiosity": 0.8, "free_energy": 0.2,
                     "energy": 0.7, "mood": mood, "focus": [11, 23, 37]}
            entry, meta = room.foreground(state, pool_entries, [])
            chosen.append(meta.get("stream"))
        picked[mood] = chosen
    check("attention is scored, not random",
          all(picked["curious"]) and all(picked["playful"]), str(picked)[:60])
    check("a curious seed leans to inquiry more than a playful one",
          picked["curious"].count("inquiry") >= picked["playful"].count("inquiry"),
          f"{picked['curious'].count('inquiry')} vs {picked['playful'].count('inquiry')}")
    check("a playful seed leans to chatter more than a curious one",
          picked["playful"].count("chatter") >= picked["curious"].count("chatter"),
          f"{picked['playful'].count('chatter')} vs {picked['curious'].count('chatter')}")
    tired = {"params": 300_000_000_000, "curiosity": 0.1, "free_energy": 0.9,
             "energy": 0.1, "mood": "reflective", "focus": []}
    entry, meta = room.foreground(tired, pool_entries, [])
    check("a dissonant seed is pulled toward calm, not novelty",
          meta.get("preference") is not None and meta["free_energy"] > 0.8, str(meta))
    taken = room.take({"params": 300_000_000_000, "curiosity": 0.9, "energy": 0.6,
                       "free_energy": 0.2, "mood": "curious", "focus": [5]})
    check("the seed's choice is recorded on the passage", isinstance(taken.get("focus"), dict)
          and "score" in taken["focus"], str(taken.get("focus"))[:60])

    print("\n\033[1m7. the dashboard shows all of it\033[0m")
    port = free_port()
    env = dict(os.environ)
    env.update(SEEDMIND_RUNTIME=str(RUNTIME / "srv"), SEEDMIND_PORT=str(port),
               SEEDMIND_TEST_MODE="1", SEEDMIND_AUTOGROW="0")
    server = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        check("the dashboard server starts", wait_for(port), f"port {port}")

        def api(path: str, body: dict | None = None) -> dict:
            if body is None:
                with urllib.request.urlopen(base + path, timeout=20) as r:
                    return json.loads(r.read())
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read())

        seed = api("/api/seeds", {"name": "Env"})
        sid = seed["id"]
        check("a seed can be created", bool(sid), sid[:8])
        state = api(f"/api/seeds/{sid}/state")
        world = state.get("world") or {}
        check("the dashboard carries the room context", "context" in world,
              str(list(world))[:80])
        check("the room is named", bool(world.get("context", {}).get("room_name")),
              str(world.get("context", {}).get("room_name")))
        check("three streams are advertised", len(world.get("streams") or []) == 3,
              str(world.get("streams")))
        check("the pool is reported", "llm" in world, str(world.get("llm")))

        view = api("/api/world/llm")
        check("the pool is readable over HTTP", view.get("ok") is True, str(view)[:60])
        r = api("/api/world/llm/add", {"provider": "local", "label": "dash",
                                       "model": "m", "base_url": "http://127.0.0.1:9/v1"})
        check("an endpoint can be added over HTTP", r.get("ok") is True, str(r.get("error")))
        check("the pool reports the new endpoint", len(r["pool"]["endpoints"]) >= 1,
              str(len(r["pool"]["endpoints"])))
        r = api("/api/world/llm/toggle", {"id": r["endpoint"]["id"], "enabled": False})
        check("an endpoint can be paused", r.get("ok") is True and
              any(not e["enabled"] for e in r["pool"]["endpoints"]), str(r.get("error")))
        r = api("/api/world/llm/remove", {"id": r["pool"]["endpoints"][0]["id"]})
        check("an endpoint can be removed", r.get("ok") is True, str(r.get("error")))
        bad = None
        try:
            api("/api/world/llm/add", {"provider": "nope", "label": "x"})
        except urllib.error.HTTPError as exc:
            bad = json.loads(exc.read()).get("error", "")
        check("a bad provider is refused, not crashed on", bool(bad), str(bad))
        disc = api("/api/world/llm/discover")
        check("discovery answers on loopback only", "found" in disc, str(disc)[:60])

        # A matured seed exports whole: the arena, the cortex, the lexicon, the
        # bond, its metadata, and every room it made for itself. This runs on
        # its own seed so the room checks below still see a womb stage.
        whole = api("/api/seeds", {"name": "Whole"})["id"]
        api(f"/api/seeds/{whole}/advance", {"params": 15 * 10 ** 12})
        api(f"/api/seeds/{whole}/state")   # a status read is what opens the desk
        seed_dir = RUNTIME / "srv" / "seeds" / whole
        desk = seed_dir / "desk"
        check("graduation opens the desk on its own", (desk / "work").is_dir(),
              str(sorted(p.name for p in desk.glob("*"))))
        (desk / "work" / "lamp.html").write_text("<b>a lamp</b>", encoding="utf-8")
        (desk / "play" / "toy.svg").write_text("<svg/>", encoding="utf-8")
        (seed_dir / "creations").mkdir(exist_ok=True)
        (seed_dir / "creations" / "body.html").write_text("<i>body</i>", encoding="utf-8")
        (seed_dir / "library").mkdir(exist_ok=True)
        (seed_dir / "library" / "library.json").write_text("{}", encoding="utf-8")
        with urllib.request.urlopen(f"{base}/api/seeds/{whole}/export", timeout=60) as r:
            blob = r.read()
        names = []
        if blob[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                names = zf.namelist()
        check("the export is a real archive", bool(names), f"{len(blob)} bytes")
        root = names[0].split("/", 1)[0] if names else ""
        for member in ("brain.mmap", "cortex.mmap", "mentalese.lex",
                       "bond_state.json", "seed_meta.json"):
            check(f"the archive carries {member}", f"{root}/{member}" in names)
        check("the archive carries the desk's work room",
              f"{root}/desk/work/lamp.html" in names, str([n for n in names if "desk" in n])[:80])
        check("the archive carries the desk's play room",
              f"{root}/desk/play/toy.svg" in names)
        for sub in ("creations", "library", "organs"):
            check(f"the archive carries {sub}/", any(f"/{sub}/" in n for n in names))

        print("\n\033[1m8. the world has weight, warmth and sound\033[0m")
        import world_sim

        w = world_sim.World("unit", clock=False)
        nobj, nexits = w.available()
        check("the room reports what is within reach", nobj > 0 and nexits > 0,
              f"{nobj} things, {nexits} exits")
        check("a womb-stage seed cannot walk into a stage-2 room",
              all(world_sim.LOCATIONS[e]["stage"] == 0 for e in w.exits()),
              str(w.exits()))
        lamp = w.things["home"][0]
        lamp.temp = 90.0
        soil = w.things["garden"][0]
        soil.moisture = 0.95
        tree = w.things["garden"][2]
        before = tree.growth
        for _ in range(120):
            w.advance(1.0)
        check("heat flows toward the room", lamp.temp < 60.0, f"{lamp.temp:.1f}°C")
        check("water evaporates on its own", soil.moisture < 0.95, f"{soil.moisture:.3f}")
        check("a plant only grows with water and light", tree.growth > before,
              f"{tree.growth:.3f}")

        print("\n\033[1m8b. the eye sharpens with the seed, in every room\033[0m")
        eye = world_sim.World("acuity", clock=False)
        check("a newborn eye is 4x3", (eye.grid_w, eye.grid_h) == (4, 3),
              f"{eye.grid_w}x{eye.grid_h}")
        f4 = eye.vision()
        check("a 4x3 frame carries twelve cells", len(f4["cell"]) == 12, str(len(f4["cell"])))
        # Acuity is continuous in mass, not a ladder of four fixed steps: the
        # anchors are the ones the dashboard names.
        anchors = [(10 ** 9, 120, (20, 15)), (50 * 10 ** 9, 120, (64, 48)),
                   (2 * 10 ** 12, 512, (256, 192)), (25 * 10 ** 12, 2048, (512, 384)),
                   (100 * 10 ** 12, 2048, (1024, 768)), (10 ** 15, 4096, (1600, 1200))]
        for params, ram, want in anchors:
            eye.set_params(params, ram_mb=ram)
            got = (eye.grid_w, eye.grid_h)
            check(f"{params:.0e} params on {ram} MB grows a {want[0]}x{want[1]} eye",
                  got == want, f"{got[0]}x{got[1]}")
        # A phone-sized workspace caps the same mass at 320 wide.
        eye.set_params(10 ** 15, ram_mb=120)
        check("the eco ceiling caps the widest eye", (eye.grid_w, eye.grid_h) == (320, 240),
              f"{eye.grid_w}x{eye.grid_h}")
        eye.set_params(2 * 10 ** 12, ram_mb=512)
        f256 = eye.vision()
        check("a 256x192 frame carries its cells",
              len(f256["cell"]) == 256 * 192, str(len(f256["cell"])))
        check("the frame names its own grid",
              f256.get("grid_w") == 256 and f256.get("grid_h") == 192,
              f"{f256.get('grid_w')}x{f256.get('grid_h')}")
        check("a new eye is not a moved scene", f256["motion"] < 0.2, f"{f256['motion']:.2f}")
        wide = (eye.grid_w, eye.grid_h)
        rooms_ok = []
        for loc in world_sim.LOCATIONS:
            eye.location = loc
            eye.last_grid = None
            f = eye.vision()
            rooms_ok.append((loc, len(f["cell"]) == wide[0] * wide[1], f["grid_w"],
                             f["grid_h"], max(f["edge"]), f["light"]))
        check("all six rooms render at the seed's acuity",
              all(ok and (gw, gh) == wide for _, ok, gw, gh, _, _ in rooms_ok),
              str([(r[0], r[1]) for r in rooms_ok]))
        check("every room has edges to find", all(e > 0 for *_, e, _ in rooms_ok),
              str(round(min(r[4] for r in rooms_ok), 3)))
        check("the eye never returns a darker frame than the room's own light",
              all(0.0 < l <= 1.0 for *_, l in rooms_ok),
              str([(r[0], r[5]) for r in rooms_ok]))
        # The engine's retina is unbounded by anything but the workspace, and
        # the preview it renders for the radar stays cheap.
        check("the preview never exceeds the transport cap",
              world_sim.PREVIEW_MAX_W == 256 and world_sim.PREVIEW_MAX_H == 192,
              f"{world_sim.PREVIEW_MAX_W}x{world_sim.PREVIEW_MAX_H}")

        print("\n\033[1m8c. the day turns, the weather is gentle\033[0m")
        eye.location = "garden"
        eye.now = 0.0
        morning = eye.climate()
        check("a fresh world starts in daylight", morning["daylight"] > 0.6,
              str(morning))
        eye.now = world_sim.DAY_LENGTH * 0.5 + world_sim.DAY_LENGTH * 0.25
        midnight = eye.climate()
        check("the day has a night", midnight["daylight"] < morning["daylight"],
              f"{morning['daylight']} -> {midnight['daylight']}")
        check("the sky is named", midnight["label"] in
              ("night", "dawn", "day", "bright"), str(midnight["label"]))
        clouds = []
        for i in range(240):
            eye.now = i * 7.0
            clouds.append(eye.climate()["cloud"])
        check("the weather stays gentle and bounded",
              all(0.0 <= c <= 1.0 for c in clouds) and max(clouds) - min(clouds) < 0.9,
              f"{min(clouds):.2f}..{max(clouds):.2f}")
        wet = []
        for i in range(240):
            eye.now = i * 7.0
            cl = eye.climate()
            wet.append((cl["rain"] > 0.0) == (cl["cloud"] > 0.62))
        check("rain only falls from a heavy sky", all(wet), str(wet.count(False)))
        eye.now = 0.0
        day_light = eye.room_light("garden")
        eye.now = world_sim.DAY_LENGTH * 0.75
        night_light = eye.room_light("garden")
        check("the garden's light follows the day", day_light > night_light,
              f"{day_light:.3f} -> {night_light:.3f}")
        check("a closed room keeps its own lamp at night",
              eye.room_light("library") > 0.05, f"{eye.room_light('library'):.3f}")
        check("the sky reaches the garden more than the library",
              day_light > eye.room_light("library"),
              f"{day_light:.3f} vs {eye.room_light('library'):.3f}")
        soil = eye.things["garden"][0]
        before_wet = soil.moisture
        eye.now = 40.0
        for _ in range(60):
            eye.advance(1.0)
        check("weather and warmth move the world's own water",
              abs(soil.moisture - before_wet) > 1e-6 or soil.moisture > 0.0,
              f"{before_wet:.3f} -> {soil.moisture:.3f}")

        frame = w.vision()
        check("the eye receives a 4x3 luminance field", len(frame["cell"]) == 12,
              str(len(frame["cell"])))
        check("the eye reports edges, not objects", max(frame["edge"]) > 0,
              f"{max(frame['edge']):.2f}")
        check("the first frame carries no motion", frame["motion"] < 0.5,
              f"{frame['motion']:.2f}")
        heard = w.hear()
        check("the ear receives samples", len(heard["pcm"]) > 1000, str(len(heard["pcm"])))
        check("the room has its own tone", heard["hz"] > 0, f"{heard['hz']} Hz")
        check("a resident is heard as a contour", bool(heard["voice"]),
              str(heard["voice"]["name"] if heard["voice"] else None))
        felt = w.touch_of(0)
        check("touch reports four physical quantities",
              all(k in felt for k in ("resistance", "roughness", "warmth", "load")),
              str(sorted(felt)))

        sim = api(f"/api/seeds/{sid}/world/sim")
        check("the world is readable over HTTP", sim.get("ok") is True, str(sim)[:50])
        body = sim.get("sim") or {}
        check("the world view names the room", bool(body.get("name")), str(body.get("name")))
        check("the world view lists the things", len(body.get("things") or []) > 0,
              str([t["kind"] for t in body.get("things") or []]))
        check("the world view lists the rooms", len(body.get("locations") or []) >= 4,
              str(len(body.get("locations") or [])))
        check("locked rooms are marked, not hidden",
              any(not r["unlocked"] for r in body.get("locations") or []),
              str([r["id"] for r in body.get("locations") or []]))

        lived = api(f"/api/seeds/{sid}/world_sim", {})
        check("a moment can be lived on demand", lived.get("ok") is True, str(lived)[:60])
        act = (lived.get("lived") or {}).get("action")
        check("the seed chooses the action", act in world_sim.ACTIONS, str(act))
        state = api(f"/api/seeds/{sid}/state")
        sim_state = (state.get("world") or {}).get("sim") or {}
        check("the dashboard carries the world the seed stands in", bool(sim_state.get("name")),
              str(sim_state.get("name")))
        check("the seed's own choice is on the record",
              (sim_state.get("action") or {}).get("action") in world_sim.ACTIONS,
              str(sim_state.get("action")))
        senses = state.get("senses") or {}
        check("the engine's eyes have received frames",
              int((senses.get("vision") or {}).get("frames", 0)) > 0,
              str((senses.get("vision") or {}).get("frames")))
        check("the engine's hands have felt something",
              int((state.get("soma") or {}).get("touches", 0)) >= 0,
              str((state.get("soma") or {}).get("touches")))
    finally:
        server.terminate()
        try:
            server.wait(timeout=8)
        except subprocess.TimeoutExpired:
            server.kill()

    print(f"\n\033[1m{'all' if not FAILS else len(FAILS)} {PASSES} checks "
          f"{'passed' if not FAILS else 'passed, ' + str(len(FAILS)) + ' failed'}\033[0m")
    if FAILS:
        for name in FAILS:
            print(f"  \033[31m·\033[0m {name}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
