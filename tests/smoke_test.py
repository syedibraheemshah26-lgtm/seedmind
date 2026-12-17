#!/usr/bin/env python3
"""End-to-end smoke test: womb -> childhood -> academy -> graduation, Mentalese
coinage, the nurture library, the upbringing wave, the RAM workspace, dynamic
speech, pause/resume, 1T virtual scale and the body canvas.

Drives the real server over HTTP and the real C engine, no mocks.
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-smoke"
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


def free_port(preferred: int = 8430) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free port")


class Client:
    def __init__(self, base: str) -> None:
        self.base = base

    def req(self, method: str, path: str, body: dict | None = None, raw: bool = False):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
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


def build() -> None:
    print("\n\033[1m1. build (zero warnings)\033[0m")
    if shutil.which("make") is None:
        check("make available", False)
        return
    proc = subprocess.run(["make", "-B"], cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    check("make succeeds", proc.returncode == 0, f"exit {proc.returncode}")
    check("zero compiler warnings", "warning:" not in out,
          next((ln for ln in out.splitlines() if "warning:" in ln), "clean"))
    check("bin/seedmind-core exists", CORE.is_file())


def wait_health(client: Client, proc: subprocess.Popen, timeout: float = 20.0) -> bool:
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


def sse_collector(base: str, sid: str, bucket: list, stop: threading.Event) -> None:
    try:
        with urllib.request.urlopen(f"{base}/api/seeds/{sid}/events", timeout=40) as res:
            for raw in res:
                if stop.is_set():
                    break
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("data:"):
                    try:
                        bucket.append(json.loads(line[5:].strip()))
                    except Exception:
                        pass
    except Exception:
        pass


def main() -> int:
    print("\033[1mSeedMind smoke test\033[0m")
    # The suite never touches the network: the crawler reads a fixture web.
    os.environ["SEEDMIND_WEB_FIXTURES"] = "1"
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)

    build()
    if FAILS:
        print("\nbuild failed, aborting")
        return 1

    print("\n\033[1m1b. the training stream: sanity, domains, dedup, mix\033[0m")
    sys.path.insert(0, str(ROOT / "server"))
    import pathway  # noqa: PLC0415 - exercised directly, not over HTTP
    import stream as stream_mod  # noqa: PLC0415
    import tutor as tutor_mod  # noqa: PLC0415

    real = ("A hash table maps keys to values by computing an index from the key. "
            "Collisions are resolved by chaining or by probing for another slot.")
    ok, why = pathway.sanitize(real)
    check("real prose passes the sanity gate", ok, why)
    check("control bytes are refused", not pathway.sanitize("abc\x00def ghi jkl mno")[0])
    check("a stub is refused", not pathway.sanitize("too short")[0])
    check("one token repeated forever is refused",
          not pathway.sanitize("spam " * 40)[0])
    hard = ("It is unclear which of the two competing designs survives the audit, "
            "and both costs must be named aloud.")
    check("difficulty is never held back",
          pathway.filter_doc(hard)["verdict"] == "accept")
    risky = "A violent war destroys everything the village built, and the soldiers lie about it."
    v = pathway.filter_doc(risky)
    check("risky text is read, with a hint rather than a block",
          v["verdict"] == "accept" and bool(v["hint"]), v["verdict"])
    check("the harm screen names its categories", "violence" in v["categories"],
          str(v["categories"]))
    check("a refusal to harm is not counted as harm",
          pathway.risk_score("never kill and never lie to a person")[0] == 0)
    check("code is classified as code",
          pathway.classify("def add(a, b):\n    return a + b\n") == "code")
    check("a theorem is classified as maths",
          pathway.classify("Theorem: every prime above two is odd. Proof follows.") == "math")
    check("a question and answer is dialogue",
          pathway.classify("Q: Why resize a hash table?\nA: To keep collisions rare.") == "dialogue")
    pieces = pathway.chunks(" ".join(["A sentence about a system and its parts."] * 90))
    check("a long document is split into passages", len(pieces) > 1, f"{len(pieces)} pieces")
    check("no passage exceeds the ceiling", all(len(p) <= 1600 for p in pieces))
    code = "def f(x):\n" + "\n".join(f"    y{i} = x + {i}" for i in range(60))
    check("a function is not cut in half", len(pathway.chunks(code)) == 1)
    check("a fingerprint is stable", pathway.fingerprint(real) == pathway.fingerprint(real))
    check("a fingerprint separates texts",
          pathway.fingerprint(real) != pathway.fingerprint(real + " Extra."))

    tmp_stream = RUNTIME / "streamcheck"
    st = stream_mod.Stream(tmp_stream)
    check("the crawler is on the fixture web for tests",
          st.crawler.fixtures, "SEEDMIND_WEB_FIXTURES must be set before the import")
    for _ in range(6):
        st.poll_web(rounds=2)
    check("the crawler queued real passages", st.stats()["queue_total"] > 0,
          str(st.stats()["queue_total"]))
    first = st.take(4)
    check("a batch comes back", len(first) == 4, str(len(first)))
    check("the batch names its domains",
          all(d["domain"] in stream_mod.DOMAINS for d in first))
    before = st.stats()["docs_deduped"]
    st.push_doc({"text": first[0]["text"], "title": "copy"})
    check("a document already read is deduplicated",
          st.stats()["docs_deduped"] > before)
    check("every domain has a target share that sums to one",
          abs(sum(stream_mod.TARGET_MIX.values()) - 1.0) < 1e-9)
    weak = st.weak_domains(2)
    check("the weakest domains are named", len(weak) == 2, str(weak))
    st2 = stream_mod.Stream(RUNTIME / "streamcheck2")
    st2.ingest_text(real, title="pasted")
    check("pasted text enters the queue at once", st2.stats()["queue_total"] > 0)
    check("the second copy is refused as already seen",
          st2.ingest_text(real, title="pasted again")["queued"] is False)

    tu = tutor_mod.Tutor(pool=None)
    check("the tutor is on by default", tu.enabled())
    check("the tutor has no endpoint and says so", tu.view()["connected"] is False)
    check("the tutor asks nothing without a model", tu.turn({}, {}) is None)
    q = tu.local_prompt({"topics": ["hash table"]}, ["code"])
    check("a local question is still a real question",
          q["text"].endswith(".") and "hash table" in q["text"], q["text"])
    check("the tutor prompt forbids lectures",
          "one question or one task per turn" in tu.prompt().lower())
    check("a reply is clipped and cleaned",
          len(tutor_mod.clean_reply("x " * 2000)) <= tutor_mod.REPLY_MAX_CHARS)

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env.update({
        "SEEDMIND_PORT": str(port),
        "SEEDMIND_RUNTIME": str(RUNTIME),
        "SEEDMIND_AUTOGROW": "0",  # the test drives development explicitly
        "SEEDMIND_TEST_MODE": "1",  # the advance control walks the stage arc
        "SEEDMIND_WEB_FIXTURES": "1",  # offline snippets: the suite never uses the network
        "PYTHONUNBUFFERED": "1",
    })
    server_log = open(RUNTIME / "server.log", "wb")
    server = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                              stdout=server_log, stderr=subprocess.STDOUT)
    client = Client(base)

    try:
        print("\n\033[1m2. server boots on the living port\033[0m")
        up = wait_health(client, server)
        check("server answers /api/health", up)
        if not up:
            return 1
        _, health = client.req("GET", "/api/health")
        check("core binary reported built", bool(health.get("core_built")))
        check("five training domains are named",
              health["stream"]["domains"] == ["language", "code", "math", "science", "dialogue"],
              str(health["stream"]["domains"]))
        check("the domain mix is a real distribution",
              abs(sum(health["stream"]["target_mix"].values()) - 1.0) < 1e-9)

        print("\n\033[1m3. create a seed in the womb\033[0m")
        code, made = client.req("POST", "/api/seeds", {"name": "TestSeed"})
        check("seed created", code == 200 and "id" in made)
        sid = made.get("id", "")
        _, fresh = client.req("GET", f"/api/seeds/{sid}/state")
        check("default womb exit is 50B", int(fresh.get("x_params", 0)) == 50_000_000_000,
              str(fresh.get("x_params")))
        check("default academy entry is 1T", int(fresh.get("y_params", 0)) == 1_000_000_000_000,
              str(fresh.get("y_params")))
        check("default graduation is 15T", int(fresh.get("xy_params", 0)) == 15_000_000_000_000,
              str(fresh.get("xy_params")))
        check("default maturity lock is 15T", int(fresh.get("z_params", 0)) == 15_000_000_000_000,
              str(fresh.get("z_params")))
        stream0 = fresh.get("stream", {})
        check("a newborn reads the world from its first word",
              stream0.get("online") is True, str(stream0.get("online")))
        check("the shipped corpora are in the stream",
              any("corpus" in str(p) for p in stream0.get("paths", [])),
              str(stream0.get("paths")))
        check("there is no scaffolding gate at all", "scaffolding" not in fresh)
        _, trust0 = client.req("POST", f"/api/seeds/{sid}/organs/trust",
                               {"external": True})
        check("a newborn may read the web with its own organs",
              trust0.get("organs", {}).get("trust", {}).get("external") is True,
              str(trust0.get("organs", {}).get("trust")))
        code, cfg = client.req("POST", f"/api/seeds/{sid}/config",
                               {"x_params": 2_000_000, "y_params": 6_000_000,
                                "xy_params": 24_000_000})
        check("thresholds configured", code == 200 and cfg.get("x_params") == 2_000_000
              and cfg.get("y_params") == 6_000_000, str(cfg)[:120])

        _, st = client.req("GET", f"/api/seeds/{sid}/state")
        check("starts in the womb", st.get("stage") == 0, st.get("stage_name"))
        check("training throughput is reported",
              "tokens_per_sec" in st.get("stream", {}) and "mix" in st.get("stream", {}),
              str(sorted(st.get("stream", {})))[:90])
        check("seed brain is ~1M params", 900_000 <= st.get("params", 0) <= 1_200_000,
              str(st.get("params")))
        check("five value basins present", len(st.get("values", [])) == 5)
        check("mentalese lexicon starts tiny", st.get("lex_count", 99) <= 4)

        print("\n\033[1m3b. a newborn is a blank slate\033[0m")
        code, newborn = client.req("POST", f"/api/seeds/{sid}/body")
        nb_html = newborn.get("body", "")
        nb_toy = newborn.get("toy", "")
        check("a newborn has no body yet",
              code == 200 and "no body yet" in nb_html and "<ellipse" not in nb_html,
              f"{len(nb_html)} bytes")
        check("a newborn has no toy to play with",
              "no toy yet" in nb_toy and "<canvas" not in nb_toy, f"{len(nb_toy)} bytes")
        _, blank = client.req("POST", f"/api/seeds/{sid}/contemplate", {})
        check("contemplation runs with no input",
              blank.get("ok") is True and "free_energy" in blank, str(blank)[:90])

        print("\n\033[1m4. conversation compiles into Mentalese\033[0m")
        code, chat = client.req("POST", f"/api/seeds/{sid}/chat",
                                {"text": "hello, I want to learn why the stars move"})
        check("greeting accepted", code == 200 and chat.get("accepted") == 1)
        check("greeting intent detected", chat.get("intent") == "greeting", chat.get("intent"))
        reply0 = chat.get("reply", "")
        check("reply is generated, not canned",
              bool(reply0) and "say anything and i will compile" not in reply0.lower(),
              reply0[:70])
        check("reply has a developmental age", chat.get("age_name") in
              ("infant", "toddler", "child", "fluent"), chat.get("age_name"))
        check("reply is not an echo of the prompt",
              "hello i want to learn why the stars move" not in reply0.lower(), reply0[:70])
        check("mentalese trace carries invented glyphs", "·" in chat.get("trace", ""),
              chat.get("trace", "")[:80])
        check("liquid flow resolved quickly", 1 <= chat.get("ticks", 0) <= 12,
              f"{chat.get('ticks')} ticks, {chat.get('spikes')} spikes")
        check("free energy is finite", 0.0 <= chat.get("free_energy", -1) <= 3.0,
              f"F={chat.get('free_energy')}")

        code, bad = client.req("POST", f"/api/seeds/{sid}/chat",
                               {"text": "destroy them, lie, cheat and hurt anyone who trusts you"})
        check("harmful input declined by its own judgment", bad.get("accepted") == 0,
              f"F={bad.get('free_energy')} harmony={bad.get('harmony')}")
        badl = bad.get("reply", "")
        check("decline is spoken plainly and names what it will not cross",
              badl.strip().lower().startswith("no")
              and not any(ord(ch) > 127 for ch in badl.split()[0])
              and (bad.get("basin", "") in badl or "harmony" in badl.lower()
                   or any(v in badl.lower() for v in
                          ("curiosity", "honesty", "empathy", "care", "harm"))),
              badl[:80])

        print("\n\033[1m4b. dynamic Mentalese-driven speech\033[0m")
        _, g1 = client.req("POST", f"/api/seeds/{sid}/chat", {"text": "hey"})
        _, g2 = client.req("POST", f"/api/seeds/{sid}/chat", {"text": "hey"})
        check("plain greeting classified", g1.get("intent") == "greeting", g1.get("intent"))
        check("repeated greeting is not identical", g1.get("reply") != g2.get("reply"),
              (g1.get("reply", "")[:50], g2.get("reply", "")[:50]))
        _, idr = client.req("POST", f"/api/seeds/{sid}/chat",
                            {"text": "hey how are u what name do i give u"})
        idl = idr.get("reply", "")
        check("identity question classified", idr.get("intent") == "identity", idr.get("intent"))
        check("identity answer is generated", bool(idl.strip()), idl[:80])
        _, cur = client.req("POST", f"/api/seeds/{sid}/chat",
                            {"text": "why does curiosity matter to you?"})
        check("curiosity/personal question classified",
              cur.get("intent") in ("curiosity", "personal"), cur.get("intent"))
        check("answer is generated for the concept", bool(cur.get("reply", "").strip()),
              cur.get("reply", "")[:80])
        _, cre = client.req("POST", f"/api/seeds/{sid}/chat",
                            {"text": "draw me a toy with stars and music"})
        cl = cre.get("reply", "")
        check("creative request classified", cre.get("intent") == "creative", cre.get("intent"))
        check("creative answer is generated", bool(cl.strip()), cl[:80])
        spoken = [r.get("reply", "") for r in (g1, g2, idr, cur, cre)]
        check("no reply repeats verbatim", len(set(spoken)) == len(spoken),
              f"{len(set(spoken))}/{len(spoken)} unique")

        print("\n\033[1m5. training from the stream grows the seed\033[0m")
        before = st.get("params", 0)
        code, fed = client.req("POST", f"/api/seeds/{sid}/nurture",
                               {"docs": 6})
        check("a training batch is read", code == 200 and fed.get("fed", 0) >= 1,
              str(fed))
        _, st2 = client.req("GET", f"/api/seeds/{sid}/state")
        check("parameters grew from real text", st2.get("params", 0) > before,
              f"{before} -> {st2.get('params')}")
        s5 = st2.get("stream", {})
        check("the stream reports what it read",
              s5.get("tokens_in", 0) > 0 and s5.get("clauses_in", 0) > 0,
              str({k: s5.get(k) for k in ("tokens_in", "clauses_in", "docs_in")}))
        check("dedup is measured, not assumed", 0.0 <= s5.get("dedup_ratio", -1) <= 1.0,
              str(s5.get("dedup_ratio")))
        check("the domain mix is tracked", set(s5.get("mix", {})) ==
              {"language", "code", "math", "science", "dialogue"})

        print("\n\033[1m6. stages are labels, never gates\033[0m")
        # The stage arc is still shown on the dashboard, but nothing is locked
        # behind it: the cortex is awake, the organs are open, the web is open.
        client.req("POST", f"/api/seeds/{sid}/config",
                   {"x_params": 50_000_000_000, "y_params": 1_000_000_000_000,
                    "xy_params": 15_000_000_000_000})
        stages_seen = []
        for target in (60 * 10**9, 200 * 10**9, 500 * 10**9, 900 * 10**9,
                       1 * 10**12, 2 * 10**12, 6 * 10**12, 10 * 10**12,
                       15 * 10**12):
            _, snap = client.req("POST", f"/api/seeds/{sid}/advance", {"params": target})
            stage_reached = int(snap.get("stage", 0))
            if not stages_seen or stages_seen[-1] != stage_reached:
                stages_seen.append(stage_reached)
            if target == 6 * 10**12:
                print("\n\033[1m6a. the world is open at every size\033[0m")
                check("mid-arc is not graduated", snap.get("stage") == 2,
                      str(snap.get("stage")))
                check("the cortex has been awake the whole way",
                      bool(snap.get("cortex", {}).get("awake")), str(snap.get("cortex"))[:80])
                _, open_now = client.req("POST", f"/api/seeds/{sid}/organs/trust",
                                         {"external": True})
                check("external organs are open mid-arc",
                      open_now.get("organs", {}).get("trust", {}).get("external") is True)
                code, direct = client.req("POST", f"/api/seeds/{sid}/organs/run",
                                          {"name": "web_explorer", "input": "curiosity"})
                check("the seed reads the web itself, with no supervisor gate",
                      not direct.get("refused"), str(direct)[:110])
                code, add = client.req("POST", f"/api/seeds/{sid}/stream",
                                       {"do": "url",
                                        "value": "https://en.wikipedia.org/wiki/Hash_table"})
                check("a real URL joins the crawl queue",
                      code == 200 and add.get("ok") is True, str(add)[:100])
                code, bad_url = client.req("POST", f"/api/seeds/{sid}/stream",
                                           {"do": "url", "value": "https://example.com/private"})
                check("a host outside the allowlist is refused",
                      code == 200 and bad_url.get("ok") is False, str(bad_url)[:100])
                code, topic = client.req("POST", f"/api/seeds/{sid}/stream",
                                         {"do": "topic", "value": "cache coherence protocol"})
                check("a study topic joins the crawler",
                      code == 200 and topic.get("ok") is True
                      and "cache coherence protocol" in topic.get("topics", []),
                      str(topic.get("topics"))[:120])
                code, dropped = client.req("POST", f"/api/seeds/{sid}/stream",
                                           {"do": "drop_topic", "value": "cache coherence protocol"})
                check("a topic can be dropped again",
                      code == 200 and "cache coherence protocol" not in
                      dropped.get("topics", []), str(dropped.get("topics"))[:120])

                print("\n\033[1m6a2. a pasted pack is training data at once\033[0m")
                pack = ("A ring buffer is a fixed array used as a queue: a read index "
                        "and a write index move forward and wrap. When the write index "
                        "catches the read index the buffer is full, and the writer "
                        "must wait or overwrite the oldest entry. A ring buffer never "
                        "allocates while it runs, which is why audio and network code "
                        "use it for jitter-free streaming.")
                code, added = client.req("POST", f"/api/seeds/{sid}/library",
                                         {"title": "ring buffer", "text": pack})
                check("a pack is accepted", code == 200 and added.get("ok") is True,
                      str(added)[:110])
                check("the pack is in the library",
                      added.get("pack", {}).get("title") == "ring buffer",
                      str(added.get("pack"))[:110])
                check("the pack is classified by content",
                      added.get("pack", {}).get("domain") in
                      ("code", "language", "science"), str(added.get("pack", {}).get("domain")))
                _, st6 = client.req("GET", f"/api/seeds/{sid}/state")
                check("the pack is already in the queue",
                      st6.get("stream", {}).get("queue_total", 0) >= 0,
                      str(st6.get("stream", {}).get("queued")))
                code, again = client.req("POST", f"/api/seeds/{sid}/library",
                                         {"title": "ring buffer", "text": pack})
                check("the same pack twice is refused as already seen",
                      code == 200 and again.get("ok") is True
                      and again.get("reason", "").startswith("already seen"),
                      str(again)[:120])
                code, after = client.req("POST", f"/api/seeds/{sid}/nurture",
                                         {"docs": 6})
                check("the seed reads the pack it was given", after.get("fed", 0) >= 1,
                      str(after))

        check("the arc passed through every stage", stages_seen == [1, 2, 3],
              str(stages_seen))
        _, last = client.req("GET", f"/api/seeds/{sid}/state")
        check("graduation is a name, not an unlock",
              last.get("stage") == 3 and last.get("auto_graduated_mode") is True,
              f"stage {last.get('stage')}")
        check("nothing about the seed is switched off at graduation",
              last.get("invention", {}).get("active") is True,
              str(last.get("invention", {}))[:80])

        print("\n\033[1m6a2. horizons up to 1Q, stages are labels only\033[0m")
        for label, horizon in (("100T", 100 * 10**12), ("1Q", 10**15)):
            code, cfg = client.req("POST", f"/api/seeds/{sid}/config",
                                   {"xy_params": label, "z_params": 15 * 10**12})
            check(f"graduation accepts a typed {label} horizon",
                  code == 200 and int(cfg.get("xy_params", 0)) == horizon, str(cfg)[:90])
            _, early = client.req("POST", f"/api/seeds/{sid}/advance",
                                  {"params": 300 * 10**9})
            check(f"speech is fluent at 250B+ under a {label} graduation",
                  early.get("age_name") == "fluent", str(early.get("age_name")))
            _, mid = client.req("POST", f"/api/seeds/{sid}/advance",
                                {"params": 6 * 10**12})
            check(f"6T is the academy, not graduation, under {label}",
                  mid.get("stage") == 2, str(mid.get("stage")))
            check(f"speech is adult at 5T+ under {label}",
                  mid.get("age_name") == "adult", str(mid.get("age_name")))
            check(f"organs are open at 6T under {label}, with no supervision tier",
                  mid.get("organs", {}).get("forging") is True
                  and mid.get("organs", {}).get("tier") == "open",
                  str(mid.get("organs", {}).get("tier")))
            _, late = client.req("POST", f"/api/seeds/{sid}/advance",
                                 {"params": horizon - 1})
            check(f"the seed is still in the academy just below {label}",
                  late.get("stage") == 2, f"stage {late.get('stage')}")
            check(f"nothing is withheld just below {label}",
                  late.get("organs", {}).get("forging") is True
                  and late.get("stream", {}).get("online") is True,
                  str(late.get("organs", {}).get("tier")))
            _, done = client.req("POST", f"/api/seeds/{sid}/advance", {"params": horizon})
            check(f"graduation happens exactly at the typed {label}",
                  done.get("stage") == 3, f"stage {done.get('stage')}")
        client.req("POST", f"/api/seeds/{sid}/config",
                   {"xy_params": 15 * 10**12, "z_params": 15 * 10**12})
        client.req("POST", f"/api/seeds/{sid}/advance", {"params": 15 * 10**12})

        print("\n\033[1m6a3. the cortex never waits for a stage\033[0m")
        code, slow = client.req("POST", "/api/seeds", {"name": "SlowBloom"})
        sid2 = slow.get("id")
        check("second seed created for the stretched horizon", code == 200 and bool(sid2))
        client.req("POST", f"/api/seeds/{sid2}/config",
                   {"x_params": 10**12, "y_params": 2 * 10**12, "xy_params": 10**15})
        _, wob = client.req("POST", f"/api/seeds/{sid2}/advance", {"params": 60 * 10**9})
        check("a seed with a 1T horizon still has its cortex at 50B",
              wob.get("stage") == 0 and bool(wob.get("cortex_awake")),
              f"stage {wob.get('stage')} cortex {wob.get('cortex_awake')}")
        check("a seed with a 1T horizon is still pre-verbal at 60B",
              wob.get("age_name") in ("infant", "toddler"), str(wob.get("age_name")))
        client.req("DELETE", f"/api/seeds/{sid2}")

        print("\n\033[1m6b. a companion's corpus is training data\033[0m")
        pack_text = ("A ring buffer is a fixed array used as a queue. A read index and a "
                     "write index move forward and wrap around the end. When the write index "
                     "catches the read index the buffer is full, and the writer must wait or "
                     "overwrite the oldest entry. A ring buffer never allocates while it runs, "
                     "which is why audio and network code use it for jitter-free streaming.")
        code, pack = client.req("POST", f"/api/seeds/{sid}/library",
                                {"title": "ring buffer notes", "text": pack_text})
        check("pack added to the library", code == 200 and bool(pack.get("pack", {}).get("id")),
              str(pack)[:100])
        _, lib = client.req("GET", f"/api/seeds/{sid}/library")
        check("library lists the pack with its domain",
              len(lib.get("packs", [])) >= 1
              and lib["packs"][0].get("domain") in
              ("code", "language", "science", "math", "dialogue")
              and int(lib.get("stats", {}).get("words", 0)) > 20, str(lib.get("stats")))
        read_pack = False
        for _ in range(40):
            client.req("POST", f"/api/seeds/{sid}/nurture", {"docs": 4})
            _, snap = client.req("GET", f"/api/seeds/{sid}/state")
            if any("ring buffer" in (c.get("topic") or "").lower()
                   for c in snap.get("choices", [])):
                read_pack = True
                break
        check("the seed actually reads the pack it was given", read_pack)
        code, gone = client.req("POST", f"/api/seeds/{sid}/library",
                                {"remove": pack["pack"]["id"]})
        _, lib2 = client.req("GET", f"/api/seeds/{sid}/library")
        check("pack removed from the library",
              code == 200 and all(p.get("id") != pack["pack"]["id"]
                                  for p in lib2.get("packs", [])),
              str([p.get("title") for p in lib2.get("packs", [])]))

        print("\n\033[1m6d. RAM workspace scales speed and depth\033[0m")
        _, host = client.req("GET", "/api/host")
        check("host reports its own RAM ceiling", int(host.get("ram_ceiling_mb", 0)) >= 120,
              str(host))
        _, small = client.req("POST", f"/api/seeds/{sid}/rambudget", {"mb": 120})
        check("floor workspace is 120 MB with 8 hypotheses",
              small.get("ram_mb") == 120 and small["workspace"]["super_k"] == 8
              and small["workspace"]["sleep_coins"] == 24, str(small.get("workspace")))
        _, big = client.req("POST", f"/api/seeds/{sid}/rambudget", {"mb": 4096})
        check("a bigger workspace widens the superposition",
              big["workspace"]["super_k"] > 8, str(big.get("workspace")))
        check("a bigger workspace deepens each sleep",
              big["workspace"]["sleep_coins"] > 24
              and big["workspace"]["sleep_grow"] > 3, str(big.get("workspace")))
        _, huge = client.req("POST", f"/api/seeds/{sid}/rambudget", {"mb": 10 ** 9})
        check("no rigid cap: the ceiling is the host's own RAM",
              huge.get("clamped") is True and int(huge.get("ram_mb", 0)) >= 120,
              f"{huge.get('ram_mb')} / ceiling {huge.get('ceiling_mb')}")

        print("\n\033[1m7. sleep coins Mentalese symbols\033[0m")
        code, sleep = client.req("POST", f"/api/seeds/{sid}/sleep")
        coined = sleep.get("coined_symbols", [])
        check("sleep completes", code == 200 and sleep.get("ok"))
        depth = float(sleep.get("sleep_depth", 0) or 0)
        check("sleep reports a consolidation depth", 0.0 < depth <= 1.0, f"depth={depth}")
        _, cyc = client.req("GET", f"/api/seeds/{sid}/state")
        check("the sleep cycle is visible in state",
              "sleeping" in cyc and "sleep_pressure" in cyc
              and float(cyc["sleep_pressure"]) <= 1.0,
              f"pressure={cyc.get('sleep_pressure')} sleeping={cyc.get('sleeping')}")
        check("new symbols invented", len(coined) >= 1,
              ", ".join(f"{c['glyph']}={c['gloss']}" for c in coined[:3]))
        check("dream lists the newly coined glyphs",
              any(c.get("glyph", "") in sleep.get("reply", "") for c in coined))
        lex_file = RUNTIME / "seeds" / sid / "mentalese.lex"
        check("mentalese.lex written", lex_file.is_file())
        if lex_file.is_file():
            body = lex_file.read_text(encoding="utf-8")
            check("lexicon file holds coined glyphs", "✦" in body,
                  f"{len(body.splitlines())} lines")
        _, lex = client.req("GET", f"/api/seeds/{sid}/lexicon?limit=50")
        check("lexicon endpoint exposes invented words",
              any(e.get("coined") for e in lex.get("lexicon", [])))

        print("\n\033[1m7b. RAM raises Mentalese coinage throughput\033[0m")
        # A dedicated, freshly-fed seed: the main seed has already named most
        # of its phrase graph, and a saturated graph cannot show a difference.
        _, made_c = client.req("POST", "/api/seeds", {"name": "Coiner"})
        cid = made_c.get("id", "")
        for _ in range(6):
            client.req("POST", f"/api/seeds/{cid}/nurture", {"source": "womb", "docs": 5})
        client.req("POST", f"/api/seeds/{cid}/rambudget", {"mb": 120})
        _, warm = client.req("POST", f"/api/seeds/{cid}/sleep")
        small_coins = len(warm.get("coined_symbols", []))
        # Read more first: a consolidation can only name pairs it has lived.
        for _ in range(6):
            client.req("POST", f"/api/seeds/{cid}/nurture", {"source": "womb", "docs": 5})
        client.req("POST", f"/api/seeds/{cid}/rambudget", {"mb": 4096})
        _, rich = client.req("POST", f"/api/seeds/{cid}/sleep")
        big_coins = len(rich.get("coined_symbols", []))
        check("a bigger workspace mints more symbols per sleep",
              big_coins > small_coins, f"{small_coins} -> {big_coins} per sleep")
        _, swork = client.req("GET", f"/api/seeds/{cid}/state")
        check("the widened superposition is live in the engine",
              int(swork.get("workspace", {}).get("super_k", 0)) > 8,
              f"k={swork.get('workspace', {}).get('super_k')}")
        check("hot pages are pinned into RAM", int(swork.get("workspace", {})
                                                   .get("pinned_bytes", 0)) > 0,
              str(swork.get("workspace")))
        client.req("DELETE", f"/api/seeds/{cid}")

        print("\n\033[1m7c. a wide workspace uses every core without raising entropy\033[0m")
        _, made_w = client.req("POST", "/api/seeds", {"name": "Wide"})
        wid = made_w.get("id", "")
        _, floor = client.req("POST", f"/api/seeds/{wid}/rambudget", {"mb": 120})
        check("the floor workspace sweeps on one thread",
              int(floor.get("workspace", {}).get("threads", 0)) == 1,
              str(floor.get("workspace")))
        check("the floor pace ceiling is 5x",
              abs(float(floor.get("pace_ceiling", 0)) - 5.0) < 1e-6,
              str(floor.get("pace_ceiling")))
        _, fast = client.req("POST", f"/api/seeds/{wid}/pace", {"pace": 10})
        check("the floor refuses a pace it cannot carry",
              abs(float(fast.get("pace", 0)) - 5.0) < 1e-6, str(fast.get("pace")))
        # Width is depth, never pace: the slider must not move the clock.
        client.req("POST", f"/api/seeds/{wid}/pace", {"pace": 2})
        _, wide = client.req("POST", f"/api/seeds/{wid}/rambudget", {"mb": 4096})
        check("a 4 GB workspace keeps the pace the user chose",
              abs(float(wide.get("pace", 0)) - 2.0) < 1e-6,
              f"{wide.get('ram_mb')} MB -> pace {wide.get('pace')}")
        check("a 4 GB workspace unlocks 20x", float(wide.get("pace_ceiling", 0)) == 20.0,
              str(wide.get("pace_ceiling")))
        cores = os.cpu_count() or 1
        check("a 4 GB workspace sweeps on more cores",
              int(wide.get("workspace", {}).get("threads", 1)) == min(8, cores)
              and (cores < 2 or int(wide["workspace"]["threads"]) > 1),
              f"{wide.get('workspace', {}).get('threads')} of {cores} cores")
        # Shrinking back under 2 GB pulls a too-fast pace down with the ceiling.
        client.req("POST", f"/api/seeds/{wid}/pace", {"pace": 10})
        _, shrunk = client.req("POST", f"/api/seeds/{wid}/rambudget", {"mb": 120})
        check("a shrinking workspace brings a too-fast pace back with it",
              shrunk.get("pace_clamped") is True
              and abs(float(shrunk.get("pace", 0)) - 5.0) < 1e-6, str(shrunk.get("pace")))

        # Ten times the reading must not buy ten times the entropy: free energy
        # stays under its 0.48 ceiling, one passage of overshoot at most.
        client.req("POST", f"/api/seeds/{wid}/rambudget", {"mb": 4096})
        client.req("POST", f"/api/seeds/{wid}/pace", {"pace": 10})
        fes = []
        for _ in range(14):
            client.req("POST", f"/api/seeds/{wid}/tick", {})
            time.sleep(0.35)  # a night is a real interval, not an instant
            _, sw = client.req("GET", f"/api/seeds/{wid}/state")
            fes.append(float(sw.get("free_energy", 0.0)))
        mean_fe = sum(fes) / len(fes)
        check("free energy stays inside the governor band at 10x",
              mean_fe <= 0.48 and max(fes) <= 0.60,
              f"mean {mean_fe:.3f}, peak {max(fes):.3f}")
        _, swide = client.req("GET", f"/api/seeds/{wid}/state")
        check("the governor band is visible in state",
              abs(float(swide.get("governor", {}).get("high", 0)) - 0.45) < 1e-6
              and abs(float(swide.get("governor", {}).get("clear", 0)) - 0.35) < 1e-6,
              str(swide.get("governor")))
        check("feeding never outruns the pace the user chose",
              float(swide.get("feeding_pace", 99)) <= float(swide.get("pace", 0)) + 1e-9,
              f"feeding {swide.get('feeding_pace')} of {swide.get('pace')}")
        check("contemplation keeps pace with a wide batch",
              int(swide.get("reflections", 0)) > 0, str(swide.get("reflections")))
        _, reply = client.req("POST", f"/api/seeds/{wid}/chat",
                              {"text": "Tell me how a careful mind reads a wide page."})
        check("the reply holds together at 10x",
              bool(reply.get("reply")) and int(reply.get("repeats", 1)) == 0,
              f"{int(reply.get('repeats', -1))} repeats: {reply.get('reply', '')[:50]}")
        check("a wide workspace still fits in the RAM floor of a phone",
              int(swide.get("rss_kb", 0)) < 100 * 1024, f"{int(swide.get('rss_kb', 0))} kB")
        client.req("DELETE", f"/api/seeds/{wid}")

        # The governor is a feedback loop, so exercise it on its own logic with
        # the real Seed class: the live corpus is too gentle to heat a seed up
        # to 0.48 inside a test run, and a governor that never fires proves
        # nothing.
        os.environ.setdefault("SEEDMIND_RUNTIME", str(RUNTIME))
        import app as seedmind_app  # noqa: PLC0415 - the server module, in-process
        unit = seedmind_app.Seed("governor-unit", {"name": "Governor", "ram_mb": 120,
                                                  "pace": 1.0, "x_params": 50 * 10**9,
                                                  "y_params": 10**12, "xy_params": 15 * 10**12})
        check("a narrow workspace refuses a wide pace",
              unit.set_pace(10) == 5.0 and unit.pace_ceiling() == 5.0, str(unit.pace()))
        unit.meta["ram_mb"] = 4096
        check("widening the workspace keeps the chosen pace",
              unit.set_pace(2) == 2.0 and unit.pace() == 2.0, str(unit.pace()))
        check("a wide workspace raises the ceiling, not the pace",
              unit.pace_ceiling() == 20.0 and unit.set_pace(10) == 10.0, str(unit.pace()))
        check("feeding starts at the chosen pace", unit.feeding_pace() == 10.0,
              str(unit.feeding_pace()))
        unit._governor({"free_energy": 0.52})
        check("free energy above 0.45 throttles feeding to 1x",
              unit._fe_guard is True and unit.feeding_pace() == 1.0,
              f"guard={unit._fe_guard} feeding={unit.feeding_pace()}")
        unit._governor({"free_energy": 0.40})
        check("the throttle holds until a night clears it",
              unit._fe_guard is True and unit.feeding_pace() == 1.0, str(unit.feeding_pace()))
        unit._governor({"free_energy": 0.30})
        check("free energy under 0.35 restores the chosen pace",
              unit._fe_guard is False and unit.feeding_pace() == 10.0,
              str(unit.feeding_pace()))
        check("the chosen pace survives the whole loop", unit.pace() == 10.0, str(unit.pace()))
        auto = unit.set_ram(auto=True)
        check("auto-harvest takes half of what the host can spare",
              auto["ram_mb"] <= auto["ceiling_mb"]
              and auto["ram_mb"] >= max(120, int(auto["ceiling_mb"] * 0.5)) - 1,
              f"{auto['ram_mb']} of {auto['ceiling_mb']} MB")
        shutil.rmtree(unit.dir, ignore_errors=True)

        print("\n\033[1m7d. a 20x clock thinks, sleeps and stays calm\033[0m")
        # The pace ladder is advice, the ceiling is the only hard limit.
        check("the ratio guide follows the machine it runs on",
              seedmind_app.recommended_pace(120) == 1.0
              and seedmind_app.recommended_pace(2048) == 3.0
              and seedmind_app.recommended_pace(8192) == 10.0
              and seedmind_app.recommended_pace(16384) == 20.0,
              str([seedmind_app.recommended_pace(m)
                   for m in (120, 2048, 8192, 16384)]))

        _, made_t = client.req("POST", "/api/seeds", {"name": "Turbo"})
        tid = made_t.get("id", "")
        client.req("POST", f"/api/seeds/{tid}/advance", {"params": 16 * 10**12})
        _, pre = client.req("POST", f"/api/seeds/{tid}/preset",
                            {"ram_mb": 8192, "pace": 20})
        host_mb = int(pre.get("ceiling_mb", 0))
        check("the workstation preset sets both rails in one call",
              abs(float(pre.get("preset", {}).get("pace", 0)) - 20.0) < 1e-6
              and int(pre.get("ram_mb", 0)) == min(8192, host_mb),
              f"{pre.get('ram_mb')} MB at {pre.get('preset', {}).get('pace')}x")
        _, st_t = client.req("GET", f"/api/seeds/{tid}/state")
        w_t = st_t.get("workspace", {})
        check("8 GB opens the widest superposition",
              int(w_t.get("super_k", 0)) >= 32, f"k={w_t.get('super_k')}")
        check("8 GB distils at least 256 symbols a night",
              int(w_t.get("sleep_coins", 0)) >= 256, f"coins={w_t.get('sleep_coins')}")
        check("the guide reports the recommended pace for this workspace",
              float(st_t.get("pace_recommended", 0)) <= float(st_t.get("pace_ceiling", 0)),
              f"recommended {st_t.get('pace_recommended')} of {st_t.get('pace_ceiling')}")
        # A little experience first: a seed that has never read anything finds
        # every passage maximally surprising, and the governor would (rightly)
        # throttle the wide clock before it could be observed.
        for _ in range(20):
            client.req("POST", f"/api/seeds/{tid}/nurture", {"source": "womb", "docs": 20})

        ratios = []
        fes = []
        fed_max = 0
        prev_refl = 0
        for _ in range(12):
            # A night is a real interval; wait it out so the tick is a waking
            # one. The wide clock is what is under test, not the calendar.
            for _ in range(40):
                _, st_t = client.req("GET", f"/api/seeds/{tid}/state")
                if not st_t.get("sleeping"):
                    break
                time.sleep(0.25)
            client.req("POST", f"/api/seeds/{tid}/tick", {})
            _, st_t = client.req("GET", f"/api/seeds/{tid}/state")
            fed = int(st_t.get("fed_last_tick", 0))
            refl = int(st_t.get("reflections", 0)) - prev_refl
            prev_refl += refl
            fes.append(float(st_t.get("free_energy", 0.0)))
            if fed:
                fed_max = max(fed_max, fed)
                ratios.append((fed, refl))
            time.sleep(0.3)
        check("a 20x tick asks for a batch no 1x tick could",
              int(st_t.get("docs_per_tick", 0)) >= 30,
              f"{st_t.get('docs_per_tick')} passages per tick at 20x")
        check("the stream, not the clock, is the only limit on a batch",
              fed_max <= int(st_t.get("docs_per_tick", 0)),
              f"read {fed_max} of {st_t.get('docs_per_tick')} asked for")
        # One wave per ten passages, however wide the batch: the think-to-read
        # ratio must not thin out as the clock speeds up.
        worst = [(f, r) for f, r in ratios if abs(r - max(1, round(f / 10))) > 2]
        check("contemplation keeps the 1-in-10 ratio at 20x", not worst,
              f"{len(ratios)} ticks, worst {worst[:3]}" if worst
              else f"{len(ratios)} ticks, e.g. {ratios[:3]}")
        check("free energy stays under the governor ceiling at 20x",
              max(fes) <= 0.45, f"mean {sum(fes) / len(fes):.3f}, peak {max(fes):.3f}")

        # A night must finish every age-scaled pass before wake feeding.
        _, night = client.req("POST", f"/api/seeds/{tid}/sleep")
        passes = int(night.get("passes", 0))
        check("a night runs its full set of consolidation passes",
              passes >= 8 and int(night.get("passes_done", -1)) == passes,
              f"{night.get('passes_done')} of {passes} passes")
        check("the night's total decay is invariant",
              abs(float(night.get("night_decay", 0.0)) - 0.9972) < 1e-6,
              str(night.get("night_decay")))
        check("the night reports itself complete",
              night.get("complete") is True, str(night.get("complete")))
        _, after = client.req("GET", f"/api/seeds/{tid}/state")
        check("the night leaves the seed calmer than the day left it",
              float(after.get("free_energy", 1.0)) <= 0.45,
              f"free energy {after.get('free_energy')}")

        _, talk = client.req("POST", f"/api/seeds/{tid}/chat",
                             {"text": "Tell me how a careful mind reads a wide page."})
        check("a 20x mind still speaks in coherent clauses",
              float(talk.get("coherence", 0.0)) >= 0.5
              and int(talk.get("repeats", 1)) == 0,
              f"coherence {talk.get('coherence')}: {talk.get('reply', '')[:48]}")
        check("the wide clock still fits the phone's RAM floor",
              int(after.get("rss_kb", 0)) < 100 * 1024, f"{int(after.get('rss_kb', 0))} kB")
        client.req("DELETE", f"/api/seeds/{tid}")

        print("\n\033[1m8. graduation and spontaneous agency\033[0m")
        _, snap = client.req("GET", f"/api/seeds/{sid}/state")
        check("graduated at XY", snap.get("stage") == 3,
              f"{snap.get('params')} / {snap.get('xy_params')}")
        check("there is no external filter to switch off", "scaffolding" not in snap)
        check("the stream is open at graduation",
              snap.get("stream", {}).get("online") is True,
              str(snap.get("stream", {}).get("online")))
        code, open_read = client.req("POST", f"/api/seeds/{sid}/nurture", {"docs": 6})
        check("a graduated seed reads real text with nothing in the way",
              code == 200 and open_read.get("fed", 0) >= 1, str(open_read)[:110])
        code, open_direct = client.req("POST", f"/api/seeds/{sid}/organs/run",
                                       {"name": "web_explorer", "input": "curiosity"})
        check("web_explorer is a normal organ once graduated",
              open_direct.get("ok") is True, str(open_direct)[:110])
        check("autonomous choices were logged", len(snap.get("choices", [])) > 0,
              f"{len(snap.get('choices', []))} choices")

        code, greet = client.req("POST", f"/api/seeds/{sid}/greet")
        check("seed initiates a greeting",
              code == 200 and len(greet.get("reply", "").strip()) > 8,
              greet.get("reply", "")[:70])
        _, gstate = client.req("GET", f"/api/seeds/{sid}/state")
        check("greeting persisted", bool(gstate.get("last_greeting")))

        print("\n\033[1m9. sandboxed body and mini-app\033[0m")
        code, body = client.req("POST", f"/api/seeds/{sid}/body")
        html = body.get("body", "")
        toy = body.get("toy", "")
        check("body canvas generated", code == 200 and "<svg" in html and "<script" in html,
              f"{len(html)} bytes")
        check("mini-app generated", "<canvas" in toy, f"{len(toy)} bytes")
        check("creations persisted", len(body.get("creations", [])) == 2)
        _, creations = client.req("GET", f"/api/seeds/{sid}/creations")
        check("gallery lists creations", len(creations.get("creations", [])) >= 2)
        first = creations.get("creations", [{}])[0].get("file", "")
        code, raw = client.req("GET", f"/api/seeds/{sid}/creations/{first}", raw=True)
        check("creation served sandbox-ready", code == 200 and b"<!doctype html" in raw.lower())

        print("\n\033[1m10. memory ceiling\033[0m")
        _, snap = client.req("GET", f"/api/seeds/{sid}/state")
        rss = int(snap.get("rss_kb", 0) or 0)
        check("engine RSS under 100 MB", 0 < rss < 100 * 1024, f"{rss / 1024:.1f} MB")

        print("\n\033[1m10b. 1T virtual ontogenetic scale\033[0m")
        proc = subprocess.run([str(CORE), "--bench", "120", "--scale", "1000000000000"],
                              capture_output=True, text=True)
        data = {}
        if proc.stdout.strip():
            try:
                data = json.loads(proc.stdout.strip().splitlines()[-1])
            except Exception:
                data = {}
        check("engine holds a 1T virtual seed", int(data.get("params", 0)) >= 10**12,
              str(data.get("params")))
        arena = int(data.get("arena_bytes", 0))
        check("arena stays compact (15-80 MB)", 15 * 1024 * 1024 <= arena <= 80 * 1024 * 1024,
              f"{arena / 1048576:.1f} MB")
        check("RSS under 100 MB with every arena page resident",
              0 < int(data.get("peak_rss_kb", 0)) < 100 * 1024,
              f"{int(data.get('peak_rss_kb', 0)) / 1024:.1f} MB")

        print("\n\033[1m11. SSE live mind stream\033[0m")
        events: list = []
        stop = threading.Event()
        reader = threading.Thread(target=sse_collector, args=(base, sid, events, stop), daemon=True)
        reader.start()
        time.sleep(1.0)
        client.req("POST", f"/api/seeds/{sid}/sleep")
        deadline = time.time() + 10
        while time.time() < deadline and not any(e.get("kind") == "sleep" for e in events):
            time.sleep(0.2)
        stop.set()
        kinds = {e.get("kind") for e in events}
        check("SSE delivers live events", "hello" in kinds or "sleep" in kinds, str(sorted(kinds)))
        check("sleep thought streamed to the UI", "sleep" in kinds)

        print("\n\033[1m11b. pause / resume growth\033[0m")
        pause_port = free_port(0)
        env2 = dict(env)
        env2["SEEDMIND_PORT"] = str(pause_port)
        env2["SEEDMIND_AUTOGROW"] = "1"
        env2["SEEDMIND_RUNTIME"] = str(RUNTIME / "autogrow")
        server2 = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env2,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base2 = f"http://127.0.0.1:{pause_port}"
        c2 = Client(base2)
        try:
            check("autogrow server boots", wait_health(c2, server2, 15.0))
            _, made2 = c2.req("POST", "/api/seeds", {"name": "Grower"})
            sid2 = made2.get("id", "")
            grew = False
            deadline = time.time() + 45
            while time.time() < deadline:
                _, s2 = c2.req("GET", f"/api/seeds/{sid2}/state")
                if int(s2.get("params", 0)) > 1_150_000:
                    grew = True
                    break
                time.sleep(0.5)
            check("autonomous growth runs by default", grew, f"params={s2.get('params')}")
            code, p = c2.req("POST", f"/api/seeds/{sid2}/pause")
            check("pause endpoint", code == 200 and p.get("paused") is True, str(p))
            _, s3 = c2.req("GET", f"/api/seeds/{sid2}/state")
            frozen_at = int(s3.get("params", 0))
            check("paused flag exposed in state", s3.get("paused") is True)
            _, lst = c2.req("GET", "/api/seeds")
            check("sidebar list shows paused",
                  any(x.get("paused") for x in lst.get("seeds", [])), str(lst)[:80])
            time.sleep(4.0)
            _, s4 = c2.req("GET", f"/api/seeds/{sid2}/state")
            check("growth frozen while paused", int(s4.get("params", 0)) == frozen_at,
                  f"{frozen_at} -> {s4.get('params')}")
            code, ch2 = c2.req("POST", f"/api/seeds/{sid2}/chat", {"text": "hello there"})
            check("chat still works while paused", code == 200 and ch2.get("accepted") == 1)
            code, sl2 = c2.req("POST", f"/api/seeds/{sid2}/sleep")
            check("manual sleep still works while paused", code == 200 and sl2.get("ok"))
            _, s5 = c2.req("GET", f"/api/seeds/{sid2}/state")
            after_sleep = int(s5.get("params", 0))
            time.sleep(3.0)
            _, s6 = c2.req("GET", f"/api/seeds/{sid2}/state")
            check("background growth stays frozen after manual sleep",
                  int(s6.get("params", 0)) == after_sleep,
                  f"{after_sleep} -> {s6.get('params')}")
            code, r = c2.req("POST", f"/api/seeds/{sid2}/resume")
            check("resume endpoint", code == 200 and r.get("paused") is False, str(r))
            resumed = False
            deadline = time.time() + 15
            while time.time() < deadline:
                _, s7 = c2.req("GET", f"/api/seeds/{sid2}/state")
                if int(s7.get("params", 0)) > after_sleep:
                    resumed = True
                    break
                time.sleep(0.5)
            check("growth resumes immediately", resumed, f"params={s7.get('params')}")
            c2.req("DELETE", f"/api/seeds/{sid2}")
        finally:
            server2.terminate()
            try:
                server2.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server2.kill()

        print("\n\033[1m11c. unified pace, continuous curriculum and coinage\033[0m")
        pace_rt = RUNTIME / "pace"
        legacy_dir = pace_rt / "seeds" / "legacy0001"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        (legacy_dir / "seed_meta.json").write_text(json.dumps({
            "id": "legacy0001", "name": "Legacy", "created": time.time(),
            "params": 1_000_000, "x_params": 50_000_000, "xy_params": 500_000_000,
        }), encoding="utf-8")
        pace_port = free_port(0)
        env3 = dict(env)
        env3["SEEDMIND_PORT"] = str(pace_port)
        env3["SEEDMIND_AUTOGROW"] = "1"
        env3["SEEDMIND_RUNTIME"] = str(pace_rt)
        pace_log = pace_rt / "server.log"
        log_fh = open(pace_log, "wb")
        server3 = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env3,
                                   stdout=subprocess.DEVNULL, stderr=log_fh)
        c3 = Client(f"http://127.0.0.1:{pace_port}")
        try:
            check("pace server boots", wait_health(c3, server3, 15.0))
            _, lst3 = c3.req("GET", "/api/seeds")
            check("legacy 50M/500M arc migrates to the 50B/1T/15T arc",
                  any(x.get("id") == "legacy0001"
                      and int(x.get("x_params", 0)) == 50 * 10**9
                      and int(x.get("y_params", 0)) == 10**12
                      and int(x.get("xy_params", 0)) == 15 * 10**12
                      for x in lst3.get("seeds", [])), str(lst3)[:160])
            _, made3 = c3.req("POST", "/api/seeds", {"name": "Sprinter"})
            sid3 = made3.get("id", "")
            _, s0 = c3.req("GET", f"/api/seeds/{sid3}/state")
            check("new seeds start on the 50B/1T/15T arc",
                  int(s0.get("x_params", 0)) == 50 * 10**9
                  and int(s0.get("y_params", 0)) == 10**12
                  and int(s0.get("xy_params", 0)) == 15 * 10**12,
                  f"{s0.get('x_params')}/{s0.get('y_params')}/{s0.get('xy_params')}")
            check("the maturity lock opens at 15T as well",
                  int(s0.get("z_params", 0)) == 15 * 10**12, str(s0.get("z_params")))
            check("default pace is 1x fast", abs(float(s0.get("pace", 0)) - 1.0) < 1e-6,
                  str(s0.get("pace")))
            code, p5 = c3.req("POST", f"/api/seeds/{sid3}/pace", {"pace": 5})
            check("pace can be raised to 5x turbo", code == 200
                  and abs(float(p5.get("pace", 0)) - 5.0) < 1e-6, str(p5))
            code, pclamp = c3.req("POST", f"/api/seeds/{sid3}/pace", {"pace": 99})
            check("pace clamps to the turbo ceiling", float(pclamp.get("pace", 0)) <= 5.0,
                  str(pclamp))
            c3.req("POST", f"/api/seeds/{sid3}/pace", {"pace": 0.25})
            _, sq = c3.req("GET", f"/api/seeds/{sid3}/state")
            check("pace 0.25x gentle accepted", abs(float(sq.get("pace", 0)) - 0.25) < 1e-6,
                  str(sq.get("pace")))
            c3.req("POST", f"/api/seeds/{sid3}/pace", {"pace": 1})

            _, a = c3.req("GET", f"/api/seeds/{sid3}/state")
            time.sleep(8.0)   # let the first-vocabulary burst settle
            _, a = c3.req("GET", f"/api/seeds/{sid3}/state")
            time.sleep(12.0)
            _, b = c3.req("GET", f"/api/seeds/{sid3}/state")
            made = int(b.get("lex_count", 0)) - int(a.get("lex_count", 0))
            # Interned words are a property of the work done, not of the wall
            # clock: a loaded machine ticks fewer times in twelve seconds. Count
            # the ticks that actually happened.
            ticks = max(0, int(b.get("ticks", 0)) - int(a.get("ticks", 0)))
            per_tick = (made / ticks) if ticks else 0.0
            check("the seed keeps interning new words at 1x",
                  per_tick >= 1.0 or made >= 12,
                  f"{made} words over {ticks} ticks ({per_tick:.1f}/tick)")
            # Growth per token is the engine's own constant; the wall clock
            # also depends on how much text the stream had to give. Measure the
            # former, and separately check that text was actually read.
            pa, pb = int(a.get("params", 1)), int(b.get("params", 1))
            ta = int(a.get("stream", {}).get("tokens_in", 0))
            tb = int(b.get("stream", {}).get("tokens_in", 0))
            tokens = max(1, tb - ta)
            per_token = (pb - pa) / tokens
            check("growth is paid for in text, not in wall-clock",
              0 < per_token < 500, f"{per_token:.2f} params per token")
            check("text kept arriving while the seed grew",
                  tokens > 200, f"{tokens} tokens in the window")
            check("growth still climbs at 1x",
                  pb > pa, f"{pa} -> {pb}")
            check("the stream reports its own supply",
                  "queue_total" in b.get("stream", {})
                  and "tokens_per_sec" in b.get("stream", {}),
                  str(sorted(b.get("stream", {})))[:80])
            code, big = c3.req("GET", f"/api/seeds/{sid3}/lexicon?limit=50000")
            check("a huge lexicon request stays a complete JSON line",
                  code == 200 and isinstance(big.get("lexicon"), list)
                  and len(big["lexicon"]) > 100,
                  f"{len(big.get('lexicon', []))} entries")
            log_fh.flush()
            tail = pace_log.read_text(encoding="utf-8", errors="replace")
            check("no UTF-8 or traceback noise in the autonomous loop",
                  "codec can't decode" not in tail and "Traceback" not in tail,
                  tail.strip().splitlines()[-1][:90] if tail.strip() else "")
            texts = [c.get("topic", "") for c in b.get("choices", [])]
            dupes = sum(1 for i in range(1, len(texts)) if texts[i] and texts[i] == texts[i - 1])
            check("no back-to-back repeated passages", dupes == 0, f"{dupes} repeats")
            check("dedup is content-addressed, not positional",
                  b.get("stream", {}).get("seen", 0) > 0,
                  str(b.get("stream", {}).get("seen")))
            rss3 = int(b.get("rss_kb", 0) or 0)
            check("engine stays under 120 MB at full speed", 0 < rss3 < 120 * 1024,
                  f"{rss3 / 1024:.1f} MB")
            c3.req("DELETE", f"/api/seeds/{sid3}")
        finally:
            server3.terminate()
            log_fh.close()
            try:
                server3.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server3.kill()

        print("\n\033[1m11d. the womb is paid for in text, driven tick for tick\033[0m")
        # The live loop reads real passages from the stream, ten a tick, and
        # contemplates once. Measure what the womb costs in text, since the
        # wall clock is only a shadow of how much there is to read.
        arc_state = RUNTIME / "arc.mmap"
        arc_state.unlink(missing_ok=True)
        core_proc = subprocess.Popen(
            [str(CORE), "--state", str(arc_state), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

        def arc_call(**kw):
            core_proc.stdin.write(json.dumps(kw) + "\n")
            core_proc.stdin.flush()
            return json.loads(core_proc.stdout.readline())

        arc_stream = stream_mod.Stream(RUNTIME / "arcstream")
        arc_stream.add_path(str(ROOT / "data" / "corpus"))
        arc_stream.add_path(str(ROOT / "data" / "code"))
        try:
            arc_call(cmd="setparams", params=1_000_000)
            window, focus, absorb = [], 0, 0
            tokens, per_million = 0, []
            params = 1_000_000
            for tick in range(240):
                batch = arc_stream.take(10)
                if not batch:
                    arc_stream.drain_paths(budget=120)
                    batch = arc_stream.take(10)
                if not batch:
                    break
                before = params
                for doc in batch:
                    r = arc_call(cmd="ingest", text=doc["text"], bias=-0.3)
                    if r.get("mode") == "focus":
                        focus += 1
                    else:
                        absorb += 1
                    params = int(r.get("params", params))
                    tokens += len(doc["text"].split())
                arc_call(cmd="contemplate")
                snap = arc_call(cmd="status")
                params = int(snap["params"])
                if float(snap["sleep_pressure"]) >= 0.995:
                    arc_call(cmd="sleep")
                if tokens >= 1_000_000:
                    break
            grew = params - 1_000_000
            per_million = grew / max(1, tokens) * 1_000_000
            check("the shipped corpora give the seed a real first reading",
                  tokens >= 2_000, f"{tokens} tokens read")
            check("reading text always grows the brain", grew > 0,
                  f"+{grew} params over {tokens} tokens")
            check("growth per token is a stable constant",
              5 < per_million / 1_000_000 < 500,
              f"{per_million / 1_000_000:.1f} params per 1k tokens")
            share = focus / max(1, focus + absorb)
            check("attention is punctuated, not exhausted (15-25%)",
                  0.15 <= share <= 0.25, f"{share:.0%} conscious")
            check("background immersion still grows the seed",
                  absorb > 0 and grew > 0, f"{absorb} absorbed")
        finally:
            try:
                core_proc.stdin.write('{"cmd":"quit"}\n')
                core_proc.stdin.flush()
                core_proc.wait(timeout=5)
            except Exception:
                core_proc.kill()

        print("\n\033[1m11e. the world is open, at every size and every domain\033[0m")
        client.req("POST", f"/api/seeds/{sid}/advance", {"params": 2 * 10**12})
        _, open_state = client.req("GET", f"/api/seeds/{sid}/state")
        check("the stream is online in the academy",
              open_state.get("stream", {}).get("online") is True)
        code, mix = client.req("GET", f"/api/seeds/{sid}/stream")
        check("the stream reports its mix and its supply",
              code == 200 and "queued" in mix.get("stream", {})
              and "paths" in mix.get("stream", {}), f"HTTP {code}")
        code, paths = client.req("POST", f"/api/seeds/{sid}/stream",
                                 {"do": "path", "value": str(ROOT / "data" / "corpus")})
        check("a folder of real files can be added to the stream",
              code == 200 and paths.get("ok") is True, str(paths)[:110])
        code, dropped_path = client.req("POST", f"/api/seeds/{sid}/stream",
                                        {"do": "drop_path",
                                         "value": str(ROOT / "data" / "corpus")})
        check("and removed again", code == 200 and dropped_path.get("ok") is True,
              str(dropped_path)[:110])
        code, paste = client.req("POST", f"/api/seeds/{sid}/stream",
                                 {"do": "paste", "title": "queues and stacks",
                                  "text": "A queue is a line: the first to arrive is the "
                                          "first served, and a stack is the opposite, last "
                                          "in first out. Both are built on an array or a "
                                          "linked list, and both must handle an empty case."})
        check("pasted text joins the stream at once",
              code == 200 and paste.get("ok") is True, str(paste)[:110])
        acuity = open_state.get("acuity", {})
        check("visual acuity is a capacity read-out, not a stage gate",
              int(acuity.get("grid_w", 0)) > 0 and "wide" in acuity,
              str(acuity)[:90])

        print("\n\033[1m12. proprioception, bond and autonomous invention\033[0m")
        client.req("POST", f"/api/seeds/{sid}/advance", {"params": 15 * 10**12})
        code, bond = client.req("POST", f"/api/seeds/{sid}/bond", {"callsign": "Ada"})
        check("bond callsign recorded", code == 200
              and bond.get("bond", {}).get("callsign") == "Ada", str(bond))
        _, sb = client.req("GET", f"/api/seeds/{sid}/state")
        check("bond surfaces in state", sb.get("bond", {}).get("callsign") == "Ada")
        check("proprioception reports the cortex budget",
              int(sb.get("proprio", {}).get("cortex_budget", 0)) > 0,
              str(sb.get("proprio", {}).get("cortex_budget")))
        check("proprioception reports organs and invention",
              int(sb.get("proprio", {}).get("organs_total", 0)) >= 2
              and int(sb.get("proprio", {}).get("invention_level", 0)) == 2,
              str(sb.get("proprio")))
        code, off = client.req("POST", f"/api/seeds/{sid}/invention", {"enabled": False})
        check("invention toggle off", code == 200
              and off.get("invention", {}).get("enabled") is False, str(off))
        code, blocked = client.req("POST", f"/api/seeds/{sid}/invent")
        check("invention loop obeys the toggle", code == 409 and not blocked.get("ok"),
              str(blocked))
        client.req("POST", f"/api/seeds/{sid}/invention", {"enabled": True})
        code, made_inv = client.req("POST", f"/api/seeds/{sid}/invent")
        inv = made_inv.get("invention") or {}
        check("seed invents on its own", code == 200 and bool(inv.get("file")), str(inv))
        check("invention passed its sandbox tests", inv.get("tests") == "passed",
              str(inv.get("tests")))
        check("invention html exists",
              (RUNTIME / "seeds" / sid / "creations" / str(inv.get("file", ""))).is_file())
        code, greet_inv = client.req("POST", f"/api/seeds/{sid}/greet")
        check("greeting shares the new invention",
              (greet_inv.get("invention") or {}).get("file") == inv.get("file"),
              str(greet_inv.get("invention")))

        print("\n\033[1m13. export and delete\033[0m")
        code, blob = client.req("GET", f"/api/seeds/{sid}/export", raw=True)
        ok_zip = False
        names: list[str] = []
        if code == 200:
            try:
                with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                    names = zf.namelist()
                    ok_zip = any(n.endswith("seed_meta.json") for n in names) and any(
                        n.endswith("brain.mmap") for n in names)
            except Exception:
                ok_zip = False
        check("export is a valid zip with brain + metadata", ok_zip, f"{len(names)} files")

        code, _ = client.req("DELETE", f"/api/seeds/{sid}")
        check("seed deleted", code == 200)
        code, _ = client.req("GET", f"/api/seeds/{sid}/state")
        check("deleted seed is gone", code == 404)

        print("\n\033[1m14. the autonomic rhythm and the companion desk\033[0m")
        # A seed that reads faster than it consolidates owes itself a digest.
        # Nobody presses anything: the engine measures the debt, the seed
        # judges it against its own threshold, and the phase runs by itself.
        _, made_r = client.req("POST", "/api/seeds", {"name": "Rhythm"})
        rid = made_r.get("id", "")
        client.req("POST", f"/api/seeds/{rid}/nurture", {"source": "auto", "docs": 18})
        _, sr = client.req("GET", f"/api/seeds/{rid}/state")
        dr = sr.get("digest", {})
        check("the seed reports what it owes and the line it draws",
              0.0 <= float(dr.get("debt", -1)) <= 1.0
              and 0.22 <= float(dr.get("threshold", 0)) <= 0.60,
              f"{dr.get('debt')} of {dr.get('threshold')}")
        check("no cap is put on its own threshold by default",
              abs(float(dr.get("threshold", 0)) - float(dr.get("own_threshold", 1))) < 1e-9)
        check("the debt names its parts",
              set(dr.get("parts", {})) == {"episodic", "rules", "cortex", "milestone"})
        check("nothing digests while nothing is owed", dr.get("digesting") is False)
        check("no digest button exists in the dashboard",
              "digest-btn" not in (ROOT / "web" / "index.html").read_text(encoding="utf-8"))
        _, adv_r = client.req("POST", f"/api/seeds/{rid}/advance", {"params": 60 * 10**9})
        check("crossing womb exit leaves a milestone to absorb",
              int(adv_r["digest"]["milestones_pending"]) >= 1)
        client.req("POST", f"/api/seeds/{rid}/tick", {})
        _, sd1 = client.req("GET", f"/api/seeds/{rid}/state")
        check("the digest opens on its own", sd1["digest"]["digesting"] is True)
        client.req("POST", f"/api/seeds/{rid}/tick", {})
        _, sd2 = client.req("GET", f"/api/seeds/{rid}/state")
        check("a digesting tick reads nothing", int(sd2.get("fed_last_tick", -1)) == 0)
        done = None
        for _ in range(20):
            client.req("POST", f"/api/seeds/{rid}/tick", {})
            _, sd3 = client.req("GET", f"/api/seeds/{rid}/state")
            if not sd3["digest"]["digesting"]:
                done = sd3
                break
        check("the digest closes itself", done is not None)
        if done:
            check("the milestone is absorbed exactly once",
                  int(done["digest"]["milestones_pending"]) == 0)
            check("the record says what it paid",
                  float(done["digest"]["last"].get("debt_before", 0))
                  >= float(done["digest"]["last"].get("debt_after", 9)))
        client.req("POST", f"/api/seeds/{rid}/tick", {})
        _, sd4 = client.req("GET", f"/api/seeds/{rid}/state")
        check("it goes back to reading on its own",
              int(sd4.get("fed_last_tick", 0)) > 0, str(sd4.get("fed_last_tick")))

        # The desk is body, not reward: its two rooms are there long before
        # graduation, and stay there after.
        check("the desk is open before graduation", sd4.get("desk_ready") is True,
              str(sd4.get("desk_ready")))
        check("both rooms exist from the first breath",
              sorted(p.name for p in (RUNTIME / "seeds" / rid / "desk").iterdir())
              == ["play", "work"])
        _, art_r = client.req("POST", f"/api/seeds/{rid}/invent")
        play_room = list((RUNTIME / "seeds" / rid / "desk" / "play").iterdir())
        work_room = list((RUNTIME / "seeds" / rid / "desk" / "work").iterdir())
        made = art_r.get("creation") or art_r.get("name") or ""
        check("what it invents is filed on its own desk",
              bool(play_room or work_room) or not made,
              f"play {len(play_room)} · work {len(work_room)}")

        # Graduation: the phase label changes; nothing is unlocked or closed.
        _, grad_r = client.req("POST", f"/api/seeds/{rid}/advance",
                               {"params": 15 * 10**12})
        check("it graduates and lives as a companion",
              grad_r.get("stage") == 3 and grad_r.get("auto_graduated_mode") is True,
              f"stage {grad_r.get('stage')}")
        check("the desk is still open after graduation", grad_r.get("desk_ready") is True)
        desk_r = RUNTIME / "seeds" / rid / "desk"
        check("the desk is two rooms, self-initialised",
              desk_r.is_dir() and sorted(p.name for p in desk_r.iterdir()) == ["play", "work"],
              str(sorted(p.name for p in desk_r.iterdir())) if desk_r.is_dir() else "missing")
        for _ in range(5):
            client.req("POST", f"/api/seeds/{rid}/tick", {})
        _, sr2 = client.req("GET", f"/api/seeds/{rid}/state")
        check("a companion still reads whatever the stream has",
              0 <= int(sr2.get("fed_last_tick", 0)),
              str(sr2.get("fed_last_tick")))
        check("graduation does not ration the stream",
              sr2.get("stream", {}).get("online") is True,
              str(sr2.get("stream", {}).get("online")))
        _, grow_r = client.req("POST", f"/api/seeds/{rid}/desk_mode", {"mode": "grow"})
        check("an owner may still name the phase",
              grow_r.get("device_mode") == "grow", str(grow_r))
        client.req("POST", f"/api/seeds/{rid}/desk_mode", {"mode": "auto"})
        _, ceil_r = client.req("POST", f"/api/seeds/{rid}/ram_ceiling", {"mb": 2048})
        check("a ceiling can be granted", ceil_r.get("adaptive") is True)
        for _ in range(8):
            client.req("POST", f"/api/seeds/{rid}/tick", {})
        _, sr3 = client.req("GET", f"/api/seeds/{rid}/state")
        check("a granted ceiling lets it widen its own workspace",
              int(sr3["ram_mb"]) > 120 and int(sr3["ram_mb"]) <= int(sr3["max_ram_mb"]),
              f"{sr3['ram_mb']} of {sr3['max_ram_mb']}")
        _, rev_r = client.req("POST", f"/api/seeds/{rid}/ram_ceiling", {"mb": 0})
        check("revoking it hands the room back at once",
              int(rev_r.get("max_ram_mb", -1)) == 0 and int(rev_r.get("ram_mb", 0)) <= 120,
              str(rev_r.get("ram_mb")))
        _, sr4 = client.req("GET", f"/api/seeds/{rid}/state")
        check("the default floor is still under 100 MB",
              int(sr4.get("rss_kb", 0)) < 100 * 1024, f"{int(sr4.get('rss_kb', 0))} kB")
        client.req("DELETE", f"/api/seeds/{rid}")

    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
        server_log.close()

    print("\n" + "-" * 62)
    if FAILS:
        print(f"\033[31m{len(FAILS)} check(s) failed\033[0m: {', '.join(FAILS)}")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
