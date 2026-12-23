#!/usr/bin/env python3
"""The digest gate and the two-region cortex split.

Checks, with no mocks:
1. Concept extraction picks definitional sentences, skips questions, clips.
2. Gate accounting: received bytes are digested or dropped; percent reaches
   100; a failed engine requeues the page; restart does not strand progress.
3. Engine routing: dialogue and digested concepts train the base region;
   raw reading trains the study region; base and study token counts diverge.
4. The dashboard exposes the gate progress bar and renderer.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
sys.path.insert(0, str(ROOT / "server"))
import digest as digest_mod  # noqa: E402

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


def test_extract() -> None:
    print("\n\033[1m1. concept extraction\033[0m")
    doc = (
        "What is a cache?\n"
        "A cache is a small fast memory that stores data so future requests are served faster.\n"
        "It is nice.\n"
        "Which cache should I use?\n"
        "Memory holds the data a program is using right now.\n"
    )
    lines = digest_mod.extract_concepts(doc, limit=4)
    check("concept lines are produced", 1 <= len(lines) <= 4, str(lines))
    check("the definition is chosen", any("cache is a small fast memory" in l for l in lines))
    check("a second fact is chosen", any("memory holds the data" in l.lower() for l in lines))
    check("questions are never concepts", not any(l.endswith("?") for l in lines))
    check("lines are sentences", all(l.endswith(".") for l in lines), str(lines))
    check("empty text yields nothing", digest_mod.extract_concepts("   ") == [])
    long_line = "A buffer is a region of memory that stores bytes " + ("for reading and writing " * 12)
    clipped = digest_mod.extract_concepts(long_line, limit=1)
    check("long lines are clipped", bool(clipped) and len(clipped[0]) <= digest_mod.MAX_LINE_CHARS + 1,
          str(len(clipped[0]) if clipped else 0))
    code = digest_mod.extract_concepts("def double(x):\n    return x * 2\n", limit=1)
    check("a code line survives as code", bool(code) and "def double(x):" in code[0], str(code))


def test_dialogue() -> None:
    print("\n\033[1m1b. dialogue extraction (talk stage)\033[0m")
    labeled = (
        "Q: Why does a hash table need to be resized?\n"
        "A: Because the load factor grows and collisions become frequent.\n"
        "\n"
        "Q: What should I do when I am wrong?\n"
        "A: Say so plainly, repair what you broke, and write down\n"
        "what the mistake taught you.\n"
    )
    pairs = digest_mod.extract_dialogue(labeled)
    check("labeled pairs are extracted", len(pairs) == 2, str(pairs))
    check("speaker labels are stripped",
          all("Q:" not in p and "A:" not in p for p in pairs), str(pairs))
    check("a wrapped answer is joined", any("write down what the mistake" in p for p in pairs),
          str(pairs))
    check("a pair keeps question then answer",
          pairs and pairs[0].startswith("Why does a hash table") and
          "? Because the load factor" in pairs[0], str(pairs[:1]))

    plain = (
        "hey. hello, how are you?\n"
        "how are you? i am well, thank you for asking.\n"
        "what is your name? my name is seedmind, and i am still becoming.\n"
    )
    pp = digest_mod.extract_dialogue(plain)
    check("transcript pairs are extracted", len(pp) == 3, str(pp))
    check("transcript pairs keep both turns",
          pp and pp[0] == "Hey. Hello, how are you?", str(pp[:1]))

    prose = (
        "A cache is a small fast store that keeps answers close to the place "
        "they are needed. It is used by every layer of a computer.\n"
        "Memory holds the data a program is using right now. The operating "
        "system gives each process its own space.\n"
        "A loop repeats a block of work until a condition is met. Most "
        "programs spend their time inside one.\n"
    )
    check("prose is never mistaken for a dialogue", digest_mod.extract_dialogue(prose) == [])
    check("empty text yields no pairs", digest_mod.extract_dialogue("  ") == [])
    cs = digest_mod.extract_concepts(
        "Q: What is a cache?\nA: A cache stores the answer for the next request.\n"
        "Memory holds the data a program is using.\n", limit=4)
    check("concept extraction skips speaker labels",
          not any(c.startswith(("A:", "Q:")) for c in cs), str(cs))


def test_purity() -> None:
    print("\n\033[1m1c. chat purity (speaking region only)\033[0m")
    import app as app_mod
    check("purity admits only the speaking region",
          app_mod.PURE_REPLY_SOURCES == ("predict", "code"))
    vocab = {"hello", "how", "are", "you", "memory", "holds", "the",
             "data", "program", "is", "using", "a"}
    check("a real sentence is speech-like",
          app_mod.speech_like("Memory holds the data a program is using.",
                              "what is data", vocab))
    check("babble is not speech-like",
          not app_mod.speech_like(
              "Ot Is meds defind meds and memory uechaurites am olgain.",
              "explain memory to me", vocab))
    check("the question's own words count as known",
          app_mod.speech_like("Apple. What is an apple?", "what is an apple", vocab))
    js = (ROOT / "web" / "app.js").read_text()
    css = (ROOT / "web" / "style.css").read_text()
    check("babble is shown as babble and never learned back",
          "msg-tag babble" in js and ".msg-tag.babble" in css
          and "babble_skipped" in (ROOT / "server" / "app.py").read_text())


def test_unseen_and_self_qa() -> None:
    print("\n\033[1m1d. unseen scoreboard, self-questioning, simple feed\033[0m")
    import probes as probes_mod
    probes = probes_mod.load_probes()
    check("the probe set is substantial", len(probes) >= 25, str(len(probes)))
    corpus = " ".join(p.read_text(encoding="utf-8", errors="ignore").lower()
                      for p in (ROOT / "data" / "corpus").glob("*.txt"))
    leaked = [p for p in probes if p.lower() in corpus]
    check("no probe appears in the training corpus", not leaked, str(leaked[:3]))
    check("no probe is an exact taught question",
          not any(p.lower() + "?" in corpus or p.lower() + "." in corpus for p in probes))
    check("the probes folder is not a stream path",
          "data\" / \"probes\"" not in (ROOT / "server" / "stream.py").read_text()
          and "probes" not in (ROOT / "server" / "app.py").read_text().split("self.stream.paths.append")[0][-200:])
    blind = probes_mod.blind_prompts()
    outside = probes_mod.outside_prompts()
    check("the blind sets are substantial", len(blind) >= 60, str(len(blind)))
    check("the outside set is substantial", len(outside) >= 10, str(len(outside)))
    held = [p.lower() for p in blind + outside]
    check("no blind or outside prompt appears in the corpus",
          not [p for p in held if p in corpus], str([p for p in held if p in corpus][:3]))
    check("the trainer scores blind and outside prompts each epoch",
          "evaluate_all(core" in (ROOT / "scripts" / "train_seed.py").read_text()
          and "predict_grow" in (ROOT / "scripts" / "train_seed.py").read_text())
    vocab = {"the", "moon", "is", "bright", "a", "and", "round", "what"}
    good = probes_mod.score_reply("what is the moon", "The moon is bright and round.", vocab)
    check("a clean on-topic sentence scores", good["sentence"] and good["on_topic"]
          and not good["babble"], str(good))
    check("a full definition counts as useful",
          probes_mod.score_reply("what is a star",
                                 "A star is a ball of burning gas that shines far away at night.",
                                 vocab)["useful"])
    check("a keyword-bearing broken fragment is not useful",
          not probes_mod.score_reply("what is food",
                                     "The food . i am the wake and read to talk.", vocab)["useful"])
    check("a bare kind-of skeleton is not useful",
          not probes_mod.score_reply("what is a star", "Star is a kind of burning.",
                                     vocab)["useful"])
    check("a one-word greeting is useful",
          probes_mod.score_reply("hi there", "Hello.", vocab)["useful"])
    junk = probes_mod.score_reply("what is the moon", "Thma ints br dt moon aa.", vocab)
    check("babble is flagged and not a sentence", junk["babble"] or not junk["sentence"], str(junk))
    check("a one-word reply is answered but not a sentence",
          probes_mod.score_reply("hi", "Hello!", vocab)["answered"]
          and not probes_mod.score_reply("hi", "Hello!", vocab)["sentence"])
    check("'a' and 'i' are not junk",
          probes_mod.score_reply("how are you", "I am a friend.", vocab)["sentence"])

    sq = digest_mod.self_questions(
        "A cache is a small fast store that keeps answers nearby. "
        "What is a cache? It is a store. Memory holds data.", limit=4)
    check("a definition becomes a question it asks itself",
          any(q.startswith("What is a cache? A cache is") for q in sq), str(sq))
    check("self-questions never invent the answer",
          all(q.split("? ", 1)[1] in
              "A cache is a small fast store that keeps answers nearby." for q in sq), str(sq))
    check("a question is never its own lesson",
          not any("What is a cache? What is a cache" in q for q in sq))

    stream_src = (ROOT / "server" / "stream.py").read_text()
    app_src = (ROOT / "server" / "app.py").read_text()
    check("simple English is the beginner-phase feed",
          "simple.wikipedia.org" in stream_src
          and "self.stream.simple = self.beginner_feed()" in app_src
          and "def beginner_feed" in app_src)
    check("self-questions feed the speaking region in train",
          "digest_mod.self_questions(doc[\"text\"]" in app_src and "\"self_qa\"" in app_src)
    check("the unseen scoreboard is wired to state, tick and stream",
          "def evaluate_unseen" in app_src and "self._unseen_tick()" in app_src
          and '"unseen":' in app_src and 'what == "probe"' in app_src)
    js = (ROOT / "web" / "app.js").read_text()
    html = (ROOT / "web" / "index.html").read_text()
    check("the dashboard shows the unseen score",
          "function renderUnseen" in js and "unseen-run" in js
          and 'id="unseen-box"' in html and "Unseen scoreboard" in html)


def test_gate_accounting() -> None:
    print("\n\033[1m2. gate accounting and retry\033[0m")
    gate = digest_mod.DigestGate()
    doc = ("A cache is a small fast memory that stores data so future requests are served faster. "
           "Memory holds the data a program is using right now. " * 3)
    for _ in range(3):
        gate.receive(doc, "test", "language")
    snap = gate.snapshot()
    check("received bytes and docs are counted",
          snap["received_bytes"] == len(doc.encode()) * 3 and snap["received_docs"] == 3,
          f"{snap['received_docs']} docs")
    check("pending work shows 0%", snap["percent"] == 0.0 and snap["pending_docs"] == 3, str(snap["percent"]))
    seen: list[str] = []

    def learn(text: str, weight: int):
        seen.append(text)
        return {"ok": True, "learned": 3}

    done = gate.digest_tick(learn, budget_bytes=10 ** 9, seconds=5.0)
    snap = gate.snapshot()
    check("all queued docs digest", done == 3 and snap["pending_docs"] == 0, str(done))
    check("progress reaches 100%", snap["percent"] == 100.0, str(snap["percent"]))
    check("concepts and compression are tracked",
          snap["concepts"] == len(seen) and snap["concepts"] > 0 and snap["compression"] > 1.0,
          f"{snap['concepts']} concepts, {snap['compression']}x")
    check("the gate names its regions and extractor",
          snap["regions"] == ["study:raw", "concepts:base", "dialogue:base"]
          and snap["extractor"] == "rule-based")

    # A failing engine must not lose the page or claim progress.
    gate.receive(doc, "test", "language")
    before = gate.snapshot()
    done = gate.digest_tick(lambda t, w: {"ok": False}, budget_bytes=10 ** 9, seconds=5.0)
    after = gate.snapshot()
    check("a failed learn is requeued, not counted",
          done == 0 and after["pending_docs"] == 1 and after["percent"] == before["percent"],
          f"{after['pending_docs']} pending, {after['percent']}%")
    check("a retry then digests it", gate.digest_tick(learn, budget_bytes=10 ** 9, seconds=5.0) == 1
          and gate.snapshot()["percent"] == 100.0)

    # Overflow drops the oldest pages and still ends at 100%.
    gate2 = digest_mod.DigestGate()
    big = "A loop repeats a block of work until a condition is met. " * 220
    for _ in range(digest_mod.MAX_PENDING_DOCS + 5):
        gate2.receive(big, "test", "language")
    s2 = gate2.snapshot()
    check("queue overflow is bounded", s2["pending_docs"] <= digest_mod.MAX_PENDING_DOCS,
          str(s2["pending_docs"]))
    check("overflow is booked as dropped, not pending",
          s2["dropped_bytes"] > 0 and s2["pending_docs"] < s2["received_docs"])

    # A restart closes the gap instead of sticking below 100%.
    gate3 = digest_mod.DigestGate()
    gate3.receive(doc, "test", "language")
    restored = digest_mod.DigestGate(gate3.state())
    s3 = restored.snapshot()
    check("a restart never strands the bar", s3["percent"] == 100.0 and s3["pending_docs"] == 0,
          f"{s3['percent']}%")


def core_call(proc: subprocess.Popen, **kw) -> dict:
    proc.stdin.write(json.dumps(kw) + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def test_engine_routing() -> None:
    print("\n\033[1m3. engine routing: base vs study\033[0m")
    if not CORE.is_file():
        check("engine binary exists", False, str(CORE))
        return
    d = tempfile.mkdtemp(prefix="seedmind-gate-")
    proc = subprocess.Popen(
        [str(CORE), "--state", os.path.join(d, "s.json"), "--seed", "1",
         "--cortex", os.path.join(d, "cx.mmap"), "--cortex-max", str(64 << 20), "--serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    try:
        st0 = core_call(proc, cmd="status")
        c0 = st0.get("cortex", {})
        check("both regions are bound at birth",
              c0.get("predict", {}).get("on") is True and c0.get("study", {}).get("on") is True)
        check("both regions are separate objects",
              c0["predict"].get("arch") and c0["study"].get("arch"))

        for _ in range(3):
            core_call(proc, cmd="nurture", text="a cache stores the answer so the next request is cheap",
                      domain="language", weight=1)
        st1 = core_call(proc, cmd="status")["cortex"]
        base1, study1 = st1["predict"]["tokens"], st1["study"]["tokens"]
        check("reading trains the study region", study1 > 60, str(study1))
        check("reading does not train the speaking region", base1 == c0["predict"]["tokens"],
              f"{base1} vs {c0['predict']['tokens']}")

        core_call(proc, cmd="nurture", text="hello. how are you? i am well, thank you.",
                  domain="dialogue", weight=1)
        st2 = core_call(proc, cmd="status")["cortex"]
        base2, study2 = st2["predict"]["tokens"], st2["study"]["tokens"]
        check("dialogue trains the speaking region", base2 > base1, f"{base1} -> {base2}")
        check("dialogue does not train the study region", study2 == study1)

        r = core_call(proc, cmd="digest", text="a cache stores an answer for later requests", weight=2)
        check("digest command files a concept", r.get("ok") is True and int(r.get("learned", 0)) > 0, str(r))
        st3 = core_call(proc, cmd="status")["cortex"]
        check("digest trains the speaking region only",
              st3["predict"]["tokens"] > base2 and st3["study"]["tokens"] == study2,
              f"base {base2} -> {st3['predict']['tokens']}, study {study2} -> {st3['study']['tokens']}")
        labels = [t.get("label") for t in st3.get("trunk_map", [])]
        check("concepts are filed under their own trunk", "concepts" in labels, str(labels))
        # Once the seed can talk, reading is flagged `speak` by the caller and
        # trains the speaking region itself (not the silent study mirror), so
        # it learns English prose and not only its drilled question/answer pairs.
        core_call(proc, cmd="ingest", text="A planet is a large round body that orbits a star.",
                  speak=1)
        st4 = core_call(proc, cmd="status")["cortex"]
        check("reading marked speak trains the speaking region, not the study mirror",
              st4["study"]["tokens"] == st3["study"]["tokens"]
              and st4["predict"]["tokens"] > st3["predict"]["tokens"],
              f"predict {st3['predict']['tokens']} -> {st4['predict']['tokens']}, "
              f"study {st3['study']['tokens']} -> {st4['study']['tokens']}")
        check("study region weights are reported",
              st3["study"].get("params", 0) > 0 and st3["predict"].get("params", 0) > 0)
        check("total params include both regions",
              int(r.get("params", 0)) > int(st3["predict"]["params"]) + int(st3["study"]["params"]) - 1,
              f"total {r.get('params')}")
        check("study has no say entry point exposed in stats", "speaks" in st3["study"])
    finally:
        try:
            core_call(proc, cmd="quit")
        except Exception:
            pass
        proc.kill()
        shutil.rmtree(d, ignore_errors=True)


def test_ui() -> None:
    print("\n\033[1m4. dashboard\033[0m")
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "web" / "style.css").read_text(encoding="utf-8")
    check("reading panel has the digest progress bar",
          'id="gate-progress"' in html and 'id="gate-fill"' in html
          and 'role="progressbar"' in html and 'id="gate-pct"' in html)
    check("the gate renderer is wired", "function renderGate" in js and "renderGate(s)" in js)
    check("the bar is styled", ".gate-bar" in css and ".gate-head" in css)
    check("the diet stage is shown beside the gate", "talk stage (" in js and "s.diet" in js)
    check("quiet turns render as a non-verbal state",
          "msg-tag quiet" in js and ".msg.quiet" in css)


def main() -> int:
    test_extract()
    test_dialogue()
    test_purity()
    test_unseen_and_self_qa()
    test_gate_accounting()
    test_engine_routing()
    test_ui()
    print("\n" + "-" * 62)
    if FAILS:
        print(f"\033[31m{len(FAILS)} check(s) failed\033[0m: {', '.join(FAILS)}")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
