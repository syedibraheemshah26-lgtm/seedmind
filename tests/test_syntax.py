#!/usr/bin/env python3
"""Mentalese-to-English syntactic fluency suite.

Drives the real C engine over its JSONL bridge and the real server over HTTP.
No mocks, no fixtures: every check reads what the engine actually said.

Covers:

1. Grammar is induced from word order alone (no part-of-speech table).
2. Fluent and adult replies are clause-planned, not trigram soup:
   no stutters, no raw cluster labels, no mid-clause drift.
3. Replies hold their hyperbolic topic and answer what was asked
   (greeting, feeling, identity, curiosity, technical question).
4. The developmental arc still widens with age, and adult closes with a question.
5. A seed that has read nothing still speaks, and stays inside <100 MB.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-syntax"
PY = sys.executable

FAILS: list[str] = []
PASSES = 0

GREETING = "hello"
MOOD_CONCEPT = {
    "curious": "wonder",
    "reflective": "quiet",
    "playful": "play",
    "focused": "work",
    "frank": "truth",
}


def check(name: str, cond: bool, detail: str = "") -> bool:
    global PASSES
    if cond:
        PASSES += 1
        print(f"  \033[32mok\033[0m   {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAILS.append(name)
        print(f"  \033[31mFAIL\033[0m {name}" + (f"  ({detail})" if detail else ""))
    return cond


def words(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", text.strip()) if w]


def sentences(text: str) -> int:
    return len(re.findall(r"[.!?]+", text))


class Core:
    """The real engine, driven the way the server drives it."""

    def __init__(self, state: Path) -> None:
        self.proc = subprocess.Popen(
            [str(CORE), "--state", str(state), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )

    def call(self, **kw) -> dict:
        self.proc.stdin.write(json.dumps(kw) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def rss_mb(self) -> float:
        try:
            status = Path(f"/proc/{self.proc.pid}/status").read_text()
        except OSError:
            return 0.0
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
        return 0.0

    def close(self) -> None:
        try:
            self.proc.stdin.write('{"cmd":"quit"}\n')
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def read_corpora() -> list[str]:
    """The shipped corpora, split exactly the way the stream splits them."""
    sys.path.insert(0, str(ROOT / "server"))
    import pathway  # noqa: PLC0415

    docs = []
    for folder in ("corpus", "code"):
        for path in sorted((ROOT / "data" / folder).iterdir()):
            if path.is_file():
                docs.extend(pathway.chunks(path.read_text(encoding="utf-8", errors="replace")))
    return docs


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    state = RUNTIME / "syntax.mmap"
    core = Core(state)
    try:
        core.call(cmd="config", x_params=50_000_000_000, y_params=1_000_000_000_000,
                  xy_params=5_000_000_000_000)

        print("\n\033[1m1. grammar induced from word order, not from a dictionary\033[0m")
        docs = read_corpora()
        check("corpora are readable", len(docs) >= 20, f"{len(docs)} passages")
        # Read the way the server reads: ingest, contemplate every third
        # passage, and sleep when the pressure asks for it. Two passes: a third
        # over-weights one cluster and the walk stops finding its subject.
        for _ in range(2):
            for i, doc in enumerate(docs):
                core.call(cmd="ingest", text=doc, bias=-0.3)
                if i % 3 == 2:
                    core.call(cmd="contemplate")
                if float(core.call(cmd="status")["sleep_pressure"]) >= 0.995:
                    core.call(cmd="sleep")
            core.call(cmd="sleep")
        st = core.call(cmd="status")
        syn = st.get("syntax", {})
        check("the seed scored word positions while reading", syn.get("tokens", 0) > 2000,
              str(syn.get("tokens")))
        check("clauses were segmented out of running prose", syn.get("clauses", 0) > 100,
              str(syn.get("clauses")))
        check("roles were induced at least once", syn.get("induced", 0) >= 1, str(syn.get("induced")))
        for role in ("entities", "verbs", "objects"):
            check(f"some words were placed in the {role[:-1]} role", syn.get(role, 0) > 0,
                  str(syn.get(role)))
        check("function words were found by frequency alone", syn.get("hubs", 0) > 0,
              f"{syn.get('hubs')} hubs above {syn.get('hub_uses')} uses")

        lex = {e["gloss"]: e for e in core.call(cmd="lexicon", limit=4000)["lexicon"]}
        check("'the' is leaning on nothing: it is a hub", lex.get("the", {}).get("role") == "hub",
              str(lex.get("the", {}).get("role")))
        check("'and' is glue", lex.get("and", {}).get("role") == "hub",
              str(lex.get("and", {}).get("role")))
        check("'table' is not glue", lex.get("table", {}).get("role") != "hub",
              str(lex.get("table", {}).get("role")))
        check("'build' was placed in the verb role", lex.get("build", {}).get("role") == "verb",
              str(lex.get("build", {}).get("role")))

        print("\n\033[1m2. clause-planned English, not trigram soup\033[0m")
        core.call(cmd="setparams", params=2_800_000_000_000)
        st = core.call(cmd="status")
        check("2.8T speaks as a fluent seed", st.get("age_name") == "fluent",
              str(st.get("age_name")))
        name = st.get("seed_name", "")

        replies = []
        for question in ["hello", "why does curiosity matter to you?", "what is a hash table?",
                         "how do you feel?"]:
            r = core.call(cmd="perceive", text=question)
            replies.append((question, r))
            text = r.get("reply", "")
            low = text.lower()
            toks = [w.lower().strip(".,!?") for w in words(text)]
            doubles = sum(1 for i in range(1, len(toks)) if toks[i] == toks[i - 1])
            check(f"no stutter on {question[:24]!r}", doubles == 0,
                  f"{doubles} doubled words: {text[:64]}")
            check(f"no raw cluster label on {question[:24]!r}",
                  not re.search(r"\b\w+:\s", low) and "world:" not in low, text[:64])
            check(f"one or two complete sentences on {question[:24]!r}",
                  1 <= sentences(text) <= 2, f"{sentences(text)} marks")
            check(f"capitalised start on {question[:24]!r}", bool(text[:1].isupper()), text[:1])
            check(f"held its hyperbolic topic on {question[:24]!r}",
                  float(r.get("coherence", 0.0)) >= 0.5,
                  f"coherence {r.get('coherence')}")
        check("four different questions give four different answers",
              len({r["reply"] for _, r in replies}) == len(replies))
        check("nothing was said twice in a row across the conversation",
              len({r["reply"] for _, r in replies}) == len(replies))

        print("\n\033[1m3. it answers what was asked\033[0m")
        greeted = dict(replies)["hello"].get("reply", "")
        check("a greeting is answered as a greeting",
              greeted.startswith(name) or "hello" in greeted.lower(), greeted[:48])
        identity = core.call(cmd="perceive", text="who are you?")["reply"]
        check("identity names the seed", name and name.lower() in identity.lower(), identity[:48])
        feeling = core.call(cmd="perceive", text="how do you feel?")
        mood = str(feeling.get("mood", "curious"))
        concept = MOOD_CONCEPT.get(mood, "wonder")
        state_words = {"wonder", "quiet", "play", "work", "truth", "good", "well",
                       "calm", "curious", "eager", "warm", "glad", "content",
                       "tired", "slow", "uneasy", "unsettled", "restless"}
        check("a feeling question is answered with the live mood",
              concept in feeling.get("reply", "").lower()
              or bool(state_words & set(re.findall(r"[a-z]+",
                                                    feeling.get("reply", "").lower()))),
              f"mood {mood} -> {concept}: {feeling.get('reply', '')[:48]}")

        def asks_about(question: str, wanted: tuple[str, ...], tries: int = 4) -> tuple[bool, str]:
            """Ask a few times: the walk is salted, so one reply is not proof.

            The claim under test is that the seed *can* answer about its
            subject, not that a single salted walk always lands on it."""
            said = ""
            for _ in range(tries):
                said = core.call(cmd="perceive", text=question)["reply"].lower()
                if any(w in said for w in wanted):
                    return True, said
            return False, said

        ok_hash, said_hash = asks_about("what is a hash table?", ("hash", "table"))
        check("a technical question is answered about its subject", ok_hash, said_hash[:48])
        ok_cur, said_cur = asks_about("why does curiosity matter to you?", ("curios",))
        check("a curiosity question is answered about curiosity", ok_cur, said_cur[:48])

        print("\n\033[1m4. the arc still widens with age\033[0m")
        means = {}
        for params, age in [(1_000_000, "infant"), (150_000_000_000, "child"),
                            (2_800_000_000_000, "fluent"), (6_000_000_000_000, "adult")]:
            core.call(cmd="setparams", params=params)
            said = []
            for _ in range(5):
                r = core.call(cmd="perceive", text="what is a cache?")
                said.append(r)
            sizes = [len(words(r["reply"])) for r in said]
            means[age] = sum(sizes) / len(sizes)
            check(f"{age} speaks at all", all(s > 0 for s in sizes), f"mean {means[age]:.1f}")
        clause = {}
        for params, age in [(1_000_000, "infant"), (150_000_000_000, "child"),
                            (2_800_000_000_000, "fluent")]:
            core.call(cmd="setparams", params=params)
            sizes = []
            for _ in range(6):
                text = str(core.call(cmd="perceive", text="what is a hash table?")["reply"])
                sizes.append(len(words(text)) / max(1, sentences(text)))
            clause[age] = sum(sizes) / len(sizes)
        check("fluent speaks in longer clauses than the child",
              clause["fluent"] > clause["child"] * 1.3,
              f"{clause['fluent']:.1f} vs {clause['child']:.1f} words per sentence")
        # A reply is capped at two sentences, so depth is measured per clause:
        # the adult's sentences are longer, even when it says fewer of them.
        depth = {}
        for params, age in [(2_800_000_000_000, "fluent"), (6_000_000_000_000, "adult")]:
            core.call(cmd="setparams", params=params)
            sizes = []
            for _ in range(6):
                r = core.call(cmd="perceive", text="what is a hash table?")
                text = str(r.get("reply", ""))
                parts = [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p]
                sizes.append(max(len(words(p)) for p in parts) if parts else 0)
            depth[age] = sum(sizes) / len(sizes)
        check("adult speaks in deeper clauses than fluent",
              depth["adult"] >= depth["fluent"], f"{depth['adult']:.1f} vs {depth['fluent']:.1f}")
        check("no reply runs past two sentences", all(
            sentences(core.call(cmd="perceive", text=q)["reply"]) <= 2
            for q in ["what is a hash table?", "why does curiosity matter to you?",
                      "how do you feel?", "tell me about a hash table"]), "two at most")
        check("the infant speaks in fragments, the adult in whole thoughts",
              means["infant"] <= means["fluent"] * 0.55
              and means["infant"] < means["adult"] * 0.4,
              f"infant {means['infant']:.1f}, child {means['child']:.1f}, "
              f"fluent {means['fluent']:.1f}, adult {means['adult']:.1f}")
        adult = [core.call(cmd="perceive", text="what is a cache?")["reply"] for _ in range(6)]
        check("adult always closes with a question",
              all(r.strip().endswith("?") for r in adult), adult[-1][:48])

        print("\n\033[1m5. no generator tells: openers, bigrams, endings\033[0m")
        core.call(cmd="setparams", params=2_800_000_000_000)
        said = [core.call(cmd="perceive", text=q)["reply"]
                for q in ["hello", "what is a cache?", "why does curiosity matter to you?",
                          "how do you feel?", "tell me about a hash table",
                          "what is a pointer?", "how does a hash table work?",
                          "what should we build?"]]
        opens = []
        for reply in said:
            first = re.match(r"^(?:\"|')?([A-Za-z']+)", reply.strip())
            opens.append(first.group(1).lower() if first else "")
            low = reply.lower()
            pairs = [f"{a} {b}" for a, b in zip(re.findall(r"[a-z']+", low),
                                                re.findall(r"[a-z']+", low)[1:])]
            repeated = [p_ for p_ in set(pairs) if pairs.count(p_) > 1]
            check("no phrase said twice inside a reply", not repeated,
                  f"{repeated[:3]} in {reply[:48]}")
            tail = re.findall(r"[A-Za-z']+", reply)
            check("a reply does not end on a function word",
                  bool(tail) and tail[-1].lower() not in
                  {"the", "a", "an", "of", "to", "and", "or", "but", "that", "with",
                   "in", "on", "for", "is", "was", "be", "as", "at", "by", "it"},
                  tail[-1] if tail else "")
        distinct = len({o for o in opens if o})
        check("eight answers do not all open the same way", distinct >= 5,
              f"{distinct} distinct openers: {opens}")
        check("answers do not open in a long identical run",
              all(not (a == b == c) for a, b, c in zip(opens, opens[1:], opens[2:])),
              str(opens))

        print("\n\033[1m6. a seed that has read nothing, and the memory budget\033[0m")
        fresh = Core(RUNTIME / "fresh.mmap")
        try:
            r = fresh.call(cmd="perceive", text="hello")
            check("a fresh seed still speaks", bool(r.get("reply", "").strip()),
                  r.get("reply", "")[:40])
            fresh_syn = fresh.call(cmd="status")["syntax"]
            check("a fresh seed has not induced a grammar yet", fresh_syn["induced"] == 0
                  and fresh_syn["verbs"] == 0, str(fresh_syn))
        finally:
            fresh.close()
        rss = core.rss_mb()
        check("the engine stays under 100 MB", 0 < rss < 100.0, f"{rss:.1f} MB")

        print("\n\033[1m7. the same fluency reaches the dashboard over HTTP\033[0m")
        port = free_port()
        env = dict(os.environ)
        env.update(SEEDMIND_RUNTIME=str(RUNTIME / "srv"), SEEDMIND_PORT=str(port),
                   SEEDMIND_TEST_MODE="1", SEEDMIND_AUTOGROW="0")
        server = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base = f"http://127.0.0.1:{port}"
        try:
            def req(method: str, path: str, body: dict | None = None):
                data = json.dumps(body).encode() if body is not None else None
                rq = urllib.request.Request(base + path, data=data, method=method,
                                            headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(rq, timeout=30) as res:
                    return json.loads(res.read() or b"{}")
            deadline = time.time() + 20
            up = False
            while time.time() < deadline and not up:
                try:
                    req("GET", "/api/health")
                    up = True
                except Exception:
                    time.sleep(0.25)
            check("server boots", up)
            made = req("POST", "/api/seeds", {"name": "Syntax"})
            sid = made.get("id", "")
            req("POST", f"/api/seeds/{sid}/nurture", {"source": "auto", "docs": 48})
            req("POST", f"/api/seeds/{sid}/sleep")
            req("POST", f"/api/seeds/{sid}/advance", {"params": 2_800_000_000_000})
            chat = req("POST", f"/api/seeds/{sid}/chat", {"text": "what is a hash table?"})
            reply = str(chat.get("reply", ""))
            check("the dashboard carries a fluent reply",
                  len(words(reply)) >= 4 and 1 <= sentences(reply) <= 2, reply[:56])
            check("the API reports topic coherence", isinstance(chat.get("coherence"), float),
                  str(chat.get("coherence")))
            check("the API reports zero stutters", chat.get("repeats") == 0, str(chat.get("repeats")))
            state = req("GET", f"/api/seeds/{sid}/state")
            check("the dashboard sees the induced grammar",
                  state.get("syntax", {}).get("verbs", 0) > 0,
                  str(state.get("syntax", {}).get("verbs")))
            req("DELETE", f"/api/seeds/{sid}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
    finally:
        core.close()

    print("\n" + "-" * 62)
    if FAILS:
        print(f"\033[31m{len(FAILS)} check(s) failed\033[0m: {', '.join(FAILS)}")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
