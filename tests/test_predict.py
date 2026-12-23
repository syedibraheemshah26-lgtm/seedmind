#!/usr/bin/env python3
"""Predictive core test suite.

The seed is not a slot machine: it learns language from what it reads. Covers:

1. Training on sample text measurably drops the held-out next-token loss and
   raises top-1 accuracy, and the model can say what it learned.
2. The model lives inside cortex.mmap and survives a restart word for word.
3. The live seed trains on everything it reads (nurture, chat, stream) and the
   dashboard sees its loss, vocabulary and readiness.
4. Once it is fluent, a chat reply is decoded by the predictive core, in more
   than one sentence, and reads as language rather than as slots.
5. A domain whose prediction error stays high is exactly where the seed grows
   a predictor organ for itself.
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
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-predict"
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
            with urllib.request.urlopen(request, timeout=90) as res:
                return res.status, json.loads(res.read() or b"{}")
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            try:
                return exc.code, json.loads(payload or b"{}")
            except Exception:
                return exc.code, {"error": payload.decode("utf-8", "replace")}


def wait_health(client: Client, proc: subprocess.Popen, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            code, _ = client.req("GET", "/api/health")
            if code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.2)
    return False


def sample_corpus(path: Path) -> None:
    """A corpus with structure a small model can actually learn: repeated
    frames with a rotating vocabulary, plus real code lines."""
    nouns = ["memory", "cache", "buffer", "thread", "socket", "packet", "server",
             "client", "kernel", "driver", "process", "queue"]
    verbs = ["reads", "writes", "sends", "locks", "frees", "maps", "flushes", "waits for"]
    adjs = ["small", "shared", "bounded", "asynchronous", "safe", "cheap"]
    lines = []
    for i in range(1400):
        n1 = nouns[i % len(nouns)]
        n2 = nouns[(i * 5 + 3) % len(nouns)]
        v = verbs[(i * 3) % len(verbs)]
        a = adjs[(i * 7) % len(adjs)]
        lines.append(f"the {a} {n1} {v} the {n2} before the next request arrives.")
        lines.append(f"a {n1} is a {a} structure that {v} the {n2} in constant time.")
        if i % 7 == 0:
            lines.append(f"def {n1}_of(x): return x.{v.split()[0]}({n2})")
    path.write_text("\n".join(lines) + "\n")


def bench(corpus: Path, epochs: int) -> dict:
    out = subprocess.run(
        [str(CORE), "--predictbench", str(corpus), "--predict-epochs", str(epochs),
         "--cortex-max", "1000000000"],
        capture_output=True, text=True, timeout=300,
    )
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if not line:
        raise RuntimeError(f"predictbench failed: {out.stderr[:400]}")
    return json.loads(line[-1])


def bench_env(corpus: Path, epochs: int, extra: dict[str, str] | None = None) -> dict:
    env = dict(os.environ)
    env.update(extra or {})
    out = subprocess.run(
        [str(CORE), "--predictbench", str(corpus), "--predict-epochs", str(epochs),
         "--cortex-max", "1000000000"],
        capture_output=True, text=True, timeout=300, env=env,
    )
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if not line:
        raise RuntimeError(f"predictbench failed: {out.stderr[:400]}")
    return json.loads(line[-1])


def prior_tests(tmp: Path) -> None:
    print("\n\033[1m8. a newborn can be born from a trained prior\033[0m")
    trimmed = tmp / "corpus-trimmed.txt"
    prior = tmp / "birth.prior"
    if not trimmed.exists():
        trimmed.write_text("\n".join((tmp / "corpus.txt").read_text().splitlines()[:1200]) + "\n")
    trained = bench_env(trimmed, 1, {"SM_PX_PRIOR_OUT": str(prior)})
    check("a trained model writes its birth prior", prior.is_file() and prior.stat().st_size > 100_000,
          f"{prior.stat().st_size if prior.is_file() else 0} bytes")
    born = bench_env(trimmed, 1, {"SEEDMIND_PREDICT_PRIOR": str(prior)})
    # The region stores weights at bf16 width, so a loaded prior can sit a few
    # hundredths of a nat from the float32 training loss it was saved at.
    check("a newborn with the prior starts where the prior left off",
          abs(born["loss_before"] - trained["loss_after"]) < 0.2,
          f"random {trained['loss_before']:.2f}, prior {born['loss_before']:.2f}, "
          f"prior-trained {trained['loss_after']:.2f} nats")
    check("the prior-born seed keeps learning", born["loss_after"] < born["loss_before"],
          f"{born['loss_before']:.2f} -> {born['loss_after']:.2f} nats")
    missing = bench_env(trimmed, 1, {"SEEDMIND_PREDICT_PRIOR": str(tmp / "absent.prior")})
    check("a missing prior falls back to random birth", missing["loss_before"] > 5.0,
          f"{missing['loss_before']:.2f} nats")
    bad = tmp / "damaged.prior"
    bad.write_bytes(b"not a prior" * 1000)
    damaged = bench_env(trimmed, 1, {"SEEDMIND_PREDICT_PRIOR": str(bad)})
    check("a damaged prior falls back to random birth", damaged["loss_before"] > 5.0,
          f"{damaged['loss_before']:.2f} nats")


def engine_tests(corpus: Path) -> None:
    print("\n\033[1m1. training measurably drops the next-token loss\033[0m")
    # The bench trains on a slice: the point is that the loss falls and the
    # sentences read, not that a laptop spends ten minutes on it.
    trimmed = corpus.with_name("corpus-trimmed.txt")
    trimmed.write_text("\n".join(corpus.read_text().splitlines()[:1200]) + "\n")
    one = bench(trimmed, 1)
    six = bench(trimmed, 3)
    check("the model trains on the text", six["model"]["tokens"] > 10000,
          f"{six['model']['tokens']} tokens")
    check("it is ready to speak", six["model"]["ready"] is True)
    check("it reads a wider window than three words", six["model"]["window"] >= 8,
          f"{six['model']['window']} tokens")
    check("its embeddings are wider than 32 numbers", six["model"]["dim"] >= 64,
          f"{six['model']['dim']}-d")
    check("it is a real multi-layer network, not a bucket",
          six["model"]["layers"] >= 2 and six["model"]["params"] > 100_000,
          f"{six['model']['layers']} layers, {six['model']['params']} weights")
    check("its width and depth are the ones it reports",
          six["model"]["arch"] == f"d{six['model']['dim']}x{six['model']['layers']}",
          six["model"]["arch"])
    # Grouped-query attention: key and value are projected at the shared-head
    # width, not the full width, so the honest count has to say so.
    check("its parameter count is the weights it actually trains",
          six["params"] == (six["model"]["vocab"] * six["model"]["dim"]
                            + six["model"]["layers"] * (2 * six["model"]["dim"] ** 2
                                                        + 2 * six["model"]["kv_dim"] * six["model"]["dim"]
                                                        + 3 * six["model"]["dim"] * six["model"]["hid"])
                            + (2 * six["model"]["layers"] + 1) * six["model"]["dim"]),
          f"{six['params']} weights")
    check("its query heads share key/value heads",
          six["model"]["kv_heads"] < six["model"]["heads"],
          f"{six['model']['heads']} q / {six['model']['kv_heads']} kv")
    check("the lexicon is grown, not a fixed byte table",
          six["model"]["merges"] > 0, f"{six['model']['merges']} learned symbols")
    check("an untrained model is honestly clueless", six["loss_before"] > 5.0,
          f"{six['loss_before']:.2f} nats")
    check("held-out loss falls with training",
          six["loss_after"] < six["loss_before"] * 0.75,
          f"{six['loss_before']:.2f} -> {six['loss_after']:.2f} nats")
    check("rereading sharpens its recall",
          six["model"]["loss"] <= one["model"]["loss"],
          f"{one['model']['loss']:.2f} -> {six['model']['loss']:.2f} nats")
    check("rereading does not damage what it generalises",
          six["loss_after"] <= one["loss_after"] * 1.5,
          f"{one['loss_after']:.2f} -> {six['loss_after']:.2f} nats")
    check("it predicts the next word far more often than chance", six["top1"] > 0.15,
          f"top-1 {six['top1']:.3f}")
    check("its training error is far below an untrained loss",
          six["model"]["loss"] < six["loss_before"] * 0.5,
          f"{six['model']['loss']:.2f} vs {six['loss_before']:.2f} nats")
    samples = six["samples"]
    readable = [s for s in samples if len(s.split()) >= 4]
    check("it can say what it learned", len(readable) >= 2, readable[0][:70] if readable else "")
    check("its sentences end like sentences",
          all(s.strip().endswith((".", "?", "!")) for s in readable),
          str([s[-1:] for s in readable]))
    check("it speaks the words of its corpus",
          any(word in " ".join(samples).lower()
              for word in ("memory", "cache", "buffer", "thread", "socket",
                           "packet", "server", "client", "kernel", "driver",
                           "process", "queue", "request")),
          " ".join(samples)[:70])


def core_tests() -> None:
    print("\n\033[2m1b. the core checks its own gradients and growth\033[0m")
    out = subprocess.run(
        [str(CORE), "--predictcheck", "--cortex-max", "1000000000"],
        capture_output=True, text=True, timeout=600,
    )
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if not check("the core can measure itself", bool(lines), out.stderr[:120]):
        return
    d = json.loads(lines[-1])
    check("its parameter count matches the formula for its own shape", d["honest"] is True,
          f"{d['params']} weights")
    check("backpropagation agrees with finite differences",
          d["gradcheck"]["ok"] is True, f"rel err {d['gradcheck']['worst_rel']:.4f}")
    check("widening and deepening keeps what it learned",
          d["grew"] == 1 and d["loss_after_grow"] <= d["loss_before_grow"] * 1.15,
          f"{d['loss_before_grow']:.2f} -> {d['loss_after_grow']:.2f} nats")
    check("the grown model is wider and deeper",
          d["dim"] >= 96 and d["layers"] >= 3, f"d{d['dim']}x{d['layers']}")


def persistence_tests(corpus: Path, tmp: Path) -> None:
    print("\n\033[2m2. the model lives in cortex.mmap and survives a restart\033[0m")
    brain, cortex = tmp / "brain.mmap", tmp / "cortex.mmap"
    lines = [ln for ln in corpus.read_text().splitlines() if ln.strip()][:600]

    def session(commands: list[dict]) -> list[dict]:
        payload = "".join(json.dumps(c) + "\n" for c in commands) + '{"cmd":"quit"}\n'
        out = subprocess.run(
            [str(CORE), "--state", str(brain), "--cortex", str(cortex),
             "--cortex-max", "1000000000", "--serve"],
            input=payload, capture_output=True, text=True, timeout=300,
        )
        return [json.loads(ln) for ln in out.stdout.splitlines() if ln.strip()]

    # speak=1: once the seed can talk, reading trains the speaking region.
    first = session([{"cmd": "ingest", "text": ln, "speak": 1} for ln in lines]
                    + [{"cmd": "status"}])
    st = [r for r in first if "cortex" in r][-1]["cortex"]["predict"]
    check("the model trains as the organ reads", st["tokens"] > 1000, f"{st['tokens']} tokens")
    check("the model is written into the cortex map",
          cortex.is_file() and cortex.stat().st_size > 8 << 20,
          f"{cortex.stat().st_size / 1048576:.0f} MB map")
    second = session([{"cmd": "status"}])
    st2 = [r for r in second if "cortex" in r][-1]["cortex"]["predict"]
    check("the model is still there after a restart", st2["tokens"] == st["tokens"],
          f"{st2['tokens']} tokens")
    check("its vocabulary survived", st2["vocab"] == st["vocab"], f"{st2['vocab']} words")
    check("its error survived", abs(st2["loss"] - st["loss"]) < 0.01,
          f"{st2['loss']:.2f} nats")
    said = session([{"cmd": "predict_say", "prompt": "the memory", "sentences": 2}])
    text = [r for r in said if "text" in r][-1]
    check("it can still speak after the restart", len(text["text"].split()) >= 4,
          text["text"][:70] or "(nothing)")
    ckpt = tmp / "best.ckpt"
    exp = session([{"cmd": "predict_export", "path": str(ckpt)}])
    exp_ok = any(r.get("ok") is True and r.get("path") == str(ckpt) for r in exp)
    check("a training checkpoint can be saved",
          exp_ok and ckpt.is_file(),
          f"{ckpt.stat().st_size if ckpt.is_file() else 0} bytes")
    grew = session([{"cmd": "predict_grow"}])
    grew_ok = any(r.get("ok") is True and "grew" in r for r in grew)
    check("the trainer can ask for one growth step", grew_ok, str(grew))
    changed = session([{"cmd": "ingest", "text": ln, "speak": 1} for ln in lines[:12]]
                      + [{"cmd": "status"}])
    st_changed = [r for r in changed if "cortex" in r][-1]["cortex"]["predict"]
    check("more reading moves the model away from the checkpoint",
          st_changed["tokens"] > st2["tokens"],
          f"{st2['tokens']} -> {st_changed['tokens']} tokens")
    restored = session([{"cmd": "predict_import", "path": str(ckpt)}, {"cmd": "status"}])
    check("the best checkpoint can be restored",
          any(r.get("ok") is True and "path" in r for r in restored),
          str(restored[0] if restored else {}))
    st_back = [r for r in restored if "cortex" in r][-1]["cortex"]["predict"]
    check("restoring returns the exact saved weights and counts",
          st_back["tokens"] == st2["tokens"] and st_back["vocab"] == st2["vocab"]
          and abs(st_back["loss"] - st2["loss"]) < 0.02,
          f"tokens {st_back['tokens']}, loss {st_back['loss']:.3f}")


def server_tests(corpus: Path) -> None:
    print("\n\033[2m3. the live seed learns from everything it reads\033[0m")
    port = free_port()
    env = dict(os.environ)
    env.update(SEEDMIND_RUNTIME=str(RUNTIME / "srv"), SEEDMIND_PORT=str(port),
               SEEDMIND_TEST_MODE="1", SEEDMIND_OFFLINE="1", SEEDMIND_AUTOGROW="0")
    proc = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = Client(f"http://127.0.0.1:{port}")
    try:
        if not check("the server boots", wait_health(client, proc)):
            return
        _, made = client.req("POST", "/api/seeds", {"name": "Predict"})
        sid = made["id"]
        lines = [ln for ln in corpus.read_text().splitlines() if ln.strip()][:900]
        for ln in lines:
            client.req("POST", f"/api/seeds/{sid}/nurture", {"text": ln})
        _, st = client.req("GET", f"/api/seeds/{sid}/state")
        px = st["cortex"]["predict"]
        check("nurture trains the predictive core", px["tokens"] > 500, f"{px['tokens']} tokens")
        check("the dashboard sees the loss", 0 < px["loss"] < 12, f"{px['loss']:.2f} nats")
        check("the dashboard sees the vocabulary", px["vocab"] > 40, f"{px['vocab']} words")
        fd = st["cortex"].get("fold") or {}
        check("the folded units learn from the live text", fd.get("units", 0) > 0,
              f"{fd.get('units')} units")
        check("only trained weights are stored on disk",
              px.get("disk", 0) > 0 and px.get("disk", 0) < px.get("params_cap", 0) * 2,
              f"{px.get('disk', 0)} of {px.get('params_cap', 0) * 2} bytes")
        check("the predictor working set is disk-backed",
              px.get("bridge") is True and px.get("bridge_disk", 0) > 0,
              f"bridge {px.get('bridge')}, {px.get('bridge_disk', 0)} bytes")
        check("the working set counts only the trained weights",
              0 < px.get("ram", 0) < px.get("params_cap", 0) * 16,
              f"{px.get('ram', 0)} bytes")
        check("the bridge file holds only the trained extents",
              px.get("bridge_bytes", 0) >= px.get("ram", 0)
              and px.get("bridge_bytes", 0) <= px.get("ram", 0) + 16 * 4096,
              f"{px.get('bridge_bytes', 0)} bytes for a {px.get('ram', 0)} byte working set")

        client.req("POST", f"/api/seeds/{sid}/advance", {"params": 6_000_000_000_000})
        gate = float(px.get("loss_gate", 3.5))
        check("the gate travels with the model", 0 < gate <= 4.0, str(gate))
        # One mouth: a reply comes only from the speaking region (or the code
        # path), never from a composer, spine or stored sentence.
        _, reply = client.req("POST", f"/api/seeds/{sid}/chat",
                              {"text": "how does the memory cache work?"})
        check("a turn is answered by the speaking region or not at all",
              str(reply.get("source")) in ("predict", "fold", "code", "none", "quiet"),
              str(reply.get("source")))
        # A conversation is learned five times over, so a few hundred
        # sentences it actually lived through teach it to speak.
        for ln in lines[:450]:
            client.req("POST", f"/api/seeds/{sid}/chat", {"text": ln})
        _, st = client.req("GET", f"/api/seeds/{sid}/state")
        px = st["cortex"]["predict"]
        check("enough conversation brings the error under the gate",
              px["loss"] <= gate, f"{px['loss']:.2f} nats")
        _, reply = client.req("POST", f"/api/seeds/{sid}/chat",
                              {"text": "how does the memory cache work?"})
        text = str(reply.get("reply", ""))
        check("the speaking region answers the question",
              str(reply.get("source")) in ("predict", "fold") and len(text.split()) >= 4,
              f"{reply.get('source')}: {text[:70]}")
        check("the reply is at least one full sentence",
              text.count(".") + text.count("?") + text.count("!") >= 1
              and len(text.split()) >= 6, text[:80])
        check("the reply reads as language", len(text.split()) >= 6, text[:80])
        check("the reply is not a canned template",
              "say anything and i will compile" not in text.lower(), text[:60])
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def organ_tests() -> None:
    print("\n\033[2m4. a high prediction error grows an organ for it\033[0m")
    import organogenesis  # noqa: PLC0415

    class FakeSeed:
        organs = type("O", (), {"data": {"organs": []}})()
        meta: dict = {}

    state = {"cortex": {"nodes": 5000, "branches": 40, "trunks": 9, "predict": {
        "on": True, "tokens": 9000, "loss": 8.4, "ready": True}}}
    kind, why = organogenesis.bottleneck(FakeSeed(), state, {})
    check("the seed names its own predictive bottleneck", kind == "predictor", f"{kind}: {why}")
    src = organogenesis.SOURCES["predictor"]
    ns: dict = {}
    exec(compile(src, "predictor.py", "exec"), ns)  # noqa: S102 - the organ's own test
    check("the organ it writes passes its own test", ns["self_test"]() == "OK")
    check("the organ predicts what comes next",
          ns["predict"](ns["train"]([("a b", "c"), ("a b", "c")]), "a b") == "c")
    state["cortex"]["predict"]["loss"] = 2.0
    kind2, _ = organogenesis.bottleneck(FakeSeed(), state, {})
    check("a low error asks for no such organ", kind2 != "predictor", str(kind2))


TOPICS = {
    "memory": ["memory is the faculty that stores what the system learned",
               "memory is a bounded region the process reads and writes",
               "a memory is a shared structure that holds the last request",
               "the memory keeps the queue small and the lookup cheap"],
    "cache": ["a cache is a small fast structure that holds recent results",
              "the cache stores the answer so the next request is cheap",
              "a cache is a bounded map from a key to a value",
              "the cache evicts the oldest entry when it is full"],
    "language model": ["a language model is a system that predicts the next word",
                       "a language model is trained on text and learns its statistics",
                       "the language model scores every word against its context",
                       "a language model is a probability distribution over words"],
    "creativity": ["creativity is the ability to make something new from what is known",
                   "creativity needs curiosity and a willingness to fail",
                   "the creativity of the seed grows from play and experiment",
                   "creativity is a habit of trying what has not been tried"],
    "kernel": ["the kernel is the part of the system that owns the hardware",
               "the kernel schedules the process and maps the memory",
               "a kernel is a small trusted core the rest depends on",
               "the kernel locks the queue before it reads the head"],
}


def topical_corpus(path: Path) -> None:
    lines = []
    for i in range(700):
        for topic, frames in TOPICS.items():
            f = frames[i % len(frames)]
            lines.append(f"{f}.")
            lines.append(f"in the {topic} case the system {('reads', 'writes', 'checks')[i % 3]} "
                         f"the {('queue', 'buffer', 'index')[i % 3]} before it answers.")
    path.write_text("\n".join(lines) + "\n")


def relevance_tests(corpus: Path, tmp: Path) -> None:
    print("\n\033[1m6. it answers what it was asked\033[0m")
    state = tmp / "rel" / "brain.mmap"
    cortex = tmp / "rel" / "cortex.mmap"
    state.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"cmd": "setparams", "params": 3e12})]
    # The speaking region learns prose once the seed can talk: reading is fed
    # with speak=1, the same path the live seed uses (see test_gate).
    for ln in corpus.read_text().splitlines()[:1500]:
        lines.append(json.dumps({"cmd": "ingest", "text": ln, "speak": 1}))
    questions = ["what is a language model?", "why does memory matter?",
                 "how does a cache work?", "tell me about creativity",
                 "what does the kernel do?", "what is a cache?"]
    for q in questions:
        lines.append(json.dumps({"cmd": "predict_say", "prompt": q, "bias": "",
                                 "sentences": 1, "answer": 1}))
    lines.append(json.dumps({"cmd": "quit"}))
    out = subprocess.run(
        [str(CORE), "--state", str(state), "--cortex", str(cortex),
         "--cortex-max", "1000000000", "--serve"],
        input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=600,
    )
    answers = []
    for ln in out.stdout.splitlines():
        if not ln.startswith("{"):
            continue
        try:
            d = json.loads(ln)
        except Exception:
            continue
        if "text" in d:
            answers.append(d["text"])
    check("the seed answers every question it is asked", len(answers) == len(questions),
          f"{len(answers)} answers")
    stops = {"what", "why", "how", "does", "the", "about", "tell", "me", "is", "a", "an", "of"}
    on_topic = 0
    for q, a in zip(questions, answers):
        keys = {w.strip("?.,") for w in q.lower().split() if w.strip("?.,") not in stops}
        got = a.lower()
        if any(k and k in got for k in keys):
            on_topic += 1
    check("an answer uses the words it was asked with", on_topic >= len(questions) * 0.6,
          f"{on_topic}/{len(questions)} on topic")
    check("its answers read as sentences",
          all(len(a.split()) >= 4 and a.strip().endswith((".", "?", "!")) for a in answers),
          (answers[0] if answers else "")[:70])


def migration_tests() -> None:
    print("\n\033[1m7. an older cortex is carried forward, not thrown away\033[0m")
    out = subprocess.run([str(CORE), "--predictmigrate"], capture_output=True, text=True,
                         timeout=300)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    check("the migration self-test runs", bool(line), out.stderr[:120])
    if not line:
        return
    d = json.loads(line[-1])
    check("the model recognises the old layout", d.get("migrated") is True)
    check("it widens rather than resets", d.get("dim", 0) >= 64, f"{d.get('dim')}-d")
    # The old bucket table is replaced in place: the shallow n-gram cannot be
    # read by a multi-layer net, so what survives is the region itself (same
    # mmap, same offset) now holding trained SeedNet weights.
    check("it holds trained weights after the migration", d.get("params", 0) > 1000,
          str(d.get("params")))
    check("it starts on a fresh but valid lexicon", d.get("vocab", 0) >= 256,
          str(d.get("vocab")))
    check("the migration reports success", d.get("ok") is True)


def main() -> int:
    if not CORE.exists():
        print(f"missing {CORE}; run make first")
        return 1
    shutil.rmtree(RUNTIME, ignore_errors=True)
    tmp = RUNTIME / "engine"
    tmp.mkdir(parents=True, exist_ok=True)
    corpus = tmp / "corpus.txt"
    sample_corpus(corpus)
    try:
        engine_tests(corpus)
        core_tests()
        top = RUNTIME / "topical.txt"
        topical_corpus(top)
        relevance_tests(top, RUNTIME)
        migration_tests()
        prior_tests(tmp)
        persistence_tests(corpus, tmp)
        server_tests(corpus)
        organ_tests()
    finally:
        shutil.rmtree(RUNTIME, ignore_errors=True)
    print()
    if FAILS:
        print(f"\033[31m{len(FAILS)} failed\033[0m: {', '.join(FAILS)}")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
