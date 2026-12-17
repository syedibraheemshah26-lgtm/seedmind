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


def engine_tests(corpus: Path) -> None:
    print("\n\033[1m1. training measurably drops the next-token loss\033[0m")
    one = bench(corpus, 1)
    six = bench(corpus, 6)
    check("the model trains on the text", six["model"]["tokens"] > 10000,
          f"{six['model']['tokens']} tokens")
    check("it is ready to speak", six["model"]["ready"] is True)
    check("an untrained model is honestly clueless", six["loss_before"] > 5.0,
          f"{six['loss_before']:.2f} nats")
    check("held-out loss falls with training",
          six["loss_after"] < six["loss_before"] * 0.5,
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

    first = session([{"cmd": "nurture", "text": ln} for ln in lines] + [{"cmd": "status"}])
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
        check("nurture trains the predictive core", px["tokens"] > 2000, f"{px['tokens']} tokens")
        check("the dashboard sees the loss", 0 < px["loss"] < 12, f"{px['loss']:.2f} nats")
        check("the dashboard sees the vocabulary", px["vocab"] > 40, f"{px['vocab']} words")

        client.req("POST", f"/api/seeds/{sid}/advance", {"params": 6_000_000_000_000})
        _, reply = client.req("POST", f"/api/seeds/{sid}/chat",
                              {"text": "how does the memory cache work?"})
        text = str(reply.get("reply", ""))
        check("a fluent seed speaks through the predictive core",
              reply.get("source") == "predict", str(reply.get("source")))
        check("the reply is more than one sentence",
              text.count(".") + text.count("?") + text.count("!") >= 2, text[:80])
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
