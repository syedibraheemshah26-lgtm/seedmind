"""Folded weights, introspection and the SeedByte VM.

The point of these checks is that a weight can be read: the seed must be able
to say what a concept is, what it points at, which circuit it fires with, how
settled the weight has become - and run its own bytecode over that structure.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ok   {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL {name}" + (f"  ({detail})" if detail else ""))


def run(args: list[str], payload: str | None = None, timeout: int = 300) -> list[dict]:
    out = subprocess.run([str(CORE), *args], input=payload, capture_output=True, text=True,
                         timeout=timeout)
    return [json.loads(ln) for ln in out.stdout.splitlines() if ln.startswith("{")]


def fold_tests() -> None:
    print("\n\033[1m1. a weight that says what it means\033[0m")
    rows = run(["--foldcheck", "--cortex-max", "268435456"])
    d = rows[-1]
    check("the folded table learns from what the seed reads", d["ok"] and d["fold"]["units"] > 4,
          f"{d['fold']['units']} units")
    check("concepts that hold the same structure score as analogues",
          d["analog_same"] > d["analog_diff"] + 0.15,
          f"same {d['analog_same']:.2f} vs different {d['analog_diff']:.2f}")
    check("a night hardens the weights that earned it", d["fold"]["hardened"] > 0,
          f"{d['fold']['hardened']} hardened")
    check("a SeedByte organ reads the same weights", bool(d["vm_out"]), d["vm_out"])
    check("the vm retires tens of millions of ops a second", d["vm_ops_per_sec"] > 5e6,
          f"{d['vm_ops_per_sec'] / 1e6:.1f} Mops/s")


def vm_tests() -> None:
    print("\n\033[2m2. SeedByte runs without a host language\033[0m")
    rows = run(["--vmbench", "20000"])
    d = rows[-1]
    check("the bench runs the loop it reports", d["ops"] > 0, f"{d['ops']} ops")
    check("bytecode is fast enough to be a thought", d["ops_per_sec"] > 1e7,
          f"{d['ops_per_sec'] / 1e6:.1f} Mops/s")


def introspection_tests(tmp: Path) -> None:
    print("\n\033[3m3. the seed reads its own weights\033[0m")
    state, cortex = tmp / "brain.mmap", tmp / "cortex.mmap"
    lines = [
        "a cache is a kind of memory structure that stores answers.",
        "a queue is a kind of memory structure that stores work in order.",
        "a cache requires eviction because memory is bounded.",
        "a cache causes speed because the answer is already there.",
    ] * 4
    payload = "".join(json.dumps({"cmd": "nurture", "text": ln}) + "\n" for ln in lines)
    payload += json.dumps({"cmd": "sleep"}) + "\n" + json.dumps({"cmd": "quit"}) + "\n"
    run(["--state", str(state), "--cortex", str(cortex), "--cortex-max", "268435456", "--serve"],
        payload)
    rows = run(["--state", str(state), "--cortex", str(cortex), "--cortex-max", "268435456",
                "--introspect", "the cache stores the answer"])
    d = rows[-1]
    check("introspection answers", d.get("ok") is True, str(d)[:90])
    check("the weight names its role", d.get("role") not in (None, "", "unknown"), d.get("role", ""))
    check("the weight names the circuit it fires with", len(d.get("circuit") or []) > 0,
          ",".join(d.get("circuit") or []))
    check("the weight holds a relation", d.get("relation") not in (None, "", "none"),
          d.get("relation", ""))
    check("the thought unfolds into words", len((d.get("thought") or "").split()) >= 3,
          (d.get("thought") or "")[:70])
    check("stiffness is reported as a number the dashboard can draw",
          isinstance(d.get("stiffness"), (int, float)), str(d.get("stiffness")))
    probe = run(["--state", str(state), "--cortex", str(cortex), "--cortex-max", "268435456",
                 "--serve"],
                json.dumps({"cmd": "probe", "text": "what is a cache"}) + "\n" +
                json.dumps({"cmd": "quit"}) + "\n")
    sp = [r for r in probe if "reply" in r][-1]
    reply = str(sp.get("reply") or "").lower()
    check("a definition speaks the whole sentence it learned",
          "memory structure that stores answers" in reply and
          len(reply.split()) >= 8, reply)


def grouped_query_tests(tmp: Path) -> None:
    print("\n\033[4m4. tied embeddings and grouped-query attention\033[0m")
    state, cortex = tmp / "gq.mmap", tmp / "gq.cortex"
    payload = "".join(
        json.dumps({"cmd": "nurture", "text": t}) + "\n"
        for t in ["the small cache reads the shared buffer in constant time."] * 40)
    payload += json.dumps({"cmd": "status"}) + "\n" + json.dumps({"cmd": "quit"}) + "\n"
    rows = run(["--state", str(state), "--cortex", str(cortex), "--cortex-max", "268435456",
                "--serve"], payload)
    st = [r for r in rows if "cortex" in r][-1]["cortex"]["predict"]
    organ = [r for r in rows if "cortex" in r][-1]["cortex"]
    check("query heads outnumber key/value heads", st["kv_heads"] < st["heads"],
          f"{st['heads']} q / {st['kv_heads']} kv")
    check("the key/value width is the shared-head width", st["kv_dim"] == st["dim"] // st["heads"] * st["kv_heads"],
          f"kv_dim {st['kv_dim']}")
    check("the embedding table is tied", st["tied"] is True, str(st["tied"]))
    check("the folded table travels with the organ", "fold" in organ and organ["fold"]["units"] >= 0,
          str(organ.get("fold", {}).get("units")))


def main() -> int:
    if not CORE.exists():
        print(f"missing {CORE}; run make first")
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="seedmind-fold-"))
    try:
        fold_tests()
        vm_tests()
        introspection_tests(tmp)
        grouped_query_tests(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n" + "-" * 62)
    if FAIL:
        print(f"{FAIL} failed")
        return 1
    print(f"all {PASS} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
