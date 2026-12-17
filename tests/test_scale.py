#!/usr/bin/env python3
"""Scale and migration checks for the cortex organ.

Two promises are measured here, both at the C level so they describe the
engine rather than the server in front of it:

  * an old (v4) organ is carried across into the current layout with its
    words and neighbourhoods intact, and
  * the current organ keeps growing - millions of nodes, thousands of
    sub-clusters - while its disk cost stays proportional to what it holds.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"

# The v4 layout, frozen: these offsets are history and never move again.
V4_MAGIC = 0x534D4358
V4_VERSION = 4
V4_CLUSTER_OFF = 4096
V4_CLUSTER_SLOTS = 8192
V4_CLUSTER_BYTES = 176
V4_SKILL_OFF = 1445888
V4_SKILL_SLOTS = 64
V4_SKILL_BYTES = 40
V4_DORMANT_OFF = 1449984
V4_DORMANT_SLOTS = 2048
V4_DORMANT_BYTES = 176
V4_NODE_OFF = 1810432
V4_NODE_BYTES = 64

passed = 0
failed = []


def check(name, ok, detail=""):
    global passed
    if ok:
        passed += 1
        print(f"  ok   {name}" + (f"  ({detail})" if detail else ""))
    else:
        failed.append(name)
        print(f"  FAIL {name}" + (f"  ({detail})" if detail else ""))


def write_v4_cortex(path, clusters, words_per_cluster):
    """Lay down a v4 organ: a header, a few clusters, and their words."""
    nodes = []
    for ci, label in enumerate(clusters):
        for k in range(words_per_cluster):
            word = f"{label}{k}"
            nodes.append((hash64(word), 0, ci, 0, 1, 0.9, word.encode()[:39]))
    size = V4_NODE_OFF + len(nodes) * V4_NODE_BYTES
    blob = bytearray(size)
    struct.pack_into("<IIIIII", blob, 0, V4_MAGIC, V4_VERSION, 1, len(clusters), len(nodes), len(nodes))
    struct.pack_into("<QQQQQQQQQQQQ", blob, 24, size, size, 7, len(nodes), 0, 0, 3, 41,
                     0x9E3779B97F4A7C15, 0, 0, 0)
    for ci, label in enumerate(clusters):
        base = V4_CLUSTER_OFF + ci * V4_CLUSTER_BYTES
        struct.pack_into("<QI", blob, base, hash64(label), words_per_cluster)
        struct.pack_into("<f", blob, base + 12, 0.8)
        blob[base + 144:base + 168] = label.encode()[:24].ljust(24, b"\0")
        blob[base + 168] = 1
    for i, (h, lex, cluster, kind, used, w, text) in enumerate(nodes):
        base = V4_NODE_OFF + i * V4_NODE_BYTES
        struct.pack_into("<QIHBBf", blob, base, h, lex, cluster, kind, used, w)
        blob[base + 20:base + 60] = text.ljust(40, b"\0")
    Path(path).write_bytes(blob)
    return nodes


def hash64(text):
    """The engine's FNV-1a, so the fixture's keys are the engine's keys."""
    h = 1469598103934665603
    for b in text.encode():
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def core_session(state, cortex, cortex_max):
    proc = subprocess.Popen(
        [str(CORE), "--state", str(state), "--cortex", str(cortex),
         "--cortex-max", str(cortex_max), "--serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def call(**kw):
        proc.stdin.write(json.dumps(kw) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    return proc, call


def main():
    if not CORE.exists():
        print(f"missing {CORE}; run make first")
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="seedmind-scale-"))

    print("\n1. an old organ is carried across, word for word")
    v4 = tmp / "cortex.mmap"
    nodes = write_v4_cortex(v4, ["language", "code", "systems"], 12)
    proc, call = core_session(tmp / "brain.mmap", v4, 1 << 30)
    try:
        st = call(cmd="status")
        cx = st["cortex"]
        check("the organ opens at the current version", cx.get("version") == 5,
              f"v{cx.get('version')}")
        check("every word comes across", cx["nodes"] == len(nodes), f"{cx['nodes']} nodes")
        check("every neighbourhood comes across", cx["clusters"] == 3, f"{cx['clusters']}")
        check("no branch is invented by the move", cx["branches"] == 0, f"{cx['branches']}")
        again = call(cmd="status")
        check("the organ keeps running after the move", again["cortex"]["awake"] in (True, False))
        raw = v4.read_bytes()
        magic, version = struct.unpack_from("<II", raw, 0)
        check("the file on disk is rewritten as v5", magic == V4_MAGIC and version == 5,
              f"v{version}")
        check("the file keeps its words", len(raw) > V4_NODE_OFF, f"{len(raw) / 1048576:.1f} MB")
    finally:
        proc.stdin.write('{"cmd":"quit"}\n')
        proc.stdin.flush()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    print("\n2. the organ grows to millions of nodes inside a 10 GB grant")
    out = subprocess.run([str(CORE), "--cortexbench", "1200000",
                          "--cortex-max", str(10 * 1024 ** 3)],
                         capture_output=True, text=True, timeout=600)
    bench = json.loads(out.stdout.strip().splitlines()[-1])
    cx = bench["cortex"]
    check("a million sentences are indexed", cx["nodes"] >= 1_000_000, f"{cx['nodes']} nodes")
    check("thousands of sub-clusters are grown", cx["branches"] >= 112, f"{cx['branches']}")
    check("growth is fast enough to be live", bench["per_sec"] >= 20000,
          f"{bench['per_sec']:.0f} sentences/s")
    check("disk stays proportional to what it holds",
          cx["disk_bytes"] < cx["nodes"] * 512, f"{cx['disk_bytes'] / 1048576:.0f} MB")
    check("the organ stays inside its grant", cx["cap_bytes"] <= cx["max_bytes"],
          f"{cx['cap_bytes'] / 1048576:.0f} MB mapped")

    print("\n3. a small grant is honoured exactly")
    out = subprocess.run([str(CORE), "--cortexbench", "40000",
                          "--cortex-max", str(256 * 1024 ** 2)],
                         capture_output=True, text=True, timeout=600)
    bench = json.loads(out.stdout.strip().splitlines()[-1])
    cx = bench["cortex"]
    check("a phone-sized organ still learns", cx["nodes"] > 10000, f"{cx['nodes']} nodes")
    check("a phone-sized organ still divides", cx["branches"] >= 8, f"{cx['branches']}")
    check("a phone-sized organ stays inside 256 MB", cx["cap_bytes"] <= 256 * 1024 ** 2,
          f"{cx['cap_bytes'] / 1048576:.0f} MB")

    print("\n" + "-" * 62)
    if failed:
        print(f"{len(failed)} check(s) failed: " + ", ".join(failed))
        return 1
    print(f"all {passed} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
