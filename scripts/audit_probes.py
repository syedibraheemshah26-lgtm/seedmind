#!/usr/bin/env python3
"""Audit the probe-tailored corpus lines against independent held-out probes.

Two questions are answered with real numbers:

1. Which corpus lesson lines are just the 34 M3 probes with a comma pause or an
   inserted word? Those lines were written late in training and could be probe
   gaming rather than general language.
2. How does the speaking region score on probe sets it has never seen:
   - the 34 M3 probes,
   - a fresh independent set over different topics and wording,
   - the same comma/inserted-word transformations applied to other topics?

The engine is opened on a temporary copy of the seed so the audit is read-only.
Run from the repo root:

    python3 scripts/audit_probes.py --seed-dir runtime/seeds/eed3270b17
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
import probes as probes_mod  # noqa: E402
import digest as digest_mod  # noqa: E402

CORPUS = ROOT / "data" / "corpus"
PROBES = ROOT / "data" / "probes"
CORE = ROOT / "bin" / "seedmind-core"


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


FILLERS = {"really", "actually", "so", "most", "fully", "very", "that", "this",
           "big", "biggest", "feeling", "friend", "do", "you", "think", "for",
           "lunch", "today", "have", "to", "ever", "just"}


def question_of(pair: str) -> str:
    cuts = [i for i in (pair.find("?"), pair.find(".")) if i > 0]
    return pair[:min(cuts)].strip() if cuts else pair.strip()


def inserted_extra(q: str, probe: str) -> list[str] | None:
    """The extra words if probe is a token subsequence of q, else None."""
    a, b = tokens(probe), tokens(q)
    if not a or not b or a == b:
        return None
    extra: list[str] = []
    j = 0
    for tok in b:
        if j < len(a) and tok == a[j]:
            j += 1
        else:
            extra.append(tok)
    if j != len(a) or not extra:
        return None
    return extra


def audit_corpus(probes: list[str]) -> dict:
    probes_low = [p.lower().strip() for p in probes]
    probe_set = set(probes_low)
    comma_rows: list[tuple[str, str, str]] = []
    inserted_rows: list[tuple[str, str, str]] = []
    for path in sorted(CORPUS.glob("*.txt")):
        for pair in digest_mod.extract_dialogue(path.read_text(encoding="utf-8", errors="replace")):
            q = question_of(pair)
            low = q.lower().strip()
            nocomma = " ".join(low.replace(",", " ").split())
            if "," in low and nocomma in probe_set and low not in probe_set:
                comma_rows.append((path.name, q, nocomma))
                continue
            if low in probe_set:
                continue
            for p in probes_low:
                extra = inserted_extra(low, p)
                if extra and all(tok in FILLERS for tok in extra):
                    inserted_rows.append((path.name, q, p))
                    break
    return {"comma": comma_rows, "inserted": inserted_rows}


class Core:
    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc

    def call(self, **kw) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(kw, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("core closed the pipe")
        return json.loads(line)


def evaluate_file(core: Core, path: Path, vocab: set[str]) -> dict:
    prompts = probes_mod.load_probes(path)
    res = probes_mod.evaluate(core, prompts=prompts, vocab=vocab)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", default=str(ROOT / "runtime" / "seeds" / "eed3270b17"))
    ap.add_argument("--threads", default="2")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    seed_dir = Path(args.seed_dir)
    unseen = probes_mod.load_probes(PROBES / "unseen.txt")
    audit = audit_corpus(unseen)
    print(f"tailored comma-pause lines: {len(audit['comma'])}")
    for fname, q, p in audit["comma"]:
        print(f"  [{fname}] {q}  <->  probe: {p}")
    print(f"tailored inserted-word lines: {len(audit['inserted'])}")
    for fname, q, p in audit["inserted"]:
        print(f"  [{fname}] {q}  <->  probe: {p}")

    for name in ("independent.txt", "transform_audit.txt"):
        corpus_text = " ".join(p.read_text(encoding="utf-8", errors="ignore").lower()
                               for p in CORPUS.glob("*.txt"))
        bad = [p for p in probes_mod.load_probes(PROBES / name)
               if p.lower() in corpus_text]
        print(f"{name}: corpus leaks = {bad}")

    vocab: set[str] = set()
    for p in CORPUS.glob("*.txt"):
        vocab.update(w.lower() for w in re.findall(r"[A-Za-z][A-Za-z']+",
                                                    p.read_text(encoding="utf-8", errors="ignore")))
    tmp = Path(tempfile.mkdtemp(prefix="seedmind-audit-"))
    try:
        for name in ("brain.mmap", "cortex.mmap"):
            shutil.copy2(seed_dir / name, tmp / name)
        env = {**os.environ, "OMP_NUM_THREADS": str(args.threads),
               "SEEDMIND_CORTEX_ONLY": "1"}
        prior = ROOT / "runtime" / "priors" / "birth.prior"
        if prior.is_file():
            env.setdefault("SEEDMIND_PREDICT_PRIOR", str(prior))
        proc = subprocess.Popen(
            [str(CORE), "--state", str(tmp / "brain.mmap"), "--seed", "1",
             "--cortex", str(tmp / "cortex.mmap"), "--cortex-max", str(10 << 30),
             "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, env=env)
        core = Core(proc)
        try:
            st = core.call(cmd="status").get("cortex", {}).get("predict", {})
            print("\nmodel:", {k: st.get(k) for k in
                               ("arch", "params", "tokens", "window", "loss", "growth")})
            out = {}
            for name in ("unseen.txt", "independent.txt", "transform_audit.txt"):
                res = evaluate_file(core, PROBES / name, vocab)
                summary = {k: res.get(k) for k in
                           ("count", "answered", "clean", "good", "on_topic",
                            "no_stutter", "babble", "held_out_loss", "top1_acc")}
                out[name] = {"summary": summary, "rows": res.get("rows", [])}
                print(f"\n== {name}: {summary}")
                for row in res.get("rows", []):
                    s = row["score"]
                    ok = (s["sentence"] and s["on_topic"] and not s["babble"]
                          and s["no_stutter"])
                    print(f"  {'OK ' if ok else 'BAD'} {row['prompt']} -> {row['reply']}")
            if args.json:
                print("\n" + json.dumps(out, ensure_ascii=False, indent=2))
        finally:
            try:
                core.call(cmd="quit")
            except Exception:
                pass
            proc.kill()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
