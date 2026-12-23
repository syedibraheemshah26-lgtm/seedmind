#!/usr/bin/env python3
"""Summarise one training run: the growth curve, the last probe table, and the
M3 gate (clean >= 30, on-topic >= 25, useful >= 15, held-out loss < 2.0).

Reads the `[epoch] {...}` lines printed by scripts/train_seed.py and the
per-epoch `rows-N.json` files it saves. Prints Markdown and, when a summary
file is given (or GITHUB_STEP_SUMMARY is set), appends it there.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

GATE = {"clean": 30, "on_topic": 25, "useful": 15, "held_out_loss": 2.0,
        "blind_ratio": 0.50, "outside_ratio": 0.50}


def epoch_rows(log_path: Path) -> list[dict]:
    rows: list[dict] = []
    if not log_path.is_file():
        return rows
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("[epoch] "):
            continue
        try:
            rows.append(json.loads(line[len("[epoch] "):]))
        except Exception:
            pass
    return rows


def final_rows(run_dir: Path) -> tuple[str, list[dict]]:
    best = run_dir / "rows-best.json"
    if best.is_file():
        try:
            return best.name, json.loads(best.read_text(encoding="utf-8"))
        except Exception:
            pass
    files = sorted(run_dir.glob("rows-*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        return "", []
    try:
        return files[-1].name, json.loads(files[-1].read_text(encoding="utf-8"))
    except Exception:
        return files[-1].name, []


def report(log_path: Path, run_dir: Path) -> tuple[str, bool]:
    rows = epoch_rows(log_path)
    lines = ["## SeedMind training", ""]
    if not rows:
        lines.append("No epoch rows found in the training log.")
        return "\n".join(lines), False
    lines += [
        "Each row is one epoch = one full pass over the dialogue and prose corpus. "
        "`params` is the count of learned speaking weights, not a clock. "
        "`val` is the combined held-out loss on the 34 M3 probes and the blind "
        "sets; `blind` is useful answers on fresh wording; `quiet` is how often "
        "outside-knowledge questions get silence.",
        "",
        "| epoch | secs | tokens | params | arch | vocab | merges | loss | "
        "held-out | val | blind | quiet | clean | on topic | useful |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.get('epoch')} | {r.get('secs')} | {r.get('tokens')} | {r.get('params')} | "
            f"{r.get('arch')} | {r.get('vocab')} | {r.get('merges')} | {r.get('loss')} | "
            f"{r.get('held_out_loss')} | {r.get('val_loss')} | "
            f"{r.get('blind_useful')}/{r.get('blind_count')} | "
            f"{r.get('outside_quiet')}/{r.get('outside_count')} | "
            f"{r.get('clean')} | {r.get('on_topic')} | {r.get('good')} |"
        )
    best_epoch = rows[-1].get("best_epoch")
    best_row = next((r for r in rows if r.get("epoch") == best_epoch), None) or rows[-1]
    last = best_row
    held = last.get("held_out_loss")
    blind_ratio = last.get("blind_ratio")
    outside_ratio = last.get("outside_ratio")
    gate = (
        last.get("clean", 0) >= GATE["clean"]
        and last.get("on_topic", 0) >= GATE["on_topic"]
        and last.get("good", 0) >= GATE["useful"]
        and held is not None
        and float(held) < GATE["held_out_loss"]
        and blind_ratio is not None
        and float(blind_ratio) >= GATE["blind_ratio"]
        and outside_ratio is not None
        and float(outside_ratio) >= GATE["outside_ratio"]
    )
    lines += [
        "",
        f"Best epoch by combined held-out loss: {best_epoch}",
        "M3 gate on the 34 unseen probes (useful = a real answer, not keyword overlap): " +
        ("PASS" if gate else "FAIL"),
        f"- clean >= {GATE['clean']}: {last.get('clean')}",
        f"- on topic >= {GATE['on_topic']}: {last.get('on_topic')}",
        f"- useful >= {GATE['useful']}: {last.get('good')}",
        f"- held-out loss < {GATE['held_out_loss']}: {held}",
        f"- blind useful >= {int(GATE['blind_ratio'] * 100)}%: "
        f"{last.get('blind_useful')}/{last.get('blind_count')} ({blind_ratio})",
        f"- outside quiet >= {int(GATE['outside_ratio'] * 100)}%: "
        f"{last.get('outside_quiet')}/{last.get('outside_count')} ({outside_ratio})",
    ]
    name, probes = final_rows(run_dir)
    if probes:
        replies = [str(r.get("reply", "")).strip() for r in probes if str(r.get("reply", "")).strip()]
        unique = len(set(replies))
        lines += [
            "",
            f"### Final probe replies ({name})",
            "",
            f"Repeated lines: {len(replies) - unique} across {len(replies)} replies.",
            "",
            "| prompt | reply | source | useful |",
            "|---|---|---|---|",
        ]
        for r in probes:
            reply = str(r.get("reply", "")).replace("|", "/").replace("\n", " ")[:120]
            useful = (r.get("score") or {}).get("useful", False)
            lines.append(f"| {r.get('prompt')} | {reply} | {r.get('source')} | "
                         f"{'yes' if useful else 'no'} |")
    return "\n".join(lines), gate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="train.log")
    ap.add_argument("--dir", default="runtime/trained")
    ap.add_argument("--gate-exit", action="store_true",
                    help="exit non-zero when the M3 gate fails")
    args = ap.parse_args()
    text, gate = report(Path(args.log), Path(args.dir))
    print(text)
    out = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if args.gate_exit and not gate:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
