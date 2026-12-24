#!/usr/bin/env python3
"""Write a short, clear summary of a living-loop report log.

Used by the GitHub Actions live-train workflow (job summary) and by hand:

    python3 scripts/live_summary.py --log runtime/living-web-talk/curve-grow6.jsonl

It only reads the JSONL report rows that ``scripts/live_loop.py`` wrote. No
number is estimated: missing fields are shown as "not measured".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def fmt(v, digits=4):
    if v is None:
        return "not measured"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and "beat" in row:
            rows.append(row)
    return rows


def best(rows: list[dict], key: str) -> tuple[float | None, int | None]:
    hits = [(float(r[key]), r.get("beat")) for r in rows
            if isinstance(r.get(key), (int, float)) and float(r[key]) > 0]
    if not hits:
        return None, None
    return min(hits, key=lambda x: x[0])


def summary(rows: list[dict]) -> str:
    if not rows:
        return "## Live training\n\nNo report rows were written.\n"
    first, last = rows[0], rows[-1]
    lines: list[str] = []
    lines.append("## Live training report")
    lines.append("")
    lines.append(f"- Reports: **{len(rows)}** · beats **{first.get('beat')} → {last.get('beat')}** "
                 f"· last run time {fmt(last.get('elapsed_s'), 1)} s")
    m0 = first.get("model") or {}
    m1 = last.get("model") or {}
    lines.append(f"- Model: **{m1.get('arch')}** · params **{m1.get('params')}** "
                 f"(was {m0.get('params')}) · tokens **{m1.get('tokens')}** "
                 f"· growth steps **{m1.get('growth')}** · merges {m1.get('merges')}")
    hl_best, hl_beat = best(rows, "held_out_loss")
    lines.append("")
    lines.append("### Scores (lower loss is better; higher word overlap is better)")
    lines.append("")
    lines.append("| Measure | First | Last | Best | Best beat |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(f"| Held-out loss (nats/token) | {fmt(first.get('held_out_loss'))} | "
                 f"{fmt(last.get('held_out_loss'))} | {fmt(hl_best)} | {hl_beat if hl_beat is not None else '—'} |")
    qa_rows = [r for r in rows if isinstance(r.get("web_qa"), dict)]
    if qa_rows:
        q0 = qa_rows[0].get("web_qa") or {}
        q1 = qa_rows[-1].get("web_qa") or {}
        al = [(float(r["web_qa"]["answer_loss"]), r.get("beat"),
               (r["web_qa"].get("word_f1"), r["web_qa"].get("answered"), r["web_qa"].get("n")))
              for r in qa_rows
              if isinstance(r["web_qa"].get("answer_loss"), (int, float))
              and float(r["web_qa"]["answer_loss"]) > 0]
        if al:
            b = min(al, key=lambda x: x[0])
            lines.append(f"| Web-question answer loss | {fmt(q0.get('answer_loss'))} | "
                         f"{fmt(q1.get('answer_loss'))} | {fmt(b[0])} | {b[1]} |")
            lines.append(f"| Web-question word overlap (F1) | {fmt(q0.get('word_f1'), 3)} | "
                         f"{fmt(q1.get('word_f1'), 3)} | {fmt(b[2][0], 3)} | {b[1]} |")
            lines.append(f"| Web questions answered | {q0.get('answered')}/{q0.get('n')} | "
                         f"{q1.get('answered')}/{q1.get('n')} | — | — |")
    spoken = 0
    quiet = 0
    last_spoken: list[str] = []
    for r in rows:
        for rep in r.get("replies") or []:
            if not isinstance(rep, dict):
                continue
            if rep.get("quiet") or not str(rep.get("reply") or "").strip():
                quiet += 1
            else:
                spoken += 1
                last_spoken.append(str(rep.get("reply") or "").strip()[:160])
    lines.append("")
    lines.append("### Speech")
    lines.append("")
    lines.append(f"- Sampled unprompted replies: **{spoken} spoken**, **{quiet} quiet**.")
    if last_spoken:
        lines.append("- Last spoken samples: " + " · ".join(f"“{s}”" for s in last_spoken[-3:]))
    sm = last.get("web_qa", {}) if isinstance(last.get("web_qa"), dict) else {}
    for s in (sm.get("samples") or [])[:2]:
        lines.append(f"- Q: {s.get('q')}  ")
        lines.append(f"  It said: “{str(s.get('answer') or '')[:220]}”")
    lines.append("")
    lines.append("### Tokens trained (running total by source)")
    lines.append("")
    t0 = first.get("trained_tokens") or {}
    t1 = last.get("trained_tokens") or {}
    total1 = sum(int(v or 0) for v in t1.values())
    for k in ("digest", "web_raw", "local", "other"):
        a = int(t1.get(k) or 0)
        d = a - int(t0.get(k) or 0)
        share = (100.0 * a / total1) if total1 else 0.0
        lines.append(f"- {k}: **{a}** ({share:.1f}%) · this run +{d}")
    lines.append(f"- total: **{total1}**")
    anc = last.get("anchor") if isinstance(last.get("anchor"), dict) else None
    if anc:
        lines.append("")
        lines.append(f"- Anchor: best held-out **{fmt(anc.get('best_loss'))}** "
                     f"at beat {anc.get('best_beat')} · saves {anc.get('saves')} "
                     f"· restores {anc.get('restores')}")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", default="", help="append the markdown to this file (e.g. GITHUB_STEP_SUMMARY)")
    args = ap.parse_args()
    rows = load_rows(Path(args.log))
    text = summary(rows)
    if args.out:
        with open(args.out, "a", encoding="utf-8") as fh:
            fh.write(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
