#!/usr/bin/env python3
"""Pack a standalone living-loop work dir for the app and for GitHub Actions.

Two outputs from one read-only snapshot of a work dir such as
``runtime/living-web-talk``:

* ``--runtime-out``: a tar.gz of the work dir (brain, cortex, living loop state,
  web stream state, anchor, fixed QA check) that a runner extracts back to
  ``runtime/living-web-talk`` and resumes with ``scripts/live_loop.py``.
* ``--seed-out``: a portable seed .zip (same member rules as the dashboard
  import) carrying the model, the living loop state and the training logs.
  Import it with **Import .zip** in the dashboard to keep growing it there.

Nothing is trained or changed here: this only copies real files.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RUNTIME_FILES = (
    "brain.mmap", "cortex.mmap", "anchor.ckpt", "anchor.json",
    "web-qa-eval.jsonl", "codec-corpus.txt",
)
RUNTIME_DIRS = ("living", "stream")


def seed_meta(sid: str, name: str, params: int) -> dict:
    return {
        "id": sid,
        "name": name,
        "created": time.time(),
        "seed_value": 1,
        "x_params": 50_000_000_000,
        "y_params": 1_000_000_000_000,
        "xy_params": 15_000_000_000_000,
        "z_params": 15_000_000_000_000,
        "stage": 3,
        "params": params,
        "coined": 0,
        "lex_count": 1,
        "choices": [],
        "milestones": [],
        "milestone_stage": 0,
        "creations": [],
        "cursor_womb": 0,
        "cursor_pathway": 0,
        "paused": False,
        "cortex_max": 1 << 28,
        "cortex_path": "",
        "invention": True,
        "inventions": [],
        "organogenesis": True,
        "organs_grown": 0,
        "organogenesis_nights": 0,
        "organs_self": [],
        "auto_pause_offline": True,
        "auto_pause_disk": True,
        "min_free_disk_mb": 500,
        "ram_mb": 120,
        "max_ram_mb": 0,
        "entity_enabled": True,
        "last_active": time.time(),
        "living_enabled": True,
        "report_every": 4,
    }


def latest_curve(work: Path) -> Path | None:
    logs = [p for p in work.glob("curve*.jsonl") if p.is_file()]
    if not logs:
        return None
    return max(logs, key=lambda p: p.stat().st_mtime)


def pack_runtime(work: Path, out: Path) -> None:
    import tarfile
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tf:
        for name in RUNTIME_FILES:
            src = work / name
            if src.is_file():
                tf.add(src, arcname=f"living-web-talk/{name}")
        for sub in RUNTIME_DIRS:
            base = work / sub
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                if not path.is_file() or path.name.startswith("."):
                    continue
                if path.suffix in (".tmp", ".part"):
                    continue
                rel = path.relative_to(work).as_posix()
                tf.add(path, arcname=f"living-web-talk/{rel}")


def pack_seed(work: Path, out: Path, sid: str, name: str, params: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    root = "living-web-talk"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{root}/seed_meta.json",
                    json.dumps(seed_meta(sid, name, params), ensure_ascii=False))
        for name_file in ("brain.mmap", "cortex.mmap"):
            src = work / name_file
            if src.is_file():
                zf.write(src, f"{root}/{name_file}")
        for sub, want in (("living", ("living.json", "living.jsonl")),):
            for fname in want:
                src = work / sub / fname
                if src.is_file():
                    zf.write(src, f"{root}/{sub}/{fname}")
        qa = work / "web-qa-eval.jsonl"
        if qa.is_file():
            zf.write(qa, f"{root}/training/web-qa-eval.jsonl")
        curve = latest_curve(work)
        if curve is not None:
            zf.write(curve, f"{root}/training/curve.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "runtime" / "living-web-talk"))
    ap.add_argument("--runtime-out", default=str(ROOT / "seeds" / "living-web-talk-runtime.tar.gz"))
    ap.add_argument("--seed-out", default=str(ROOT / "seeds" / "living-web-talk-seed.zip"))
    ap.add_argument("--id", default="11fe6b8a2c")
    ap.add_argument("--name", default="Living Web Talk")
    ap.add_argument("--params", type=int, default=3_000_000_000_000,
                    help="developmental params stored in seed_meta (live_loop uses 3e12)")
    args = ap.parse_args()
    work = Path(args.dir)
    if not (work / "brain.mmap").is_file() or not (work / "cortex.mmap").is_file():
        print(f"missing brain.mmap or cortex.mmap in {work}", file=sys.stderr)
        return 1
    rt = Path(args.runtime_out)
    sd = Path(args.seed_out)
    pack_runtime(work, rt)
    pack_seed(work, sd, args.id, args.name, args.params)
    with zipfile.ZipFile(sd) as zf:
        bad = zf.testzip()
        if bad:
            print(f"corrupt seed zip member: {bad}", file=sys.stderr)
            return 1
    print(f"runtime bundle {rt} ({rt.stat().st_size} bytes)")
    print(f"seed archive   {sd} ({sd.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
