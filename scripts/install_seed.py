#!/usr/bin/env python3
"""Install a trained seed directory into the server's seed shelf.

    python3 scripts/install_seed.py runtime/trained2 --name Primer

Copies brain.mmap and cortex.mmap into runtime/seeds/<id>/ and writes a
seed_meta.json the server lifts onto its current schema. Stop the server first
if it is already running (it reads the shelf at startup).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="trained seed directory (brain.mmap, cortex.mmap)")
    ap.add_argument("--name", default="Primer")
    ap.add_argument("--runtime", default=str(ROOT / "runtime"))
    ap.add_argument("--id", default="")
    args = ap.parse_args()
    src = Path(args.src)
    brain = src / "brain.mmap"
    cortex = src / "cortex.mmap"
    if not brain.is_file() or not cortex.is_file():
        print(f"missing brain.mmap / cortex.mmap in {src}", file=sys.stderr)
        return 1
    sid = args.id or uuid.uuid4().hex[:10]
    dest = Path(args.runtime) / "seeds" / sid
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(brain, dest / "brain.mmap")
    shutil.copyfile(cortex, dest / "cortex.mmap")
    size = cortex.stat().st_size
    meta = {
        "id": sid,
        "name": args.name,
        "created": time.time(),
        "last_active": time.time(),
        "cortex_max": max(1 << 30, size * 2),
        "params": 1_000_000,
        "stage": 2,
        "x_params": 500_000_000_000,
        "y_params": 1_000_000_000_000,
        "xy_params": 15_000_000_000_000,
        "paused": True,
    }
    (dest / "seed_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
