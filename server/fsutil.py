"""Atomic file writes shared by the server modules.

Staging under a single ``<path>.tmp`` name is not safe here: the auto-grow
loop, HTTP handlers and the world's background threads all save at once, and
one thread's ``os.replace`` can consume the file another thread is about to
move, which surfaces as ``[Errno 2] ... seed_meta.tmp -> seed_meta.json``.
Every write stages under a name unique to the process, thread and call, so a
save never collides with another save of the same file.
"""

from __future__ import annotations

import itertools
import json
import os
import threading
from pathlib import Path

_SEQ = itertools.count()


def staging_path(path: Path) -> Path:
    return path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.{next(_SEQ)}.tmp"
    )


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    tmp = staging_path(path)
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, payload, indent: int = 2,
                      ensure_ascii: bool = False) -> None:
    atomic_write_text(path, json.dumps(payload, indent=indent, ensure_ascii=ensure_ascii))
