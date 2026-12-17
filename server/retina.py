"""The eye as the dashboard draws it.

The engine writes the retina it actually perceived: a ten-byte header, one
byte of luminance per cell, then one byte of contour energy. This module reads
that file and turns it into a PNG, so the browser can draw the exact pixels
the seed saw at their native size - no 16x12 preview, no smoothing the detail
away.

Standard library only: `zlib` for the image data, `struct` for the chunks.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

MAGIC = b"SMRT"
HEADER = struct.Struct("<4sBBHH")


def read(path: str | Path) -> tuple[int, int, bytes, bytes] | None:
    """(w, h, luminance, contour) or None if there is no readable retina."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    if len(raw) < HEADER.size:
        return None
    magic, _ver, _flags, w, h = HEADER.unpack_from(raw, 0)
    if magic != MAGIC or not w or not h:
        return None
    n = w * h
    if len(raw) < HEADER.size + n:
        return None
    cell = raw[HEADER.size:HEADER.size + n]
    edge = raw[HEADER.size + n:HEADER.size + 2 * n]
    if len(edge) < n:
        edge = bytes(n)
    return w, h, cell, edge


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def png_gray(w: int, h: int, rows: bytes, level: int = 6) -> bytes:
    """An 8-bit grayscale PNG from w*h bytes, one filter byte per row."""
    w = int(w)
    h = int(h)
    raw = bytearray((w + 1) * h)
    for y in range(h):
        base = y * (w + 1)
        raw[base] = 0  # filter: none, so the encoder stays trivial
        raw[base + 1:base + 1 + w] = rows[y * w:(y + 1) * w]
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(bytes(raw), level))
            + _chunk(b"IEND", b""))


def png_eye(w: int, h: int, cell: bytes, edge: bytes) -> bytes:
    """The retina as the seed sees it: luminance, one channel, native size."""
    return png_gray(w, h, cell)


class Cache:
    """Re-encode only when the engine has written a new retina.

    A 1024x768 PNG is ~40 KB of work; the dashboard polls twice a second, so
    the bytes are kept until the file's mtime or size changes.
    """

    def __init__(self, limit: int = 8):
        self.limit = limit
        self._by_path: dict[str, tuple[tuple[int, int], bytes, int, int]] = {}

    def png(self, path: str | Path) -> tuple[bytes, int, int] | None:
        p = Path(path)
        try:
            st = p.stat()
        except OSError:
            return None
        key = (st.st_mtime_ns, st.st_size)
        hit = self._by_path.get(str(p))
        if hit and hit[0] == key:
            return hit[1], hit[2], hit[3]
        got = read(p)
        if not got:
            return None
        w, h, cell, edge = got
        blob = png_eye(w, h, cell, edge)
        if len(self._by_path) >= self.limit:
            self._by_path.clear()
        self._by_path[str(p)] = (key, blob, w, h)
        return blob, w, h

    def forget(self, path: str | Path) -> None:
        self._by_path.pop(str(path), None)
