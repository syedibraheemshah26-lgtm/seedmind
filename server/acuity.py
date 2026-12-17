"""The eye's size: one policy shared by the engine and the dashboard.

Kept apart from any world simulation so that vision, audio and the server all
agree on how wide the retina is without dragging a room along with them.
"""
from __future__ import annotations

import math

GRID_W = 4
GRID_MAX_W = 1600
PREVIEW_MAX_W = 256
PREVIEW_MAX_H = 192
VISION_WIDE_RAM_MB = 512
SAMPLE_RATE = 16000

# The anchors the dashboard names, and the widths they stand for. Between two
# anchors the width moves in log2 of the mass, so growth reads as doubling
# without ever jumping a whole tier. Kept in lockstep with sm_vision_acuity().
ACUITY_P = (0.0, 1.0e6, 5.0e10, 2.0e12, 2.5e13, 1.0e14, 1.0e15)
ACUITY_W = (4.0, 4.0, 64.0, 256.0, 512.0, 1024.0, 1600.0)


def acuity_cap(ram_mb: int) -> int:
    """The widest retina a workspace of this size may allocate."""
    mb = int(ram_mb or 0) or 120
    if mb < 256:
        return 320
    if mb < 512:
        return 512
    if mb < 1024:
        return 768
    if mb < 2048:
        return 1024
    if mb < 4096:
        return 1280
    return GRID_MAX_W


def acuity_for(params: int, ram_mb: int = 0) -> tuple[int, int]:
    """The retina this seed's eyes have grown into, continuous in mass.

        1M -> 4      50B -> 64      2T -> 256     25T -> 512
      100T -> 1024   1P -> 1600

    Exactly 4:3 at every step because the width is kept a multiple of four.
    """
    p = float(max(0, int(params or 0)))
    lw = 2.0
    if p >= ACUITY_P[1]:
        i = 1
        while i + 1 < len(ACUITY_P) and p > ACUITY_P[i + 1]:
            i += 1
        if i + 1 >= len(ACUITY_P):
            i = len(ACUITY_P) - 2
        span = math.log10(ACUITY_P[i + 1]) - math.log10(ACUITY_P[i])
        t = (math.log10(p) - math.log10(ACUITY_P[i])) / span if span else 0.0
        t = min(1.0, max(0.0, t))
        lw = math.log2(ACUITY_W[i]) + t * (math.log2(ACUITY_W[i + 1]) - math.log2(ACUITY_W[i]))
    w = int(2.0 ** lw + 0.5)
    w = (w // 4) * 4
    w = max(GRID_W, min(w, acuity_cap(ram_mb), GRID_MAX_W))
    return (w, w // 4 * 3)
