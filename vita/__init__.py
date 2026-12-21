"""Vita: SeedMind's homeostatic agency core.

SeedNet predicts. Vita is the separate structure that *wants*, chooses, acts
and keeps a continuous life. Start with ``vita.core.VitaAgent``; run a short
life with ``python3 -m vita run``.
"""
from .core import (
    ACTIONS,
    NEEDS,
    Body,
    VitaAgent,
    VitalMesh,
    __version__,
)

__all__ = ["ACTIONS", "NEEDS", "Body", "VitaAgent", "VitalMesh", "__version__"]
