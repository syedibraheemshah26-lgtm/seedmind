"""SeedMind's self: one persistent chooser, its two books and its speech gate."""
from .core import AFFORDANCES, NEEDS, Entity, __version__
from .lesion import MODES, apply_lesion, describe as describe_lesion

__all__ = ["AFFORDANCES", "NEEDS", "Entity", "MODES", "apply_lesion",
           "describe_lesion", "__version__"]
