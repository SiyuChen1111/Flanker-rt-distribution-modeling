"""Small, reproducible SDNet-inspired Flanker branch.

This package deliberately keeps task learning, behaviour fitting, and serial
rollouts separate.  It is a diagnostic research branch, not a promoted model.
"""

from .recurrent import SDNetGRU
from .stopping import CausalStopRule

__all__ = ["SDNetGRU", "CausalStopRule"]
