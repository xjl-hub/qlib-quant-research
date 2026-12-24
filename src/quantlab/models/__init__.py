"""Qlib-compatible cross-sectional factor models."""

from .equal_weight import EqualWeightModel
from .icir_weight import ICIRWeightModel

__all__ = ["EqualWeightModel", "ICIRWeightModel"]
