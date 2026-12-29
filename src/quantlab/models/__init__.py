"""Qlib-compatible cross-sectional factor models."""

from .equal_weight import EqualWeightModel
from .icir_weight import ICIRWeightModel
from .pytorch_gru_cs import CSGRU
from .pytorch_hist_ts import HIST
from .rank_loss import SoftRankICLoss

__all__ = ["CSGRU", "HIST", "EqualWeightModel", "ICIRWeightModel", "SoftRankICLoss"]
