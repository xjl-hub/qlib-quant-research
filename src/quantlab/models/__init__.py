"""Qlib-compatible cross-sectional factor models."""

from .equal_weight import EqualWeightModel
from .icir_weight import ICIRWeightModel
from .pytorch_att_gru_ts import AttentionGRU, AttentionGRUModel
from .pytorch_gru_ts import GRU
from .pytorch_hist_ts import HIST
from .losses import SoftRankICLoss

__all__ = [
    "AttentionGRU",
    "AttentionGRUModel",
    "GRU",
    "HIST",
    "EqualWeightModel",
    "ICIRWeightModel",
    "SoftRankICLoss",
]
