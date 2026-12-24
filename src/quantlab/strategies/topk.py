"""Periodic equal-weight selection for Qlib daily backtests."""

import numpy as np
import pandas as pd
from qlib.backtest.decision import TradeDecisionWO
from qlib.contrib.strategy.signal_strategy import WeightStrategyBase


class TopKStrategy(WeightStrategyBase):
    """Reset all selected stocks to equal target weights every N trading steps."""

    def __init__(self, signal, topk=50, rebalance_freq=5, risk_degree=0.95, **kwargs):
        for name, value in (("topk", topk), ("rebalance_freq", rebalance_freq)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(risk_degree, bool) or not 0 < risk_degree <= 1:
            raise ValueError("risk_degree must be in (0, 1]")
        if isinstance(signal, pd.DataFrame) and signal.shape[1] != 1:
            raise ValueError("signal must have one score column")
        if isinstance(signal, (pd.Series, pd.DataFrame)) and (
            signal.index.names != ["datetime", "instrument"] or not signal.index.is_unique
        ):
            raise ValueError("signal requires a unique (datetime, instrument) index")
        super().__init__(signal=signal, risk_degree=risk_degree, **kwargs)
        self.topk = topk
        self.rebalance_freq = rebalance_freq

    def generate_trade_decision(self, execute_result=None):
        if self.trade_calendar.get_trade_step() % self.rebalance_freq:
            return TradeDecisionWO([], self)
        return super().generate_trade_decision(execute_result)

    def generate_target_weight_position(self, score, current, trade_start_time, trade_end_time):
        """Return stock-only weights. None tells Qlib to skip orders, including sales."""
        if isinstance(score, pd.DataFrame):
            score = score.squeeze(axis="columns")
            if not isinstance(score, pd.Series):
                raise ValueError("expected a single score column")
        selected = score[np.isfinite(score)].sort_index().nlargest(self.topk)
        if selected.empty:
            return None
        return dict.fromkeys(selected.index, 1.0 / len(selected))
