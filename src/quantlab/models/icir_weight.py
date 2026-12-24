"""Estimate signed weights from fully realized training returns."""

import numpy as np
import pandas as pd
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.weight import Reweighter
from qlib.model.base import Model

from quantlab.factors.metrics import calc_all_ic


class ICIRWeightModel(Model):
    """Use training ICIR signs unless constrained. Conflicting factors receive zero weight.

    The caller must purge overlapping labels before fitting. Lookback counts distinct
    training dates and does not schedule refits.
    """

    def __init__(self, method: str = "rank_ic", lookback: int | None = None, directions: dict[str, int] | None = None):
        if method not in ("ic", "rank_ic"):
            raise ValueError("method must be ic or rank_ic")
        if lookback is not None and (type(lookback) is not int or lookback < 1):
            raise ValueError("lookback must be a positive integer or None")
        self.method = method
        self.lookback = lookback
        self.directions = directions

    def fit(self, dataset: DatasetH, reweighter: Reweighter | None = None):
        if reweighter is not None:
            raise NotImplementedError("Sample reweighting is unsupported")
        try:
            train = dataset.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        except KeyError as exc:
            raise ValueError("Expected training features and one label") from exc
        if train.empty or "label" not in train or train["label"].shape[1] != 1:
            raise ValueError("Expected nonempty training data with one label")
        if self.lookback is not None:
            dates = train.index.get_level_values("datetime")
            train = train.loc[dates.isin(dates.unique().sort_values()[-self.lookback :])]
        x = train["feature"]
        if x.columns.empty or not x.columns.is_unique:
            raise ValueError("Expected unique, nonempty factor columns")
        directions = {} if self.directions is None else self.directions
        if not isinstance(directions, dict) or any(type(d) is not int or d not in (-1, 1) for d in directions.values()):
            raise ValueError("directions must map factor names to integer +1 or -1")
        unknown = set(directions).difference(x.columns)
        if unknown:
            raise ValueError(f"Unknown factors: {sorted(unknown)}")
        fixed = pd.Series(directions, dtype=float).reindex(x.columns)
        result = calc_all_ic(dict(x.items()), train["label"].iloc[:, 0], n_jobs=1)
        key = "ric" if self.method == "rank_ic" else "ic"
        ic = pd.DataFrame({name: result[name][key] for name in x}).replace([np.inf, -np.inf], np.nan)
        std = ic.std(ddof=1)
        ratio = ic.mean().div(std.where(std.gt(0) & ic.nunique().gt(1)))
        direction = fixed.fillna(np.sign(ratio)).fillna(0).astype(int)
        strength = (ratio * direction).clip(lower=0).fillna(0)
        total = strength.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("No usable ICIR after filtering invalid or conflicting factors")
        self.ic_, self.icir_ = ic, ratio
        self.directions_ = direction
        self.weights_ = direction * strength / total
        return self

    def predict(self, dataset: DatasetH, segment: str | slice = "test") -> pd.Series:
        weights = getattr(self, "weights_", None)
        if weights is None:
            raise RuntimeError("Call fit before predict")
        x = dataset.prepare(segment, col_set="feature", data_key=DataHandlerLP.DK_I)
        missing = weights.index.difference(x.columns)
        if len(missing):
            raise ValueError(f"Missing factors: {missing.tolist()}")
        if not x.columns.is_unique or not x.index.is_unique or list(x.index.names) != ["datetime", "instrument"]:
            raise ValueError("Expected unique columns and (datetime, instrument) keys")
        active = weights[weights.ne(0)]
        return x.loc[:, active.index].dot(active).rename("score")

    # TODO: 研究方向切换阈值、指数衰减与权重平滑。
