"""Equal weighting for signed factor scores."""

import pandas as pd
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.weight import Reweighter
from qlib.model.base import Model


class EqualWeightModel(Model):
    """Use a fixed sign per factor, defaulting to positive. No labels required."""

    def __init__(self, directions: dict[str, int] | None = None):
        self.directions = directions

    def fit(self, dataset: DatasetH, reweighter: Reweighter | None = None):
        if reweighter is not None:
            raise NotImplementedError("Sample reweighting is unsupported")
        x = dataset.prepare("train", col_set="feature", data_key=DataHandlerLP.DK_I)
        if x.empty:
            raise ValueError("Empty training features")
        if not x.columns.is_unique:
            raise ValueError("Expected unique factor columns")
        directions = {} if self.directions is None else self.directions
        if not isinstance(directions, dict) or any(type(d) is not int or d not in (-1, 1) for d in directions.values()):
            raise ValueError("directions must map factor names to integer +1 or -1")
        unknown = set(directions).difference(x.columns)
        if unknown:
            raise ValueError(f"Unknown factors: {sorted(unknown)}")
        self.directions_ = pd.Series(directions, dtype=float).reindex(x.columns).fillna(1).astype(int)
        self.weights_ = self.directions_ / len(x.columns)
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
