"""Estimate signed weights from fully realized training returns."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.weight import Reweighter
from qlib.model.base import Model

from quantlab.factors.metrics import calc_ic


def _calc_factor_ic(panel: pd.Series, label: pd.Series, method: str) -> pd.Series:
    """Return one factor's per-date IC series, or empty when the valid panel is empty."""
    if panel.empty:
        return pd.Series(dtype=float)
    ic_series, rank_ic_series = calc_ic(panel, label.loc[panel.index])
    return rank_ic_series if method == "rank_ic" else ic_series


class ICIRWeightModel(Model):
    """Use training ICIR signs unless constrained. Conflicting factors receive zero weight.

    Use all learning samples in the caller-purged training segment.
    Set n_jobs > 1 (or -1) to calculate per-factor IC in parallel worker processes.
    """

    def __init__(self, method: str = "rank_ic", directions: dict[str, int] | None = None, n_jobs: int = 1):
        if method not in ("ic", "rank_ic"):
            raise ValueError("method must be ic or rank_ic")
        self.method = method
        self.directions = directions
        self.n_jobs = n_jobs

    def fit(self, dataset: DatasetH, reweighter: Reweighter | None = None):

        # 检查是否支持样本重加权
        if reweighter is not None:
            raise NotImplementedError("Sample reweighting is unsupported")

        # 取出带有features和labels的训练数据集
        try:
            train = dataset.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        except KeyError as exc:
            raise ValueError("Expected training features and one label") from exc

        # 检查训练数据集是否为空，且标签列是否存在且只有一列
        if train.empty or "label" not in train or train["label"].shape[1] != 1:
            raise ValueError("Expected nonempty training data with one label")

        # 取出训练特征数据，检查特征列是否唯一且非空
        x = train["feature"]
        if x.columns.empty or not x.columns.is_unique:
            raise ValueError("Expected unique, nonempty factor columns")

        # 检查是否输入先验方向参数，格式是否为字典，且值为 +1 或 -1 的整数
        directions = {} if self.directions is None else self.directions
        if not isinstance(directions, dict) or any(type(d) is not int or d not in (-1, 1) for d in directions.values()):
            raise ValueError("directions must map factor names to integer +1 or -1")
        unknown = set(directions).difference(x.columns)
        if unknown:
            raise ValueError(f"Unknown factors: {sorted(unknown)}")
        fixed = pd.Series(directions, dtype=float).reindex(x.columns)

        # 取出训练标签数据
        label = train["label"].iloc[:, 0]
        # 截面不足两个取值的日期相关系数无定义，先剔除，避免 scipy 对常数输入告警。
        varied = x.groupby(level="datetime").transform("nunique").gt(1)
        varied &= label.groupby(level="datetime").transform("nunique").gt(1).to_numpy()[:, None]

        # 逐因子计算每日截面 IC 序列（ic 或 rank_ic）；n_jobs != 1 时用进程池按因子并行。
        if self.n_jobs == 1 or len(x.columns) < 2:
            ic_columns = [_calc_factor_ic(x.loc[varied[name], name], label, self.method) for name in x.columns]
        else:
            ic_columns = Parallel(n_jobs=self.n_jobs, backend="loky")(
                delayed(_calc_factor_ic)(x.loc[varied[name], name], label, self.method) for name in x.columns
            )
        per_factor_ic = dict(zip(x.columns, ic_columns))
        # 汇总为“日期 × 因子”的 IC 面板，非有限值视为缺失。
        ic_panel = pd.DataFrame(per_factor_ic).replace([np.inf, -np.inf], np.nan)

        # ICIR = 平均 IC / IC 标准差；IC 无波动或样本不足时比值无定义，置为 NaN。
        ic_mean = ic_panel.mean()
        ic_std = ic_panel.std(ddof=1)
        has_spread = ic_std.gt(0) & ic_panel.nunique().gt(1)
        icir = ic_mean.div(ic_std.where(has_spread))

        # 最终方向：先验方向优先，否则取 ICIR 符号；无法确定时为 0。
        direction = fixed.fillna(np.sign(icir)).fillna(0).astype(int)
        # 保留与最终方向同号的 ICIR；方向冲突或 ICIR 无定义的因子强度为 0。
        aligned_icir = icir.where(icir.mul(direction).gt(0), 0.0)

        # 按对齐后 ICIR 的绝对值之和归一化，得到 sum(|weight|) == 1 的有符号权重。
        total_abs = aligned_icir.abs().sum()
        if not np.isfinite(total_abs) or total_abs <= 0:
            raise ValueError("No usable ICIR after filtering invalid or conflicting factors")

        # 保存模型参数与权重
        self.ic_ = ic_panel
        self.icir_ = icir
        self.directions_ = direction
        self.weights_ = aligned_icir / total_abs
        return self

    def predict(self, dataset: DatasetH, segment: str | slice = "test") -> pd.Series:
        """Compute weighted factor scores for the given segment."""
        # 取出训练好的权重，若未训练则报错
        weights = getattr(self, "weights_", None)
        if weights is None:
            raise RuntimeError("Call fit before predict")

        # 取出 segment 的特征数据，检查特征列是否唯一且非空
        x = dataset.prepare(segment, col_set="feature", data_key=DataHandlerLP.DK_I)
        missing = weights.index.difference(x.columns)
        if len(missing):
            raise ValueError(f"Missing factors: {missing.tolist()}")
        if not x.columns.is_unique or not x.index.is_unique or list(x.index.names) != ["datetime", "instrument"]:
            raise ValueError("Expected unique columns and (datetime, instrument) keys")

        # 仅使用非零权重的因子计算加权得分，返回“日期 × 因子”的加权和。
        active = weights[weights.ne(0)]
        score = x.loc[:, active.index].dot(active).rename("score")
        return score

