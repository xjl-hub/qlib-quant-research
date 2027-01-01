"""Daily cross-sectional processors. Qlib copies inputs for writable processors."""

import warnings

import numpy as np
import pandas as pd
from qlib.data.dataset.processor import Processor, get_group_columns


class InfToNaN(Processor):
    """将 inf/-inf 替换为 NaN。"""

    def __init__(self, fields_group="feature"):
        self.fields_group = fields_group

    def __call__(self, df):
        cols = get_group_columns(df, self.fields_group)
        df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
        return df


class MADWinsorize(Processor):
    """按交易日横截面做 MAD 缩尾去极值，n 为 MAD 倍数。"""

    def __init__(self, fields_group="feature", n=3):
        if not np.isfinite(n) or n <= 0:
            raise ValueError("Expected positive MAD multiplier")
        self.fields_group = fields_group
        self.n = n

    def __call__(self, df):
        cols = get_group_columns(df, self.fields_group)
        center = df[cols].groupby(level="datetime").transform("median")
        mad = (df[cols] - center).abs().groupby(level="datetime").transform("median")
        width = mad.where(mad > 0) * (self.n * 1.4826)
        df[cols] = df[cols].clip(center - width, center + width)
        return df


class CSMedianFill(Processor):
    """按交易日横截面用中位数填充缺失值。"""

    def __init__(self, fields_group="feature"):
        self.fields_group = fields_group

    def __call__(self, df):
        cols = get_group_columns(df, self.fields_group)
        df[cols] = df[cols].fillna(df[cols].groupby(level="datetime").transform("median"))
        return df


class Neutralize(Processor):
    """按交易日横截面回归中性化（行业哑变量 + 风格因子），输出残差。"""

    def __init__(self, fields_group="feature", industry=None, style_factors=None):
        self.fields_group = fields_group
        self.industry = industry
        self.style_factors = [style_factors] if isinstance(style_factors, str) else list(style_factors or [])
        if not industry and not self.style_factors:
            raise ValueError("Specify at least one control")

    def __call__(self, df):
        """按交易日横截面回归中性化，写回残差。

        一个因子在某日的**有效样本** = 该因子当日有值 且 风格值齐全 且 行业代码非空的股票。
        有效样本逐行完全相同的因子合并成一组，共用一次最小二乘（同一样本 ⇒ 同一设计矩阵）。

        估不出参数的组（有效样本数不多于参数个数，或行业哑变量造成共线）整组放弃，
        对应位置的残差保持 NaN；完全没有有效样本的组不算异常，也不计数。
        """
        group_cols = get_group_columns(df, self.fields_group)
        factors = df[group_cols]
        styles = df["style"][self.style_factors] if self.style_factors else None
        industrys = df["industry", self.industry] if self.industry else None

        result = np.full(factors.shape, np.nan, dtype=np.float32)
        insufficient = 0

        # 按交易日切分：date_rows 是当日样本在 df 里的行位置
        for date_rows in df.groupby(level="datetime", sort=False).indices.values():
            # 当日因子值 (当日股票数 × 因子数)，缺失为 NaN
            y = factors.iloc[date_rows].to_numpy(dtype=float)

            # 控制变量：常数项 + 风格因子，所有因子共用
            X = np.ones((len(date_rows), 1))
            if styles is not None:
                X = np.column_stack([X, styles.iloc[date_rows].to_numpy(dtype=float)])

            # 有效样本掩码 (当日股票数 × 因子数)：因子自身有值 且 控制变量齐全
            valid = np.isfinite(y) & np.isfinite(X).all(axis=1, keepdims=True)
            if industrys is not None:
                valid &= industrys.iloc[date_rows].notna().to_numpy()[:, None]

            # 有效样本逐行相同的因子归为一组，共用一个设计矩阵
            groups = {}
            for j in range(valid.shape[1]):
                groups.setdefault(valid[:, j].tobytes(), []).append(j)

            for group in groups.values():
                used = valid[:, group[0]]  # 同组各列有效样本一致，取第一列代表
                n = int(used.sum())
                if n == 0:  # 当日完全没有有效样本：残差保持 NaN，不算样本不足
                    continue

                X_group = X[used]
                if industrys is not None:
                    dummy = pd.get_dummies(industrys.iloc[date_rows[used]], drop_first=True, dtype=float)
                    X_group = np.column_stack([X_group, dummy])  # 行业哑变量，drop_first 防与常数项共线
                p = X_group.shape[1]
                if n <= p:  # 样本数不多于参数个数，估不出来
                    insufficient += 1
                    continue

                Y = y[used][:, group]  # 组内所有因子的观测 (有效股票数 × 组内因子数)
                coef, _, rank, _ = np.linalg.lstsq(X_group, Y, rcond=None)
                if rank < p:  # 设计矩阵共线，例如某行业只剩一只票
                    insufficient += 1
                    continue

                result[np.ix_(date_rows[used], group)] = Y - X_group @ coef

        if insufficient:
            warnings.warn(
                f"Insufficient observations or rank in {insufficient} regression groups", RuntimeWarning, stacklevel=2
            )

        df[group_cols] = pd.DataFrame(result, index=df.index, columns=factors.columns)
        return df


class DropAuxiliary(Processor):
    """删除辅助列组（默认 industry、style），只保留因子与标签。"""

    def __init__(self, groups=("industry", "style")):
        self.groups = tuple(groups)

    def __call__(self, df):
        return df.loc[:, ~df.columns.get_level_values(0).isin(self.groups)]
