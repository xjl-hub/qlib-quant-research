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
        group_cols = get_group_columns(df, self.fields_group)
        factors = df[group_cols]
        result = np.full(factors.shape, np.nan, dtype=np.float32)
        styles = df["style"][self.style_factors] if self.style_factors else None
        codes = df["industry", self.industry] if self.industry else None
        skipped = 0
        for rows in df.groupby(level="datetime", sort=False).indices.values():
            y = factors.iloc[rows].to_numpy(dtype=float)
            x = np.ones((len(rows), 1))
            if styles is not None:
                x = np.column_stack([x, styles.iloc[rows].to_numpy(dtype=float)])
            valid = np.isfinite(x).all(axis=1)
            if codes is not None:
                valid &= codes.iloc[rows].notna().to_numpy()
            masks = np.isfinite(y) & valid[:, None]
            groups = {}
            for j, mask in enumerate(masks.T):
                groups.setdefault(mask.tobytes(), []).append(j)
            for cols in groups.values():
                keep = masks[:, cols[0]]
                if not keep.any():
                    # 整组当日无有效观测，残差为 NaN，无需估计。
                    continue
                design = x[keep]
                if codes is not None:
                    dummy = pd.get_dummies(codes.iloc[rows[keep]], drop_first=True, dtype=float)
                    design = np.column_stack([design, dummy])
                if len(design) <= design.shape[1]:
                    skipped += 1
                    continue
                values = y[keep][:, cols]
                coef, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
                if rank < design.shape[1]:
                    skipped += 1
                    continue
                result[np.ix_(rows[keep], cols)] = values - design @ coef
        if skipped:
            warnings.warn(
                f"Insufficient observations or rank in {skipped} regression groups", RuntimeWarning, stacklevel=2
            )
        df[group_cols] = pd.DataFrame(result, index=df.index, columns=factors.columns)
        return df


class DropAuxiliary(Processor):
    """删除辅助列组（默认 industry、style），只保留因子与标签。"""

    def __init__(self, groups=("industry", "style")):
        self.groups = tuple(groups)

    def __call__(self, df):
        return df.loc[:, ~df.columns.get_level_values(0).isin(self.groups)]
