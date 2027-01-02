"""Daily cross-sectional processors. Qlib copies inputs for writable processors."""

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from qlib.data.dataset.processor import Processor, get_group_columns


class InfToNaN(Processor):
    """将 inf/-inf 替换为 NaN."""

    def __init__(self, fields_group: str = "feature") -> None:
        """配置处理范围和参数.

        Parameters
        ----------
        fields_group : str
            要处理的列组，默认 feature。

        Returns
        -------
        None
            保存处理配置。
        """
        self.fields_group = fields_group

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """将正负无穷替换为缺失值.

        Parameters
        ----------
        df : pd.DataFrame
            按日期和股票索引、按字段分组的面板。

        Returns
        -------
        pd.DataFrame
            原地更新指定列组的面板。
        """
        cols = get_group_columns(df, self.fields_group)
        df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
        return df


class MADWinsorize(Processor):
    """按交易日横截面做 MAD 缩尾去极值，n 为 MAD 倍数."""

    def __init__(self, fields_group: str = "feature", n: float = 3) -> None:
        """配置处理范围和参数.

        Parameters
        ----------
        fields_group : str
            要处理的列组，默认 feature。
        n : float
            有限正数，控制截尾阈值的 MAD 倍数。

        Returns
        -------
        None
            保存处理配置。
        """
        if not np.isfinite(n) or n <= 0:
            raise ValueError("Expected positive MAD multiplier")
        self.fields_group = fields_group
        self.n = n

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """按日用中位数与 MAD 截尾.

        Parameters
        ----------
        df : pd.DataFrame
            按日期和股票索引、按字段分组的面板。

        Returns
        -------
        pd.DataFrame
            指定列组已原地截尾的面板。
        """
        cols = get_group_columns(df, self.fields_group)
        center = df[cols].groupby(level="datetime").transform("median")
        mad = (df[cols] - center).abs().groupby(level="datetime").transform("median")
        width = mad.where(mad > 0) * (self.n * 1.4826)
        df[cols] = df[cols].clip(center - width, center + width)
        return df


class CSMedianFill(Processor):
    """按交易日横截面用中位数填充缺失值."""

    def __init__(self, fields_group: str = "feature") -> None:
        """配置处理范围和参数.

        Parameters
        ----------
        fields_group : str
            要处理的列组，默认 feature。

        Returns
        -------
        None
            保存处理配置。
        """
        self.fields_group = fields_group

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """按日用截面中位数填补缺失值.

        Parameters
        ----------
        df : pd.DataFrame
            按日期和股票索引、按字段分组的面板。

        Returns
        -------
        pd.DataFrame
            原地填补后的面板，全空截面仍为空。
        """
        cols = get_group_columns(df, self.fields_group)
        df[cols] = df[cols].fillna(df[cols].groupby(level="datetime").transform("median"))
        return df


class Neutralize(Processor):
    """按交易日横截面回归中性化（行业哑变量 + 风格因子），输出残差."""

    def __init__(
        self,
        fields_group: str = "feature",
        industry_factors: str | Sequence[str] | None = None,
        style_factors: str | Sequence[str] | None = None,
    ) -> None:
        """配置每日截面回归控制项.

        Parameters
        ----------
        fields_group : str
            待中性化的特征或标签列组。
        industry_factors : str, sequence of str or None
            分类名要求加载完整行业分类，代码序列使用指定行业，默认不控制行业。
        style_factors : str, sequence of str or None
            参与回归的风格名称或名称序列，默认不控制风格。

        Returns
        -------
        None
            保存控制项配置。
        """
        self.fields_group = fields_group
        self.industry_factors = industry_factors
        self.style_factors = [style_factors] if isinstance(style_factors, str) else list(style_factors or [])
        if not self.industry_factors and not self.style_factors:
            raise ValueError("Specify at least one control")

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """按日对有效样本相同的因子联合回归，将残差写回原面板.

        Parameters
        ----------
        df : pd.DataFrame
            日期和股票索引的面板，含待处理列及选用的行业独热列、风格列。

        Returns
        -------
        pd.DataFrame
            原索引和列结构不变，按有效秩计算剩余自由度，无剩余自由度的组保留空残差并汇总告警。
        """
        group_cols = get_group_columns(df, self.fields_group)
        factors = df[group_cols]
        style_exposures = df["style"][self.style_factors].to_numpy() if self.style_factors else None
        industry_exposures = None
        if self.industry_factors:
            industries = df["industry"]
            if not isinstance(self.industry_factors, str):
                industries = industries[list(self.industry_factors)]
            industry_exposures = industries.to_numpy()

        result = np.full(factors.shape, np.nan, dtype=np.float32)
        insufficient = 0

        # 按交易日切分：date_rows 是当日样本在 df 里的行位置
        for date_rows in df.groupby(level="datetime", sort=False).indices.values():
            # 当日因子值 (当日股票数 × 因子数)，缺失为 NaN
            y = factors.iloc[date_rows].to_numpy(dtype=float)

            # 控制变量：常数项 + 风格因子，所有因子共用
            X = np.ones((len(date_rows), 1))
            if style_exposures is not None:
                X = np.column_stack([X, style_exposures[date_rows]])

            # 有效样本掩码 (当日股票数 × 因子数)：因子自身有值 且 控制变量齐全
            valid = np.isfinite(y) & np.isfinite(X).all(axis=1, keepdims=True)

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
                if industry_exposures is not None:
                    indicators = industry_exposures[date_rows[used]]
                    indicators = indicators[:, indicators.any(axis=0)]
                    # 未选行业的全零行已构成参照组，只有全覆盖时才需去掉一列。
                    if indicators.any(axis=1).all():
                        indicators = indicators[:, 1:]
                    X_group = np.column_stack([X_group, indicators])
                Y = y[used][:, group]  # 组内所有因子的观测 (有效股票数 × 组内因子数)
                coef, _, rank, _ = np.linalg.lstsq(X_group, Y, rcond=None)
                if n <= rank:
                    insufficient += 1
                    continue

                result[np.ix_(date_rows[used], group)] = Y - X_group @ coef

        if insufficient:
            warnings.warn(
                f"No residual degrees of freedom in {insufficient} regression groups", RuntimeWarning, stacklevel=2
            )

        df[group_cols] = pd.DataFrame(result, index=df.index, columns=factors.columns)
        return df


class DropAuxiliary(Processor):
    """删除辅助列组（默认 industry、style），只保留因子与标签."""

    def __init__(self, groups: tuple[str, ...] = ("industry", "style")) -> None:
        """配置处理范围和参数.

        Parameters
        ----------
        groups : tuple of str
            要移除的辅助列组，默认行业和风格。

        Returns
        -------
        None
            保存处理配置。
        """
        self.groups = tuple(groups)

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """移除已使用的辅助列组.

        Parameters
        ----------
        df : pd.DataFrame
            按日期和股票索引、按字段分组的面板。

        Returns
        -------
        pd.DataFrame
            保留原索引及其他列组的新面板。
        """
        return df.loc[:, ~df.columns.get_level_values(0).isin(self.groups)]
