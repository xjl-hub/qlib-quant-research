"""Point-in-time research panels on the local Qlib trading calendar."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from qlib.data import D
from qlib.data.data import ExpressionD
from qlib.data.dataset.loader import DataLoader, QlibDataLoader

from quantlab.utils import build_sample_index, from_qlib_symbol, to_qlib_symbol

from .reader import RawReader


def _names(reader: RawReader, table: str, field: str, requested: str | Sequence[str] | None) -> list[str]:
    """根据分区目录解析名称并检查未知项和重复项.

    Parameters
    ----------
    reader : RawReader
        用于定位分区并读取原始数据的读取器。
    table : str
        原始数据表目录名。
    field : str
        分区字段名，例如 factor_name。
    requested : str, sequence of str or None
        指定单项或多项，all 表示全部，None 表示不加载。

    Returns
    -------
    names : list of str
        指定顺序的有效名称，选择全部时按名称排序。
    """
    if requested is None:
        return []
    available = {p.name.split("=", 1)[1] for p in (reader.root / table).glob(field + "=*") if p.is_dir()}
    names = (
        sorted(available) if requested == "all" else ([requested] if isinstance(requested, str) else list(requested))
    )
    unknown = set(names) - available
    if unknown or not names or len(set(names)) != len(names):
        raise ValueError(f"Unknown, empty or repeated {table}: {unknown or names}")
    return names


def _panel(reader: RawReader, index: pd.MultiIndex, names: Sequence[str], group: str, lag: int = 0) -> pd.DataFrame:
    """按目标日期和股票对齐原始数据，支持按交易日滞后取值.

    Parameters
    ----------
    reader : RawReader
        用于定位分区并读取原始数据的读取器。
    index : pd.MultiIndex
        采样器的日期与股票索引，层名为 datetime 和 instrument，行顺序与样本一致。
    names : sequence of str
        按输出顺序指定的分区名称。
    group : {"industry", "style", "feature"}
        决定读取接口及输出列的一级分组。
    lag : int
        向前回溯的交易日数，默认 0 使用当日数据。

    Returns
    -------
    panel : pd.DataFrame
        行与 index 对齐，列为分组及名称。行业为代码，数值数据为 float32。
    """
    calendar = pd.DatetimeIndex(D.calendar())
    sessions = calendar.get_indexer(index.get_level_values(0)) - lag
    symbols = index.get_level_values(1).unique()
    raw = [from_qlib_symbol(s) for s in symbols]
    values = np.full((len(index), len(names)), np.nan, dtype=object if group == "industry" else np.float32)
    if sessions.max() >= 0:
        kw = dict(symbols=raw, start_time=calendar[max(0, sessions.min())], end_time=calendar[sessions.max()])
        field = "industry_code" if group == "industry" else "factor_value"
        kw["columns"] = ["datetime", "symbol", field]
        target = pd.MultiIndex.from_arrays(
            [
                calendar[sessions.clip(min=0)],
                pd.Categorical(index.get_level_values(1), categories=symbols).rename_categories(raw),
            ]
        )
        for j, name in enumerate(names):
            if group == "industry":
                df = reader.read_industries(category=name, **kw)
            else:
                read = reader.read_style_factor_exp if group == "style" else reader.read_factors
                df = read(factor_names=[name], **kw)
            series = df.set_index(["datetime", "symbol"], verify_integrity=True)[field]
            values[:, j] = series.reindex(target).to_numpy()
        values[sessions < 0] = np.nan
    return pd.DataFrame(values, index=index, columns=pd.MultiIndex.from_product([[group], names]))


class FactorDataLoader(DataLoader):
    """Load Parquet Alpha and optional Qlib expressions on historical members."""

    def __init__(
        self,
        raw_dir: str | Path = "data/raw",
        factors: str | Sequence[str] | None = None,
        expressions: dict[str, str] | None = None,
        factor_lag: int = 0,
    ) -> None:
        """配置原始 Alpha 因子与 Qlib 表达式特征.

        Parameters
        ----------
        raw_dir : str or Path
            原始数据根目录，默认为 data/raw。
        factors : str, sequence of str or None
            原始因子名称，all 选择全部，None 跳过原始因子。
        expressions : dict[str, str] or None
            特征名到 Qlib 表达式的映射，名称不能与原始因子重复。
        factor_lag : int
            仅用于原始因子的非负交易日滞后数，默认 0。

        Returns
        -------
        None
            保存读取器和通过校验的特征配置。
        """
        self.reader = RawReader(raw_dir)
        self.factors = _names(self.reader, "factors", "factor_name", factors)
        self.expressions = dict(expressions or {})
        if not (self.factors or self.expressions) or set(self.factors) & self.expressions.keys():
            raise ValueError("Missing or overlapping features")
        if type(factor_lag) is not int or factor_lag < 0:
            raise ValueError("factor_lag must be a nonnegative integer")
        self.factor_lag = factor_lag

    def load(
        self,
        instruments: str | dict | list[str] | None = None,
        start_time: str | pd.Timestamp | None = None,
        end_time: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """加载历史股票池内的因子与表达式特征，拒绝引用未来数据的表达式.

        Parameters
        ----------
        instruments : str, dict, list of str or None
            股票池名称或配置按历史成分取样，代码列表覆盖全部交易日，None 表示全市场。
        start_time : str, pd.Timestamp or None
            起始日（含），None 表示不限定起点。
        end_time : str, pd.Timestamp or None
            结束日（含），None 表示不限定终点。

        Returns
        -------
        features : pd.DataFrame
            以日期和股票为索引的特征面板，feature 分组内原始因子在前。
        """
        index = build_sample_index(instruments, start_time, end_time)
        blocks = []
        if self.expressions:
            for expr in self.expressions.values():
                if ExpressionD.get_expression_instance(expr).get_extended_window_size()[1] > 0:
                    raise ValueError(f"Forward feature: {expr}")
            config = {"feature": (list(self.expressions.values()), list(self.expressions))}
            data = QlibDataLoader(config).load(instruments, start_time, end_time)
            blocks.append(data.reindex(index).astype("float32"))
        if self.factors:
            blocks.insert(0, _panel(self.reader, index, self.factors, "feature", self.factor_lag))
        return blocks[0] if len(blocks) == 1 else pd.concat(blocks, axis=1)


class ExposureDataLoader(DataLoader):
    """加载行业独热编码和填补后的风格暴露."""

    def __init__(
        self,
        raw_dir: str | Path = "data/raw",
        industry_factors: str | Sequence[str] | None = None,
        style_factors: str | Sequence[str] | None = None,
    ) -> None:
        """选择行业分类和风格因子，并校验数据分区.

        Parameters
        ----------
        raw_dir : str or Path
            原始数据根目录，默认为 data/raw。
        industry_factors : str, sequence of str or None
            分类名（如 sw_l1）按当期代码排序展开。
            代码序列从 sw_l1 按指定顺序选列，未选行业对应全零行。None 或空序列表示不加载。
        style_factors : str, sequence of str or None
            风格名称或列表，all 选择全部，None 表示不加载。

        Returns
        -------
        None
            保存读取器及所选暴露字段，至少选择一类暴露。
        """
        # 行业和风格暴露均从同一原始数据目录读取。
        self.reader = RawReader(raw_dir)
        if isinstance(industry_factors, str):
            category = industry_factors
            self.industry_factors = None
        else:
            category = "sw_l1" if industry_factors else None
            self.industry_factors = industry_factors
        self.industry = _names(self.reader, "industries", "category", category)
        if len(self.industry) > 1:
            raise ValueError("ExposureDataLoader supports one industry category")
        # 将 "all" 展开为当前数据目录中实际可用的全部风格因子名称。
        requested_styles = None if isinstance(style_factors, (list, tuple)) and not style_factors else style_factors
        self.style_factors = _names(self.reader, "style_factor_exp", "factor_name", requested_styles)
        if not self.industry and not self.style_factors:
            # 至少需要行业或风格暴露之一作为数据面板内容。
            raise ValueError("Specify industry or style_factors")

    def load(
        self,
        instruments: str | dict | list[str] | None = None,
        start_time: str | pd.Timestamp | None = None,
        end_time: str | pd.Timestamp | None = None,
        *,
        index: pd.MultiIndex | None = None,
    ) -> pd.DataFrame:
        """生成个股暴露矩阵，按本次加载的每日截面中位数填补风格缺失值.

        Parameters
        ----------
        instruments : str, dict, list of str or None
            股票池名称或配置按历史成分取样，代码列表覆盖全部交易日，None 表示全市场。
        start_time : str, pd.Timestamp or None
            起始日（含），None 表示不限定起点。
        end_time : str, pd.Timestamp or None
            结束日（含），None 表示不限定终点。
        index : pd.MultiIndex or None
            目标股票日期键，索引层依次为 datetime 和 instrument。
            提供时直接使用这些键，否则按股票池及日期范围构造索引。

        Returns
        -------
        exposures : pd.DataFrame
            按目标键排列的 float32 矩阵，行业独热列在前，风格列保留原始单位。
        """
        if index is None:
            index = build_sample_index(instruments, start_time, end_time)
        parts = []
        if self.industry:
            codes = _panel(self.reader, index, self.industry, "industry").iloc[:, 0]
            if codes.isna().any():
                raise ValueError("Missing industry classification")
            categories = pd.Categorical(codes, categories=self.industry_factors)
            industry = pd.get_dummies(categories, dtype=np.float32)
            industry.index = index
            industry.columns = pd.MultiIndex.from_product([["industry"], industry.columns])
            parts.append(industry)
        if self.style_factors:
            styles = _panel(self.reader, index, self.style_factors, "style")
            styles = styles.where(np.isfinite(styles))
            styles = styles.fillna(styles.groupby(level="datetime").transform("median"))
            if not np.isfinite(styles.to_numpy()).all():
                raise ValueError("Missing style exposure after daily median fill")
            parts.append(styles.astype(np.float32, copy=False))
        return pd.concat(parts, axis=1)


class IndexWeightDataLoader(DataLoader):
    """加载完整指数权重并适配 Qlib 面板格式."""

    def __init__(self, raw_dir: str | Path | RawReader, benchmark: str) -> None:
        """配置原始数据目录及基准指数.

        Parameters
        ----------
        raw_dir : str, Path or RawReader
            包含 index_components 分区的原始数据目录，或已有的原始数据读取器。
        benchmark : str
            指数的 Qlib 代码，例如 SH000905。

        Returns
        -------
        None
            初始化基准配置和原始数据读取器。
        """
        self.reader = raw_dir if isinstance(raw_dir, RawReader) else RawReader(raw_dir)
        self.benchmark = benchmark

    def load(
        self,
        instruments: None = None,
        start_time: str | pd.Timestamp | None = None,
        end_time: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """读取并校验完整指数权重，按交易日归一化.

        Parameters
        ----------
        instruments : None
            Qlib 加载器兼容参数。完整基准不支持按股票池过滤。
        start_time : str, pd.Timestamp or None
            含起始日，None 表示使用日历起点。
        end_time : str, pd.Timestamp or None
            含结束日，None 表示使用日历终点。

        Returns
        -------
        weights : pd.DataFrame
            行索引为 datetime、instrument，唯一一列为 weight。
            权重以小数表示，每个交易日合计为 1。
        """
        if instruments is not None:
            raise ValueError("Benchmark weights require the complete index")
        # RawReader 使用带市场后缀的原始代码，将 Qlib 指数代码转换为原始数据格式。
        benchmark_symbol = from_qlib_symbol(self.benchmark)
        # 读取指定日期范围内基准指数的成分股及其百分数权重。
        components = self.reader.read_index_components(
            benchmark_symbol,
            start_time=start_time,
            end_time=end_time,
            columns=["datetime", "symbol", "weight"],
        )
        if components.empty:
            raise ValueError(f"Incomplete benchmark {self.benchmark}")
        # 成分股代码转换为 Qlib 格式，以便和暴露面板的股票索引一致。
        components["instrument"] = components["symbol"].map(to_qlib_symbol)
        # 用日期和股票组成唯一键，并把百分数权重转换为小数。
        weights = components.set_index(["datetime", "instrument"], verify_integrity=True).weight / 100
        # 校验成分覆盖、权重有效性及每日权重合计，容忍原始权重的小幅舍入误差。
        expected_dates = pd.DatetimeIndex(D.calendar(start_time=start_time, end_time=end_time))
        totals = weights.groupby(level="datetime").sum()
        if (
            expected_dates.empty
            or not totals.index.equals(expected_dates)
            or not np.isfinite(weights.to_numpy()).all()
            or not (weights > 0).all()
            or not np.allclose(
                totals.to_numpy(),
                1,
                atol=0.005,
            )
        ):
            raise ValueError(f"Incomplete benchmark {self.benchmark}")
        weights = (weights / weights.groupby(level="datetime").transform("sum")).astype(np.float32)
        return weights.to_frame("weight").sort_index()
