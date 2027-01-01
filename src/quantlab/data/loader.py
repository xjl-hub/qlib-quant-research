"""Point-in-time research panels on the local Qlib trading calendar."""

import numpy as np
import pandas as pd
from qlib.data import D
from qlib.data.data import ExpressionD
from qlib.data.dataset.loader import DataLoader, QlibDataLoader

from quantlab.utils import build_sample_index, from_qlib_symbol, to_qlib_symbol

from .reader import RawReader


def _names(reader, table, field, requested):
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


def _panel(reader, index, names, group, lag=0):
    """Map requested keys to source keys before reading, one column at a time."""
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

    def __init__(self, raw_dir="data/raw", factors=None, expressions=None, factor_lag=0):
        self.reader = RawReader(raw_dir)
        self.factors = _names(self.reader, "factors", "factor_name", factors)
        self.expressions = dict(expressions or {})
        if not (self.factors or self.expressions) or set(self.factors) & self.expressions.keys():
            raise ValueError("Missing or overlapping features")
        if type(factor_lag) is not int or factor_lag < 0:
            raise ValueError("factor_lag must be a nonnegative integer")
        self.factor_lag = factor_lag

    def load(self, instruments=None, start_time=None, end_time=None):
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
    """读取股票级行业、风格暴露，并生成基准指数的日频聚合行业、风格暴露。"""

    def __init__(self, raw_dir="data/raw", industry=None, style_factors=None):
        """初始化原始数据读取器，并校验所请求的行业类别和风格因子。"""
        # 行业和风格暴露均从同一原始数据目录读取。
        self.reader = RawReader(raw_dir)
        requested_industry = (
            None if isinstance(industry, (list, tuple)) and not industry else industry
        )
        self.industry = _names(self.reader, "industries", "category", requested_industry)
        if len(self.industry) > 1:
            raise ValueError("ExposureDataLoader supports one industry category")
        # 将 "all" 展开为当前数据目录中实际可用的全部风格因子名称。
        requested_styles = (
            None if isinstance(style_factors, (list, tuple)) and not style_factors else style_factors
        )
        self.style_factors = _names(self.reader, "style_factor_exp", "factor_name", requested_styles)
        if not self.industry and not self.style_factors:
            # 至少需要行业或风格暴露之一作为数据面板内容。
            raise ValueError("Specify industry or style_factors")

    def load(self, instruments=None, start_time=None, end_time=None):
        """按股票池和日期范围读取个股级原始暴露面板。"""
        # 使用 Qlib 日历和股票池生成需要加载的 (日期, 股票) 键。
        index = build_sample_index(instruments, start_time, end_time)
        parts = []
        if self.industry:
            parts.append(_panel(self.reader, index, self.industry, "industry"))
        if self.style_factors:
            parts.append(_panel(self.reader, index, self.style_factors, "style"))
        return pd.concat(parts, axis=1)

    def load_benchmark_exposures(self, benchmark, start_time=None, end_time=None):
        """读取并按日汇总基准暴露；benchmark 使用 Qlib 指数代码，如 ``SH000905``。"""
        # 基准目标同时需要行业和风格数据，缺少任一配置都无法组成完整目标。
        if not self.industry or not self.style_factors:
            raise ValueError("Benchmark-relative exposures require industry and style factors")

        # RawReader 使用带市场后缀的原始代码，将 Qlib 指数代码转换为原始数据格式。
        benchmark_symbol = from_qlib_symbol(benchmark)
        # 读取指定日期范围内基准指数的成分股及其百分数权重。
        components = self.reader.read_index_components(
            benchmark_symbol,
            start_time=start_time,
            end_time=end_time,
            columns=["datetime", "symbol", "weight"],
        )
        if components.empty:
            raise ValueError(f"Incomplete benchmark {benchmark}")
        # 成分股代码转换为 Qlib 格式，以便和暴露面板的股票索引一致。
        components["instrument"] = components["symbol"].map(to_qlib_symbol)
        # 用日期和股票组成唯一键，并把百分数权重转换为小数。
        weights = components.set_index(
            ["datetime", "instrument"], verify_integrity=True
        ).weight / 100
        # 只读取基准成分股对应日期的行业与风格暴露。
        panel = pd.concat(
            [
                _panel(self.reader, weights.index, self.industry, "industry"),
                _panel(self.reader, weights.index, self.style_factors, "style"),
            ],
            axis=1,
        )
        # 行业分类缺失时无法正确汇总行业权重，因此直接报错。
        industry = panel["industry"][self.industry[0]]
        if industry.isna().any():
            raise ValueError("Missing industry classification")

        # 风格暴露缺失时仅用基准自身当日截面的中位数填补，避免跨日信息泄漏。
        styles = panel["style"]
        styles = styles.fillna(styles.groupby(level="datetime").transform("median"))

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
            raise ValueError(f"Incomplete benchmark {benchmark}")
        # 中位数填补后仍有缺失或非有限值时，不能生成有效的风格目标。
        if not np.isfinite(styles.to_numpy(dtype=np.float32)).all():
            raise ValueError("Missing or invalid benchmark style exposures")

        # 通过每日权重和再次归一化，确保后续加权暴露使用严格归一的权重。
        benchmark_weights = weights / weights.groupby(level="datetime").transform("sum")
        # 按日期和行业汇总基准权重，得到各行业在基准中的权重占比。
        industry_targets = (
            pd.DataFrame(
                {
                    "datetime": styles.index.get_level_values("datetime"),
                    "industry": industry.to_numpy(),
                    "weight": benchmark_weights.to_numpy(),
                }
            )
            .groupby(["datetime", "industry"], sort=True)
            .weight.sum()
            .unstack(fill_value=0)
            .astype(np.float32)
        )
        industry_targets.columns = pd.MultiIndex.from_product(
            [["industry"], industry_targets.columns]
        )
        # 风格目标为每个因子按基准权重计算的日频加权平均值。
        style_targets = (
            styles.mul(benchmark_weights, axis=0)
            .groupby(level="datetime", sort=True)
            .sum()
            .astype(np.float32)
        )
        # 标记列所属类型，便于调用方按 industry/style 分别取目标。
        style_targets.columns = pd.MultiIndex.from_product([["style"], style_targets.columns])
        # 返回以日期为索引、以 (暴露类型, 类别/因子) 为列的基准目标面板。
        return pd.concat([industry_targets, style_targets], axis=1)
