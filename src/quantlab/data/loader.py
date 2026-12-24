"""Point-in-time research panels on the local Qlib trading calendar."""

import numpy as np
import pandas as pd
from qlib.data import D
from qlib.data.data import ExpressionD
from qlib.data.dataset.loader import DataLoader, QlibDataLoader

from .converter import from_qlib_symbol
from .reader import RawReader


def return_label(period=1, lag=1, price="open"):
    """Open-to-open (default) or close-to-close return from t+lag to t+lag+period."""
    if price not in ("open", "close", "$open", "$close"):
        raise ValueError("price must be 'open' or 'close'")
    price = "$" + price.removeprefix("$")
    if type(period) is not int or period <= 0 or type(lag) is not int or lag < 0:
        raise ValueError("Expected period > 0 and lag >= 0 in sessions")
    entry = f"Ref({price}, {-lag})" if lag else price
    return f"Ref({price}, {-lag - period}) / {entry} - 1"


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


def _sample(instruments, start, end):
    days = pd.DatetimeIndex(D.calendar(start_time=start, end_time=end))
    if days.empty:
        raise ValueError("No trading dates in range")
    market = "all" if instruments is None else instruments
    if isinstance(market, str):
        market = D.instruments(market)
    if isinstance(market, dict):
        try:
            spans = D.list_instruments(market, start_time=days[0], end_time=days[-1], as_list=False)
        except (KeyError, FileNotFoundError) as exc:
            raise ValueError(f"Invalid universe {market}") from exc
        pieces = []
        for symbol, ranges in spans.items():
            for a, b in ranges:
                dates = days[days.slice_indexer(a, b)]
                if len(dates):
                    pieces.append(pd.MultiIndex.from_product([dates, [symbol]]))
        if not pieces:
            raise ValueError("No active stocks")
        index = pieces[0].append(pieces[1:]).sort_values()
    else:
        index = pd.MultiIndex.from_product([days, sorted(market)])
    if not len(index) or not index.is_unique:
        raise ValueError("Empty or duplicate sample")
    return index.set_names(["datetime", "instrument"])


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
                read = reader.read_style_factors if group == "style" else reader.read_factors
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
        index = _sample(instruments, start_time, end_time)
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
    """Independent industry codes and unmodified supplier style exposures."""

    def __init__(self, raw_dir="data/raw", industry=None, style_factors=None):
        self.reader = RawReader(raw_dir)
        self.industry = industry
        self.style_factors = _names(self.reader, "style_factors", "factor_name", style_factors)
        if industry:
            _names(self.reader, "industries", "category", [industry])
        elif not self.style_factors:
            raise ValueError("Specify industry or style_factors")

    def load(self, instruments=None, start_time=None, end_time=None):
        index = _sample(instruments, start_time, end_time)
        parts = []
        if self.industry:
            parts.append(_panel(self.reader, index, [self.industry], "industry"))
        if self.style_factors:
            parts.append(_panel(self.reader, index, self.style_factors, "style"))
        return pd.concat(parts, axis=1)
