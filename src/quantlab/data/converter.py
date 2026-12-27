"""raw 表 → 存储形态的纯变换：不读写磁盘，也不依赖 Qlib。"""

import numpy as np
import pandas as pd

from quantlab.utils import to_qlib_symbol

from .schema import ADJUSTED_FACTOR, BIN_DTYPE, QUOTE_BINS, QUOTE_FIELDS


def convert_calendar(df):
    """Trading dates of a calendar table as a sorted, unique DatetimeIndex."""
    days = pd.DatetimeIndex(df.datetime)
    if days.empty or days.has_duplicates or days.hasnans or not days.equals(days.normalize()):
        raise ValueError("Expected unique trading dates")
    return days.sort_values()


def convert_instruments(df, calendar):
    """Index membership rows to (instrument, start, end) spans."""
    positions = calendar.get_indexer(df.datetime)
    if (positions < 0).any() or df.symbol.isna().any():
        raise ValueError("Invalid membership key")
    rows = []
    for symbol, idx in df.groupby("symbol").indices.items():
        dates = np.sort(positions[idx])
        gaps = np.diff(dates)
        if (gaps == 0).any():
            raise ValueError(f"Duplicate membership {symbol}")
        for span in np.split(dates, np.flatnonzero(gaps > 1) + 1):
            rows.append((to_qlib_symbol(symbol), calendar[span[0]], calendar[span[-1]]))
    return pd.DataFrame(rows, columns=["instrument", "start", "end"])


def raw_quote_columns(adjust_type):
    """Raw columns to read for one instrument's quotes."""
    extra = ("factor",) if adjust_type == "none" else ()
    return ("datetime", *QUOTE_FIELDS.values(), *extra)


def convert_quotes(raw, adjust_type):
    """Map raw quotes to the stored field names and append the factor column."""
    quotes = raw[["datetime", *QUOTE_FIELDS.values()]].rename(
        columns={source: name for name, source in QUOTE_FIELDS.items()}
    )
    if adjust_type == "none":
        if "factor" not in raw:
            raise ValueError("Unadjusted quotes require a factor column")
        quotes["factor"] = raw["factor"].astype("float32")
    else:
        quotes["factor"] = ADJUSTED_FACTOR
    return quotes


def align_quotes(quotes, calendar):
    """Align stored quote fields to the calendar range, returning the start index and values per field."""
    dates = pd.DatetimeIndex(quotes.datetime)
    positions = calendar.get_indexer(dates)
    if dates.empty or dates.has_duplicates or (positions < 0).any():
        raise ValueError("Missing, duplicate or off-calendar price key")
    start = positions.min()
    aligned = quotes.set_index("datetime").reindex(calendar[start : positions.max() + 1])
    return int(start), {field: aligned[field].to_numpy() for field in QUOTE_BINS}


def convert_index_weights(df, calendar):
    """Convert one complete index snapshot history to daily decimal weights."""
    if df.empty or df.symbol.isna().any():
        raise ValueError("Expected nonempty, unique index membership keys")
    if "index_symbol" in df and df.index_symbol.nunique() != 1:
        raise ValueError("Expected one index")
    rows = calendar.get_indexer(df.datetime)
    if (rows < 0).any():
        raise ValueError("Off-calendar index weights")
    if (df.update_date > df.datetime).any():
        raise ValueError("Future index update")
    weight = df.weight.astype(float)
    if ((weight < 0) | (weight > 100)).any():
        raise ValueError("Invalid percentage weight")
    # Fill only absent members. Existing rows with unknown weights stay NaN.
    values = (weight / 100).where(df.update_date.notna()).astype("float32")
    cols, symbols = pd.factorize(df.symbol)
    if pd.Index(rows * len(symbols) + cols).has_duplicates:
        raise ValueError("Duplicate index membership keys")
    panel = np.zeros((len(calendar), len(symbols)), dtype=BIN_DTYPE)
    panel[~calendar.isin(df.datetime)] = np.nan
    panel[rows, cols] = values.to_numpy()
    return pd.DataFrame(panel, index=calendar, columns=symbols.map(to_qlib_symbol))
