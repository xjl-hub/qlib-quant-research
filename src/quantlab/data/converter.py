import re

import numpy as np
import pandas as pd

MARKETS = {"XSHG": "SH", "XSHE": "SZ"}


def to_qlib_symbol(symbol):
    match = re.fullmatch(r"([0-9]{6})\.(XSHG|XSHE)", symbol)
    if not match:
        raise ValueError(symbol)
    return MARKETS[match[2]] + match[1]


def from_qlib_symbol(symbol):
    if not re.fullmatch(r"(SH|SZ)[0-9]{6}", symbol):
        raise ValueError(symbol)
    return symbol[2:] + "." + {v: k for k, v in MARKETS.items()}[symbol[:2]]


def convert_calendar(df):
    days = pd.DatetimeIndex(df.datetime)
    if days.empty or days.has_duplicates or days.hasnans or not days.equals(days.normalize()):
        raise ValueError("Expected unique trading dates")
    return days.sort_values()


def convert_instruments(df, calendar):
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


def convert_features(df, calendar, fields):
    dates = pd.DatetimeIndex(df.datetime)
    positions = calendar.get_indexer(dates)
    if dates.empty or dates.has_duplicates or (positions < 0).any():
        raise ValueError("Missing, duplicate or off-calendar price key")
    start = positions.min()
    aligned = df.set_index("datetime").reindex(calendar[start : positions.max() + 1])
    return {f: np.r_[start, aligned[f].to_numpy()].astype("<f4") for f in fields}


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
    panel = np.zeros((len(calendar), len(symbols)), dtype="<f4")
    panel[~calendar.isin(df.datetime)] = np.nan
    panel[rows, cols] = values.to_numpy()
    return pd.DataFrame(panel, index=calendar, columns=symbols.map(to_qlib_symbol))
