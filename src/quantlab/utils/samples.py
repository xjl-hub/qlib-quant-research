"""Shared utilities for QuantLab research workflows."""

import pandas as pd
from qlib.data import D


def build_sample_index(instruments, start, end) -> pd.MultiIndex:
    """Return sorted, unique (datetime, instrument) keys for the inclusive trading range.

    Named and configured universes respect historical membership. Explicit symbols
    are included on every trading day.
    """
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


def daily_indices(index):
    """Collect actual row positions even for instrument-major TSDataSampler indices."""
    dates = index.get_level_values("datetime")
    groups = index.to_frame(index=False).groupby(dates, sort=True).indices
    return list(groups.values())
