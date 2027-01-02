"""Shared utilities for QuantLab research workflows."""

import numpy as np
import pandas as pd
from qlib.data import D


def build_sample_index(
    instruments: str | dict | list[str] | None, start: str | pd.Timestamp | None, end: str | pd.Timestamp | None
) -> pd.MultiIndex:
    """构建指定交易区间内的股票样本索引.

    Parameters
    ----------
    instruments : str, dict, list of str or None
        股票池名称或配置按历史成分取样，代码列表覆盖全部交易日，None 表示全市场。
    start : str, pd.Timestamp or None
        起始日期（含），None 表示从日历起点开始。
    end : str, pd.Timestamp or None
        结束日期（含），None 表示截至日历末尾。

    Returns
    -------
    index : pd.MultiIndex
        按日期和股票代码排序的唯一键，层名为 datetime 和 instrument。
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


def daily_indices(index: pd.MultiIndex) -> list[np.ndarray]:
    """按交易日分组，保留每只股票在原采样器中的位置.

    Parameters
    ----------
    index : pd.MultiIndex
        采样器的日期与股票索引，层名为 datetime 和 instrument，行顺序与样本一致。

    Returns
    -------
    groups : list of np.ndarray
        按日期升序排列的整数位置数组，同日样本无需连续存储。
    """
    dates = index.get_level_values("datetime")
    groups = pd.Series(dates).groupby(dates, sort=True).indices
    return list(groups.values())
