"""Return labels and leakage prevention across dataset segments."""

import pandas as pd
from qlib.data import D


def return_label(period=1, lag=1, price="open"):
    """Open-to-open (default) or close-to-close return from t+lag to t+lag+period."""
    if price not in ("open", "close", "$open", "$close"):
        raise ValueError("price must be 'open' or 'close'")
    price = "$" + price.removeprefix("$")
    if type(period) is not int or period <= 0 or type(lag) is not int or lag < 0:
        raise ValueError("Expected period > 0 and lag >= 0 in sessions")
    entry = f"Ref({price}, {-lag})" if lag else price
    return f"Ref({price}, {-lag - period}) / {entry} - 1"


def purge_segments(segments, horizon):
    """Trim only earlier segments whose label exit would overlap the next segment."""
    if type(horizon) is not int or horizon < 0:
        raise ValueError("Invalid horizon")
    days = pd.DatetimeIndex(D.calendar())
    bounds = sorted((pd.Timestamp(a), pd.Timestamp(b), k) for k, (a, b) in segments.items())
    result = {}
    for i, (a, b, key) in enumerate(bounds):
        if pd.isna(a) or pd.isna(b) or b < a:
            raise ValueError(f"Invalid segment: {key}")
        start = days.searchsorted(a)
        stop = days.searchsorted(b, side="right")
        if i + 1 < len(bounds):
            next_start = days.searchsorted(bounds[i + 1][0])
            if stop > next_start:
                raise ValueError("Overlapping segments")
            limit = next_start - horizon
            if stop > limit:
                stop = limit
                if stop > start:
                    b = days[stop - 1]
        if stop <= start:
            raise ValueError(f"Empty segment: {key}")
        result[key] = (a, b)
    return result
