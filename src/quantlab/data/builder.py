import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.utils import from_qlib_symbol, to_qlib_symbol

from .converter import (
    convert_calendar,
    convert_features,
    convert_index_weights,
    convert_instruments,
)
from .reader import RawReader

INDICES = {"000300.XSHG": "csi300", "000905.XSHG": "csi500", "000852.XSHG": "csi1000", "000985.XSHG": "csi_all"}
FIELDS = "open high low close pre_close volume amount avg high_limit low_limit paused".split()


class QlibDataBuilder:
    def __init__(self, raw_dir="data/raw", output_dir="data/qlib"):
        self.reader = RawReader(raw_dir)
        self.output_dir = Path(output_dir)
        a, b = self.reader.root.resolve(), self.output_dir.resolve()
        if a == b or a in b.parents or b in a.parents:
            raise ValueError("Raw and output directories must be separate")

    def _scope(self, **params):
        file = self.output_dir / ".scope.json"
        if not file.exists() and self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise ValueError("Use an empty output directory")
        scope = json.loads(file.read_text()) if file.exists() else {}
        for k, v in params.items():
            if k in scope and scope[k] != v:
                raise ValueError(f"Incompatible {k}, use another output directory")
        if params:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(scope | params))
        return scope | params

    def _dates(self, start, end):
        full = convert_calendar(self.reader.read_calendar(start_time=start, end_time=end))
        observed = self.reader.read_bars(start_time=start, end_time=end, columns=["datetime"]).datetime
        days = full[full <= observed.max()]
        if days.empty or not days.equals(pd.DatetimeIndex(observed.unique()).sort_values()):
            raise ValueError("Market dates disagree with calendar")
        return days, full

    def build_calendar(self, start_time=None, end_time=None):
        days, full = self._dates(start_time, end_time)
        self._scope(start=str(days[0].date()), end=str(days[-1].date()), future=str(full[-1].date()))
        folder = self.output_dir / "calendars"
        folder.mkdir(exist_ok=True)
        for key, dates in [("day", days), ("day_future", full)]:
            path = folder / f"{key}.txt"
            content = "".join(dates.strftime("%Y-%m-%d\n"))
            if path.exists() and path.read_text() != content:
                raise ValueError("Calendar changed, rebuild in a new directory")
            path.write_text(content)
        logging.info("Trading days %d / %d", len(days), len(full))

    def _range(self, start, end):
        days = pd.DatetimeIndex((self.output_dir / "calendars/day.txt").read_text().splitlines())
        if start is not None or end is not None:
            if not days.equals(self._dates(start, end)[0]):
                raise ValueError("Different calendar range")
        return days, dict(start_time=days[0], end_time=days[-1])

    def _selection(self, **options):
        normalized = {}
        for key, values in options.items():
            values = [values] if isinstance(values, str) else values
            if values is not None:
                if not len(values):
                    raise ValueError("Empty selection")
                for value in values:
                    to_qlib_symbol(value)
            normalized[key] = sorted(set(values)) if values is not None else None
        if set(normalized.get("indices") or []) - INDICES.keys():
            raise ValueError("Unknown index")
        self._scope(**normalized)

    def build_instruments(self, symbols=None, index_symbols=None, start_time=None, end_time=None):
        days, period = self._range(start_time, end_time)
        self._selection(stocks=symbols, indices=index_symbols)
        folder = self.output_dir / "instruments"
        folder.mkdir(exist_ok=True)

        def save(name, frame):
            frame.to_csv(folder / f"{name}.txt", sep="\t", header=False, index=False, date_format="%Y-%m-%d")

        bars = self.reader.read_bars(symbols, columns=["symbol", "datetime"], **period)
        bounds = bars.groupby("symbol").datetime.agg(["min", "max"])
        if bounds.empty or (symbols is not None and set(self._scope()["stocks"]) - set(bounds.index)):
            raise ValueError("Requested stocks missing from price history")
        save("all", bounds.rename(index=to_qlib_symbol).reset_index())
        indices = self._scope()["indices"] or list(INDICES)
        save("indices", pd.DataFrame([(to_qlib_symbol(i), days[0], days[-1]) for i in indices]))
        for code in indices:
            d = self.reader.read_index_components(
                [code], columns=["datetime", "symbol", "weight", "update_date"], **period
            )
            summary = d.groupby("datetime").agg(total=("weight", "sum"), updates=("update_date", "nunique"))
            unusual = summary[(summary.total.sub(100).abs() > 0.5) | (summary.updates > 1)]
            if len(unusual):
                logging.warning(
                    "%s mixed updates or weight deviation >0.5pp: %d days, max %.3f%%",
                    code,
                    len(unusual),
                    summary.total.max(),
                )
            if symbols is not None:
                d = d[d.symbol.isin(bounds.index)]
            spans = convert_instruments(d, days)
            limits = bounds.rename(index=to_qlib_symbol)
            gaps = spans.join(limits, on="instrument")
            missing = gaps["min"].isna() | (gaps.start < gaps["min"]) | (gaps.end > gaps["max"])
            if missing.any():
                logging.warning(
                    "%s %d spans exceed price coverage, e.g. %s", code, missing.sum(), gaps[missing].instrument.iloc[0]
                )
            save(INDICES[code], spans)

    def _write(self, symbol, frame, days):
        path = self.output_dir / "features" / to_qlib_symbol(symbol).lower()
        path.mkdir(parents=True, exist_ok=True)
        if frame[FIELDS].isna().any().any():
            logging.warning("%s has missing fields", symbol)
        for field, values in convert_features(frame, days, FIELDS).items():
            values.tofile(path / f"{field}.day.bin")

    def build_stock_features(self, adjust_type="pre", symbols=None, start_time=None, end_time=None):
        days, period = self._range(start_time, end_time)
        if adjust_type not in ("pre", "post"):
            raise ValueError(adjust_type)
        self._selection(stocks=symbols)
        self._scope(adjust_type=adjust_type)
        read = self.reader.read_bars
        labels = self._scope()["stocks"] or sorted(
            read(columns=["symbol"], adjust_type=adjust_type, **period).symbol.unique()
        )
        for offset in range(0, len(labels), 600):
            batch = labels[offset : offset + 600]
            data = read(batch, adjust_type, columns=["datetime", "symbol", *FIELDS], **period)
            if set(data.symbol) != set(batch) or set(batch) & INDICES.keys():
                raise ValueError("Missing stock or index collision")
            for symbol, df in data.groupby("symbol"):
                self._write(symbol, df, days)
            logging.info("Stocks %d/%d", offset + len(batch), len(labels))

    def build_index_features(self, index_symbols=None, start_time=None, end_time=None):
        days, period = self._range(start_time, end_time)
        self._selection(indices=index_symbols)
        for code in self._scope()["indices"] or INDICES:
            df = self.reader.read_index_bars([code], **period)
            if len(df) != len(days):
                raise ValueError(f"Incomplete index {code}")
            self._write(code, df, days)

    def build_index_weights(self, index_symbols=None, start_time=None, end_time=None, *, symbols=None):
        """Write per-stock index weights against the existing calendar and stock universe."""
        days, period = self._range(start_time, end_time)
        path = self.output_dir / "instruments/all.txt"
        if not path.exists():
            raise ValueError("Build instruments before weights")
        scope = self._scope()
        if symbols is not None:
            self._selection(stocks=symbols)
        allowed = scope.get("indices") or list(INDICES)
        codes = [index_symbols] if isinstance(index_symbols, str) else index_symbols
        codes = allowed if codes is None else codes
        if not codes or set(codes) - set(allowed):
            raise ValueError("Unknown or out-of-scope index")
        bounds = pd.read_csv(path, sep="\t", names=["stock", "start", "end"], parse_dates=["start", "end"])
        for code in codes:
            raw = self.reader.read_index_components(
                [code], columns=["datetime", "symbol", "weight", "update_date"], **period
            )
            daily = raw.groupby("datetime")
            totals = daily.weight.sum()
            logging.info("%s: %d days, percentage totals %.3f to %.3f", code, len(totals), totals.min(), totals.max())
            unusual = (totals.sub(100).abs() > 0.5) | (daily.update_date.nunique() > 1)
            if unusual.any() or len(totals) != len(days) or raw.isna().any().any():
                logging.warning(
                    "%s: %d mixed or off-total dates, %d absent dates, %d incomplete rows",
                    code,
                    unusual.sum(),
                    len(days) - len(totals),
                    raw.isna().any(axis=1).sum(),
                )
            panel = convert_index_weights(raw, days)
            default = np.where(days.isin(totals.index), 0, np.nan).astype("<f4")
            filename = f"{INDICES[code]}_weight.day.bin"
            spans = bounds.set_index("stock")
            # Membership can outlive or lack a price series. Preserve source weights.
            if scope.get("stocks") is None:
                extra = panel.columns.difference(spans.index)
                for stock in extra:
                    dates = raw.loc[raw.symbol == from_qlib_symbol(stock), "datetime"]
                    spans.loc[stock] = [dates.min(), dates.max()]
                    logging.warning("%s: %s has weights but no stock price history", code, stock)
            for stock, start, end in spans.itertuples():
                from_qlib_symbol(stock)
                lo, hi = days.get_loc(start), days.get_loc(end)
                values = panel[stock].to_numpy() if stock in panel else default
                folder = self.output_dir / "features" / stock.lower()
                folder.mkdir(parents=True, exist_ok=True)
                np.r_[lo, values[lo : hi + 1]].astype("<f4").tofile(folder / filename)
            self._scope(**{INDICES[code] + "_weight": True})
            logging.info("Wrote %s for %d stocks", filename, len(spans))
            del panel, daily, raw

    def build(self, adjust_type="pre", symbols=None, index_symbols=None, start_time=None, end_time=None):
        period = dict(start_time=start_time, end_time=end_time)
        self.build_calendar(**period)
        self.build_instruments(symbols, index_symbols, **period)
        self.build_stock_features(adjust_type, symbols, **period)
        self.build_index_features(index_symbols, **period)
        self.build_index_weights(index_symbols)

    def verify(self):
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D

        qlib.init(provider_uri=str(self.output_dir.resolve()), region=REG_CN, kernels=1, clear_mem_cache=True)
        scope = self._scope()
        days, full = self._dates(scope["start"], scope["future"])
        period = dict(start_time=days[0], end_time=days[-1])
        for future, expected in [(False, days), (True, full)]:
            pd.testing.assert_index_equal(pd.DatetimeIndex(D.calendar(future=future)), expected, check_names=False)

        def members(name, **kw):
            return sorted(D.list_instruments(D.instruments(name), as_list=True, **kw))

        stocks = []
        indices = scope.get("indices") or list(INDICES)
        if (self.output_dir / "instruments/all.txt").exists():
            stocks = members("all", **period)
            for code in indices:
                for day in days[[0, len(days) // 2, -1]]:
                    raw = self.reader.read_index_components([code], scope["stocks"], day, day)
                    actual = (
                        members(INDICES[code], start_time=day, end_time=day)
                        if (self.output_dir / f"instruments/{INDICES[code]}.txt").stat().st_size
                        else []
                    )
                    if actual != sorted(raw.symbol.map(to_qlib_symbol)):
                        raise ValueError(f"Pool mismatch {code} {day}")
        if not (self.output_dir / "features").exists():
            logging.info("Calendar and available instruments verified")
            return
        codes = []
        if "adjust_type" in scope:
            if not stocks:
                stocks = sorted(
                    p.name.upper()
                    for p in (self.output_dir / "features").iterdir()
                    if from_qlib_symbol(p.name.upper()) not in INDICES
                )
            codes.extend(from_qlib_symbol(s) for s in stocks[:: max(1, len(stocks) // 10)])
        if (self.output_dir / "features" / to_qlib_symbol(indices[0]).lower()).exists():
            codes.extend(indices)
        fields = ["$" + f for f in FIELDS]
        expr = ["Ref($close,1)", "Mean($close,5)", "$close/Ref($close,1)-1"]
        for code in codes:
            if code in INDICES:
                raw = self.reader.read_index_bars([code], **period)
            else:
                raw = self.reader.read_bars([code], scope["adjust_type"], **period)
            want = raw.set_index("datetime").reindex(days)[FIELDS].astype("float32")
            got = D.features([to_qlib_symbol(code)], fields + expr, **period).droplevel("instrument").reindex(days)
            np.testing.assert_allclose(got[fields], want, rtol=0, atol=0, err_msg=code)
            # Qlib evaluates expressions within the stored series before alignment.
            close = want.close.loc[raw.datetime.min() : raw.datetime.max()]
            for key, expected in zip(
                expr, [close.shift(), close.rolling(5, min_periods=1).mean(), close / close.shift() - 1], strict=True
            ):
                np.testing.assert_allclose(got[key], expected.reindex(days), rtol=1e-5, atol=1e-6, err_msg=code + key)
        for code in indices:
            field = INDICES[code] + "_weight"
            if not scope.get(field):
                continue
            for day in days[[0, len(days) // 2, -1]]:
                universe = members("all", start_time=day, end_time=day)
                raw = self.reader.read_index_components([code], start_time=day, end_time=day)
                expected = (raw.weight / 100).where(raw.update_date.notna())
                expected.index = raw.symbol.map(to_qlib_symbol)
                expected = expected.reindex(universe, fill_value=0 if len(raw) else np.nan)
                sample = list(
                    dict.fromkeys([*expected.dropna().nlargest(5).index, *universe[:: max(1, len(universe) // 10)]])
                )
                if not sample:
                    continue
                got = D.features(sample, ["$" + field], start_time=day, end_time=day)
                actual = got.iloc[:, 0].droplevel("datetime").reindex(sample)
                np.testing.assert_allclose(actual, expected.loc[sample], rtol=1e-6, err_msg=f"{field} {day}")
            logging.info("Verified %s via D.features", field)
        logging.info("Verified %d price series, %d stocks, %d days", len(codes), len(stocks), len(days))
