import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.data import D

from quantlab.utils import from_qlib_symbol, to_qlib_symbol

from .converter import (
    raw_quote_columns,
    align_quotes,
    convert_quotes,
    convert_calendar,
    convert_index_weights,
    convert_instruments,
)
from .reader import RawReader
from .schema import ADJUST_TYPES, BIN_DTYPE, BIN_SUFFIX, INDEX_NAMES, QUOTE_BINS, WEIGHT_SUFFIX, write_bin

# 步骤按依赖顺序执行，manifest 记录参数、日历与已完成步骤
STEPS = ("calendar", "instruments", "quotes", "weights", "risk_model")
MANIFEST = "manifest.json"
LEGACY_SCOPE = ".scope.json"
VERSION = 1


@dataclass(frozen=True)
class BuildPlan:
    """Frozen parameters and calendar facts of one build."""

    adjust_type: str
    stocks: tuple[str, ...] | None
    indices: tuple[str, ...]
    days: pd.DatetimeIndex
    future: pd.DatetimeIndex

    @property
    def parameters(self):
        return {
            "adjust_type": self.adjust_type,
            "stocks": None if self.stocks is None else list(self.stocks),
            "indices": list(self.indices),
        }

    @property
    def calendar(self):
        return {
            "start": str(self.days[0].date()),
            "end": str(self.days[-1].date()),
            "future": str(self.future[-1].date()),
        }


@dataclass(frozen=True)
class Manifest:
    """Build parameters, calendar facts and finished steps of an output directory."""

    parameters: dict
    calendar: dict
    built: tuple[str, ...] = ()
    risk_calendar: dict | None = None

    @classmethod
    def read(cls, path):
        data = json.loads(path.read_text())
        if data.get("version") != VERSION:
            raise ValueError(f"Unsupported manifest version: {data.get('version')}")
        periods = data.get("risk_calendar")
        if periods and "start" in periods:
            # 旧清单未区分股票池，按迁移后的目录识别已有数据。
            markets = [m for m in ("csi500", "csi_all") if (path.parent / "riskmodel" / m).is_dir()]
            if len(markets) != 1:
                raise ValueError("Migrate legacy risk data to a single riskmodel/<market> directory first")
            periods = {markets[0]: periods}
        return cls(data["parameters"], data["calendar"], tuple(data["built"]), periods)

    def write(self, path):
        data = {
            "version": VERSION,
            "parameters": self.parameters,
            "calendar": self.calendar,
            "built": list(self.built),
        }
        if self.risk_calendar is not None:
            data["risk_calendar"] = self.risk_calendar
        path.write_text(json.dumps(data, indent=2))

    def done(self, step, risk_calendar=None):
        built = tuple(s for s in STEPS if s in {*self.built, step})
        return Manifest(self.parameters, self.calendar, built, risk_calendar or self.risk_calendar)


class QlibDataBuilder:
    def __init__(self, raw_dir="data/raw", output_dir="data/qlib"):
        self.reader = RawReader(raw_dir)
        self.output_dir = Path(output_dir)
        a, b = self.reader.root.resolve(), self.output_dir.resolve()
        if a == b or a in b.parents or b in a.parents:
            raise ValueError("Raw and output directories must be separate")

    @staticmethod
    def _normalize(values):
        if values is None:
            return None
        values = [values] if isinstance(values, str) else list(values)
        if not values:
            raise ValueError("Empty selection")
        for value in values:
            to_qlib_symbol(value)
        return tuple(sorted(set(values)))

    def _dates(self, start, end, adjust_type="pre"):
        full = convert_calendar(self.reader.read_calendar(start_time=start, end_time=end))
        observed = self.reader.read_bars(
            adjust_type=adjust_type, start_time=start, end_time=end, columns=["datetime"]
        ).datetime
        if observed.empty:
            raise ValueError(f"No bars for adjust_type {adjust_type!r}")
        days = full[full <= observed.max()]
        if days.empty or not days.equals(pd.DatetimeIndex(observed.unique()).sort_values()):
            raise ValueError("Market dates disagree with calendar")
        return days, full

    def plan(self, adjust_type="pre", stocks=None, indices=None, start_time=None, end_time=None):
        """Freeze the build parameters and calendar range into a plan."""
        if adjust_type not in ADJUST_TYPES:
            raise ValueError(adjust_type)
        stocks = self._normalize(stocks)
        if stocks and set(stocks) & INDEX_NAMES.keys():
            raise ValueError("Stock collides with an index")
        indices = self._normalize(indices) or self._normalize(list(INDEX_NAMES))
        if set(indices) - INDEX_NAMES.keys():
            raise ValueError("Unknown index")
        days, future = self._dates(start_time, end_time, adjust_type)
        return BuildPlan(adjust_type, stocks, indices, days, future)

    def _migrate(self, legacy):
        scope = json.loads(legacy.read_text())
        built = []
        if (self.output_dir / "calendars/day.txt").exists():
            built.append("calendar")
        if (self.output_dir / "instruments/all.txt").exists():
            built.append("instruments")
        if (self.output_dir / "features").exists() and "adjust_type" in scope:
            built.append("quotes")
        if any(scope.get(f"{INDEX_NAMES[code]}{WEIGHT_SUFFIX}") for code in INDEX_NAMES):
            built.append("weights")
        manifest = Manifest(
            parameters={
                "adjust_type": scope.get("adjust_type"),
                "stocks": scope.get("stocks"),
                "indices": sorted(scope["indices"]) if scope.get("indices") else sorted(INDEX_NAMES),
            },
            calendar={key: scope[key] for key in ("start", "end", "future")},
            built=tuple(built),
        )
        manifest.write(self.output_dir / MANIFEST)
        legacy.unlink()
        logging.info("Migrated %s to %s", LEGACY_SCOPE, MANIFEST)
        return manifest

    def _manifest(self, plan=None, *, risk=False):
        """Load the manifest, migrating a legacy .scope.json, and check it against the plan."""
        path = self.output_dir / MANIFEST
        legacy = self.output_dir / LEGACY_SCOPE
        if path.exists():
            manifest = Manifest.read(path)
        elif legacy.exists():
            manifest = self._migrate(legacy)
        else:
            if plan is None:
                raise ValueError("Manifest not found; build the output directory first")
            if self.output_dir.exists() and any(self.output_dir.iterdir()):
                raise ValueError("Use an empty output directory")
            return Manifest(plan.parameters, plan.calendar)
        if risk:
            return manifest
        if plan is not None and manifest.built == ("risk_model",):
            return Manifest(plan.parameters, plan.calendar, manifest.built, manifest.risk_calendar)
        if plan is not None:
            for key, value in plan.parameters.items():
                current = manifest.parameters[key]
                if isinstance(current, list) and isinstance(value, list):
                    same = sorted(current) == sorted(value)
                else:
                    same = current == value
                if not same:
                    raise ValueError(f"Incompatible {key}, use another output directory")
            if manifest.calendar != plan.calendar:
                raise ValueError("Calendar changed, rebuild in a new directory")
        return manifest

    def _commit(self, plan, step, action):
        risk = step == "risk_model"
        manifest = self._manifest(plan, risk=risk)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        result = action(plan)
        calendars = manifest.risk_calendar
        if risk:
            calendars = {**(calendars or {}), INDEX_NAMES[plan.indices[0]]: plan.calendar}
        manifest.done(step, calendars).write(self.output_dir / MANIFEST)
        return result

    def write_calendar(self, plan):
        self._commit(plan, "calendar", self._write_calendar)

    def _write_calendar(self, plan):
        folder = self.output_dir / "calendars"
        folder.mkdir(exist_ok=True)
        for key, dates in [("day", plan.days), ("day_future", plan.future)]:
            path = folder / f"{key}.txt"
            content = "".join(dates.strftime("%Y-%m-%d\n"))
            if path.exists() and path.read_text() != content:
                raise ValueError("Calendar changed, rebuild in a new directory")
            path.write_text(content)
        logging.info("Trading days %d / %d", len(plan.days), len(plan.future))

    def write_instruments(self, plan):
        self._commit(plan, "instruments", self._write_instruments)

    def _stock_bounds(self, plan):
        period = dict(start_time=plan.days[0], end_time=plan.days[-1])
        symbols = None if plan.stocks is None else list(plan.stocks)
        bars = self.reader.read_bars(symbols, plan.adjust_type, columns=["symbol", "datetime"], **period)
        bounds = bars.groupby("symbol").datetime.agg(["min", "max"])
        if bounds.empty or (symbols is not None and set(symbols) - set(bounds.index)):
            raise ValueError("Requested stocks missing from price history")
        return bounds

    def _components(self, code, days):
        """Read the reader's cleaned index snapshots and flag remaining anomalies."""
        raw = self.reader.read_index_components(
            [code],
            columns=["datetime", "symbol", "weight", "update_date"],
            start_time=days[0],
            end_time=days[-1],
        )
        daily = raw.groupby("datetime")
        totals = daily.weight.sum()
        unusual = (totals.sub(100).abs() > 0.5) | (daily.update_date.nunique() > 1)
        logging.info("%s: %d days, weight totals %.3f to %.3f", code, len(totals), totals.min(), totals.max())
        if unusual.any() or len(totals) != len(days) or raw.isna().any().any():
            logging.warning(
                "%s: %d mixed or off-total dates, %d absent dates, %d incomplete rows",
                code,
                unusual.sum(),
                len(days) - len(totals),
                raw.isna().any(axis=1).sum(),
            )
        return raw

    def _write_instruments(self, plan):
        days = plan.days
        folder = self.output_dir / "instruments"
        folder.mkdir(exist_ok=True)

        def save(name, frame):
            frame.to_csv(folder / f"{name}.txt", sep="\t", header=False, index=False, date_format="%Y-%m-%d")

        bounds = self._stock_bounds(plan)
        save("all", bounds.rename(index=to_qlib_symbol).reset_index())
        save("indices", pd.DataFrame([(to_qlib_symbol(i), days[0], days[-1]) for i in plan.indices]))
        for code in plan.indices:
            d = self._components(code, days)
            if plan.stocks is not None:
                d = d[d.symbol.isin(bounds.index)]
            spans = convert_instruments(d, days)
            limits = bounds.rename(index=to_qlib_symbol)
            gaps = spans.join(limits, on="instrument")
            missing = gaps["min"].isna() | (gaps.start < gaps["min"]) | (gaps.end > gaps["max"])
            if missing.any():
                logging.warning(
                    "%s %d spans exceed price coverage, e.g. %s", code, missing.sum(), gaps[missing].instrument.iloc[0]
                )
            save(INDEX_NAMES[code], spans)

    @staticmethod
    def _stale_bins(folder):
        """Quote bins outside the stored field set; index weight bins are kept."""
        keep = {f"{field}{BIN_SUFFIX}" for field in QUOTE_BINS}
        weight_suffix = f"{WEIGHT_SUFFIX}{BIN_SUFFIX}"
        return sorted(
            p for p in folder.glob(f"*{BIN_SUFFIX}") if p.name not in keep and not p.name.endswith(weight_suffix)
        )

    def _write(self, symbol, frame, days, adjust_type):
        path = self.output_dir / "features" / to_qlib_symbol(symbol).lower()
        path.mkdir(parents=True, exist_ok=True)
        quotes = convert_quotes(frame, adjust_type)
        if quotes.isna().any().any():
            logging.warning("%s has missing fields", symbol)
        start, values = align_quotes(quotes, days)
        for field, data in values.items():
            write_bin(path / f"{field}{BIN_SUFFIX}", start, data)
        for file in self._stale_bins(path):
            file.unlink()

    def write_quotes(self, plan):
        self._commit(plan, "quotes", self._write_quotes)

    def _write_quotes(self, plan):
        days = plan.days
        period = dict(start_time=days[0], end_time=days[-1])
        read = self.reader.read_bars
        if plan.stocks is None:
            labels = sorted(read(columns=["symbol"], adjust_type=plan.adjust_type, **period).symbol.unique())
        else:
            labels = list(plan.stocks)
        for offset in range(0, len(labels), 600):
            batch = labels[offset : offset + 600]
            data = read(batch, plan.adjust_type, columns=["symbol", *raw_quote_columns(plan.adjust_type)], **period)
            if set(data.symbol) != set(batch):
                raise ValueError("Requested stocks missing from price history")
            for symbol, df in data.groupby("symbol"):
                self._write(symbol, df, days, plan.adjust_type)
            logging.info("Stocks %d/%d", offset + len(batch), len(labels))
        for code in plan.indices:
            df = self.reader.read_index_bars([code], **period)
            if len(df) != len(days):
                raise ValueError(f"Incomplete index {code}")
            self._write(code, df, days, None)

    def write_weights(self, plan):
        self._commit(plan, "weights", self._write_weights)

    def _write_weights(self, plan):
        days = plan.days
        path = self.output_dir / "instruments/all.txt"
        if not path.exists():
            raise ValueError("Build instruments before weights")
        bounds = pd.read_csv(path, sep="\t", names=["stock", "start", "end"], parse_dates=["start", "end"])
        for code in plan.indices:
            raw = self._components(code, days)
            panel = convert_index_weights(raw, days)
            default = np.where(days.isin(raw.datetime.unique()), 0, np.nan).astype(BIN_DTYPE)
            filename = f"{INDEX_NAMES[code]}{WEIGHT_SUFFIX}{BIN_SUFFIX}"
            spans = bounds.set_index("stock")
            # Membership can outlive or lack a price series. Preserve source weights.
            if plan.stocks is None:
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
                write_bin(folder / filename, lo, values[lo : hi + 1])
            logging.info("Wrote %s for %d stocks", filename, len(spans))

    def build(self, adjust_type="pre", stocks=None, indices=None, start_time=None, end_time=None):
        """Write calendar, instruments, quotes and index weights in that order."""
        plan = self.plan(adjust_type, stocks, indices, start_time, end_time)
        for step in (self.write_calendar, self.write_instruments, self.write_quotes, self.write_weights):
            step(plan)
        return plan

    def _members(self, name, **kw):
        return sorted(D.list_instruments(D.instruments(name), as_list=True, **kw))

    def _listed_stocks(self, days):
        if (self.output_dir / "instruments/all.txt").exists():
            return self._members("all", start_time=days[0], end_time=days[-1])
        return sorted(
            p.name.upper()
            for p in (self.output_dir / "features").iterdir()
            if from_qlib_symbol(p.name.upper()) not in INDEX_NAMES
        )

    def _verify_calendar(self, days, full):
        for future, expected in [(False, days), (True, full)]:
            pd.testing.assert_index_equal(pd.DatetimeIndex(D.calendar(future=future)), expected, check_names=False)

    def _verify_instruments(self, parameters, days):
        period = dict(start_time=days[0], end_time=days[-1])
        self._members("all", **period)
        for code in parameters["indices"]:
            for day in days[[0, len(days) // 2, -1]]:
                raw = self.reader.read_index_components([code], parameters["stocks"], day, day)
                path = self.output_dir / f"instruments/{INDEX_NAMES[code]}.txt"
                actual = self._members(INDEX_NAMES[code], start_time=day, end_time=day) if path.stat().st_size else []
                if actual != sorted(raw.symbol.map(to_qlib_symbol)):
                    raise ValueError(f"Pool mismatch {code} {day}")

    def _verify_quotes(self, parameters, days):
        period = dict(start_time=days[0], end_time=days[-1])
        for folder in (self.output_dir / "features").iterdir():
            stale = self._stale_bins(folder)
            if stale:
                raise ValueError(f"{folder.name} has unexpected fields: {[p.name for p in stale]}")
        stocks = self._listed_stocks(days)
        codes = [from_qlib_symbol(s) for s in stocks[:: max(1, len(stocks) // 10)]]
        if (self.output_dir / "features" / to_qlib_symbol(parameters["indices"][0]).lower()).exists():
            codes.extend(parameters["indices"])
        fields = ["$" + f for f in QUOTE_BINS]
        expr = ["Ref($close,1)", "Mean($close,5)", "$close/Ref($close,1)-1"]
        for code in codes:
            if code in INDEX_NAMES:
                adjust_type, raw = None, self.reader.read_index_bars([code], **period)
            else:
                adjust_type = parameters["adjust_type"]
                raw = self.reader.read_bars([code], adjust_type, **period)
            want = convert_quotes(raw, adjust_type).set_index("datetime").reindex(days).astype("float32")
            got = D.features([to_qlib_symbol(code)], fields + expr, **period).droplevel("instrument").reindex(days)
            np.testing.assert_allclose(got[fields], want[list(QUOTE_BINS)], rtol=0, atol=0, err_msg=code)
            # Qlib evaluates expressions within the stored series before alignment.
            close = want.close.loc[raw.datetime.min() : raw.datetime.max()]
            for key, expected in zip(
                expr, [close.shift(), close.rolling(5, min_periods=1).mean(), close / close.shift() - 1], strict=True
            ):
                np.testing.assert_allclose(got[key], expected.reindex(days), rtol=1e-5, atol=1e-6, err_msg=code + key)
        logging.info("Verified %d quote series", len(codes))

    def _verify_weights(self, parameters, days):
        for code in parameters["indices"]:
            field = f"{INDEX_NAMES[code]}{WEIGHT_SUFFIX}"
            for day in days[[0, len(days) // 2, -1]]:
                universe = self._members("all", start_time=day, end_time=day)
                raw = self.reader.read_index_components([code], start_time=day, end_time=day)
                # 期望值独立重算，不复用 convert_index_weights，避免用写入侧逻辑验证自己。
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

    def write_risk_model(self, plan):
        """Build one risk universe under riskmodel/<market>."""
        if plan.stocks or plan.indices not in (("000985.XSHG",), ("000905.XSHG",)):
            raise ValueError("Select CSI 500 or CSI All Share without a stock filter")
        counts = self._commit(plan, "risk_model", self._write_risk_model)
        logging.info("Built risk data: %s", counts)
        return counts

    def _write_risk_model(self, plan):
        reader = self.reader
        days = plan.days
        calendar = pd.DatetimeIndex(reader.read_calendar().datetime).sort_values()
        members = reader.read_index_components(
            plan.indices[0], start_time=days[0], end_time=days[-1], columns=["datetime", "symbol"]
        )
        if members.empty:
            raise ValueError("No index members in requested period")
        if not days.equals(pd.DatetimeIndex(members.datetime.unique()).sort_values()):
            raise ValueError("Incomplete membership calendar")
        history = calendar[max(0, calendar.get_loc(days[0]) - 249):calendar.get_loc(days[-1]) + 1]
        ret = reader.read_specific_returns(start_time=history[0], end_time=days[-1])
        vol = specific_risk(ret.pivot(index="datetime", columns="symbol", values="specific_return"), history)
        counts = dict(days=len(days), stocks=0, style_fills=0, risk_fills=0)
        for _, group in members.groupby(members.datetime.dt.year):
            dates = dict(start_time=group.datetime.min(), end_time=group.datetime.max())
            keys = ["datetime", "symbol"]
            index = pd.MultiIndex.from_frame(group[keys]).sort_values()
            industry = reader.read_industries(**dates).set_index(keys).industry_code.reindex(index)
            exposures = {}
            covariance = reader.read_style_factor_cov(**dates).set_index(["datetime", "entity_id"])
            for name in covariance.columns:
                if name.isdigit() or name in {"year", "country"}:
                    continue
                data = reader.read_style_factor_exp(name, **dates)
                exposures[name] = data.set_index(keys).factor_value.reindex(index)
            styles = pd.DataFrame(exposures)
            for day, rows in styles.groupby(level=0):
                rows = rows.droplevel(0)
                risk = vol.loc[day].reindex(rows.index)
                counts["stocks"] += len(rows)
                counts["style_fills"] += int(rows.isna().sum().sum())
                counts["risk_fills"] += int(risk.isna().sum())
                try:
                    values = risk_snapshot(rows, industry.loc[day], covariance.loc[day], risk)
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"{day.date()}: {exc}") from exc
                folder = self.output_dir / "riskmodel" / INDEX_NAMES[plan.indices[0]] / day.strftime("%Y%m%d")
                folder.mkdir(parents=True, exist_ok=True)
                for name, value in zip(("factor_exp", "factor_cov", "specific_risk"), values):
                    value.to_pickle(folder / f"{name}.pkl")
        return counts


    def _verify_risk_model(self, days, code):
        members = self._components(code, days)
        groups = members.groupby("datetime")
        for day in days:
            folder = self.output_dir / "riskmodel" / INDEX_NAMES[code] / day.strftime("%Y%m%d")
            exp = pd.read_pickle(folder / "factor_exp.pkl")
            cov = pd.read_pickle(folder / "factor_cov.pkl")
            risk = pd.read_pickle(folder / "specific_risk.pkl")
            expected = groups.get_group(day).symbol.sort_values().map(to_qlib_symbol)
            if not (
                exp.index.tolist() == expected.tolist()
                and isinstance(risk, pd.Series) and risk.index.equals(exp.index)
                and cov.index.equals(exp.columns) and cov.columns.equals(exp.columns)
                and np.isfinite(exp.values).all() and np.isfinite(risk).all() and (risk > 0).all()
                and np.isfinite(cov.values).all() and np.allclose(cov, cov.T)
                and np.linalg.eigvalsh(cov.values).min() >= -1e-10
            ):
                raise ValueError(f"Invalid risk data on {day.date()}")

    def verify(self):
        """Read the build back through Qlib and compare it with the raw data."""
        manifest = self._manifest()
        if "risk_model" in manifest.built:
            codes = {name: code for code, name in INDEX_NAMES.items()}
            for market, period in manifest.risk_calendar.items():
                days = convert_calendar(self.reader.read_calendar(
                    start_time=period["start"], end_time=period["end"]
                ))
                self._verify_risk_model(days, codes[market])
                logging.info("Verified %s risk data for %d days", market, len(days))
            if manifest.built == ("risk_model",):
                return
        qlib.init(provider_uri=str(self.output_dir.resolve()), region=REG_CN, kernels=1, clear_mem_cache=True)
        adjust_type = manifest.parameters.get("adjust_type") or "pre"
        days, full = self._dates(manifest.calendar["start"], manifest.calendar["future"], adjust_type)
        self._verify_calendar(days, full)
        if "instruments" in manifest.built:
            self._verify_instruments(manifest.parameters, days)
        if "quotes" in manifest.built:
            self._verify_quotes(manifest.parameters, days)
        if "weights" in manifest.built:
            self._verify_weights(manifest.parameters, days)
        logging.info("Verified %s", ", ".join(manifest.built))


def specific_risk(returns, days):
    """Daily percentage points, assuming JQ covariance is in percent squared."""
    return returns.reindex(days).rolling(250, min_periods=60).std() * 100


def risk_snapshot(styles, industries, cov, risk):
    """Align by labels before Qlib strips all labels from the matrices."""
    codes = sorted(k for k in cov.index if k.isdigit())
    factors = codes + sorted(styles.columns)
    if not codes or set(cov.index) - {"country"} != set(factors):
        raise ValueError("Unexpected risk factors")
    cov = cov.loc[factors, factors].astype(float)
    if not np.isfinite(cov.values).all() or not np.allclose(cov, cov.T, atol=1e-10, rtol=0):
        raise ValueError("Invalid covariance")
    cov = (cov + cov.T) / 2
    if np.linalg.eigvalsh(cov.values).min() < -1e-10:
        raise ValueError("Indefinite covariance")
    industries = industries.reindex(styles.index)
    if not industries.isin(codes).all():
        raise ValueError("Missing or unknown industry")
    dummy = pd.get_dummies(industries, dtype=float).reindex(columns=codes, fill_value=0)
    exp = pd.concat([dummy, styles.fillna(styles.median())], axis=1)[factors]
    risk = risk.reindex(exp.index)
    risk = risk.fillna(risk.median()).rename("specific_risk")
    if not np.isfinite(exp.values).all() or not np.isfinite(risk).all() or (risk <= 0).any():
        raise ValueError("Invalid exposure or specific risk")
    exp.index = pd.Index(exp.index.map(to_qlib_symbol), name="instrument")
    risk.index = exp.index
    return exp, cov, risk
