import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from .schema import ADJUST_TYPES


INDEX_SIZES = {"000300.XSHG": 300, "000905.XSHG": 500, "000852.XSHG": 1000}


def clean_index_components(raw, code):
    """Repair mixed snapshots and small membership shortfalls before universe filtering."""
    size = INDEX_SIZES.get(code)
    if raw.empty or (size is None and code != "000985.XSHG"):
        return raw
    if (raw.update_date > raw.datetime).any() or raw.duplicated(["datetime", "symbol"]).any():
        raise ValueError(f"{code}: future snapshot or duplicate member")
    daily = raw.groupby("datetime")
    mixed = daily.update_date.nunique(dropna=False).gt(1)
    # CSI All Share has no fixed count. Only mixed dates need repair.
    short = daily.size().between(size - 2, size - 1) & ~mixed if size else pd.Series(False, index=mixed.index)
    repair = mixed | short
    if not repair.any():
        return raw
    affected = raw.datetime.isin(repair[repair].index)
    rows = raw.loc[affected]
    if rows.update_date.isna().any() or not rows.weight.gt(0).fillna(False).all():
        raise ValueError(f"{code}: invalid snapshot inputs")
    latest = rows.groupby("datetime").update_date.transform("max")
    kept = rows.loc[rows.update_date == latest].copy()
    groups = kept.groupby("datetime")
    error = (groups.weight.sum() - 100).abs()
    is_mixed = mixed.loc[error.index]
    invalid = error > 0.5
    if size:
        invalid |= is_mixed & ((groups.size() != size) | (error > 0.05))
    if invalid.any():
        raise ValueError(f"{code}: unsafe snapshot repair on {invalid[invalid].index[0]}")
    kept["weight"] = kept.weight * (100 / groups.weight.transform("sum"))
    logging.warning("%s: removed %d stale rows, rescaled %d short days and %d mixed days",
                    code, len(rows) - len(kept), short.sum(), mixed.sum())
    return pd.concat([raw.loc[~affected], kept]).sort_index()


class RawReader:
    """Read Hive-partitioned Parquet with optional index snapshot repairs."""

    def __init__(self, root: str | Path = "data/raw"):
        self.root = Path(root)
        self._schemas = {}

    def _dataset(self, name):
        path = self.root / name
        if name not in self._schemas:
            inferred = ds.dataset(path, format="parquet", partitioning="hive")
            fragments = [fragment.physical_schema for fragment in inferred.get_fragments()]
            if fragments:
                schema = pa.unify_schemas(fragments, promote_options="permissive")
                partitions = [inferred.schema.field(n) for n in inferred.schema.names if n not in schema.names]
                schema = pa.schema([*schema, *partitions])
            else:
                schema = inferred.schema
            self._schemas[name] = schema
        return ds.dataset(path, format="parquet", partitioning="hive", schema=self._schemas[name])

    def _read(self, name, start, end, columns, **filters):
        data = self._dataset(name)
        expr = ds.scalar(True)
        for field, values in filters.items():
            if values is not None:
                expr &= ds.field(field).isin([values] if isinstance(values, str) else values)
        for date, lower in [(start, True), (end, False)]:
            if date is None:
                continue
            date = pd.Timestamp(date)
            expr &= ds.field("datetime") >= date if lower else ds.field("datetime") <= date
            if "year" in data.schema.names:
                expr &= ds.field("year") >= date.year if lower else ds.field("year") <= date.year
        return data.to_table(columns=columns, filter=expr).to_pandas()

    def read_calendar(self, exchange="XSHG", start_time=None, end_time=None, columns=None):
        return self._read("calendars", start_time, end_time, columns, exchange=exchange)

    def read_bars(self, symbols=None, adjust_type="pre", start_time=None, end_time=None, columns=None):
        if adjust_type not in ADJUST_TYPES:
            raise ValueError(adjust_type)
        return self._read("bars", start_time, end_time, columns, symbol=symbols, adjust_type=adjust_type)

    def read_index_bars(self, index_symbols=None, start_time=None, end_time=None, columns=None):
        return self._read("index_bars", start_time, end_time, columns, index_symbol=index_symbols)

    def read_index_components(
        self, index_symbols=None, symbols=None, start_time=None, end_time=None, columns=None, *, clean=True
    ):
        """Repair complete daily cross-sections before filtering stocks. Use clean=False for source rows."""
        if not clean:
            return self._read(
                "index_components", start_time, end_time, columns, index_symbol=index_symbols, symbol=symbols
            )
        required = ["index_symbol", "datetime", "symbol", "weight", "update_date"]
        fields = None if columns is None else list(dict.fromkeys([*columns, *required]))
        frame = self._read("index_components", start_time, end_time, fields, index_symbol=index_symbols)
        if not frame.empty:
            parts = [
                clean_index_components(group, code)
                for code, group in frame.groupby("index_symbol", sort=False, observed=True, dropna=False)
            ]
            frame = pd.concat(parts).sort_index() if len(parts) > 1 else parts[0]
        if symbols is not None:
            frame = frame[frame.symbol.isin([symbols] if isinstance(symbols, str) else symbols)]
        if columns is not None:
            frame = frame.loc[:, list(columns)]
        return frame.reset_index(drop=True)

    def read_industries(self, category="sw_l1", symbols=None, start_time=None, end_time=None, columns=None):
        return self._read("industries", start_time, end_time, columns, category=category, symbol=symbols)

    def read_factors(self, factor_names=None, symbols=None, start_time=None, end_time=None, columns=None):
        return self._read("factors", start_time, end_time, columns, factor_name=factor_names, symbol=symbols)

    def read_specific_returns(self, symbols=None, start_time=None, end_time=None, columns=None):
        return self._read("specific_returns", start_time, end_time, columns, symbol=symbols)

    def read_style_factor_exp(self, factor_names=None, symbols=None, start_time=None, end_time=None, columns=None):
        return self._read(
            "style_factor_exp", start_time, end_time, columns, factor_name=factor_names, symbol=symbols
        )

    def read_style_factor_cov(self, entity_ids=None, start_time=None, end_time=None, columns=None):
        return self._read("style_factor_cov", start_time, end_time, columns, entity_id=entity_ids)

    def read_style_factor_returns(self, start_time=None, end_time=None, columns=None):
        return self._read("style_factor_returns", start_time, end_time, columns)
