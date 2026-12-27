from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from .schema import ADJUST_TYPES


class RawReader:
    """Read Hive-partitioned Parquet without changing source values."""

    def __init__(self, root: str | Path = "data/raw"):
        self.root = Path(root)

    def _read(self, name, start, end, columns, **filters):
        data = ds.dataset(self.root / name, format="parquet", partitioning="hive")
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

    def read_index_components(self, index_symbols=None, symbols=None, start_time=None, end_time=None, columns=None):
        return self._read("index_components", start_time, end_time, columns, index_symbol=index_symbols, symbol=symbols)

    def read_industries(self, category="sw_l1", symbols=None, start_time=None, end_time=None, columns=None):
        return self._read("industries", start_time, end_time, columns, category=category, symbol=symbols)

    def read_factors(self, factor_names=None, symbols=None, start_time=None, end_time=None, columns=None):
        return self._read("factors", start_time, end_time, columns, factor_name=factor_names, symbol=symbols)

    def read_style_factors(self, factor_names=None, symbols=None, start_time=None, end_time=None, columns=None):
        return self._read("style_factors", start_time, end_time, columns, factor_name=factor_names, symbol=symbols)
