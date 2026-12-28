from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from .schema import ADJUST_TYPES


class RawReader:
    """Read Hive-partitioned Parquet without changing source values."""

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

    def read_index_components(self, index_symbols=None, symbols=None, start_time=None, end_time=None, columns=None):
        return self._read("index_components", start_time, end_time, columns, index_symbol=index_symbols, symbol=symbols)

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
