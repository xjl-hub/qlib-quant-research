"""Assemble Qlib loaders, inference and learning views."""

import pandas as pd
from qlib.data import D
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import NestedDataLoader, QlibDataLoader
from qlib.data.dataset.processor import DropnaLabel

from .loader import ExposureDataLoader, FactorDataLoader
from .processor import DropAuxiliary, Neutralize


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


class FactorDataHandler(DataHandlerLP):
    """Compose Alpha, optional exposures and labels in append mode."""

    def __init__(
        self,
        instruments="all",
        start_time=None,
        end_time=None,
        raw_dir="data/raw",
        factors=None,
        expressions=None,
        labels=None,
        industry=None,
        style_factors=None,
        factor_lag=0,
        infer_processors=None,
        learn_processors=None,
        drop_raw=False,
        **kwargs,
    ):
        if start_time is not None and end_time is not None and pd.Timestamp(start_time) > pd.Timestamp(end_time):
            raise ValueError("Invalid date range")
        exposure = ExposureDataLoader(raw_dir, industry, style_factors) if industry or style_factors else None
        loader = self._build_data_loader(FactorDataLoader(raw_dir, factors, expressions, factor_lag), exposure, labels)
        infer, learn = self._build_processors(infer_processors, learn_processors, exposure, labels)
        self._validate_config(infer, learn, exposure, labels)
        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=loader,
            infer_processors=infer,
            learn_processors=learn,
            drop_raw=drop_raw,
            **kwargs,
        )

    @staticmethod
    def _build_data_loader(features, exposure, labels):
        loaders = [features]
        if exposure:
            loaders.append(exposure)
        if labels:
            loaders.append(QlibDataLoader({"label": (list(labels.values()), list(labels))}))
        return NestedDataLoader(loaders, join="left") if len(loaders) > 1 else features

    @staticmethod
    def _build_processors(infer, learn, exposure, labels):
        infer = list(infer or [])
        if exposure and not any(isinstance(p, DropAuxiliary) for p in infer):
            infer.append(DropAuxiliary())
        if learn is None:
            learn = [DropnaLabel()] if labels else []
        return infer, list(learn)

    @staticmethod
    def _validate_config(infer, learn, exposure, labels):
        industry = exposure.industry if exposure else None
        styles = set(exposure.style_factors if exposure else [])
        for p in infer + learn:
            if isinstance(p, DropAuxiliary):
                if "industry" in p.groups:
                    industry = None
                if "style" in p.groups:
                    styles.clear()
            if isinstance(p, Neutralize):
                if (p.industry and p.industry != industry) or not styles.issuperset(p.style_factors):
                    raise ValueError("Neutralize requires matching industry and style columns before DropAuxiliary")
            if not labels and (isinstance(p, DropnaLabel) or getattr(p, "fields_group", None) == "label"):
                raise ValueError("Label processor requires labels")
