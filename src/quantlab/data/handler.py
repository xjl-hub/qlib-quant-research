"""Assemble Qlib loaders, inference and learning views."""

import pandas as pd
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import NestedDataLoader, QlibDataLoader
from qlib.data.dataset.processor import DropnaLabel

from .loader import ExposureDataLoader, FactorDataLoader
from .processor import DropAuxiliary, Neutralize


class FactorDataHandler(DataHandlerLP):
    """Compose Alpha, optional exposures and labels in independent learning and inference branches."""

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
        shared_processors=None,
        infer_processors=None,
        learn_processors=None,
        process_type=DataHandlerLP.PTYPE_I,
        drop_raw=False,
        **kwargs,
    ):
        if start_time is not None and end_time is not None and pd.Timestamp(start_time) > pd.Timestamp(end_time):
            raise ValueError("Invalid date range")
        exposure = ExposureDataLoader(raw_dir, industry, style_factors) if industry or style_factors else None
        loader = self._build_data_loader(FactorDataLoader(raw_dir, factors, expressions, factor_lag), exposure, labels)
        if process_type != DataHandlerLP.PTYPE_I:
            raise ValueError("FactorDataHandler requires PTYPE_I; use shared_processors for common transforms")
        shared = list(shared_processors or [])
        if learn_processors is None and labels:
            learn_processors = [DropnaLabel()]
        infer = self._build_processors(shared, infer_processors, exposure, labels)
        learn = self._build_processors(shared, learn_processors, exposure, labels)
        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=loader,
            process_type=process_type,
            shared_processors=shared,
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

    @classmethod
    def _build_processors(cls, shared, processors, exposure, labels):
        """Validate a branch's processors and append auxiliary cleanup when needed."""
        processors = list(processors or [])
        pipeline = [*shared, *processors]
        cls._validate_config(pipeline, exposure, labels)
        dropped = {group for p in pipeline if isinstance(p, DropAuxiliary) for group in p.groups}
        if exposure and not set(DropAuxiliary().groups).issubset(dropped):
            processors.append(DropAuxiliary())
        return processors

    @staticmethod
    def _validate_config(pipeline, exposure, labels):
        if not labels:
            for processor in pipeline:
                if isinstance(processor, DropnaLabel) or getattr(processor, "fields_group", None) == "label":
                    raise ValueError("Label processor requires labels")

        available_industry = set(exposure.industry) if exposure else set()
        available_styles = set(exposure.style_factors) if exposure else set()
        for processor in pipeline:
            if isinstance(processor, DropAuxiliary):
                if "industry" in processor.groups:
                    available_industry.clear()
                if "style" in processor.groups:
                    available_styles.clear()
                continue

            if not isinstance(processor, Neutralize):
                continue

            industry_ok = not processor.industry or processor.industry in available_industry
            style_ok = available_styles.issuperset(processor.style_factors)
            if not (industry_ok and style_ok):
                raise ValueError("Neutralize requires matching industry and style columns before DropAuxiliary")
