"""Assemble Qlib loaders, inference and learning views."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import DataLoader, NestedDataLoader, QlibDataLoader
from qlib.data.dataset.processor import DropnaLabel, Processor

from .loader import ExposureDataLoader, FactorDataLoader
from .processor import DropAuxiliary, Neutralize


class FactorDataHandler(DataHandlerLP):
    """Compose Alpha, optional exposures and labels in independent learning and inference branches."""

    def __init__(
        self,
        instruments: str | list[str] | dict = "all",
        start_time: str | pd.Timestamp | None = None,
        end_time: str | pd.Timestamp | None = None,
        raw_dir: str | Path = "data/raw",
        factors: str | Sequence[str] | None = None,
        expressions: dict[str, str] | None = None,
        labels: dict[str, str] | None = None,
        industry_factors: str | Sequence[str] | None = None,
        style_factors: str | Sequence[str] | None = None,
        factor_lag: int = 0,
        shared_processors: Sequence[Processor] | None = None,
        infer_processors: Sequence[Processor] | None = None,
        learn_processors: Sequence[Processor] | None = None,
        process_type: str = DataHandlerLP.PTYPE_I,
        drop_raw: bool = False,
        **kwargs: object,
    ) -> None:
        """组装共享、推理和训练数据处理流程.

        Parameters
        ----------
        instruments : str | list[str] | dict
            股票池名称、代码列表或配置。
        start_time : str | pd.Timestamp | None
            起始日。
        end_time : str | pd.Timestamp | None
            结束日。
        raw_dir : str | Path
            原始数据目录。
        factors : str | Sequence[str] | None
            原始因子名。
        expressions : dict[str, str] | None
            特征名到表达式的映射。
        labels : dict[str, str] | None
            标签名到表达式的映射。
        industry_factors : str | Sequence[str] | None
            行业分类名或申万一级行业代码序列。
        style_factors : str | Sequence[str] | None
            风格因子名称。
        factor_lag : int
            因子滞后交易日数。
        shared_processors : Sequence[Processor] | None
            共享处理器。
        infer_processors : Sequence[Processor] | None
            推理处理器。
        learn_processors : Sequence[Processor] | None
            训练处理器，有标签时默认剔除缺失标签。
        process_type : str
            仅支持独立分支。
        drop_raw : bool
            是否释放原始面板。
        **kwargs : object
            传递给 Qlib 的参数。

        Returns
        -------
        None
            初始化数据处理器。
        """
        if "industry" in kwargs:
            raise TypeError("Unexpected keyword argument 'industry'. Use 'industry_factors'.")
        if start_time is not None and end_time is not None and pd.Timestamp(start_time) > pd.Timestamp(end_time):
            raise ValueError("Invalid date range")
        exposure = (
            ExposureDataLoader(raw_dir, industry_factors, style_factors) if industry_factors or style_factors else None
        )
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
    def _build_data_loader(
        features: FactorDataLoader, exposure: ExposureDataLoader | None, labels: dict[str, str] | None
    ) -> DataLoader:
        """按日期和股票将辅助列左连接至特征面板.

        Parameters
        ----------
        features : FactorDataLoader
            特征加载器。
        exposure : ExposureDataLoader | None
            可选的行业与风格暴露加载器。
        labels : dict[str, str] | None
            标签名到表达式的映射。

        Returns
        -------
        DataLoader
            保持特征索引的加载器。
        """
        loaders = [features]
        if exposure:
            loaders.append(exposure)
        if labels:
            loaders.append(QlibDataLoader({"label": (list(labels.values()), list(labels))}))
        return NestedDataLoader(loaders, join="left") if len(loaders) > 1 else features

    @classmethod
    def _build_processors(
        cls,
        shared: Sequence[Processor],
        processors: Sequence[Processor] | None,
        exposure: ExposureDataLoader | None,
        labels: dict[str, str] | None,
    ) -> list[Processor]:
        """校验分支并按需追加辅助列清理步骤.

        Parameters
        ----------
        shared : Sequence[Processor]
            共享处理器。
        processors : Sequence[Processor] | None
            分支处理器。
        exposure : ExposureDataLoader | None
            可选的行业与风格暴露加载器。
        labels : dict[str, str] | None
            标签名到表达式的映射。

        Returns
        -------
        list[Processor]
            按执行顺序排列的分支处理器。
        """
        processors = list(processors or [])
        pipeline = [*shared, *processors]
        cls._validate_config(pipeline, exposure, labels)
        dropped = {group for p in pipeline if isinstance(p, DropAuxiliary) for group in p.groups}
        if exposure and not set(DropAuxiliary().groups).issubset(dropped):
            processors.append(DropAuxiliary())
        return processors

    @staticmethod
    def _validate_config(
        pipeline: Sequence[Processor], exposure: ExposureDataLoader | None, labels: dict[str, str] | None
    ) -> None:
        """按执行顺序检查标签和暴露列，禁止用行业子集代替完整分类.

        Parameters
        ----------
        pipeline : Sequence[Processor]
            共享和分支处理器。
        exposure : ExposureDataLoader | None
            可选的行业与风格暴露加载器。
        labels : dict[str, str] | None
            标签名到表达式的映射。

        Returns
        -------
        None
            缺少所需列时抛出 ValueError。
        """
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

            requested = processor.industry_factors
            industry_ok = True
            if isinstance(requested, str):
                industry_ok = requested in available_industry and exposure.industry_factors is None
            elif requested:
                industry_ok = "sw_l1" in available_industry and (
                    exposure.industry_factors is None or set(requested).issubset(exposure.industry_factors)
                )
            style_ok = available_styles.issuperset(processor.style_factors)
            if not (industry_ok and style_ok):
                raise ValueError("Neutralize requires matching industry and style columns before DropAuxiliary")
