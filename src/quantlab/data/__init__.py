"""量化研究数据读取、加载和预处理接口."""

from quantlab.utils import purge_segments, return_label

from .builder import QlibDataBuilder
from .concepts import IndustryConceptMap, PredefinedConceptMap
from .handler import FactorDataHandler
from .loader import ExposureDataLoader, FactorDataLoader, IndexWeightDataLoader
from .reader import RawReader

__all__ = [
    "RawReader",
    "QlibDataBuilder",
    "FactorDataLoader",
    "ExposureDataLoader",
    "IndexWeightDataLoader",
    "FactorDataHandler",
    "PredefinedConceptMap",
    "IndustryConceptMap",
    "return_label",
    "purge_segments",
]
