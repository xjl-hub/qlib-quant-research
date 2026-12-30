"""按交易日将行业分类和可选风格分组转换为 HIST 预定义概念矩阵。"""

import numpy as np
import pandas as pd

from quantlab.utils import from_qlib_symbol, to_qlib_symbol

from .reader import RawReader


class PredefinedConceptMap:
    """按样本日期和股票顺序对齐行业与可选的风格分位数组。"""

    def __init__(self, raw_dir="data/raw", category="sw_l1", style_factors=None):
        self.reader = RawReader(raw_dir)
        self.category = category
        path = self.reader.root / "industries" / f"category={category}"
        if not path.is_dir():
            raise ValueError(f"未找到行业分类目录: {path}")
        self.style_factors = ()
        if style_factors is not None:
            root = self.reader.root / "style_factor_exp"
            available = sorted(p.name.split("=", 1)[1] for p in root.glob("factor_name=*") if p.is_dir())
            if style_factors == "all":
                style_factors = available
            elif isinstance(style_factors, str):
                style_factors = [style_factors]
            if not style_factors or len(set(style_factors)) != len(style_factors) or set(style_factors) - set(available):
                raise ValueError(f"Invalid style_factors: {style_factors}")
            self.style_factors = tuple(style_factors)

    def _style_bins(self, index):
        """仅在当日样本池内排名，0/1/2 为低、中、高，3 表示缺失。"""
        dates = index.get_level_values("datetime")
        instruments = index.get_level_values("instrument")
        mapping = {s: from_qlib_symbol(s) for s in instruments.unique()}
        target = pd.MultiIndex.from_arrays([dates, instruments.map(mapping)], names=["datetime", "symbol"])
        bins = np.empty((len(index), len(self.style_factors)), dtype=np.uint8)
        for j, name in enumerate(self.style_factors):
            frame = self.reader.read_style_factor_exp(
                factor_names=[name], symbols=list(mapping.values()), start_time=dates.min(), end_time=dates.max(),
                columns=["datetime", "symbol", "factor_value"],
            )
            values = frame.set_index(["datetime", "symbol"], verify_integrity=True)["factor_value"].reindex(target)
            values = values.where(np.isfinite(values))
            daily = values.groupby(level="datetime", sort=False)
            if daily.count().eq(0).any():
                raise ValueError(f"Missing full daily style exposure: {name}")
            ranks = daily.rank(method="average", pct=True)
            bins[:, j] = np.select([ranks <= .3, ranks <= .7, ranks.notna()], [0, 1, 2], default=3)
        return bins

    def _read(self, index):
        """读取 index 覆盖日期和股票的行业代码，返回与 index 对齐的 Series。"""
        if index.empty:
            return pd.Series(dtype="string", index=index)
        dates = index.get_level_values("datetime")
        symbols = [from_qlib_symbol(s) for s in index.get_level_values("instrument").unique()]
        frame = self.reader.read_industries(
            category=self.category,
            symbols=symbols,
            start_time=dates.min(),
            end_time=dates.max(),
            columns=["datetime", "symbol", "industry_code"],
        )
        if frame.empty:
            return pd.Series(pd.NA, index=index, dtype="string")

        # 原始代码转为 Qlib 代码，再按 (日期, 股票) 对齐到样本索引。
        frame["instrument"] = frame["symbol"].map({s: to_qlib_symbol(s) for s in frame["symbol"].unique()})
        if frame.duplicated(["datetime", "instrument"]).any():
            raise ValueError("行业分类存在重复的 (datetime, instrument) 记录")
        series = frame.set_index(["datetime", "instrument"])["industry_code"]
        return series.astype("string").reindex(index)

    def matrices(self, index, group_indices):
        """行业列在前，每个可选风格追加低、中、高三列，缺失仅置零对应列组。"""
        if index.empty:
            return []
        bins = self._style_bins(index) if getattr(self, "style_factors", ()) else None
        codes = self._read(index)
        names = sorted({str(v) for v in codes.dropna().unique()})
        lookup = {name: j for j, name in enumerate(names)}
        matrices = []
        for rows in group_indices:
            values = codes.iloc[rows].fillna("").astype(str).to_numpy()
            matrix = np.zeros((len(rows), len(names)), dtype=np.float32)
            # 每只股票只属于一个申万一级行业，因此每行最多放一个 1。
            for i, value in enumerate(values):
                if value in lookup:
                    matrix[i, lookup[value]] = 1.0
            if bins is not None:
                style = (bins[rows, :, None] == np.arange(3)).reshape(len(rows), -1)
                matrix = np.concatenate([matrix, style], axis=1)
            matrices.append(matrix)
        return matrices


# 兼容旧版导入及 Qlib 已保存模型的反序列化。
IndustryConceptMap = PredefinedConceptMap
