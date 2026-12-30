"""按交易日读取行业分类，并生成 HIST 需要的股票-概念二值矩阵。"""

import numpy as np
import pandas as pd

from quantlab.utils import from_qlib_symbol, to_qlib_symbol

from .reader import RawReader


class IndustryConceptMap:
    """使用申万行业作为 HIST 的预定义概念，所有映射均按样本日期对齐。"""

    def __init__(self, raw_dir="data/raw", category="sw_l1"):
        self.reader = RawReader(raw_dir)
        self.category = category
        path = self.reader.root / "industries" / f"category={category}"
        if not path.is_dir():
            raise ValueError(f"未找到行业分类目录: {path}")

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
        """为每日股票列表返回 [股票数, 行业数] 的二值矩阵，缺失行业整行置零。"""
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
            matrices.append(matrix)
        return matrices
