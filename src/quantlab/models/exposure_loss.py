"""Benchmark-relative penalties on a differentiable daily portfolio."""

import numpy as np
import pandas as pd
import torch

from quantlab.data import ExposureDataLoader
from quantlab.utils import to_qlib_symbol


def load_exposure_data(raw_dir, start_time, end_time, *, instruments="csi500"):
    """One shared panel for all windows. Use the same cleaned weights as the Qlib builder."""
    if instruments not in ("csi500", "csi_all"):
        raise ValueError(instruments)
    loader = ExposureDataLoader(raw_dir, industry="sw_l1", style_factors="all")
    panel = loader.load(instruments, start_time, end_time)
    industry = panel["industry"]["sw_l1"]
    if industry.isna().any():
        raise ValueError("Missing industry classification")
    # 每个风格因子只用当天所选股票池截面的中位数填补，避免跨日引入未来信息。
    styles = panel["style"].copy()
    for name in styles:
        col = styles[name]
        if col.isna().any():
            styles[name] = col.fillna(col.groupby(level="datetime").transform("median"))
    bench = loader.reader.read_index_components(
        "000905.XSHG", start_time=start_time, end_time=end_time,
        columns=["datetime", "symbol", "weight"],
    )
    bench["instrument"] = bench.symbol.map({s: to_qlib_symbol(s) for s in bench.symbol.unique()})
    # Reader 返回百分数权重，转为小数后按交易日核对基准成分和权重合计。
    weights = bench.set_index(["datetime", "instrument"], verify_integrity=True).weight / 100
    totals = weights.groupby(level="datetime").sum()
    if (not weights.index.isin(styles.index).all() or not (weights > 0).all()
            or not np.allclose(totals.reindex(styles.index.unique("datetime")), 1, atol=0.005)):
        raise ValueError("Incomplete CSI 500 benchmark")
    styles.insert(0, "industry", pd.factorize(industry)[0].astype(np.int32))
    # 先校验再补零，避免把缺失的基准股票误当成指数外股票。
    styles.insert(0, "weight", weights.reindex(styles.index, fill_value=0).astype(np.float32))
    return styles


def align_exposures(data, index):
    """Return daily risk arrays in the same date order as daily_indices."""
    if not index.is_unique or not data.index.is_unique:
        raise ValueError("Duplicate sample or exposure keys")
    # 每日前排按采样器顺序放置预测样本，末尾补回被 DropnaLabel 过滤的股票。
    # 这些股票不参与模拟持仓，但仍参与完整基准暴露的计算。
    dates = data.index.get_level_values("datetime")
    extra = data.index[dates.isin(index.unique("datetime")) & ~data.index.isin(index)]
    aligned = data.reindex(index.append(extra))
    values = aligned[["weight", "industry", *data.columns.drop(["weight", "industry"])]].to_numpy(
        dtype=np.float32
    )
    if not np.isfinite(values).all() or (values[:, 0] < 0).any():
        raise ValueError("Missing or invalid aligned exposures")
    if (aligned.groupby(level="datetime").weight.sum() <= 0).any():
        raise ValueError("Missing benchmark weights")
    groups = aligned.groupby(level="datetime", sort=True).indices
    return [values[rows] for rows in groups.values()]


def exposure_loss(pred, benchmark_weight, industry, style, temperature=1.0):
    """Risk rows start with predicted stocks, followed by any excluded stocks."""
    pred = pred.reshape(-1)
    # 只标准化预测分数，避免分数整体放大改变模拟持仓集中度。
    z = (pred - pred.mean()) / pred.std(unbiased=False).clamp_min(1e-8)
    # 组合温度控制权重集中度。所选股票池参与 Softmax，指数外股票的基准权重为零。
    weights = torch.softmax(z / temperature, dim=0)
    # 先做 Softmax 再补零，避免未预测的股票分走组合权重。
    weights = torch.cat([weights, torch.zeros_like(benchmark_weight[pred.numel():])])
    active = weights - benchmark_weight / benchmark_weight.sum()
    # 将当天出现的行业压缩成连续编号，按行业汇总主动权重，等价于行业哑变量矩阵转置乘主动权重。
    unique_industries, stock_industry_indices = torch.unique(industry, return_inverse=True)
    industry_matrix = torch.nn.functional.one_hot(
        stock_industry_indices,
        num_classes=unique_industries.numel(),
    ).to(dtype=active.dtype)
    industry_exp = industry_matrix.T @ active
    # 风格矩阵形状为 [股票数, 风格数]，保留聚宽原始尺度。
    style_exp = style.T @ active
    # 两类偏离分别取均方值，正负偏离对称惩罚，系数在训练时施加。
    return industry_exp.square().mean(), style_exp.square().mean()
