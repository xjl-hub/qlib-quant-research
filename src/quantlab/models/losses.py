"""Custom loss functions used by quantlab models."""

import numpy as np
import pandas as pd
import torch
from torch import nn


def sigmoid_rank(x: torch.Tensor, temperature: float) -> torch.Tensor:
    """用两两分数差估计降序名次，并列时双方各计半分.

    Parameters
    ----------
    x : torch.Tensor
        长度为 N 的一维截面分数。
    temperature : float
        软排名的有限正温度，越小越接近离散排名。

    Returns
    -------
    ranks : torch.Tensor
        长度为 N 的可微降序名次，分数越高名次越小。
    """
    return 0.5 + torch.sigmoid((x[None, :] - x[:, None]) / temperature).sum(1)


def neural_rank(x: torch.Tensor, temperature: float) -> torch.Tensor:
    """用 NeuralSort 软置换矩阵计算每只股票的期望名次.

    Parameters
    ----------
    x : torch.Tensor
        长度为 N 的一维截面分数。
    temperature : float
        软排名的有限正温度，越小越接近离散排名。

    Returns
    -------
    ranks : torch.Tensor
        长度为 N 的可微降序名次，分数越高名次越小。
    """
    positions = torch.arange(1, x.numel() + 1, dtype=x.dtype, device=x.device)
    distance = (x[:, None] - x[None, :]).abs().sum(1)
    scale = x.numel() + 1 - 2 * positions
    permutation = ((scale[:, None] * x - distance) / temperature).softmax(dim=1)
    # 逐行 softmax 不保证列和为 1，这里对期望名次做列归一化。
    return (positions @ permutation) / permutation.sum(0).clamp_min(torch.finfo(x.dtype).tiny)


class SoftRankICLoss(nn.Module):
    """损失 = 1 - 标准化分数软秩之间的 Pearson 相关系数."""

    def __init__(self, method: str = "sigmoid", temperature: float = 0.1) -> None:
        """设置截面软排名算法和温度.

        Parameters
        ----------
        method : {"sigmoid", "neural_sort"}
            软排名算法，默认使用两两比较的 sigmoid。
        temperature : float
            软排名的有限正温度，越小越接近离散排名。

        Returns
        -------
        None
            在实例中保存排名函数与温度。
        """
        super().__init__()
        if method not in ("sigmoid", "neural_sort") or not 0 < temperature < float("inf"):
            raise ValueError("Expected sigmoid or neural_sort and a finite positive temperature")
        self.rank = sigmoid_rank if method == "sigmoid" else neural_rank
        self.temperature = temperature

    def _unit_rank(self, x: torch.Tensor) -> torch.Tensor:
        """将截面分数标准化后计算软秩，再去均值并归一化.

        Parameters
        ----------
        x : torch.Tensor
            长度为 N 的一维截面分数。

        Returns
        -------
        rank : torch.Tensor
            与输入等长的单位向量，所有软秩相同时返回零向量。
        """
        z = (x - x.mean()) / x.std(unbiased=False).clamp_min(1e-8)
        ranks = self.rank(z, self.temperature)
        return nn.functional.normalize(ranks - ranks.mean(), dim=0, eps=1e-8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算单日软秩相关损失，要求至少两个不同的有限标签.

        Parameters
        ----------
        pred : torch.Tensor
            单日股票预测分数，每只股票一个值。
        target : torch.Tensor
            与预测顺序一致的收益标签，排序时忽略非有限值。

        Returns
        -------
        loss : torch.Tensor
            标量损失，等于 1 减预测与标签的软秩相关系数。
        """
        pred, target = pred.reshape(-1), target.detach().reshape(-1)
        if pred.shape != target.shape:
            raise ValueError("Prediction and target lengths differ")
        valid = torch.isfinite(target)
        pred, target = pred[valid], target[valid].to(pred)
        if pred.numel() < 2 or target.max() == target.min():
            raise ValueError("Rank IC needs at least two distinct finite labels")
        return 1 - self._unit_rank(pred) @ self._unit_rank(target)
