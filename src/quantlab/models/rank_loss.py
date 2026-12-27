"""可微的 Spearman 排序（Rank IC）损失定义。对传入的整批样本计算秩相关，并返回一个标量。"""

import torch
from torch import nn


def sigmoid_rank(x, temperature):
    """按分数降序的软秩，并列时各得一半。"""
    return 0.5 + torch.sigmoid((x[None, :] - x[:, None]) / temperature).sum(1)


def neural_rank(x, temperature):
    """NeuralSort 软置换：行是名次，列是股票，返回每只股票一个秩。"""
    positions = torch.arange(1, x.numel() + 1, dtype=x.dtype, device=x.device)
    distance = (x[:, None] - x[None, :]).abs().sum(1)
    scale = x.numel() + 1 - 2 * positions
    permutation = ((scale[:, None] * x - distance) / temperature).softmax(dim=1)
    # 逐行 softmax 不保证列和为 1，这里对期望名次做列归一化。
    return (positions @ permutation) / permutation.sum(0).clamp_min(torch.finfo(x.dtype).tiny)


class SoftRankICLoss(nn.Module):
    """损失 = 1 - 标准化分数软秩之间的 Pearson 相关系数。"""

    def __init__(self, method="sigmoid", temperature=0.1):
        super().__init__()
        if method not in ("sigmoid", "neural_sort") or not 0 < temperature < float("inf"):
            raise ValueError("Expected sigmoid or neural_sort and a finite positive temperature")
        self.rank = sigmoid_rank if method == "sigmoid" else neural_rank
        self.temperature = temperature

    def _unit_rank(self, x):
        z = (x - x.mean()) / x.std(unbiased=False).clamp_min(1e-8)
        ranks = self.rank(z, self.temperature)
        return nn.functional.normalize(ranks - ranks.mean(), dim=0, eps=1e-8)

    def forward(self, pred, target):
        pred, target = pred.reshape(-1), target.detach().reshape(-1)
        if pred.shape != target.shape:
            raise ValueError("Prediction and target lengths differ")
        valid = torch.isfinite(target)
        pred, target = pred[valid], target[valid].to(pred)
        if pred.numel() < 2 or target.max() == target.min():
            raise ValueError("Rank IC needs at least two distinct finite labels")
        return 1 - self._unit_rank(pred) @ self._unit_rank(target)
