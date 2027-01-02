"""提供量化模型训练使用的损失函数."""

import torch
from torch import nn


class SoftRankICLoss(nn.Module):
    """使用 Sigmoid 软秩计算单日截面的 Rank IC 损失."""

    def __init__(self, temperature: float = 0.1) -> None:
        """设置 Sigmoid RankIC 软排名的温度.

        Parameters
        ----------
        temperature : float
            软排名的有限正温度，越小越接近离散排名。

        Returns
        -------
        None
            在实例中保存温度。
        """
        super().__init__()
        if not 0 < temperature < float("inf"):
            raise ValueError("Rank IC temperature must be finite and positive")
        self.temperature = temperature

    @staticmethod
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
        ranks = self.sigmoid_rank(z, self.temperature)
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
