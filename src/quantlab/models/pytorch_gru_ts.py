"""Cross-sectional training for Qlib's per-instrument GRU."""

from copy import deepcopy
from pathlib import Path
from typing import Self

import numpy as np
import torch
from qlib.contrib.model.pytorch_gru_ts import GRU as QlibGRU
from qlib.data.dataset import TSDataSampler, TSDatasetH

from quantlab.utils import daily_indices

from .losses import SoftRankICLoss


class GRU(QlibGRU):
    """按交易日截面训练 GRU，默认使用 Rank IC 损失，batch_size 仅用于推理."""

    def __init__(
        self,
        loss: str = "rankic",
        temperature: float = 0.1,
        **kwargs: object,
    ) -> None:
        """初始化按交易日截面训练的 GRU 和对应损失.

        Parameters
        ----------
        loss : {"rankic", "mse"}
            损失类型，默认使用基于 Sigmoid 软排名的 Rank IC。
        temperature : float
            Rank IC 软排名的有限正温度，越小越接近离散排名。
        **kwargs : dict
            传给 Qlib GRU 的网络结构、设备、优化器及训练参数。

        Returns
        -------
        None
            初始化模型、优化器和损失配置。
        """
        if loss not in ("mse", "rankic"):
            raise ValueError(f"Unknown loss {loss!r}; expected 'mse' or 'rankic'")
        super().__init__(loss=loss, **kwargs)
        if self.n_epochs < 1:
            raise ValueError("n_epochs must be positive")
        self.criterion = torch.nn.MSELoss() if loss == "mse" else SoftRankICLoss(temperature=temperature)

    def loss_fn(
        self,
        pred: torch.Tensor,
        label: torch.Tensor,
        weight: None = None,
    ) -> torch.Tensor:
        """调用当前训练窗口对应的损失函数.

        Parameters
        ----------
        pred : torch.Tensor
            单日股票预测分数，每只股票一个值。
        label : torch.Tensor
            与预测逐项对应的单日收益标签。
        weight : None
            保留的兼容参数，不支持样本加权。

        Returns
        -------
        loss : torch.Tensor
            当前截面的标量损失。
        """
        if weight is not None:
            raise ValueError("Weighted ranks are not supported")
        return self.criterion(pred, label)

    def _epoch(self, sampler: TSDataSampler, groups: list[np.ndarray], training: bool) -> float:
        """遍历一轮每日截面，训练时打乱日期并更新模型，验证时关闭梯度.

        Parameters
        ----------
        sampler : TSDataSampler
            按位置读取时序窗口的采样器，最后一列为标签。
        groups : list of np.ndarray
            按交易日升序排列的采样器行号。
        training : bool
            是否执行反向传播和参数更新。

        Returns
        -------
        score : float
            有效交易日的平均得分。排序任务为 1 减平均损失，均方误差任务为负平均损失。
        """
        self.GRU_model.train(training)
        # 训练时随机打乱日期组的顺序；验证时按原顺序遍历。
        order = np.random.permutation(len(groups)) if training else range(len(groups))
        # 保存本 epoch 中每个有效日期的损失
        losses = []
        # 训练时启用梯度计算；验证时关闭，避免构建反向传播所需的计算图。
        with torch.set_grad_enabled(training):
            for i in order:
                # 用当天样本的位置从采样器取出窗口，并转换为指定设备上的浮点张量，形状 [N, T, F + 1]
                batch = torch.as_tensor(sampler[groups[i]], dtype=torch.float32, device=self.device)
                # 从每只股票的窗口中取最后一个时间步、最后一列，作为该预测日期的标签。形状 [N]。
                labels = batch[:, -1, -1]
                valid = torch.isfinite(labels)
                y = labels[valid]
                if y.numel() < 2 or y.min() == y.max():
                    continue

                # 每只股票的完整历史序列仍然参与预测；横截面只用于把同一天的预测放在一起计算损失。
                pred = self.GRU_model(batch[valid, :, :-1])
                loss = self.loss_fn(pred, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite daily loss")
                # 训练时反向传播梯度并更新模型参数；验证时只记录损失。
                # 每个有效日期横截面会执行一次参数更新
                if training:
                    self.train_optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_value_(self.GRU_model.parameters(), 3.0)
                    self.train_optimizer.step()
                losses.append(loss.item())
        if not losses:
            raise ValueError("No usable daily cross sections")
        return (0 if self.loss == "mse" else 1) - np.mean(losses)

    def fit(
        self,
        dataset: TSDatasetH,
        evals_result: dict | None = None,
        save_path: str | Path | None = None,
        reweighter: None = None,
    ) -> Self:
        """按日训练和验证 GRU，按验证得分早停并恢复最佳模型参数.

        Parameters
        ----------
        dataset : TSDatasetH
            包含 train 和 valid 分段的 Qlib 时序数据集。
        evals_result : dict or None
            提供时原地写入每轮训练与验证得分。
        save_path : str, Path or None
            指定时将最佳网络参数写入该文件。
        reweighter : None
            保留的兼容参数，当前不支持重新加权。

        Returns
        -------
        self : GRU
            已恢复最佳验证轮次参数的当前模型。
        """
        if reweighter is not None:
            raise ValueError("GRU does not support reweighting")
        self.fitted = False
        splits = []
        for segment in ("train", "valid"):
            sampler = dataset.prepare(segment, col_set=["feature", "label"], data_key="learn")
            sampler.config(fillna_type="ffill+bfill")
            index = sampler.get_index()
            splits.append((sampler, daily_indices(index)))
        history = {} if evals_result is None else evals_result
        history.update(train=[], valid=[])
        best = -np.inf
        self.logger.info("training...")
        for epoch in range(self.n_epochs):
            self.logger.info("Epoch %d training...", epoch)
            train = self._epoch(*splits[0], training=True)
            self.logger.info("Epoch %d evaluating...", epoch)
            valid = self._epoch(*splits[1], training=False)
            history["train"].append(train)
            history["valid"].append(valid)
            self.logger.info("Epoch %d score train %.6f valid %.6f", epoch, train, valid)
            # 早停比较验证集的平均 SoftRankIC 或负均方误差。
            if valid > best:
                best, best_epoch = valid, epoch
                state = deepcopy(self.GRU_model.state_dict())
            elif epoch - best_epoch >= self.early_stop:
                self.logger.info("early stop")
                break
        self.logger.info("best score: %.6lf @ %d", best, best_epoch)
        self.GRU_model.load_state_dict(state)
        if save_path is not None:
            torch.save(state, save_path)
        self.fitted = True
        return self
