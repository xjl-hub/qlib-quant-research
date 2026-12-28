"""Cross-sectional training for Qlib's per-instrument GRU."""

from copy import deepcopy

import numpy as np
import torch
from qlib.contrib.model.pytorch_gru_ts import GRU

from .rank_loss import SoftRankICLoss


def daily_indices(index):
    """Collect actual row positions even for instrument-major TSDataSampler indices."""
    dates = index.get_level_values("datetime")
    groups = index.to_frame(index=False).groupby(dates, sort=True).indices
    return list(groups.values())


class CSGRU(GRU):
    """
    按交易日独立计算截面损失，训练时随机打乱日期。

    accum_steps 为每次参数更新累积的有效交易日数，默认每日更新。
    每日等权，末组按实际天数平均。batch_size 仅用于预测。
    """

    def __init__(self, loss="sigmoid", temperature=0.1, accum_steps: int = 1, **kwargs):
        if type(accum_steps) is not int or accum_steps < 1:
            raise ValueError("accum_steps must be a positive integer")
        self.accum_steps = accum_steps
        super().__init__(loss=loss, **kwargs)
        if self.n_epochs < 1:
            raise ValueError("n_epochs must be positive")
        self.criterion = torch.nn.MSELoss() if loss == "mse" else SoftRankICLoss(loss, temperature)

    def loss_fn(self, pred, label, weight=None):
        if weight is not None:
            raise ValueError("Weighted ranks are not supported")
        return self.criterion(pred, label)

    def _epoch(self, sampler, groups, training):
        """逐日计算截面损失。训练时累积梯度，验证时只统计日均分数。"""
        # 设置 PyTorch 模型模式：True 为训练模式，False 为评估模式。
        self.GRU_model.train(training)
        # 训练时随机打乱日期组的顺序；验证时按原顺序遍历。
        order = np.random.permutation(len(groups)) if training else range(len(groups))
        # losses 记录整轮的逐日损失，pending_days 只统计上次更新后参与反传的有效天数。
        losses = []
        pending_days = 0
        if training:
            self.train_optimizer.zero_grad()

        # 训练时启用梯度计算；验证时关闭，避免构建反向传播所需的计算图。
        with torch.set_grad_enabled(training):
            for day, i in enumerate(order, start=1):
                # 当日截面形状为 [股票数, 时间步数, 因子数 + 1]，标签取最后一个时间步。
                batch = torch.as_tensor(sampler[groups[i]], dtype=torch.float32, device=self.device)
                # 取每只股票最后一个时间步的标签得到 [N]，用同一掩码筛选标签和对应股票的特征。
                labels = batch[:, -1, -1]
                valid = torch.isfinite(labels)
                y = labels[valid]

                # 两种损失沿用相同的截面筛选条件，跳过样本不足或标签恒定的日期。
                if y.numel() >= 2 and y.min() != y.max():
                    # 去掉所有时间步的标签列。GRU 按个股处理 [有效股票数, T, F]，每只股票输出一个分数。
                    pred = self.GRU_model(batch[valid, :, :-1])
                    # 损失仅在当日股票间计算。即使累积多日梯度，也不会把不同日期的股票放在一起排序。
                    loss = self.loss_fn(pred, y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite daily loss")
                    losses.append(loss.item())

                    # 每日反传后释放当天的计算图，梯度留在参数的 .grad 中，直到本组更新完成。
                    if training:
                        loss.backward()
                        pending_days += 1

                # 最后一个交易日即使无效，也要处理之前累积的梯度。
                last_day = day == len(order)
                # 验证时计数始终为 0。训练时仅在累积满 accum_steps 天或本轮结束且有待处理梯度时更新。
                if pending_days == 0 or (pending_days < self.accum_steps and not last_day):
                    continue

                # 先平均再裁剪，保证各组使用相同的日均梯度尺度。例如累积 5 天但末组仅有 2 天，就除以 2。
                if pending_days > 1:
                    for param in self.GRU_model.parameters():
                        if param.grad is not None:
                            param.grad.div_(pending_days)
                torch.nn.utils.clip_grad_value_(self.GRU_model.parameters(), 3.0)
                # 每组只推进一次优化器，随后同时清空梯度和计数，避免影响下一组。
                self.train_optimizer.step()
                self.train_optimizer.zero_grad()
                pending_days = 0

        if not losses:
            raise ValueError("No usable daily cross sections")
        # 各有效交易日等权。早停选择最高分，因此 MSE 返回负均方误差，排序损失返回平均软 Rank IC。
        return (0 if self.loss == "mse" else 1) - np.mean(losses)

    def fit(self, dataset, evals_result=None, save_path=None, reweighter=None):
        if reweighter is not None:
            raise ValueError("CSGRU does not support reweighting")
        self.fitted = False
        splits = []
        for segment in ("train", "valid"):
            sampler = dataset.prepare(segment, col_set=["feature", "label"], data_key="learn")
            sampler.config(fillna_type="ffill+bfill")
            splits.append((sampler, daily_indices(sampler.get_index())))
        history = {} if evals_result is None else evals_result
        history.update(train=[], valid=[])
        best = -np.inf
        self.logger.info("training with accum_steps=%d", self.accum_steps)
        for epoch in range(self.n_epochs):
            self.logger.info("Epoch %d training...", epoch)
            train = self._epoch(*splits[0], training=True)
            self.logger.info("Epoch %d evaluating...", epoch)
            valid = self._epoch(*splits[1], training=False)
            history["train"].append(train)
            history["valid"].append(valid)
            self.logger.info("Epoch %d score train %.6f valid %.6f", epoch, train, valid)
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

