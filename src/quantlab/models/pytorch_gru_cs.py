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
    """Use batch_size only at inference. Shuffle dates, never stocks across dates."""

    def __init__(self, loss="sigmoid", temperature=0.1, **kwargs):
        super().__init__(loss=loss, **kwargs)
        if self.n_epochs < 1:
            raise ValueError("n_epochs must be positive")
        self.criterion = torch.nn.MSELoss() if loss == "mse" else SoftRankICLoss(loss, temperature)

    def loss_fn(self, pred, label, weight=None):
        if weight is not None:
            raise ValueError("Weighted ranks are not supported")
        return self.criterion(pred, label)

    def _epoch(self, sampler, groups, training):
        # 设置 PyTorch 模型模式：True 为训练模式，False 为评估模式。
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

                # 取有效股票的全部时间步、去掉最后的标签列，得到 [有效股票数, T, F]，送入 GRU。
                # 每只股票的完整历史序列仍然参与预测；横截面只用于把同一天的预测放在一起计算损失。
                pred = self.GRU_model(batch[valid, :, :-1])
                # 计算当天损失。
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
        self.logger.info("training...")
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

