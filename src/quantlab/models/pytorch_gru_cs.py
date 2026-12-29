"""Cross-sectional training for Qlib's per-instrument GRU."""

from copy import deepcopy

import numpy as np
import torch
from qlib.contrib.model.pytorch_gru_ts import GRU

from .exposure_loss import align_exposures, exposure_loss
from .rank_loss import SoftRankICLoss


def daily_indices(index):
    """Collect actual row positions even for instrument-major TSDataSampler indices."""
    dates = index.get_level_values("datetime")
    groups = index.to_frame(index=False).groupby(dates, sort=True).indices
    return list(groups.values())


class CSGRU(GRU):
    """Use batch_size only at inference. Shuffle dates, never stocks across dates."""

    def __init__(self, loss="sigmoid", temperature=0.1, lambda_industry=0.0, lambda_style=0.0,
                 portfolio_temperature=1.0, **kwargs):
        if not all(0 <= x < np.inf for x in (lambda_industry, lambda_style)) or not 0 < portfolio_temperature < np.inf:
            raise ValueError("Invalid exposure penalty or portfolio temperature")
        self.lambda_industry = lambda_industry
        self.lambda_style = lambda_style
        self.portfolio_temperature = portfolio_temperature
        # 两个系数都为零时沿用原训练路径，无需加载基准权重和风险暴露。
        self.use_exposure = bool(lambda_industry or lambda_style)
        if self.use_exposure and loss != "sigmoid":
            raise ValueError("Exposure regularization requires sigmoid loss")
        super().__init__(loss=loss, **kwargs)
        if self.n_epochs < 1:
            raise ValueError("n_epochs must be positive")
        self.criterion = torch.nn.MSELoss() if loss == "mse" else SoftRankICLoss(loss, temperature)

    def loss_fn(self, pred, label, weight=None):
        if weight is not None:
            raise ValueError("Weighted ranks are not supported")
        return self.criterion(pred, label)

    def _epoch(self, sampler, groups, training, exposures=None, metrics=None):
        # 设置 PyTorch 模型模式：True 为训练模式，False 为评估模式。
        self.GRU_model.train(training)
        # 训练时随机打乱日期组的顺序；验证时按原顺序遍历。
        order = np.random.permutation(len(groups)) if training else range(len(groups))
        # 保存本 epoch 中每个有效日期的损失
        losses = []
        components = []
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
                if exposures is None:
                    pred = self.GRU_model(batch[valid, :, :-1])
                    loss = self.loss_fn(pred, y)
                else:
                    pred = self.GRU_model(batch[:, :, :-1]).reshape(-1)
                    # 风险损失使用完整截面的预测，只有排序损失按标签有效性筛选。
                    rank = self.loss_fn(pred[valid], y)
                    # 列顺序与 align_exposures 一致，依次为基准权重、行业编码和各风格暴露。
                    data = torch.as_tensor(exposures[i], device=self.device)
                    ind, style = exposure_loss(
                        pred, data[:, 0], data[:, 1].long(), data[:, 2:], self.portfolio_temperature
                    )
                    loss = rank + self.lambda_industry * ind + self.lambda_style * style
                    # 还原软秩相关系数并断开计算图，避免记录指标时保留整轮反向传播所需的张量。
                    components.append(torch.stack([1 - rank, ind, style, loss]).detach())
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
        # 各交易日等权平均，避免股票数量较多的日期主导验证得分。
        if components and metrics is not None:
            keys = ("soft_rank_ic", "industry_loss", "style_loss", "total_loss")
            metrics.append(dict(zip(keys, torch.stack(components).mean(0).tolist())))
        return (0 if self.loss == "mse" else 1) - np.mean(losses)

    def fit(self, dataset, evals_result=None, save_path=None, reweighter=None, *, exposure_data=None):
        if reweighter is not None:
            raise ValueError("CSGRU does not support reweighting")
        self.fitted = False
        if self.use_exposure and exposure_data is None:
            raise ValueError("exposure_data is required for exposure regularization")
        splits = []
        for segment in ("train", "valid"):
            sampler = dataset.prepare(segment, col_set=["feature", "label"], data_key="learn")
            sampler.config(fillna_type="ffill+bfill")
            index = sampler.get_index()
            exposures = align_exposures(exposure_data, index) if self.use_exposure else None
            splits.append((sampler, daily_indices(index), exposures))
        history = {} if evals_result is None else evals_result
        history.update(train=[], valid=[])
        if self.use_exposure:
            history.update(train_metrics=[], valid_metrics=[])
        best = -np.inf
        self.logger.info("training...")
        for epoch in range(self.n_epochs):
            self.logger.info("Epoch %d training...", epoch)
            train = self._epoch(*splits[0][:2], training=True, exposures=splits[0][2],
                                metrics=history.get("train_metrics"))
            self.logger.info("Epoch %d evaluating...", epoch)
            valid = self._epoch(*splits[1][:2], training=False, exposures=splits[1][2],
                                metrics=history.get("valid_metrics"))
            history["train"].append(train)
            history["valid"].append(valid)
            self.logger.info("Epoch %d score train %.6f valid %.6f", epoch, train, valid)
            # 开启正则化时，早停比较软秩相关系数减去两项加权惩罚后的验证得分。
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

