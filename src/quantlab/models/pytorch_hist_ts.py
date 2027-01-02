"""HIST 时间序列版本.

实现框架参考 Qlib 的 pytorch_gru.py / pytorch_gru_ts.py，
模型结构参考 qlib.contrib.model.pytorch_hist.HISTModel，
并适配当前项目的 TSDatasetH、行业与风格预定义概念矩阵和排序损失。
"""

from collections.abc import Collection
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from qlib.data.dataset.handler import DataHandlerLP
from qlib.log import get_module_logger
from qlib.model.base import Model

from quantlab.utils import daily_indices
from quantlab.data.concepts import PredefinedConceptMap
from .pytorch_att_gru_ts import AttentionGRUModel
from .losses import SoftRankICLoss


class HIST(Model):
    """参考 pytorch_gru_ts.py 的 Qlib 模型接口，实现 HIST 的按日横截面训练."""

    def __init__(
        self,
        d_feat: int = 42,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.0,
        n_epochs: int = 30,
        lr: float = 0.001,
        metric: str = "",
        batch_size: int = 2000,
        early_stop: int = 5,
        loss: str = "mse",
        temperature: float = 0.1,
        base_model: str = "GRU",
        model_path: str | Path | None = None,
        optimizer: str = "adam",
        GPU: int = -1,
        n_jobs: int = 0,
        seed: int | None = None,
        raw_dir: str | Path = "data/raw",
        industry: str = "sw_l1",
        stock2concept: str | Path | None = None,
        stock_index: str | Path | None = None,
        style_factors: str | Collection[str] | None = None,
        attention_size: int | None = None,
        attention_dropout: float = 0.0,
        attention_temperature: float = 1.0,
        attention_fusion: str = "residual",
        attention_scale: float = 0.1,
        **kwargs: object,
    ) -> None:
        """初始化 HIST 的时序编码器、概念数据、优化器和截面损失.

        Parameters
        ----------
        d_feat : int
            每个时间步的因子数。
        hidden_size : int
            时序编码器的隐藏维度。
        num_layers : int
            时序编码器的循环层数。
        dropout : float
            循环层间的丢弃概率。
        n_epochs : int
            最大训练轮数。
        lr : float
            优化器学习率。
        metric : {"", "loss", "ic"}
            验证指标。空字符串与 loss 均使用负损失，ic 使用 Pearson 相关系数。
        batch_size : int
            保留的 Qlib 配置参数，训练按交易日整体处理。
        early_stop : int
            验证得分无改善时允许继续训练的轮数。
        loss : {"mse", "rankic"}
            损失类型，默认使用 MSE。Rank IC 使用 Sigmoid 软排名。
        temperature : float
            Rank IC 软排名的有限正温度，越小越接近离散排名。
        base_model : str
            时序编码器类型。
        model_path : str, Path or None
            训练开始时加载的网络参数文件。
        optimizer : {"adam", "gd"}
            参数优化算法，gd 使用 SGD。
        GPU : int
            CUDA 设备编号。负值或 CUDA 不可用时使用 CPU。
        n_jobs : int
            保留的 Qlib 并行配置参数。
        seed : int or None
            NumPy 和 PyTorch 的随机种子。
        raw_dir : str or Path
            动态概念数据的根目录。
        industry : str
            动态概念使用的行业分类。
        stock2concept : str, Path or None
            静态概念矩阵文件，行按 stock_index 对齐，列对应概念。
        stock_index : str, Path or None
            股票代码到静态概念矩阵行号的映射文件，与 stock2concept 一并设置。
        style_factors : str, collection of str or None
            动态概念追加的风格因子名称，all 表示全部。
        attention_size : int or None
            注意力投影维度，省略时使用隐藏维度。
        attention_dropout : float
            时间注意力权重的丢弃概率。
        attention_temperature : float
            时间注意力 Softmax 的有限正温度。
        attention_fusion : {"residual", "gate", "replace"}
            历史上下文和末步隐藏状态的融合方式。
        attention_scale : float
            残差融合中历史上下文的缩放系数。
        **kwargs : object
            保留的额外 Qlib 配置参数。

        Returns
        -------
        None
            初始化模型状态。
        """
        self.logger = get_module_logger("HIST")
        self.logger.info("HIST pytorch time-series version...")
        self.d_feat = d_feat
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.n_epochs = n_epochs
        self.lr = lr
        self.metric = metric
        self.batch_size = batch_size  # 兼容 Qlib 配置；HIST 按交易日整体训练
        self.early_stop = early_stop
        self.loss = loss
        self.temperature = temperature
        self.base_model = base_model
        self.model_path = model_path
        self.optimizer = optimizer.lower()
        self.device = torch.device(f"cuda:{GPU}" if torch.cuda.is_available() and GPU >= 0 else "cpu")
        self.n_jobs = n_jobs
        self.seed = seed
        if self.loss not in ("mse", "rankic"):
            raise ValueError(f"Unknown loss {self.loss!r}; expected 'mse' or 'rankic'")
        if n_epochs < 1:
            raise ValueError("n_epochs must be positive")

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.HIST_model = HISTModel(
            d_feat=d_feat,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            base_model=base_model,
            attention_size=attention_size,
            attention_dropout=attention_dropout,
            attention_temperature=attention_temperature,
            attention_fusion=attention_fusion,
            attention_scale=attention_scale,
        ).to(self.device)
        self.criterion = nn.MSELoss() if self.loss == "mse" else SoftRankICLoss(temperature=temperature)
        if self.optimizer == "adam":
            self.train_optimizer = torch.optim.Adam(self.HIST_model.parameters(), lr=self.lr)
        elif self.optimizer == "gd":
            self.train_optimizer = torch.optim.SGD(self.HIST_model.parameters(), lr=self.lr)
        else:
            raise NotImplementedError(f"optimizer {optimizer} is not supported!")

        # 默认使用当前项目的申万行业分类；也兼容原生 stock2concept/stock_index 文件。
        if stock2concept is not None or stock_index is not None:
            if style_factors is not None:
                raise ValueError("Style groups require dynamic industry concepts")
            if stock2concept is None or stock_index is None:
                raise ValueError("stock2concept 和 stock_index 需要同时提供")
            self._stock2concept = np.load(stock2concept)
            self._stock_index = np.load(stock_index, allow_pickle=True).item()
            self.concept_map = None
        else:
            self._stock2concept = None
            self._stock_index = None
            self.concept_map = PredefinedConceptMap(raw_dir=raw_dir, category=industry, style_factors=style_factors)
        self.fitted = False

    @property
    def use_gpu(self):
        return self.device != torch.device("cpu")

    def loss_fn(self, pred, label):
        mask = torch.isfinite(label)
        if self.loss == "mse":
            return torch.mean((pred[mask] - label[mask]) ** 2)
        # SoftRankICLoss 继承 nn.Module，
        # 因此 self.criterion(...) 调用时，会通过 PyTorch 的 __call__ 自动进入它的 forward()
        return self.criterion(pred[mask], label[mask])

    def metric_fn(self, pred, label):
        mask = torch.isfinite(label)
        if self.metric == "ic":
            x = pred[mask]
            y = label[mask]
            vx = x - torch.mean(x)
            vy = y - torch.mean(y)
            return torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx**2)) * torch.sqrt(torch.sum(vy**2)))
        if self.metric in ("", "loss"):
            return -self.loss_fn(pred, label)
        raise ValueError(f"unknown metric `{self.metric}`")

    def _concept_matrices(self, index, group_indices):
        """为每个交易日的股票截面构造概念矩阵。"""
        if self.concept_map is not None:
            return self.concept_map.matrices(index, group_indices)
        ids = index.get_level_values("instrument").map(self._stock_index).to_numpy(dtype=float)
        ids[~np.isfinite(ids)] = min(733, len(self._stock2concept) - 1)
        ids = ids.astype(int)
        return [self._stock2concept[ids[rows]].astype(np.float32) for rows in group_indices]

    def _prepare(self, dataset, segment, data_key):
        sampler = dataset.prepare(segment, col_set=["feature", "label"], data_key=data_key)
        sampler.config(fillna_type="ffill+bfill")
        index = sampler.get_index()
        group_indices = daily_indices(index)
        matrices = self._concept_matrices(index, group_indices)
        return sampler, group_indices, matrices

    def train_epoch(self, sampler, group_indices, matrices):
        self.HIST_model.train()
        for i in np.random.permutation(len(group_indices)):
            batch = torch.as_tensor(sampler[group_indices[i]], dtype=torch.float32, device=self.device)
            labels = batch[:, -1, -1]
            valid = torch.isfinite(labels)
            if valid.sum() < 2 or labels[valid].min() == labels[valid].max():
                continue
            concept = torch.as_tensor(matrices[i], dtype=torch.float32, device=self.device)
            pred = self.HIST_model(batch[:, :, :-1], concept).reshape(-1)
            loss = self.loss_fn(pred, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite daily loss")
            # 梯度清零、反向传播、梯度裁剪、参数更新
            self.train_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(self.HIST_model.parameters(), 3.0)
            self.train_optimizer.step()

    def test_epoch(self, sampler, group_indices, matrices):
        self.HIST_model.eval()
        losses = []
        scores = []
        with torch.no_grad():
            for i, rows in enumerate(group_indices):
                batch = torch.as_tensor(sampler[rows], dtype=torch.float32, device=self.device)
                labels = batch[:, -1, -1]
                valid = torch.isfinite(labels)
                if valid.sum() < 2 or labels[valid].min() == labels[valid].max():
                    continue
                concept = torch.as_tensor(matrices[i], dtype=torch.float32, device=self.device)
                pred = self.HIST_model(batch[:, :, :-1], concept).reshape(-1)
                loss = self.loss_fn(pred, labels)
                losses.append(loss.item())
                scores.append(self.metric_fn(pred, labels).item())
        if not losses:
            raise ValueError("No usable daily cross sections")
        return np.mean(losses), np.mean(scores)

    def fit(self, dataset, evals_result=None, save_path=None, reweighter=None):
        if reweighter is not None:
            raise ValueError("HIST does not support reweighting")
        train_data = self._prepare(dataset, "train", DataHandlerLP.DK_L)
        valid_data = self._prepare(dataset, "valid", DataHandlerLP.DK_L)
        if not train_data[1] or not valid_data[1]:
            raise ValueError("Empty data from dataset, please check your dataset config.")

        history = {} if evals_result is None else evals_result
        history.update(train=[], valid=[])
        if self.model_path is not None:
            state = torch.load(self.model_path, map_location=self.device)
            self.HIST_model.load_state_dict(state, strict=False)

        # 逐 epoch 训练、验证、记录最优模型和早停逻辑
        best_score = -np.inf
        best_epoch = 0
        best_param = deepcopy(self.HIST_model.state_dict())
        self.logger.info("training...")
        for step in range(self.n_epochs):
            self.logger.info("Epoch %d training...", step)
            self.train_epoch(*train_data)
            _, train_score = self.test_epoch(*train_data)
            _, valid_score = self.test_epoch(*valid_data)
            self.logger.info("Epoch %d score train %.6f valid %.6f", step, train_score, valid_score)
            history["train"].append(train_score)
            history["valid"].append(valid_score)
            if valid_score > best_score:
                best_score, best_epoch = valid_score, step
                best_param = deepcopy(self.HIST_model.state_dict())
            elif step - best_epoch >= self.early_stop:
                self.logger.info("early stop")
                break

        self.logger.info("best score: %.6lf @ %d", best_score, best_epoch)
        self.HIST_model.load_state_dict(best_param)
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_param, save_path)
        self.fitted = True
        if self.use_gpu:
            torch.cuda.empty_cache()
        return self

    def predict(self, dataset, segment="test", *, return_components=False):
        if not self.fitted:
            raise ValueError("model is not fitted yet!")
        # 准备测试数据
        sampler, group_indices, matrices = self._prepare(dataset, segment, DataHandlerLP.DK_I)
        # 获取索引并预分配预测结果
        index = sampler.get_index()
        columns = ["score", "predefined", "hidden", "individual", "bias"]
        preds = np.empty((len(index), len(columns)) if return_components else len(index), dtype=np.float32)
        # 切换到评估模式，关闭 dropout 等训练时行为
        self.HIST_model.eval()
        # 关闭梯度计算
        with torch.no_grad():
            # 按交易日逐日预测
            for rows, concept in zip(group_indices, matrices):
                batch = torch.as_tensor(sampler[rows], dtype=torch.float32, device=self.device)
                concept = torch.as_tensor(concept, dtype=torch.float32, device=self.device)
                values = self.HIST_model(batch[:, :, :-1], concept, return_components=return_components)
                preds[rows] = values.cpu().numpy()
        if return_components:
            return pd.DataFrame(preds, index=index, columns=columns).sort_index()
        return pd.Series(preds, index=index).sort_index()


class HISTModel(nn.Module):
    """完整 HIST 网络的各层和计算逻辑。"""

    def __init__(
        self,
        d_feat=6,
        hidden_size=64,
        num_layers=2,
        dropout=0.0,
        base_model="GRU",
        attention_size=None,
        attention_dropout=0.0,
        attention_temperature=1.0,
        attention_fusion="residual",
        attention_scale=0.1,
    ):
        super().__init__()
        self.d_feat = d_feat
        self.hidden_size = hidden_size
        if base_model == "AttentionGRU":
            self.rnn = AttentionGRUModel(
                d_feat,
                hidden_size,
                num_layers,
                dropout,
                use_prediction=False,
                attention_size=attention_size,
                attention_dropout=attention_dropout,
                attention_temperature=attention_temperature,
                attention_fusion=attention_fusion,
                attention_scale=attention_scale,
            )
        elif base_model == "GRU":
            self.rnn = nn.GRU(
                input_size=d_feat,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout,
            )
        elif base_model == "LSTM":
            self.rnn = nn.LSTM(
                input_size=d_feat,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout,
            )
        else:
            raise ValueError(f"unknown base model name `{base_model}`")

        self.fc_es = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.fc_es.weight)
        self.fc_is = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.fc_is.weight)
        self.fc_es_middle = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.fc_es_middle.weight)
        self.fc_is_middle = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.fc_is_middle.weight)
        self.fc_es_fore = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.fc_es_fore.weight)
        self.fc_is_fore = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.fc_is_fore.weight)
        self.fc_indi_fore = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.fc_indi_fore.weight)
        self.fc_es_back = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.fc_es_back.weight)
        self.fc_is_back = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.fc_is_back.weight)
        self.fc_indi = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.fc_indi.weight)
        self.leaky_relu = nn.LeakyReLU()
        self.softmax_s2t = nn.Softmax(dim=0)
        self.softmax_t2s = nn.Softmax(dim=1)
        self.fc_out_es = nn.Linear(hidden_size, 1)
        self.fc_out_is = nn.Linear(hidden_size, 1)
        self.fc_out_indi = nn.Linear(hidden_size, 1)
        self.fc_out = nn.Linear(hidden_size, 1)

    @staticmethod
    def cal_cos_similarity(x, y):
        """计算两组向量的余弦相似度，保持原生 HIST 的数值稳定项。"""
        xy = x.mm(y.T)
        x_norm = torch.sqrt(torch.sum(x * x, dim=1)).reshape(-1, 1)
        y_norm = torch.sqrt(torch.sum(y * y, dim=1)).reshape(-1, 1)
        return xy / (x_norm.mm(y_norm.T) + 1e-6)

    def forward(self, x, concept_matrix, *, return_components=False):
        """
        HIST 网络的前向计算逻辑

        1.GRU 编码个股时序 → x_hidden
        2.预定义概念分支：用行业矩阵聚合同行业股票 → 按相似度回传行业信息 → e_shared_back 和 output_es
        3.隐式概念分支：在剔除行业信息后，找每只股票最相似的另一只股票 → 构造稀疏邻居图 → 聚合同类股票信息 → i_shared_back 和 output_is
        4.个股残差分支：原始表示减去两个共享信息 → output_indi
        5.三路相加 → fc_out → 预测收益

        """
        # TSDatasetH 已给出 [N, T, F]；同时兼容原生 DatasetH 的 [N, F*T] 输入。
        if x.dim() == 2:
            # 如果是原生 DatasetH 的扁平 [N, F*T] 输入，
            # 则先 reshape 成 [N, F, T] 再转置成 [N, T, F]，保持兼容。
            x = x.reshape(len(x), self.d_feat, -1).permute(0, 2, 1)

        # 获取当前输入张量所在的设备，确保后续计算在同一设备上进行。
        device = x.device

        if isinstance(self.rnn, AttentionGRUModel):
            # AttentionGRU 返回注意力聚合后的股票表示[N, H]
            x_hidden = self.rnn(x)
        else:
            # 原生 RNN 返回所有时间步的隐藏状态 [N, T, H]
            output, _ = self.rnn(x)
            x_hidden = output[:, -1, :]

        # 1、预定义概念分支
        stock_to_concept = concept_matrix
        # 1.1、行业聚合权重
        stock_to_concept_sum = torch.sum(stock_to_concept, 0).reshape(1, -1).repeat(stock_to_concept.shape[0], 1)
        stock_to_concept_sum = stock_to_concept_sum.mul(concept_matrix)
        stock_to_concept_sum = stock_to_concept_sum + torch.ones(
            stock_to_concept.shape[0], stock_to_concept.shape[1], device=device
        )
        stock_to_concept = stock_to_concept / stock_to_concept_sum
        # 1.2、聚合行业表示
        # 每个行业得到其成分股 x_hidden 的加权平均表示 hidden [C,H]
        hidden = torch.t(stock_to_concept).mm(x_hidden)
        # 去掉当天没有股票覆盖的行业（全零行），变成 [C_active,H]
        hidden = hidden[hidden.sum(1) != 0]

        # 1.3、行业信息回传与分支输出
        if hidden.shape[0] > 0:
            # 每只股票和每个行业表示的相似度 [N,C_active]，
            # 在“行业”维度归一化，得到每只股票对各行业的注意力权重
            concept_to_stock = self.softmax_t2s(self.cal_cos_similarity(x_hidden, hidden))
            # concept_to_stock @ hidden → [N,H]：按相似度为每只股票聚合行业信息
            # fc_es 映射成行业共享表示 e_shared_info
            e_shared_info = self.fc_es(concept_to_stock.mm(hidden))
            # 从个股表示中减去，表示“被行业共享信息解释掉的部分”
            e_shared_back = self.fc_es_back(e_shared_info)
            # 预定义概念分支对最终预测的贡献
            output_es = self.leaky_relu(self.fc_es_fore(e_shared_info))
        else:
            # 处理当天行业矩阵为空的情况，防止空张量运算报错
            e_shared_back = torch.zeros_like(x_hidden)
            output_es = torch.zeros_like(x_hidden)

        # 2、隐式概念分支
        # 2.1、先剔除预定义概念信息
        # 从 x_hidden 中减去预定义概念回传的信息 e_shared_back
        i_shared_info = x_hidden - e_shared_back
        hidden = i_shared_info
        # 2.2、计算每只股票与其他股票的相似度，得到隐式概念矩阵
        i_stock_to_concept = self.cal_cos_similarity(i_shared_info, hidden)
        dim = i_stock_to_concept.shape[0]
        diag = i_stock_to_concept.diagonal(0)
        i_stock_to_concept = i_stock_to_concept * (torch.ones(dim, dim, device=device) - torch.eye(dim, device=device))
        row = torch.linspace(0, dim - 1, dim, device=device).long()
        column = i_stock_to_concept.max(1)[1].long()
        value = i_stock_to_concept.max(1)[0]
        i_stock_to_concept[row, column] = 10
        i_stock_to_concept[i_stock_to_concept != 10] = 0
        i_stock_to_concept[row, column] = value
        i_stock_to_concept = i_stock_to_concept + torch.diag_embed((i_stock_to_concept.sum(0) != 0).float() * diag)
        # 2.3、聚合隐式概念信息
        # 每只股票得到其与其他股票的相似度加权平均表示 hidden
        hidden = torch.t(i_shared_info).mm(i_stock_to_concept).t()
        hidden = hidden[hidden.sum(1) != 0]
        # 2.4、隐式概念信息回传与分支输出
        if hidden.shape[0] > 0:
            # 每只股票和每个隐式概念表示的相似度，对隐式概念做注意力归一化
            i_concept_to_stock = self.softmax_t2s(self.cal_cos_similarity(i_shared_info, hidden))
            # 聚合隐式概念信息，再映射成隐式概念共享表示 i_shared_info
            i_shared_info = self.fc_is(i_concept_to_stock.mm(hidden))
            # 从个股表示中减去，表示“被隐式概念共享信息解释掉的部分”
            i_shared_back = self.fc_is_back(i_shared_info)
            # 隐式概念分支对最终预测的贡献
            output_is = self.leaky_relu(self.fc_is_fore(i_shared_info))
        else:
            # 处理当天隐式概念矩阵为空的情况，防止空张量运算报错
            i_shared_back = torch.zeros_like(x_hidden)
            output_is = torch.zeros_like(x_hidden)

        # 3、个股残差分支
        # 3.1、从个股表示中减去预定义概念和隐式概念回传的信息，得到个股残差信息
        individual_info = x_hidden - e_shared_back - i_shared_back
        # 3.2、个股残差分支对最终预测的贡献
        output_indi = self.leaky_relu(self.fc_indi(individual_info))
        # 映射到标量预测 [N,1]，再 squeeze(-1) 变成 [N]
        score = self.fc_out(output_es + output_is + output_indi).squeeze(-1)
        if not return_components:
            return score
        # 共享预测头的偏置只计一次，三个分支使用同一组已训练的权重。
        parts = [
            nn.functional.linear(branch, self.fc_out.weight).squeeze(-1)
            for branch in (output_es, output_is, output_indi)
        ]
        return torch.stack([score, *parts, self.fc_out.bias.expand_as(score)], dim=1)
