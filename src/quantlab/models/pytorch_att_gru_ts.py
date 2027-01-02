"""Temporal attention GRU for standalone prediction and HIST."""

import math

import torch
from torch import nn

from .pytorch_gru_ts import GRU


class AttentionGRUModel(nn.Module):
    """用 GRU 的最后隐藏状态查询整个历史窗口，提取每只股票的时序表示。

    整体结构
        输入因子序列 x [N,T,F]
                  ↓ GRU
        历史隐藏状态 history [N,T,D]
            ├── last [N,D] → Query [N,A]
            ├── history    → Key   [N,T,A]
            └── history    → Value [N,T,D]

        Query 与各时间步的 Key 点积 → scores [N,T]
                  ↓ 除以 √A 和温度参数，沿时间维做 Softmax
        时间权重 weights [N,T]
                  ↓ Dropout 后对 Value 加权求和
        历史上下文 context [N,D]
                  ↓ residual / gate 与 last 融合，或 replace 直接使用 context
        股票表示 result [N,D]
            ├── use_prediction=True  → Linear(D,1) → 独立预测得分 [N]
            └── use_prediction=False → 输出股票表示 [N,D]，供 HIST 使用

    N 为批次内股票数，T 为窗口长度，F 为输入因子数，D 为 GRU 隐藏维度，
    A 为 Query 和 Key 的投影维度。return_attention=True 时额外返回
    Dropout 前的时间权重 [N,T]。
    """

    def __init__(
        self,
        d_feat=6,
        hidden_size=64,
        num_layers=2,
        dropout=0.0,
        *,
        use_prediction=True,
        attention_size=None,
        attention_dropout=0.0,
        attention_temperature=1.0,
        attention_fusion="residual",
        attention_scale=0.1,
    ):
        super().__init__()
        size = hidden_size if attention_size is None else attention_size
        if not isinstance(size, int) or size <= 0:
            raise ValueError("attention_size must be a positive integer")
        if not 0 < attention_temperature < math.inf:
            raise ValueError("attention_temperature must be positive and finite")
        if not math.isfinite(attention_scale):
            raise ValueError("attention_scale must be finite")
        if attention_fusion not in ("residual", "replace", "gate"):
            raise ValueError(f"Unknown attention_fusion: {attention_fusion}")

        # batch_first=True 使输入和输出序列按 [股票, 时间, 特征] 排列。GRU 的 dropout 只作用于层间。
        self.gru = nn.GRU(d_feat, hidden_size, num_layers, batch_first=True, dropout=dropout)
        # Linear 只变换最后一维。Query 和 Key 映射到同一 A 维空间做匹配，
        # Value 保留 D 维，便于聚合后与最后隐藏状态逐元素融合。
        self.query = nn.Linear(hidden_size, size, bias=False)
        self.key = nn.Linear(hidden_size, size, bias=False)
        self.value = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.attention_temperature = attention_temperature
        self.attention_scale = attention_scale
        self.attention_fusion = attention_fusion
        if attention_fusion == "gate":
            # 门控层接收拼接后的 2D 维向量。
            # 初始权重为零，各维历史上下文系数均为 sigmoid(-2) ≈ 0.119。
            self.gate = nn.Linear(2 * hidden_size, hidden_size)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -2.0)
        self.fc_out = nn.Linear(hidden_size, 1) if use_prediction else None

    def forward(self, x, return_attention=False):
        """对每只股票独立计算时间注意力。

        x 为 [N,T,F] 浮点张量，时间从早到晚排列，最后一个时间步对应预测日。
        默认返回 result 张量。
         - 独立预测时为 [N]，result[i] 是第 i 只股票的得分；
         - 关闭预测时为 [N,D]，result[i] 是供 HIST 使用的 D 维股票表示。

        return_attention=True 时返回二元组 (result, weights)。weights 为 [N,T]，
        weights[i,t] 表示第 i 只股票分配给第 t 个 GRU 隐藏状态的权重，每行之和为 1。
        """
        if x.ndim != 3 or x.size(1) == 0:
            raise ValueError("Expected [N, T, F] with T > 0")

        # 1. history [N,T,D] 保存最上层 GRU 在各时间步的输出，每个状态已包含此前的历史信息。
        # 第二个返回值 h_n [层数,N,D] 保存各层的最终状态，此处用 _ 忽略。
        history, _ = self.gru(x)
        # 沿时间轴取最后一步，得到 last [N,D]，同时用于构造查询和后续融合。
        last = history[:, -1]

        # 2. 用当前状态查询整个窗口（含当前步）。query [N,A] 的每一行对应一只股票的查询向量。
        query = self.query(last)
        # unsqueeze(-1) 将查询变为列向量。bmm 逐只股票做批量矩阵乘法，不混合不同股票。
        # Key [N,T,A] @ Query [N,A,1] → [N,T,1]，squeeze(-1) 去掉末尾单维，得到点积得分 [N,T]。
        scores = torch.bmm(self.key(history), query.unsqueeze(-1)).squeeze(-1)
        # 3. 除以 √A 控制点积尺度，再用温度调节集中程度。dim=1 沿 T 个时间步归一化。
        weights = (scores / (math.sqrt(query.size(-1)) * self.attention_temperature)).softmax(dim=1)
        # 4. Weights [N,1,T] @ Value [N,T,D] → [N,1,D] → context [N,D]，即按时间权重对 Value 求和。
        # 训练时 Dropout 随机丢弃并缩放权重，实际参与求和的权重和可能不为 1。返回的 weights 保持原值。
        context = torch.bmm(self.attention_dropout(weights).unsqueeze(1), self.value(history)).squeeze(1)

        # 5. 三种融合方式均输出 [N,D]。残差模式保留 last，并按固定系数叠加 context。
        if self.attention_fusion == "residual":
            result = last + self.attention_scale * context
        elif self.attention_fusion == "gate":
            # cat 沿特征维拼接为 [N,2D]，线性层和 sigmoid 为每只股票的每个隐藏维度生成门值 [N,D]。
            gate = self.gate(torch.cat((last, context), dim=-1)).sigmoid()
            # lerp 逐元素线性插值，等价于 (1 - gate) * last + gate * context。
            result = torch.lerp(last, context, gate)
        else:
            # replace 模式直接采用历史上下文。
            result = context

        # 6. 独立预测时 [N,D] → [N,1] → [N]，只压缩末维
        if self.fc_out is not None:
            result = self.fc_out(result).squeeze(-1)
        return (result, weights) if return_attention else result


class AttentionGRU(GRU):
    """复用 GRU 的截面训练与损失配置，默认采用 Rank IC 损失.

    loss 选择 rankic 或 mse。
    Rank IC 使用 Sigmoid 软排名。
    """

    def __init__(
        self,
        d_feat=6,
        hidden_size=64,
        num_layers=2,
        dropout=0.0,
        *,
        attention_size=None,
        attention_dropout=0.0,
        attention_temperature=1.0,
        attention_fusion="residual",
        attention_scale=0.1,
        **kwargs,
    ):
        super().__init__(d_feat=d_feat, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, **kwargs)
        # 替换原 GRU 模型为带注意力的 GRU 模型，保留原有训练和预测接口。
        self.GRU_model = AttentionGRUModel(
            d_feat,
            hidden_size,
            num_layers,
            dropout,
            attention_size=attention_size,
            attention_dropout=attention_dropout,
            attention_temperature=attention_temperature,
            attention_fusion=attention_fusion,
            attention_scale=attention_scale,
        ).to(self.device)
        # Qlib 父类已为普通 GRU 创建优化器，替换网络后须重新绑定参数。
        self.train_optimizer = type(self.train_optimizer)(self.GRU_model.parameters(), lr=self.lr)
