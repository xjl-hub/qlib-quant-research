# 方案 C：HIST 多周期预测

共享一个 HIST 主干，独立预测未来 1、5、20 个交易日的收益排名。训练时三个任务共同更新主干，推理时融合三个周期的得分，沿用 Top50 选股和 5 日调仓。

## 1. 网络结构

```text
因子窗口 [N, 20, 42] + 当日行业矩阵 [N, K]
                    ↓
     GRU → 行业概念 → 隐藏概念 → 个股残差
                    ↓
       三个分支的预测特征相加 [N, 42]
                    ↓
              Linear(42, 3)
          ↙         ↓         ↘
       1D 得分    5D 得分    20D 得分
```

保留原有双重残差结构。将 `fc_out` 从 `Linear(42, 1)` 改为 `Linear(42, 3)`，等价于三个独立线性预测头，仅增加 86 个参数。输出保持 `[N, 3]`，列顺序固定为 `[1D, 5D, 20D]`。

## 2. 标签与样本

在交易日 t 生成信号，下一交易日开盘买入。复用 `return_label(period=h, lag=1, price="open")` 生成三列标签。

| 周期 | 标签 | Qlib 表达式 |
|---|---|---|
| 1D | RET_1D | `Ref($open, -2) / Ref($open, -1) - 1` |
| 5D | RET_5D | `Ref($open, -6) / Ref($open, -1) - 1` |
| 20D | RET_20D | `Ref($open, -21) / Ref($open, -1) - 1` |

- 训练批次为 `[N, 20, 45]`。前 42 列为时序因子，最后一个时间步的后三列为标签。按名称核对周期顺序。
- 保留完整日截面建图，禁用 `DropnaLabel`。每个周期独立过滤无效标签，避免长周期标签缺失影响短周期训练。
- 滚动训练按最长标签设置 `horizon = lag + max(periods) = 21`，防止训练或验证标签跨入下一分段。

## 3. 联合训练

每个周期独立计算当日截面损失 `L_h = 1 - SoftRankIC(pred_h, label_h)`，复用 `SoftRankICLoss`。三个损失加权后统一反向传播。

$$
L = 0.25 L_{1d} + 0.50 L_{5d} + 0.25 L_{20d}
$$

若某周期有效样本不足两只或标签无差异，跳过该任务并重新归一化剩余权重。所有任务均无效时跳过当天。

## 4. 得分融合与评价

对每个预测头分别做当日截面 ZScore 标准化，标准差下限设为 `1e-8`。加权输出每只股票的最终得分。

$$
Score = 0.20 Z_{1d} + 0.50 Z_{5d} + 0.30 Z_{20d}
$$

以验证集上融合得分与未来 5 日收益的日均 Rank IC 作为早停指标。Recorder 将融合得分保存为 `pred.pkl`，另存三个预测头的原始得分为 `pred_horizons.pkl`，便于复用同一组预测比较融合方式。

## 5. 建议配置

以下为拟新增的配置字段和实验初值。训练权重控制各任务对参数更新的影响，融合权重控制最终排序，两者独立设置。

```yaml
label:
  price: open
  lag: 1
  periods: [1, 5, 20]
  primary_period: 5

task:
  model:
    kwargs:
      d_feat: 42
      hidden_size: 42
      num_layers: 2
      horizons: [1, 5, 20]
      loss: sigmoid
      temperature: 0.1
      loss_weights: [0.25, 0.50, 0.25]
      score_weights: [0.20, 0.50, 0.30]
      score_normalization: zscore
```
