# 方案 A：标签中性化（Label Neutralization）

## 1. 研究目的

在模型训练阶段剔除未来收益中由行业和风格因子解释的部分，使模型专注于学习个股特异收益，验证其能否提升指数增强策略的选股能力。

采用 **A1：等权截面回归（OLS）**，以原始 `GRU CSBatch Sigmoid` 为对照实验。

## 2. 核心原理

当前原始标签为未来5个交易日的开盘收益率：

$$
y_{i,t}=\frac{Open_{i,t+6}}{Open_{i,t+1}}-1
$$

在每个交易日，使用中证500历史成分股进行等权截面回归：

$$
y_{i,t}=\alpha_t+
\sum_{j=1}^{K-1}\beta_{j,t}^{ind}I_{i,j,t}
+\sum_{k=1}^{10}\beta_{k,t}^{style}X_{i,k,t}
+\epsilon_{i,t}
$$

其中：

- $I_{i,j,t}$ 为信号日的申万一级行业哑变量。
- $X_{i,k,t}$ 为信号日的10个风格因子暴露。
- $\epsilon_{i,t}$ 为中性化后的收益残差。

使用标准化后的残差作为训练标签：

$$
y_{i,t}^{neutral}=\operatorname{CSZScore}(\epsilon_{i,t})
$$

保持原有损失函数：

$$
\mathcal L=-\operatorname{SoftRankIC}
(\hat y_t,y_t^{neutral})
$$

实际回归前沿用现有 MAD 去极值处理。

## 3. 中性化参数

两组均对 42 个 Alpha 特征进行申万一级行业（`sw_l1`）和市值（`size`）中性化。仅 A1 实验组额外对标签进行行业及全部 10 个风格因子的联合回归。下表为标签中性化参数。

| 参数 | 配置 |
|---|---|
| 回归范围 | 中证500当日有效成分股 |
| 回归方式 | 每日独立 OLS 等权截面回归 |
| 截距项 | 包含 |
| 行业暴露 | 申万一级行业 `sw_l1` |
| 行业哑变量 | 按交易日动态生成，删除一个基准类别 |
| 风格暴露 | 聚宽全部10个风格因子 |
| 缺失暴露 | 排除对应回归样本 |
| 回归秩不足 | 跳过该截面并告警 |
| 基准权重 | 不参与回归 |
| 因子协方差 | 不使用 |
| 特异风险 | 不使用 |

风格因子包括：

```python
style_factors = [
    "beta",
    "book_to_price_ratio",
    "earnings_yield",
    "growth",
    "leverage",
    "liquidity",
    "momentum",
    "non_linear_size",
    "residual_volatility",
    "size",
]
```

## 4. 数据处理流程

使用当前 `FactorDataHandler` 的 `PTYPE_I` 独立处理模式，复用已有 `Neutralize` 处理器。两者均通过 `industry_factors="sw_l1"` 指定申万一级行业。

```text
Raw
 │
 ├── shared_processors
 │    ├── InfToNaN(feature)
 │    ├── MADWinsorize(feature)
 │    ├── CSMedianFill(feature)
 │    ├── Neutralize(feature)     ← 两组共用：申万一级行业 + 市值
 │    ├── CSZScoreNorm(feature)
 │    └── Fillna(feature)
 │
 ├── infer_processors
 │    └── DropAuxiliary（自动）
 │
 └── learn_processors
      ├── MADWinsorize(label)
      ├── Neutralize(label)       ← 核心变化
      ├── CSZScoreNorm(label)
      ├── DropnaLabel
      └── DropAuxiliary（自动）
```

核心配置：

```python
shared_processors=[
    InfToNaN(fields_group="feature"),
    MADWinsorize(fields_group="feature", n=mad_n),
    CSMedianFill(fields_group="feature"),
    Neutralize(fields_group="feature", industry_factors="sw_l1", style_factors=["size"]),
    CSZScoreNorm(fields_group="feature"),
    Fillna(fields_group="feature", fill_value=0),
]

learn_processors=[
    MADWinsorize(fields_group="label", n=mad_n),

    Neutralize(
        fields_group="label",
        industry_factors="sw_l1",
        style_factors=style_factors,
    ),

    CSZScoreNorm(fields_group="label"),
    DropnaLabel(),
]
```

## 5. 标签使用口径

| 使用场景 | 数据视图 | 标签 |
|---|---|---|
| 模型训练 | `learn` | 中性化收益 |
| 验证集早停 | `learn` | 中性化收益 |
| 模型推理 | `infer` | 不使用标签值 |
| 原始 IC / RankIC | `raw` | 原始未来收益 |
| 中性化 IC / RankIC | `learn` | 中性化收益 |
| 指数增强回测 | Qlib Exchange | 实际交易收益 |

原始收益评价作为主要比较指标，中性化收益评价作为辅助分析指标。

## 6. 实施范围

以 [00_ie500_gru_csbatch_sigmoid.ipynb](../notebooks/00_ie500_gru_csbatch_sigmoid.ipynb) 为模板，核对并完善：

`00_ie500_gru_csbatch_sigmoid_neutral.ipynb`

| 模块 | 实施内容 |
|---|---|
| `FactorDataHandler` | 复用当前实现 |
| `Neutralize` | 复用当前实现 |
| `ExposureDataLoader` | 加载行业及10个风格因子 |
| Notebook | 配置标签中性化及评价指标 |
| GRU CSBatch | 保持不变 |
| SoftRankICLoss | 保持不变 |
| EnhancedIndexingStrategy | 保持不变 |
| 风险模型数据 | 无需重新构建 |

行业和风格暴露直接读取原始历史数据，保持原有6个交易日的标签隔离机制。

## 7. 实验对照

| 配置 | GRU CSBatch Sigmoid | GRU CSBatch Sigmoid Neutral |
|---|---|---|
| 输入因子 | 42个 | 相同 |
| 序列长度 | 60日 | 相同 |
| 预测期限 | 5日 | 相同 |
| 特征中性化 | 申万一级行业 + 市值（`size`） | 相同 |
| **标签中性化** | **无** | **行业 + 10个风格因子** |
| 损失函数 | Sigmoid SoftRankIC | 相同 |
| 训练参数 | 原始配置 | 相同 |
| 指数增强策略 | 原始配置 | 相同 |

## 8. 验收标准

- 每日中性化残差与行业、风格解释变量近似正交。
- Raw 原始标签保持不变。
- Infer 和 Learn 中相同样本的特征值一致。
- 模型输入维度保持60日 × 42个因子。
- 统计中性化前后的有效样本数量。
- 保留原始收益 IC、RankIC 和指数增强绩效评价，补充中性化 IC、RankIC。

**方案 A 的唯一核心实验变量是训练及验证标签的中性化处理。**
