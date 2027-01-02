# Qlib Quant Research · A 股多因子研究

基于 [Microsoft Qlib](https://github.com/microsoft/qlib) 的 A 股多因子研究项目。以中证 500 历史成分为主要研究范围，以 ICIR 因子加权为基线，比较原生 GRU 和按日截面训练的 GRU，并探索 AttentionGRU、HIST 与指数增强策略。

[架构设计图](#架构设计图) · [架构目录](#架构目录) · [研究入口](#研究入口)

## 架构设计图

```mermaid
flowchart TD
    raw[("本地 Parquet 数据")]
    builder["数据构建 · build_qlib_data.py"]
    market[("Qlib 行情库 · 日历、行情与历史成分")]
    risk[("日度风险数据 · 按股票池组织")]

    config["YAML 实验配置"] --> cli["命令行 · run_experiment.py"]
    nb["Notebook 研究实验"]

    raw -->|行情、日历、指数成分| builder
    raw -->|行业、风格与特异收益| builder
    builder --> market
    builder -->|独立构建| risk

    raw -->|因子与可选暴露| dataset["QuantLab 样本构建与预处理"]
    market --> dataset
    dataset -.-> analysis["独立因子分析"]
    dataset --> train["模型训练与预测"]
    cli --> windows["固定或滚动窗口"]
    nb --> windows
    windows --> train
    train --> signals["校验并合并样本外预测"]

    signals --> evaluation["信号评价 · IC 与 Rank IC"]
    signals --> topk["TopK 策略回测"]
    signals --> enhanced["指数增强回测 · Notebook"]
    market --> topk
    market --> enhanced
    risk --> enhanced

    evaluation --> results["实验结果"]
    topk --> results
    enhanced --> results
    results -->|命令行| records[("Qlib Recorder · mlruns")]
    results -->|交互式研究| report["Notebook 图表与预测文件"]
```

- **数据层**从 `data/raw/` 接入本地 Parquet。行情构建产物和可选的日度风险数据位于 `data/qlib/`，训练用因子仍从原始分区读取。
- **研究层**由 QuantLab 提供样本对齐、截面预处理、模型和窗口编排。命令行使用 YAML 配置，Notebook 在各自文件中定义实验参数。项目内模型的 `loss="rankic"` 统一使用 Sigmoid 软排名。
- **评价层**基于合并后的样本外预测评估选股信号并连续回测。命令行实验写入 Qlib Recorder，指数增强 Notebook 还可读取按股票池构建的风险数据。

## 架构目录

```text
qlib-quant-research/
├── configs/experiments/       # ICIR 与截面 GRU（Rank IC）命令行配置
├── notebooks/                 # 基线、Rank IC 对照、指数增强及模型扩展实验
├── scripts/
│   ├── build_qlib_data.py     # 构建与校验行情库、按股票池构建风险数据
│   └── run_experiment.py      # 执行 YAML 实验并保存 Qlib 记录
├── src/quantlab/
│   ├── data/                  # 原始数据读取、行情库构建、样本与概念数据处理
│   ├── factors/               # 单因子分析、指标与图表
│   ├── models/                # ICIR、等权、截面 GRU、AttentionGRU、HIST 与损失
│   ├── strategies/            # TopK 组合策略
│   ├── workflow/              # 窗口生成与样本外预测合并
│   └── utils/                 # 证券代码、样本索引与收益标签
├── docs/                      # 标签中性化与 HIST 多周期预测方案
├── data/                      # 本地数据与产物
│   ├── raw/                   # 输入 Parquet
│   ├── qlib/                  # 生成的 Qlib 行情库及可选 riskmodel/ 子目录
│   └── processed/pred/        # 部分 Notebook 导出的预测
├── mlruns/                    # 命令行实验记录
├── Dockerfile                 # 容器环境
├── compose.yaml               # 数据准备与研究服务
└── pyproject.toml             # Python 3.12、依赖与开发配置
```

## 研究入口

| 研究方向 | Notebook | 命令行配置 |
| --- | --- | --- |
| ICIR 加权基线 | [ICIR 因子加权](notebooks/01_icir.ipynb) | [icir.yaml](configs/experiments/icir.yaml) |
| Rank IC 对照 | [原生 GRU](notebooks/03_gru_rankic.ipynb)、[截面 GRU](notebooks/03_gru_csbatch_rankic.ipynb) | [gru.yaml](configs/experiments/gru.yaml) |
| MSE 对照 | [原生 GRU](notebooks/03_gru_mse.ipynb)、[截面 GRU](notebooks/03_gru_csbatch_mse.ipynb) | — |
| 树模型 | [LightGBM](notebooks/02_lightgbm.ipynb) | — |
| 指数增强 | [ICIR](notebooks/00_ie500_icir.ipynb)、[截面 GRU](notebooks/00_ie500_gru_csbatch_rankic.ipynb)、[AttentionGRU](notebooks/00_ie500_att_gru_csbatch_rankic.ipynb) | — |
| 标签中性化 | [截面 GRU](notebooks/00_ie500_gru_csbatch_rankic_neutral.ipynb) | — |
| HIST 概念对照 | [行业概念](notebooks/00_ie500_hist_ind_rankic.ipynb)、[行业与风格概念](notebooks/00_ie500_hist_ind_style_rankic.ipynb) | — |

命令行的两组实验默认各训练一次，使用同一套中证 500 股票池、标签、样本区间和回测配置。

```powershell
python scripts/run_experiment.py --config configs/experiments/icir.yaml configs/experiments/gru.yaml
```

## 作者与许可证

作者为 XIAOJIE LIU。项目代码采用 [MIT 许可证](LICENSE)。
