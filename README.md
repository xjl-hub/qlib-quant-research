# Qlib Quant Research · A 股多因子研究

基于 [Microsoft Qlib](https://github.com/microsoft/qlib) 的 A 股研究项目。用同一套中证 500 历史成分、收益标签和交易规则，比较 ICIR 加权、LightGBM 和 GRU 的选股表现。

[快速开始](#快速开始) · [研究示例](#研究示例) · [项目架构](#项目架构) · [项目目录结构](#项目目录结构) · [使用帮助](#使用帮助)

## 核心功能

- **数据接入**：将本地行情、交易日历和历史指数成分转换为 Qlib 数据，按需读取 Parquet 因子。
- **因子分析**：进行截面预处理、行业与风格中性化，用 IC、Rank IC 和多空收益检查因子表现。
- **模型比较**：支持固定训练、扩展窗口和滑动窗口，可逐窗检查模型与样本外预测。
- **组合回测**：合并样本外评分，在同一账户中连续执行 TopK 策略，比较扣费后超额收益、回撤与换手。

## 快速开始

> [!IMPORTANT]
> 仓库不包含行情和因子数据。运行实验需要本地数据，默认配置的训练期从 2019 年开始，测试期为 2024-10-01 至 2026-12-17。

### 1. 安装项目

在支持 Conda 的终端中进入仓库根目录。已有 Python 3.12 的 `qlib` 环境时，跳过第一条命令。

```powershell
conda create -n qlib python=3.12 pip -y
conda activate qlib
python -m pip install -e .
```

[pyproject.toml](pyproject.toml) 声明了项目依赖，包含 Qlib 0.9.7 和 `ipykernel`。需要 pytest 和 Ruff 时，将最后一条命令换为 `python -m pip install -e ".[dev]"`。

### 2. 准备数据

将分区 Parquet 文件放在 `data/raw/` 下。目录名和用途如下。

| 子目录 | 内容 |
| --- | --- |
| `calendars/`、`bars/` | 交易日历、股票日行情及交易状态 |
| `index_bars/`、`index_components/` | 指数日行情、历史成分及权重 |
| `factors/` | 按因子名和年份分区的因子值 |
| `industries/` | 行业分类 |
| `style_factor_exp/` | 风格因子暴露 |
| `style_factor_returns/` | 风格与行业因子收益率 |
| `style_factor_cov/` | 风格与行业因子协方差矩阵 |
| `specific_returns/` | 股票特质收益率 |

首次使用时运行以下命令，构建并校验 `data/qlib/` 行情库。已有完整行情库时跳过此步，训练仍需保留 `data/raw/factors/`。

```powershell
python scripts/build_qlib_data.py --verify
```

行情库的内容：

- `calendars/`：`day.txt`（有行情的交易日）与 `day_future.txt`（含未来交易日，供预测对齐）；
- `instruments/`：`all.txt`（股票行情覆盖区间）、`indices.txt` 与 `csi300.txt` / `csi500.txt` / `csi1000.txt` / `csi_all.txt`（历史成分区间）；
- `features/<instrument>/`：每只股票与每个指数的日线 bin，字段固定为 `open`、`high`、`low`、`close`、`volume`、`amount`、`vwap`（对应 raw 的 `avg`）、`high_limit`、`low_limit`、`paused`、`factor`，另含指数成分权重 bin（`<index>_weight.day.bin`）；
- `manifest.json`：记录构建参数（`adjust_type`、股票与指数范围）、日历区间和已完成步骤。

`factor` 的取值：`pre` / `post` 复权行情与指数恒为 1，`none` 未复权行情写入 raw 的逐日 `factor` 列。Qlib 依赖该字段按 `trade_unit`（100 股）取整。

构建按 `calendar` → `instruments` → `quotes` → `weights` 四步执行，`--verify` 会在构建完成后用 Qlib 回读产物并与 raw 数据逐项比对。常用参数：

| 参数 | 说明 |
| --- | --- |
| `--target` | `all`或单步：`calendar` / `instruments` / `quotes` / `weights`；单步重建需与 `manifest.json` 的参数一致 |
| `--adjust-type` | 选择 `bars/` 的复权分区：`pre`（默认）/ `post` / `none` |
| `--symbols`、`--indices` | 限定股票与指数范围，默认全部 |
| `--start-time`、`--end-time` | 限定构建日期范围 |
| `--verify` | 构建后校验：Qlib 回读日历、成分池、行情字段与表达式、指数权重 |

例如只重建行情 bin（不重算日历、成分与权重）：

```powershell
python scripts/build_qlib_data.py --target quotes
```

### 3. 运行基线并查看结果

```powershell
python scripts/run_experiment.py --config configs/experiments/icir_weight.yaml
```

运行结束后，终端会打印实验名、训练模式和记录 ID。用该 ID 在 `mlruns/` 中定位实验记录。默认滚动实验的汇总记录包含合并预测、信号指标和组合日报，各窗口的模型保存在对应的训练记录中。

## 研究示例

| 模型 | Notebook | 命令行配置 |
| --- | --- | --- |
| ICIR 加权 | [查看因子方向与权重](notebooks/01_icir_weight.ipynb) | [icir_weight.yaml](configs/experiments/icir_weight.yaml) |
| LightGBM | [查看训练指标与特征增益](notebooks/02_lightgbm.ipynb) | [lightgbm.yaml](configs/experiments/lightgbm.yaml) |
| GRU（Rank IC） | [查看时序预测](notebooks/03_gru_rankic.ipynb) | — |
| 截面 GRU（Rank IC） | [查看截面训练](notebooks/03_gru_csbatch_rankic.ipynb) | — |

**交互式研究**使用 `qlib` 内核。首次配置时，在已激活的环境中运行以下命令，然后在 Jupyter 或 VS Code 中选择 `qlib`。Notebook 独立设置参数，修改 YAML 不会改变示例。

```powershell
python -m ipykernel install --user --name qlib --display-name qlib
```

**批量比较**可用一条命令依次运行三份配置。默认每 60 个交易日重新训练，每 5 个交易日等权配置评分最高的 50 只股票。只评价信号时可追加 `--skip-backtest`。

```powershell
python scripts/run_experiment.py --config "configs/experiments/*.yaml"
```

## 项目架构

[QuantLab](src/quantlab/) 负责数据接入、因子分析、滚动窗口和选股策略。命令行实验通过 Qlib 训练模型、评价信号并记录回测结果。单因子分析可独立运行。

行情库由[数据构建模块](src/quantlab/data/builder.py)从 `data/raw/` 生成：`schema` 定义存储契约与 bin 编码，`converter` 做 raw 表到存储形态的纯转换，`builder` 负责编排、写盘与校验，`reader` 读取 raw Parquet。

```mermaid
flowchart TD
    market["行情、日历与历史成分"] -->|构建| store[("Qlib 行情库")]
    store --> data["样本对齐与因子预处理"]
    factors[("Parquet 因子库")] -->|按需读取| data
    data --> analysis["单因子分析"]
    data --> train["模型训练 · ICIR / LightGBM / GRU"]
    config["YAML 实验配置"] -.->|模型与训练窗口| train
    train --> pred["校验并合并样本外预测"]
    train -->|各窗口模型| records[("Qlib Recorder · mlruns")]
    pred --> signal["信号评价 · IC / Rank IC"]
    pred --> portfolio["TopK 选股与连续回测"]
    signal --> records
    portfolio --> records
```

## 项目目录结构

```text
qlib-quant-research/
├── configs/experiments/  # 模型、训练窗口与回测配置
├── notebooks/            # 可独立运行的研究示例
├── scripts/
│   ├── build_qlib_data.py  # 构建本地 Qlib 行情库
│   └── run_experiment.py   # 运行一个或多个 YAML 实验
├── src/quantlab/         # 项目核心代码
│   ├── data/             # 数据接入：存储契约、转换、构建、读取与预处理
│   ├── factors/          # 因子评价与可视化
│   ├── models/           # ICIR 与等权因子模型
│   ├── strategies/       # TopK 选股策略
│   ├── workflow/         # 滚动训练与预测合并
│   └── utils/            # 证券代码、样本与收益标签
└── pyproject.toml        # 项目依赖与构建配置
```

## 使用帮助

- **数据加载失败**：对照[读取器](src/quantlab/data/reader.py)和[构建器](src/quantlab/data/builder.py)检查分区名、字段和日期覆盖范围。`--verify` 会先构建再校验。
- **重建某一步**：`--target calendar` / `instruments` / `quotes` / `weights`，参数须与 `manifest.json` 一致，且 `weights` 依赖 `instruments` 已构建。
- **GRU 历史不足或维度不匹配**：为首个训练日预留 19 个交易日的历史，并将 `d_feat` 设为实际输入因子数，默认 42。
- **查看命令参数**：运行 `python scripts/build_qlib_data.py --help` 或 `python scripts/run_experiment.py --help`。
- **运行测试**：先 `python -m pip install -e ".[dev]"` 安装 pytest 与 Ruff，再运行 `python -m pytest`（当前覆盖行情库构建与校验用例）。

## 作者与许可证

作者为 XIAOJIE LIU。项目代码采用 [MIT 许可证](LICENSE)。
