"""使用本地 Qlib Recorder 运行 ICIR 和 GRU 实验."""

import argparse
import hashlib
import json
import platform
import random
import subprocess
import tempfile
from contextlib import nullcontext
from copy import deepcopy
from glob import glob
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.data import D
from qlib.model.trainer import TrainerR
from qlib.workflow import R
from qlib.workflow.record_temp import PortAnaRecord, SigAnaRecord
from qlib.workflow.recorder import Recorder

from quantlab.utils import build_sample_index, return_label
from quantlab.workflow import generate_rolling_tasks, merge_rolling_predictions

ROOT = Path(__file__).resolve().parents[1]


def load_config(
    path: str | Path,
    *,
    mode: str | None = None,
    step: int | None = None,
    experiment_name: str | None = None,
) -> dict[str, Any]:
    """读取 YAML 并应用命令行对训练模式、步长和实验名称的覆盖.

    Parameters
    ----------
    path : str or Path
        YAML 配置文件路径。
    mode : str or None
        训练模式，为 None 时沿用文件配置。
    step : int or None
        滚动步长，单位为交易日，为 None 时沿用文件配置。
    experiment_name : str or None
        实验名称，为 None 时沿用文件配置。

    Returns
    -------
    config : dict
        补齐训练参数后的实验配置。
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    training = config.setdefault("training", {})
    training["mode"] = mode if mode is not None else training.get("mode", "expanding")
    training["step"] = step if step is not None else training.get("step", 20)
    if experiment_name:
        config["experiment"]["name"] = experiment_name
    return config


def prepare_tasks(config: dict[str, Any]) -> list[dict[str, Any]]:
    """组装标签表达式、数据路径和随机种子，再生成 Qlib 训练任务.

    Parameters
    ----------
    config : dict
        已解析的实验配置。

    Returns
    -------
    tasks : list of dict
        按测试区间排序的 Qlib 任务。
    """
    task = deepcopy(config["task"])
    handler = task["dataset"]["kwargs"]["handler"]["kwargs"]
    handler["raw_dir"] = str(ROOT / handler["raw_dir"])
    label = config["label"]
    handler["labels"] = {f"RET_{label['period']}D": return_label(**label)}
    if task["model"]["class"] == "GRU":
        task["model"]["kwargs"]["seed"] = config["experiment"]["seed"]
    # horizon = 标签滞后 + 持有期（交易日），用于跨窗口样本隔离。
    return generate_rolling_tasks(task, horizon=label["lag"] + label["period"], **config["training"])


def snapshot(tasks: list[dict[str, Any]], provider: Path, benchmark: str) -> dict[str, Any]:
    """记录输入分区、行情文件和运行环境，供复现实验使用.

    Parameters
    ----------
    tasks : list of dict
        按测试区间排序的 Qlib 任务。
    provider : Path
        Qlib 行情库目录。
    benchmark : str
        回测基准的 Qlib 证券代码。

    Returns
    -------
    metadata : dict
        输入文件摘要、Git 提交、Python 和依赖版本。
    """
    handler = tasks[0]["dataset"]["kwargs"]["handler"]["kwargs"]
    raw = Path(handler["raw_dir"]) / "factors"
    first = handler["start_time"].year
    last = tasks[-1]["dataset"]["kwargs"]["segments"]["test"][1].year
    factors = handler["factors"]
    files = []
    for folder in sorted(raw.glob("factor_name=*")):
        if factors == "all" or folder.name.split("=")[1] in factors:
            for year in range(first, last + 1):
                files.extend(sorted((folder / f"year={year}").rglob("*.parquet")))
    inputs = {}
    for path in files:
        with path.open("rb") as stream:
            inputs[path.relative_to(raw).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    symbols = handler["instruments"]
    if isinstance(symbols, str):
        symbols = D.list_instruments(
            D.instruments(symbols),
            handler["start_time"],
            tasks[-1]["dataset"]["kwargs"]["segments"]["test"][1],
            as_list=True,
        )
    paths = [*provider.glob("calendars/*.txt"), *provider.glob("instruments/*.txt")]
    for code in sorted(set(symbols) | {benchmark}):
        paths.extend((provider / "features" / code.lower()).glob("*.bin"))
    for path in paths:
        inputs[path.relative_to(provider).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    git = subprocess.run(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return dict(
        sha256=inputs,
        git=git.stdout.strip() or None,
        python=platform.python_version(),
        packages={k: version(k) for k in ("pyqlib", "pandas", "numpy", "mlflow", "torch")},
    )


def evaluate_signal(rec: Recorder, label: pd.DataFrame, horizon: int) -> None:
    """用测试期结束时已到期的标签评价信号，并写入记录.

    Parameters
    ----------
    rec : Recorder
        存储预测和信号评价结果的 Qlib 记录。
    label : pd.DataFrame
        收益标签面板，按日期和股票索引与合并预测逐行对齐。
    horizon : int
        标签滞后与持有期之和，单位为交易日。

    Returns
    -------
    None
        将信号指标和评价截止日期写入记录。
    """
    days = label.index.get_level_values("datetime")
    calendar = D.calendar(end_time=days.max())
    realized = label.copy()
    # 测试末尾尚未到期的 horizon 个交易日标签置空，避免引用未来结果。
    realized.loc[days.isin(calendar[-horizon:])] = np.nan
    SigAnaRecord(recorder=rec, ana_long_short=False).generate(label=realized)
    rec.set_tags(label_cutoff=str(days.max().date()))


def run_experiment(config: dict[str, Any], provider: Path, *, skip_backtest: bool = False) -> Recorder:
    """训练实验模型，校验样本外预测，并保存信号评价和可选回测.

    Parameters
    ----------
    config : dict
        已解析的实验配置。
    provider : Path
        已初始化的 Qlib 行情库目录。
    skip_backtest : bool
        为 True 时只运行信号评价。

    Returns
    -------
    rec : Recorder
        固定实验记录或滚动实验的汇总记录。
    """
    # 1. 生成固定或滚动训练任务，并固定随机种子。
    tasks = prepare_tasks(config)
    exp = config["experiment"]
    seed = exp["seed"]
    random.seed(seed)
    np.random.seed(seed)
    name = exp["name"]
    model = config["task"]["model"]["class"]
    if model == "GRU":
        import torch

        torch.set_num_threads(4)
    # 2. 记录运行筛选标签与输入数据快照。
    mode = config["training"]["mode"]
    fixed = mode == "fixed"
    tags = dict(run_group_id=uuid4().hex, mode=mode, model=model)
    metadata = snapshot(tasks, provider, config["portfolio_analysis"]["backtest"]["benchmark"])
    # 3. 用 TrainerR 逐窗口训练并保存模型与信号。
    trainer = TrainerR(experiment_name=name)
    records = trainer.train(tasks)
    trainer.end_train(records)
    # 4. 读取各窗口预测与标签，并核对样本覆盖。
    windows, preds, labels = [], {}, {}
    for i, (task, rec) in enumerate(zip(tasks, records, strict=True)):
        ds = task["dataset"]["kwargs"]
        bounds = ds["segments"]
        rec.set_tags(**tags, role="fixed" if fixed else "window", window=i)
        windows.append(dict(recorder_id=rec.id, segments=bounds))
        preds[i] = rec.load_object("pred.pkl").sort_index()
        labels[i] = rec.load_object("label.pkl").sort_index()
        expected = build_sample_index(ds["handler"]["kwargs"]["instruments"], *bounds["test"])
        if not preds[i].index.equals(expected) or not labels[i].index.equals(expected):
            raise ValueError(f"Unexpected prediction or label coverage in window {i}")
    # 5. 以完整测试区间为预期样本，严格拼接各窗口预测与标签。
    settings = config["task"]["dataset"]["kwargs"]
    expected = build_sample_index(settings["handler"]["kwargs"]["instruments"], *settings["segments"]["test"])
    pred = merge_rolling_predictions(preds, expected_index=expected)
    label = pd.concat(labels.values()).sort_index()
    # 6. 固定模式复用训练记录；滚动模式新建汇总记录保存合并结果。
    # 重新打开已完成的运行可能与非可变的 MLflow 命令参数冲突，因此固定模式不新开运行。
    with nullcontext() if fixed else R.start(experiment_name=name):
        rec = records[0] if fixed else R.get_recorder()
        if not fixed:
            rec.save_objects(**{"pred.pkl": pred, "label.pkl": label})
        # 7. 保存配置、窗口与快照产物，完成信号评价，可选组合回测。
        with tempfile.TemporaryDirectory() as tmp:
            for file, data in (("config.yaml", config), ("windows.json", windows), ("snapshot.json", metadata)):
                path = Path(tmp) / file
                path.write_text(
                    yaml.safe_dump(data, sort_keys=False)
                    if file.endswith("yaml")
                    else json.dumps(data, default=str, indent=2),
                    encoding="utf8",
                )
                rec.log_artifact(str(path))
        evaluate_signal(rec, label, config["label"]["lag"] + config["label"]["period"])
        if not skip_backtest:
            portfolio = deepcopy(config["portfolio_analysis"])
            exchange = portfolio["backtest"]["exchange_kwargs"]
            exchange["codes"] = sorted(pred.index.get_level_values("instrument").unique())
            exchange["limit_threshold"] = tuple(exchange["limit_threshold"])
            PortAnaRecord(recorder=rec, config=portfolio).generate()
        rec.set_tags(**tags, role="fixed" if fixed else "summary", backtest=str(not skip_backtest))
    # 8. 输出运行入口信息，便于定位 MLflow 记录。
    print(name, mode, rec.id, flush=True)
    return rec


def main() -> None:
    """解析命令行参数，并依次运行匹配的实验配置.

    Returns
    -------
    None
        执行实验并在终端输出记录 ID。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--mode", choices=["fixed", "expanding", "sliding"])
    parser.add_argument("--step", type=int)
    parser.add_argument("--experiment-name")
    parser.add_argument("--provider-uri", type=Path, default=ROOT / "data/qlib")
    parser.add_argument("--skip-backtest", action="store_true")
    args = parser.parse_args()
    paths = []
    for pattern in args.config:
        matches = sorted(glob(pattern))
        if not matches:
            parser.error(f"No matching configuration: {pattern}")
        paths.extend(matches)
    provider = args.provider_uri.resolve()
    qlib.init(provider_uri=str(provider), region="cn", kernels=1)
    # Qlib 在 Windows 下的文件锁使用未经百分号解码的 URI 路径，因此直接拼接本地路径。
    with R.uri_context("file:" + (ROOT / "mlruns").as_posix()):
        for path in dict.fromkeys(paths):
            config = load_config(path, mode=args.mode, step=args.step, experiment_name=args.experiment_name)
            run_experiment(config, provider, skip_backtest=args.skip_backtest)


if __name__ == "__main__":
    main()
