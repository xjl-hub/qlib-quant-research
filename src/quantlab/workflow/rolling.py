"""Qlib task preparation and strict out-of-sample stitching."""

from copy import deepcopy
from itertools import islice

import pandas as pd
from qlib.data import D
from qlib.model.ens.ensemble import RollingEnsemble
from qlib.workflow.task.gen import RollingGen

from quantlab.utils import purge_segments


def _history_start(calendar, train_start, step_len):
    pos = calendar.get_loc(train_start) - step_len + 1
    if pos < 0:
        raise ValueError("Insufficient trading history for step_len")
    return calendar[pos]


def generate_rolling_segments(
    segments: dict, *, step: int = 20, mode: str = "expanding", horizon: int = 6, step_len: int = 1
) -> tuple[list[dict], pd.Timestamp, pd.Timestamp]:
    """Return purged windows and the inclusive shared handler range, including sequence history."""
    if type(step_len) is not int or step_len < 1:
        raise ValueError("step_len must be a positive integer")
    modes = {"expanding": RollingGen.ROLL_EX, "sliding": RollingGen.ROLL_SD}
    segments = deepcopy(segments)
    calendar = pd.DatetimeIndex(D.calendar())

    # 把每个区间的起止日期对齐到数据源日历上的真实交易日。
    for name, (start, end) in segments.items():
        dates = calendar[calendar.slice_indexer(start, end)]
        if dates.empty or pd.Timestamp(end) > calendar[-1] or pd.Timestamp(start) < calendar[0]:
            raise ValueError(f"Outside available calendar: {name}")
        segments[name] = (dates[0], dates[-1])

    # 校验 train < valid < test 严格有序且不重叠。
    if not segments["train"][1] < segments["valid"][0] <= segments["valid"][1] < segments["test"][0]:
        raise ValueError("Expected ordered train, valid, test")

    first, last = segments["test"]
    expected = calendar[calendar.slice_indexer(first, last)]

    task = {"dataset": {"kwargs": {"segments": segments}}}
    if mode == "fixed":
        # 固定实验只训练一次，直接预测整个测试区间。
        tasks = [task]
        step = len(expected)
    else:
        if mode not in modes or type(step) is not int or step <= 0:
            raise ValueError("Invalid mode or rolling step")
        generator = RollingGen(step=step, rtype=modes[mode], ds_extra_mod_func=None)
        # 先截短首窗 test，避免 Qlib 越过日历最后一天探测不存在的起始日。
        segments["test"] = first, expected[min(step, len(expected)) - 1]
        tasks = [task, *islice(generator.gen_following_tasks(task, last), (len(expected) - 1) // step)]

    windows = []
    for i, window in enumerate(tasks):
        kwargs = window["dataset"]["kwargs"]
        bounds = kwargs["segments"]
        # 第 i 个窗口应负责的样本外测试区间。
        dates = expected[i * step : (i + 1) * step]
        if dates.empty or bounds["test"][0] != dates[0]:
            raise ValueError("Unexpected rolling boundary")
        bounds["test"] = (dates[0], dates[-1])
        # 按 horizon 裁剪前序区间尾部，保证标签退场不会跨越到下一个窗口。
        windows.append(purge_segments(bounds, horizon))

    if windows[-1]["test"][1] != last:
        raise ValueError("Incomplete rolling calendar")
    start = _history_start(calendar, windows[0]["train"][0], step_len)
    return windows, start, last


def generate_rolling_tasks(task: dict, *, step: int = 20, mode: str = "expanding", horizon: int = 6) -> list[dict]:
    """Attach each window to a separate Qlib task with window-specific handler and fit dates."""
    ds = task["dataset"]["kwargs"]
    step_len = ds.get("step_len", 1)
    windows, _, _ = generate_rolling_segments(
        ds["segments"], step=step, mode=mode, horizon=horizon, step_len=step_len
    )
    calendar = pd.DatetimeIndex(D.calendar())
    tasks = []
    for bounds in windows:
        window = deepcopy(task)
        kwargs = window["dataset"]["kwargs"]
        kwargs["segments"] = bounds
        handler = kwargs["handler"]["kwargs"]
        start = _history_start(calendar, bounds["train"][0], step_len)
        handler.update(start_time=start, end_time=bounds["test"][1])
        # 让处理器仅在当前窗口的训练区间内拟合。
        for key in ("shared_processors", "infer_processors", "learn_processors"):
            for processor in handler.get(key, []):
                params = processor.get("kwargs", {})
                if "fit_start_time" in params or "fit_end_time" in params:
                    params.update(fit_start_time=bounds["train"][0], fit_end_time=bounds["train"][1])

        tasks.append(window)
    return tasks


def merge_rolling_predictions(predictions: dict, *, expected_index: pd.MultiIndex) -> pd.DataFrame:
    """Reject overlaps before Qlib can silently keep the last prediction."""
    frames = list(predictions.values())
    # 每个窗口都必须产生非空的 datetime/instrument 面板。
    if not frames or any(f.empty or f.index.names != ["datetime", "instrument"] for f in frames):
        raise ValueError("Expected nonempty datetime/instrument panels")
    # 合并前检测跨窗口的重复样本。
    index = frames[0].index.append([f.index for f in frames[1:]])
    if not index.is_unique or not expected_index.is_unique:
        raise ValueError("Duplicate rolling samples")
    # 所有窗口索引的并集必须与预期的样本外样本集完全一致。
    if not index.sort_values().equals(expected_index.sort_values()):
        raise ValueError("Missing or unexpected rolling samples")
    return RollingEnsemble()(predictions)
