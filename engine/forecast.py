"""按源钟面回测持续值与训练段同星期、同槽均值。

拥堵指数由输入数据集提供。METR-LA 默认使用整个选窗定标，
只有历史同槽均值的拟合限于训练段。这是历史回测，不是实时预报。
"""

from collections import defaultdict
from datetime import timedelta
from math import isfinite, sqrt

from engine.time_utils import to_shanghai, weekday_slot_key

HORIZONS = (15, 30, 60)
METHODS = ("persistent", "hist_mean")


def _build_grid(recs, slot_minutes):
    """规则槽从首笔到末笔观测。保留空槽，同槽多笔沿用最后一笔。"""
    if not recs:
        return [], None
    values = {}
    for record in sorted(recs, key=lambda r: to_shanghai(r.timestamp)):
        ts = to_shanghai(record.timestamp).replace(second=0, microsecond=0)
        minute = ts.hour * 60 + ts.minute
        slot = ts - timedelta(minutes=minute % slot_minutes)
        value = record.congestion_index
        values[slot] = float(value) if value is not None and isfinite(value) else None
    start, end = next(iter(values)), next(reversed(values))
    step = timedelta(minutes=slot_minutes)
    return [
        values.get(start + step * i) for i in range((end - start) // step + 1)
    ], start


def _clock(ts):
    # 内部固定时区仅为承载原始钟面，不把它传给浏览器做时区换算。
    return ts.replace(tzinfo=None).isoformat(timespec="minutes")


def _calibration(dataset):
    meta = getattr(dataset, "meta", {}) or {}
    proxy = meta.get("index_proxy", {})
    days = meta.get("time_window", {}).get("days")
    if (
        days
        and proxy.get("v_free_auto_p95") is not None
        and proxy.get("v_jam_auto_p5") is not None
        and proxy.get("v_free") == proxy["v_free_auto_p95"]
        and proxy.get("v_jam") == proxy["v_jam_auto_p5"]
    ):
        return f"full_{days}_days"
    return "provided_index"


def _targets(grid, keys, history, test_start, steps):
    """起报槽和目标槽都在测试段内。某一列缺失不能使其他方法断线。"""
    for i in range(test_start + steps, len(grid)):
        samples = history.get(keys[i], ())
        yield (
            i,
            grid[i],
            grid[i - steps],
            sum(samples) / len(samples) if samples else None,
            len(samples),
        )


def _score(errors):
    n = len(errors)
    if not n:
        return None, None
    return sum(errors) / n, sqrt(sum(e * e for e in errors) / n)


def evaluate_forecast(dataset, road_id, horizons_min=HORIZONS, *, trace_horizon=None):
    """原 horizons 仍为四位小数。metrics 保留精度，按需附一个时距的逐点记录。"""
    slot = dataset.slot_minutes
    horizons = tuple(horizons_min)
    if (
        type(slot) is not int
        or slot <= 0
        or not horizons
        or any(type(m) is not int or m <= 0 or m % slot for m in horizons)
        or len(set(horizons)) != len(horizons)
    ):
        raise ValueError("horizons must be distinct positive whole slots")
    if trace_horizon is not None and (
        type(trace_horizon) is not int or trace_horizon not in horizons
    ):
        raise ValueError("trace horizon not evaluated")
    grid, start = _build_grid(
        [r for r in dataset.records if r.road_id == road_id], slot
    )
    n = len(grid)
    if n < 50:
        return {"road_id": road_id, "error": "样本不足，跳过（不编造）"}

    train_end = int(n * 0.6)
    test_start = train_end + int(n * 0.2)
    times = [start + timedelta(minutes=i * slot) for i in range(n + 1)]
    keys = [weekday_slot_key(ts, slot) for ts in times]
    history = defaultdict(list)
    for i in range(train_end):
        if grid[i] is not None:
            history[keys[i]].append(grid[i])

    phases = (
        ("train", 0, train_end),
        ("validation", train_end, test_start),
        ("test", test_start, n),
    )
    splits = [
        dict(
            phase=name,
            start_time=_clock(times[a]),
            end_time=_clock(times[b]),
            slots=b - a,
        )
        for name, a, b in phases
    ]
    calibration = _calibration(dataset)
    results, metrics, points = {}, [], []
    for minutes in horizons:
        steps = minutes // slot
        errors = {method: [] for method in METHODS}
        common = 0
        for i, observed, persistent, hist_mean, train_n in _targets(
            grid, keys, history, test_start, steps
        ):
            point = None
            if minutes == trace_horizon:
                point = dict(
                    target_time=_clock(times[i]),
                    origin_time=_clock(times[i - steps]),
                    horizon_min=minutes,
                    observed=observed,
                    train_n=train_n,
                )
                if observed is None:
                    point["observed_reason"] = "no_observation"
                points.append(point)
            for method, prediction, reason in (
                ("persistent", persistent, "no_origin"),
                ("hist_mean", hist_mean, "no_training_match"),
            ):
                error = None
                if observed is not None and prediction is not None:
                    error = abs(prediction - observed)
                    errors[method].append(error)
                if point is not None:
                    point[method] = prediction
                    point[f"{method}_abs_error"] = error
                    if prediction is None:
                        point[f"{method}_reason"] = reason
            if (
                observed is not None
                and persistent is not None
                and hist_mean is not None
            ):
                common += 1

        scores = {"steps": steps}
        same = all(len(series) == common for series in errors.values())
        for method, series in errors.items():
            mae, rmse = _score(series)
            metrics.append(
                dict(
                    horizon_min=minutes,
                    method=method,
                    mae=mae,
                    rmse=rmse,
                    n=len(series),
                    possible=max(0, n - test_start - steps),
                    common_n=common,
                    same_sample=same,
                )
            )
            scores[method] = dict(
                MAE=round(mae, 4) if series else None,
                RMSE=round(rmse, 4) if series else None,
                n=len(series),
            )
        results[f"{minutes}min"] = scores

    scale = "全选窗定标" if calibration.startswith("full_") else "沿用输入指数标尺"
    result = dict(
        road_id=road_id,
        slot_minutes=slot,
        n_train=train_end,
        n_val=test_start - train_end,
        n_test=n - test_start,
        split=f"时间顺序 60/20/20，{scale}，同槽均值仅用训练段",
        horizons=results,
        note="历史回测，时距以槽起点计。未接入实时预报。",
        source=dataset.source,
        calibration=calibration,
        splits=splits,
        metrics=metrics,
    )
    if trace_horizon is not None:
        result["points"] = points
    return result
