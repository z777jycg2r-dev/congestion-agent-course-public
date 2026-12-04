"""预测最小对照（报告 §4「最小模型对照」）。

必做基线：持续值预测 + 历史同周期均值。
- 按时间顺序划分 训练/验证/测试（绝不把未来数据用于训练或归一化）。
- 实际预测跨度服从原始采样间隔：数据 15 分钟粒度，故 15/30/60 分钟
  分别对应 1/2/4 步。
- 报告 MAE / RMSE（低速接近零时 MAPE 失真，不单独使用）。
"""

from collections import defaultdict
from datetime import timedelta

from engine.time_utils import to_shanghai, weekday_slot_key


def _build_grid(recs, slot_minutes):
    """把观测重排到规则时间网格（缺失槽为 None，避免插值造假）。"""
    if not recs:
        return [], None
    recs = sorted(recs, key=lambda r: to_shanghai(r.timestamp))
    slots = []
    for r in recs:
        ts = to_shanghai(r.timestamp).replace(second=0, microsecond=0)
        slot_start = ts - timedelta(minutes=ts.minute % slot_minutes)
        slots.append((slot_start, r.congestion_index))
    start = slots[0][0]
    end = slots[-1][0]
    valmap = {}
    for s, v in slots:
        valmap[s] = v  # 同槽多条取最后一条（演示数据每槽唯一）
    grid, t = [], start
    while t <= end:
        grid.append(valmap.get(t))  # 缺失=None，绝不插值
        t += timedelta(minutes=slot_minutes)
    return grid, start


def evaluate_forecast(dataset, road_id, horizons_min=(15, 30, 60)):
    """对单条道路评估持久值与历史同周期均值基线。"""
    slot = dataset.slot_minutes
    recs = [r for r in dataset.records if r.road_id == road_id]
    grid, start = _build_grid(recs, slot)
    n = len(grid)
    if n < 50:
        return {"road_id": road_id, "error": "样本不足，跳过（不编造）"}

    # 时间顺序切分：训练 60% / 验证 20% / 测试 20%
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    train = grid[:n_train]
    val_end = n_train + n_val
    test = grid[val_end:]

    # 训练期 (星期,槽)->值列表，用于历史同周期均值（仅训练数据拟合）
    hist = defaultdict(list)
    for i, v in enumerate(train):
        if v is None:
            continue
        ts = start + timedelta(minutes=i * slot)
        hist[weekday_slot_key(ts, slot)].append(v)

    def hist_mean(key):
        vals = hist.get(key)
        return sum(vals) / len(vals) if vals else None

    results = {}
    for h_min in horizons_min:
        h = max(1, h_min // slot)  # 步数
        err_p, err_h = [], []
        for i in range(val_end + h, n):
            truth = grid[i]
            if truth is None:
                continue
            # 持久值：h 步之前的值
            pv = grid[i - h]
            # 历史同周期：目标时刻的 (星期,槽) 在训练期的均值
            ts = start + timedelta(minutes=i * slot)
            hm = hist_mean(weekday_slot_key(ts, slot))
            if pv is not None:
                err_p.append(abs(pv - truth))
            if hm is not None:
                err_h.append(abs(hm - truth))
        results[f"{h_min}min"] = {
            "steps": h,
            "persistent": _err_metrics(err_p),
            "hist_mean": _err_metrics(err_h),
        }
    return {
        "road_id": road_id,
        "slot_minutes": slot,
        "n_train": n_train, "n_val": n_val, "n_test": len(test),
        "split": "时间顺序 60/20/20，归一化与阈值仅用训练期",
        "horizons": results,
        "note": "基线与最小对照；未接入 LibCity/图模型（扩展项）。",
    }


def _err_metrics(errs):
    if not errs:
        return {"MAE": None, "RMSE": None, "n": 0}
    mae = sum(errs) / len(errs)
    rmse = (sum(e * e for e in errs) / len(errs)) ** 0.5
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "n": len(errs)}
