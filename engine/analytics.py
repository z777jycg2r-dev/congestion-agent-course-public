"""确定性分析：周度恶化排名、时段分析、异常识别。

严格遵循报告 §4 口径：
- 只比较两周都有效的「星期—时段」配对（b）。
- ΔC(r) = mean[C(r,W1,b) − C(r,W0,b)]。
- 绝对最堵排名 与 恶化幅度排名 分开给出。
- D(r) = [mean(v0) − mean(v1)] / mean(v0)，仅在 mean(v0)>0 且覆盖足够时输出。
- 异常阈值为「项目工作阈值」，不称官方等级；可比时段覆盖率报告，并做
  70% / 90% 数据保留下的排名稳定性检查。
- 长缺口不插值；缺口仅按预设规则处理或单列说明。
"""

import math
from collections import defaultdict
from operator import attrgetter

from more_itertools import map_reduce, unique_everseen

from engine.schema import index_band
from engine.time_utils import (get_windows, possible_slots, to_shanghai,
                               weekday_slot_key)


def _aggregate(records, start, end, slot_minutes):
    """按 (星期, 时间槽) 聚合为每日值：返回 key -> 该槽在窗口内的各日均值列表。"""
    # 第一层：按 日期+key 聚合（一天内同一 key 可能多条 15-min 记录）
    by_day_key = defaultdict(list)
    for r in records:
        ts = to_shanghai(r.timestamp)
        if start <= ts <= end:
            k = weekday_slot_key(ts, slot_minutes)
            by_day_key[(ts.date(), k)].append(r.congestion_index)
    # 第二层：按 key 汇总各日均值
    out = defaultdict(list)
    for (_, k), vals in by_day_key.items():
        out[k].append(sum(vals) / len(vals))
    return out


def _spearman(xs, ys):
    """最小实现：按秩的 Pearson 相关（含平局平均秩），无第三方依赖。"""
    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1  # 1-based
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    if dx == 0 or dy == 0:
        return float("nan")
    return num / (dx * dy)


def _mean(vals):
    return sum(vals) / len(vals) if vals else float("nan")


def _median(vals):
    if not vals:
        return float("nan")
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _mad(vals):
    """相对中位数的绝对偏差取算术平均。"""
    if not vals:
        return 0.0
    med = _median(vals)
    return _mean([abs(x - med) for x in vals])


def weekly_deterioration(dataset, cov_threshold=0.8):
    """返回每道路的周度恶化结果 + 全局覆盖率与稳定性。

    cov_threshold：有效配对槽需两周都出现（出现即覆盖），此处按整体
    槽覆盖率筛选；长缺口道路覆盖率会明显偏低。
    """
    windows = get_windows(dataset.cutoff)
    slot = dataset.slot_minutes
    total = possible_slots(slot)

    per_road = {}
    agg = {}  # rid -> (a1, a0, valid_keys)，供稳定性重算
    for rid, recs in map_reduce(dataset.records, attrgetter("road_id")).items():
        rname = recs[0].road_name
        a1 = _aggregate(recs, *windows["W1"], slot)
        a0 = _aggregate(recs, *windows["W0"], slot)
        valid_keys = set(a1) & set(a0)
        coverage = len(valid_keys) / total

        # 单周按本周有效槽，变化值仅使用交集。
        mean_c_w0 = _mean([_mean(values) for values in a0.values()]) if a0 else None
        mean_c_w1 = _mean([_mean(values) for values in a1.values()]) if a1 else None
        if not valid_keys:
            per_road[rid] = _empty_road(rid, rname, coverage, total)
            per_road[rid].update(mean_c_w0=mean_c_w0, mean_c_w1=mean_c_w1,
                                 band_w1=index_band(mean_c_w1) if a1 else "n/a")
            continue

        delta_c = _delta_c(a1, a0, valid_keys)

        # 速度相对下降 D(r)（仅在基准速度>0 且覆盖足够时）
        v1 = [r.speed for r in recs
              if windows["W1"][0] <= to_shanghai(r.timestamp) <= windows["W1"][1]
              and r.speed is not None]
        v0 = [r.speed for r in recs
              if windows["W0"][0] <= to_shanghai(r.timestamp) <= windows["W0"][1]
              and r.speed is not None]
        if _mean(v0) > 0 and len(v0) >= 20 and len(v1) >= 20:
            d_r = (_mean(v0) - _mean(v1)) / _mean(v0)
        else:
            d_r = None

        per_road[rid] = {
            "road_id": rid, "road_name": rname,
            "delta_c": delta_c,
            "n_valid_pairs": len(valid_keys),
            "coverage": round(coverage, 4),
            "mean_c_w1": mean_c_w1,
            "paired_w1": _mean([_mean(a1[k]) for k in valid_keys]),
            "mean_c_w0": mean_c_w0,
            "paired_w0": _mean([_mean(a0[k]) for k in valid_keys]),
            "mean_speed_w1": round(_mean(v1), 2) if v1 else None,
            "mean_speed_w0": round(_mean(v0), 2) if v0 else None,
            "D_speed": round(d_r, 4) if d_r is not None else None,
            "passes_cov": coverage >= cov_threshold,
            "band_w1": index_band(mean_c_w1),
        }
        agg[rid] = (a1, a0, valid_keys)

    # 排名（仅在通过覆盖阈值的道路中排，未通过单列）
    ranked = [v for v in per_road.values() if v["passes_cov"]]
    ranked.sort(key=lambda v: v["delta_c"], reverse=True)
    for i, v in enumerate(ranked, 1):
        v["rank_deterioration"] = i
    chronic = sorted([v for v in per_road.values() if v.get("mean_c_w1") is not None],
                     key=lambda v: v["mean_c_w1"], reverse=True)
    for i, v in enumerate(chronic, 1):
        v["rank_absolute"] = i

    stability = _rank_stability(agg)
    return {
        "windows": {k: (windows[k][0].isoformat(), windows[k][1].isoformat())
                    for k in ("W1", "W0")},
        "slot_minutes": slot,
        "cov_threshold": cov_threshold,
        "per_road": per_road,
        "ranked_deterioration": ranked,
        "ranked_absolute": chronic,
        "stability": stability,
    }


def _delta_c(a1, a0, keys):
    """ΔC = 有效配对槽上 (W1日均值 − W0日均值) 的均值。"""
    diffs = [_mean(a1[k]) - _mean(a0[k]) for k in keys if k in a1 and k in a0]
    return _mean(diffs) if diffs else float("nan")


def _rank_stability(agg, seed=7):
    """§4 稳定性：模拟保留 70% / 90% 配对槽下的 ΔC 排名 Spearman 相关性。

    做法：对每条道路确定性地随机丢弃 (1-keep) 比例的配对槽（两周丢弃
    同一批槽，保持配对），重算 ΔC，与全量 ΔC 做跨道路 Spearman 相关。
    接近 1 表示排名稳健；明显偏离说明该覆盖率下结论不可靠。
    """
    import random
    rng = random.Random(seed)
    base = {rid: _delta_c(a1, a0, vk)
           for rid, (a1, a0, vk) in agg.items()}
    out = {}
    for keep in (0.7, 0.9):
        reduced = {}
        for rid, (a1, a0, vk) in agg.items():
            vk = list(vk)
            drop_n = int(len(vk) * (1 - keep))
            keep_keys = set(rng.sample(vk, max(1, len(vk) - drop_n))) if vk else set()
            reduced[rid] = _delta_c(a1, a0, keep_keys)
        ids = [r for r in base if not math.isnan(base[r]) and not math.isnan(reduced[r])]
        rho = _spearman([base[r] for r in ids], [reduced[r] for r in ids])
        out[f"keep_{int(keep*100)}"] = {
            "n_roads": len(ids),
            "spearman_vs_full": round(rho, 4) if not math.isnan(rho) else None,
        }
    return out


def _road_list(dataset):
    return [(r.road_id, r.road_name) for r in
            unique_everseen(dataset.records, key=attrgetter("road_id"))]


def _empty_road(rid, rname, coverage, total):
    return {
        "road_id": rid, "road_name": rname, "delta_c": None,
        "n_valid_pairs": 0, "coverage": round(coverage, 4),
        "mean_c_w1": None, "mean_c_w0": None, "paired_w1": None, "paired_w0": None,
        "mean_speed_w1": None, "mean_speed_w0": None, "D_speed": None,
        "passes_cov": coverage >= 0.8, "band_w1": "n/a",
    }


def analyze_time_slots(dataset, road_ids=None, top_n=3):
    """时段分析：每条道路按小时的平均拥堵 + 峰值时段与持续时长。"""
    recs = dataset.records
    if road_ids:
        recs = [r for r in recs if r.road_id in road_ids]
    out = {}
    for rid, rname in _road_list(dataset):
        if road_ids and rid not in road_ids:
            continue
        rr = [r for r in recs if r.road_id == rid]
        by_hour = defaultdict(list)
        for r in rr:
            by_hour[to_shanghai(r.timestamp).hour].append(r.congestion_index)
        means = {h: sum(v) / len(v) for h, v in by_hour.items()}
        if not means:
            out[rid] = {"road_name": rname, "peak_hours": [], "sustained_block": None}
            continue
        ranked_hours = sorted(means, key=lambda h: means[h], reverse=True)
        peak = [(h, round(means[h], 2)) for h in ranked_hours[:top_n]]
        # 持续：连续小时均值 > 整体均值
        overall = sum(means.values()) / len(means)
        above = sorted(h for h, m in means.items() if m > overall)
        # 找最长连续段
        longest, cur, best_start = 0, 0, None
        for h in range(24):
            if h in above:
                if cur == 0:
                    seg_start = h
                cur += 1
                if cur > longest:
                    longest, best_start = cur, seg_start
            else:
                cur = 0
        out[rid] = {
            "road_name": rname,
            "overall_mean": round(overall, 2),
            "peak_hours": peak,
            "sustained_block": (best_start, (best_start + longest - 1) % 24, longest)
            if longest > 0 else None,
        }
    return out


def road_hour_heatmap(dataset, window="W1", top_n=6):
    """道路 × 24 小时拥堵热力图（确定性，不插值）。

    口径与周度恶化一致：默认取 W1（截止前最近 7 个完整自然日），
    把窗口内同一道路、同一小时的所有观测取均值 —— 是**跨日聚合**，
    不是插值；某格无观测则 mean=None 并在前端留空。

    返回可直接可视化的矩阵 + 最堵格子 + 逐路峰值小时 + 逐小时最堵道路。
    分级沿用 schema.INDEX_BANDS，仅作项目工作阈值展示，非官方等级。
    """
    windows = get_windows(dataset.cutoff)
    if window not in ("W1", "W0"):
        raise ValueError("window 只能是 W1 或 W0")
    lo, hi = windows[window]

    roads = _road_list(dataset)  # [(road_id, road_name)]
    by_cell = defaultdict(list)
    for r in dataset.records:
        ts = to_shanghai(r.timestamp)
        if lo <= ts <= hi:
            by_cell[(r.road_id, ts.hour)].append(r.congestion_index)

    matrix, observed = [], []
    for rid, rname in roads:
        row = []
        for h in range(24):
            vals = by_cell.get((rid, h))
            if vals:
                mean = sum(vals) / len(vals)
                row.append({"hour": h, "mean": mean, "n": len(vals),
                            "band": index_band(mean)})
                observed.append(mean)
            else:
                row.append({"hour": h, "mean": None, "n": 0, "band": None})
        matrix.append({"road_id": rid, "road_name": rname, "cells": row})

    # 最堵格子（按 mean 降序；并列按 road_id/h 稳定排序，保证可复现）
    cells = [{"road_id": rid, "road_name": rname, "hour": c["hour"],
              "mean": c["mean"], "band": c["band"], "n": c["n"]}
             for m in matrix for rid, rname in [(m["road_id"], m["road_name"])]
             for c in m["cells"] if c["mean"] is not None]
    top_cells = sorted(cells, key=lambda x: (-x["mean"], x["road_id"], x["hour"]))[:top_n]

    # 逐路峰值小时
    road_peak = []
    for m in matrix:
        valid = [c for c in m["cells"] if c["mean"] is not None]
        pk = max(valid, key=lambda c: (c["mean"], -c["hour"])) if valid else None
        road_peak.append({"road_id": m["road_id"], "road_name": m["road_name"],
                          "peak_hour": pk["hour"] if pk else None,
                          "peak_mean": pk["mean"] if pk else None})

    # 逐小时最堵道路
    hour_worst = []
    for h in range(24):
        col = [c for c in cells if c["hour"] == h]
        w = max(col, key=lambda c: (c["mean"], )) if col else None
        hour_worst.append({"hour": h,
                           "road_id": w["road_id"] if w else None,
                           "road_name": w["road_name"] if w else None,
                           "mean": w["mean"] if w else None} if w else
                          {"hour": h, "road_id": None, "road_name": None,
                           "mean": None})

    n_total = len(roads) * 24
    n_missing = n_total - len(cells)
    return {
        "window": {"label": window, "start": lo.isoformat(), "end": hi.isoformat(),
                   "days": 7},
        "hours": list(range(24)),
        "matrix": matrix,
        "value_min": round(min(observed), 3) if observed else None,
        "value_max": round(max(observed), 3) if observed else None,
        "top_cells": top_cells,
        "road_peak": road_peak,
        "hour_worst": hour_worst,
        "n_cells": n_total,
        "n_missing_cells": n_missing,
        "note": (f"{window} 窗口内按「道路 × 小时」跨日取均值（聚合非插值）；"
                 f"缺测格子留空。分级为项目工作阈值，非官方等级；"
                 f"拥堵指数越大越堵。"),
    }


def _robust_threshold(vals, k=3.5):
    """项目阈值尺度沿用相对中位数的平均绝对偏差。"""
    if not vals:
        return float("inf")
    s = sorted(vals)
    n = len(s)
    med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    mad = _mean([abs(x - med) for x in s])
    return med + k * 1.4826 * mad


def detect_anomalies(dataset, road_id, k=3.5, min_samples=4):
    """异常识别（项目工作阈值，非官方等级）。

    W1 同小时中位数 + k × 1.4826 × W0 同小时相对中位数的平均绝对偏差。
    样本不足时沿用该测点的全时段估计。
    参考时段太少时只报告观察，不声称统计显著。
    """
    windows = get_windows(dataset.cutoff)
    slot = dataset.slot_minutes
    recs = [r for r in dataset.records if r.road_id == road_id]

    # W0 拟合：报告要求「同星期及同时段」，但本演示仅 1 周 W0 历史，
    # 每个 (星期,时间槽) 仅 1 个日值，不足以拟合严格阈值。采用忠实折中：
    # 按「同时段(小时)」跨星期池化（每时段多个日值），保留日内节律。
    # 阈值刻度取自 W0 的离散度，中心对齐到
    # W1 同时段的 median，以剔除 W1 相对 W0 的整体趋势（趋势由 ΔC 捕获），
    # 只保留真正的突变/尖峰，避免把渐进恶化误报为异常。
    w0_hourly = defaultdict(list)
    w1_hourly = defaultdict(list)
    for r in recs:
        ts = to_shanghai(r.timestamp)
        if windows["W0"][0] <= ts <= windows["W0"][1]:
            w0_hourly[ts.hour].append(r.congestion_index)
        elif windows["W1"][0] <= ts <= windows["W1"][1]:
            w1_hourly[ts.hour].append(r.congestion_index)
    # 池化回退（某小时样本不足时）
    pooled = [x for v in w0_hourly.values() for x in v]
    factor = 1.4826
    pooled_scale = k * factor * _mad(pooled) if pooled else 0
    pooled_w1_med = _median([x for v in w1_hourly.values() for x in v]) if w1_hourly else 0
    thr = {}
    low_sample_slots = 0
    for h in set(w0_hourly) | set(w1_hourly):
        w0v, w1v = w0_hourly.get(h, []), w1_hourly.get(h, [])
        if len(w0v) < min_samples or len(w1v) < min_samples:
            thr[h] = (pooled_w1_med + pooled_scale, True)
            low_sample_slots += 1
        else:
            scale = k * factor * _mad(w0v)
            thr[h] = (_median(w1v) + scale, False)

    # W1 检测
    anomalies = []
    for r in recs:
        ts = to_shanghai(r.timestamp)
        if not (windows["W1"][0] <= ts <= windows["W1"][1]):
            continue
        key = ts.hour
        t, low = thr.get(key, (pooled_w1_med + pooled_scale, True))
        if r.congestion_index > t:
            anomalies.append({
                "timestamp": ts.isoformat(), "value": r.congestion_index,
                "threshold": round(t, 3), "band": index_band(r.congestion_index),
                "low_sample": low,
            })
    n_w1 = sum(1 for r in recs
               if windows["W1"][0] <= to_shanghai(r.timestamp) <= windows["W1"][1])
    return {
        "road_id": road_id,
        "k": k,
        "n_fit_slots": len(thr),
        "low_sample_slots": low_sample_slots,
        "n_w1_records": n_w1,
        "n_anomalies": len(anomalies),
        "anomaly_rate": round(len(anomalies) / n_w1, 4) if n_w1 else None,
        "examples": anomalies[:5],
        "note": (f"项目工作阈值（非官方等级）为 W1 同小时中位数 + {k} × {factor} × "
                 "W0 同小时相对其中位数的平均绝对偏差。只计 W1 指数严格高于上界的时段。"
                 f"任一周该小时少于 {min_samples} 个样本时，使用该测点各周全时段估计。"
                 "参考时段少，仅报告观察，不声称显著。"),
    }


def daily_profile(dataset, date=None, road_id=None):
    """指定日期一天内的拥堵变化：24 小时曲线 + 原始粒度序列 + 与 W1 周均对照。

    - 只统计该日真实存在的观测；缺测小时留空、不插值。
    - date 支持 YYYY-MM-DD / M-D / M月D日；缺省选观测最完整的一天（只看完整度，
      不看结论，防挑樱桃）。
    - 日期不在数据范围内直接返回 error + 可查范围，绝不外推或编造。
    """
    from datetime import date as _date

    recs = dataset.records
    by_day = defaultdict(lambda: defaultdict(list))
    all_dates = set()
    for r in recs:
        ts = to_shanghai(r.timestamp)
        d = ts.date()
        all_dates.add(d)
        if road_id and r.road_id != road_id:
            continue
        by_day[d][ts.hour].append(r.congestion_index)
    if not all_dates:
        return {"error": "数据集中没有任何观测"}
    lo, hi = min(all_dates), max(all_dates)

    target, raw = None, str(date).strip() if date else ""
    if raw:
        try:
            parts = [p for p in raw.replace("月", "-").replace("日", "")
                     .replace("/", "-").split("-") if p]
            if len(parts) == 3:
                target = _date(int(parts[0]), int(parts[1]), int(parts[2]))
            elif len(parts) == 2:
                target = _date(lo.year, int(parts[0]), int(parts[1]))
        except (ValueError, TypeError):
            target = None
        if target is None or target not in all_dates:
            return {"error": "数据集中没有 %s 的观测" % raw,
                    "available_range": {"start": lo.isoformat(), "end": hi.isoformat()},
                    "n_available_dates": len(all_dates),
                    "available_dates": [d.isoformat() for d in sorted(all_dates)][:20]}
    else:
        target = max(sorted(all_dates),
                     key=lambda d: sum(len(v) for v in by_day[d].values()))

    hourly = []
    for h in range(24):
        vals = by_day.get(target, {}).get(h, [])
        mean = round(sum(vals) / len(vals), 3) if vals else None
        hourly.append({"hour": h, "mean": mean, "n": len(vals),
                       "band": index_band(mean) if mean is not None else None})

    # 与 W1「同小时跨 7 天均值」对照，复用热力图口径，不另起一套定义
    hm = road_hour_heatmap(dataset, window="W1")
    w1 = defaultdict(list)
    for row in hm["matrix"]:
        if road_id and row["road_id"] != road_id:
            continue
        for c in row["cells"]:
            if c["mean"] is not None:
                w1[c["hour"]].append(c["mean"])
    for x in hourly:
        col = w1.get(x["hour"], [])
        wm = round(sum(col) / len(col), 3) if col else None
        x["w1_mean"] = wm
        x["delta_vs_w1"] = (round(x["mean"] - wm, 3)
                            if x["mean"] is not None and wm is not None else None)

    step = dataset.slot_minutes or 15
    slots = defaultdict(list)
    for r in recs:
        if road_id and r.road_id != road_id:
            continue
        ts = to_shanghai(r.timestamp)
        if ts.date() != target:
            continue
        k = (ts.hour * 60 + ts.minute) // step
        slots[k].append(r.congestion_index)
    series = [{"slot": k, "minute": k * step,
               "mean": round(sum(slots[k]) / len(slots[k]), 3)}
              for k in sorted(slots)]

    observed = [x["mean"] for x in hourly if x["mean"] is not None]
    peak = max((x for x in hourly if x["mean"] is not None),
               key=lambda x: x["mean"], default=None)
    trough = min((x for x in hourly if x["mean"] is not None),
                 key=lambda x: x["mean"], default=None)
    return {
        "date": target.isoformat(),
        "date_chosen_by": "提问指定" if raw else "观测最完整的一天（只看完整度，不看结论）",
        "available_range": {"start": lo.isoformat(), "end": hi.isoformat()},
        "n_available_dates": len(all_dates),
        "road_id": road_id,
        "hourly": hourly, "series": series, "slot_minutes": step,
        "peak": peak, "trough": trough,
        "day_mean": round(sum(observed) / len(observed), 3) if observed else None,
        "n_records": sum(len(v) for v in by_day.get(target, {}).values()),
        "n_observed_hours": len(observed),
        "note": ("%s 当日：按小时取该日真实观测均值（聚合，不插值）；虚线为 W1 窗口内"
                 "同小时跨 7 天均值，两条线口径不同。原始时间戳无时区信息、"
                 "按固定 UTC+8 偏移挂载，绝对钟点不可按数据源当地时钟解读。"
                 "分级为项目工作阈值，非官方等级。" % target.isoformat()),
    }
