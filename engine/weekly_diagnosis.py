"""用 METR-LA 原始钟面上相邻两周的配对小时均速，衡量最近道路附近的降速。"""

import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import h5py
import numpy as np

_DATA = Path(__file__).resolve().parents[1] / "data"
_SPEEDS = _DATA / "METR-LA.h5"
_ROADS = _DATA / "metr_la_tsl" / "nearest_roads.json"
_PER_HOUR = 12  # METR-LA 每五分钟一条
_PER_DAY = 24 * _PER_HOUR
_MIN_SAMPLES = 10
_MIN_COVERAGE = 0.60


def _window(clock):
    """返回连续 14 个自然日的起点和原始行位置。完整日按时间轴判断，不按车速挑周。"""
    steps = np.diff(clock)
    if not steps.size or np.any(steps <= 0):
        raise ValueError("METR-LA 时间轴必须严格递增")
    # 常见 HDF5 打包使用秒、毫秒、微秒或纳秒。只接受对齐的五分钟采样。
    step = int(steps.min())
    if step not in (300, 300_000, 300_000_000, 300_000_000_000) or np.any(clock % step):
        raise ValueError("METR-LA 时间轴未按五分钟对齐")
    slots = clock // step
    days, counts = np.unique(slots // _PER_DAY, return_counts=True)
    complete = days[counts == _PER_DAY]
    if not complete.size:
        raise ValueError("METR-LA 缺少完整自然日")
    first_day = int(complete[-1]) - 13
    start = first_day * _PER_DAY
    if start < slots[0]:
        raise ValueError("METR-LA 不足连续 14 个自然日")
    lo, hi = np.searchsorted(slots, [start, start + 14 * _PER_DAY])
    return date(1970, 1, 1) + timedelta(days=first_day), lo, hi, slots[lo:hi] - start


def _paired_hours(start_hour, end_hour):
    """只读目标两周的全列矩阵。返回 (周, 星期偏移, 小时, 测点) 的均速和有效读数。"""
    with h5py.File(_SPEEDS, "r") as source:
        group = next(
            (
                source[k]
                for k in ("df", "data", "speed")
                if k in source and "block0_values" in source[k]
            ),
            None,
        )
        if group is None:
            raise ValueError("未找到 METR-LA 速度矩阵")
        matrix = group["block0_values"]
        labels = group["block0_items" if "block0_items" in group else "axis0"][:]
        ids = [s.decode() if isinstance(s, bytes) else str(s) for s in labels]
        clock = group["axis1"][:]
        if (
            not ids
            or len(set(ids)) != len(ids)
            or matrix.shape != (len(clock), len(ids))
        ):
            raise ValueError("METR-LA 测点编号重复或矩阵与坐标轴不匹配")
        first, lo, hi, positions = _window(clock)
        raw = matrix[lo:hi]

    # 内部缺行留空，避免后面的时间错位。每一周的日期索引相差恰好七天。
    if len(raw) != 14 * _PER_DAY:
        aligned = np.zeros((14 * _PER_DAY, len(ids)), dtype=raw.dtype)
        aligned[positions] = raw
        raw = aligned
    samples = raw.reshape(2, 7, 24, _PER_HOUR, len(ids))[:, :, start_hour:end_hour]
    valid = np.isfinite(samples) & (samples > 0)
    counts = valid.sum(axis=3)
    totals = samples.sum(axis=3, where=valid, dtype=np.float64)
    paired = (counts >= _MIN_SAMPLES).all(axis=0)
    # 两侧同时去掉未配对的分子和分母。下游按有效测点小时等权，不按原始读数加权。
    counts[:, ~paired] = 0
    means = np.divide(totals, counts, out=np.zeros_like(totals), where=paired)
    return first, ids, means, counts


def _summary(means, counts):
    """对同一组测点小时配对求均值，覆盖率分母保留未配对的格子。"""
    paired = counts[0] > 0
    pairs = int(paired.sum())
    previous, current = (float(x.sum()) / pairs if pairs else None for x in means)
    return {
        "previous": previous,
        "current": current,
        "drop": previous - current if pairs else None,
        "pairs": pairs,
        "expected_pairs": paired.size,
        "coverage": pairs / paired.size,
        "previous_samples": int(counts[0].sum()),
        "current_samples": int(counts[1].sum()),
    }


def _peak(hourly, first, means, counts):
    # hourly 以钟点升序生成，同降幅选较早的合格小时。
    best = max((h for h in hourly if h["eligible"]), key=lambda h: h["drop"])
    index = best["hour"] - hourly[0]["hour"]
    daily = []
    for day in range(7):
        row = _summary(means[:, day, index], counts[:, day, index])
        if row["pairs"]:
            previous_date = first + timedelta(days=day)
            daily.append(
                dict(
                    previous_date=previous_date.isoformat(),
                    current_date=(previous_date + timedelta(days=7)).isoformat(),
                    **row,
                )
            )
    return dict(
        **best,
        days_down=sum(row["drop"] > 0 for row in daily),
        days_total=len(daily),
        daily=daily,
    )


def weekly_diagnosis(*, start_hour=0, end_hour=24) -> dict:
    """按 [start_hour, end_hour) 重算道路排名及峰值，日期范围含首尾。

    sites 是有配对的去重测点数 (int)，mapped_sites 是覆盖率分母中的全部测点数。
    道路总体纳入所选时段内所有有效配对。道路入榜和小时参选峰值各自检查覆盖率。
    保留持平和改善的合格道路，只有 drop > 0 表示降速。峰值按日比较同组测点，
    days_total 只计有配对的日期，days_down 只计该日均速严格下降的日期。
    """
    if (
        type(start_hour) is not int
        or type(end_hour) is not int
        or not 0 <= start_hour < end_hour <= 24
    ):
        raise ValueError("请使用整数小时，要求 0 <= start_hour < end_hour <= 24")

    first, ids, means, counts = _paired_hours(start_hour, end_hour)
    mapping = json.loads(_ROADS.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not isinstance(mapping.get("by_sensor"), dict):
        raise ValueError("Invalid nearest-road mapping")  # noqa: TRY004
    by_sensor = mapping["by_sensor"]
    if any(
        not isinstance(x, dict) or not isinstance(x.get("name", ""), str)
        for x in by_sensor.values()
    ):
        raise ValueError("Invalid road label")
    groups = defaultdict(list)
    unmapped = []
    for column, sid in enumerate(ids):
        name = by_sensor.get(sid, {}).get("name")
        if name:
            groups[name].append(column)
        else:
            unmapped.append(sid)
    if not groups:
        raise ValueError("METR-LA 测点与最近道路映射无交集")

    roads, excluded = [], []
    for name, columns in groups.items():
        speeds, readings = means[..., columns], counts[..., columns]
        used = (readings[0] > 0).any(axis=(0, 1))
        road = dict(
            name=name,
            sites=int(used.sum()),
            mapped_sites=len(columns),
            site_ids=[ids[i] for i, active in zip(columns, used) if active],
            **_summary(speeds, readings),
        )
        if road["coverage"] < _MIN_COVERAGE:
            excluded.append(road)
            continue
        hourly = []
        for index, hour in enumerate(range(start_hour, end_hour)):
            row = _summary(speeds[:, :, index], readings[:, :, index])
            hourly.append(
                dict(hour=hour, eligible=row["coverage"] >= _MIN_COVERAGE, **row)
            )
        # Leave one matched date out of both weeks. A reversal warns that a
        # positive aggregate may be driven by a single unusual day.
        reversals = []
        if road["drop"] > 0:
            for day in range(7):
                keep = np.arange(7) != day
                rest = _summary(speeds[:, keep], readings[:, keep])
                if rest["pairs"] and rest["drop"] <= 0:
                    reversals.append(
                        {
                            "excluded_date": (
                                first + timedelta(days=7 + day)
                            ).isoformat(),
                            "excluded_previous": (
                                first + timedelta(days=day)
                            ).isoformat(),
                            "drop": rest["drop"],
                            "pairs": rest["pairs"],
                        }
                    )
        road["reversals"] = reversals
        road["hourly"] = hourly
        road["peak"] = _peak(hourly, first, speeds, readings)
        roads.append(road)

    roads.sort(key=lambda r: (-r["drop"], r["name"]))
    for rank, road in enumerate(roads, 1):
        road["rank"] = rank

    mapped_sites = len(ids) - len(unmapped)
    expected_pairs = mapped_sites * 7 * (end_hour - start_hour)
    pairs = sum(r["pairs"] for r in roads + excluded)
    return {
        "current_start": (first + timedelta(days=7)).isoformat(),
        "current_end": (first + timedelta(days=13)).isoformat(),
        "previous_start": first.isoformat(),
        "previous_end": (first + timedelta(days=6)).isoformat(),
        "start_hour": start_hour,
        "end_hour": end_hour,
        "source": _SPEEDS.name,
        "unit": "mph",
        "total_sites": len(ids),
        "mapped_sites": mapped_sites,
        "unmapped_site_ids": unmapped,
        "mapping": _ROADS.name,
        "attribution": mapping.get("attribution"),
        "mapping_note": "按测点最近道路名称分组，不能确认实际所属路段、方向或整条道路状况。",
        "time_note": "原始钟面，时区未核实。以最后一个具有完整五分钟时间轴的自然日结束。",
        "metric": "同测点、同星期、同小时的均速等权配对，前周减本周。正值是拥堵恶化代理，不能推断成因。",
        "valid_rule": "只计有限正速度，不插值。配对两侧各自达到最低有效读数。",
        "expected_samples_per_hour": _PER_HOUR,
        "min_samples_per_hour": _MIN_SAMPLES,
        "coverage_threshold": _MIN_COVERAGE,
        "coverage_rule": "配对数 / (全部映射测点数 × 7 × 小时数)。道路入榜和峰值候选各自检查。",
        "pairs": pairs,
        "expected_pairs": expected_pairs,
        "coverage": pairs / expected_pairs,
        "missing_note": "零值、负值和非有限值按缺测处理。未配对的测点小时不参与均速，集中缺测可能影响排名。",
        "roads": roads,
        "excluded_roads": sorted(excluded, key=lambda r: r["name"]),
    }
