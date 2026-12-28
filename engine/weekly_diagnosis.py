"""用 METR-LA 原始钟面上相邻两周的配对小时均速，衡量最近道路附近的降速。"""

import json
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
from hashlib import sha256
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
ROAD_ALGORITHM = "road_paired_hours_v1"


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


def _calendar(first, weekdays, exclude_dates, include_dates):
    """把任一周的日期映射到同一日偏移，先取交集，再成对排除。"""
    for name, values in (
        ("weekdays", weekdays),
        ("exclude_dates", exclude_dates),
        ("include_dates", include_dates),
    ):
        if not isinstance(values, (tuple, list, range, set, frozenset)):
            raise ValueError(f"{name} 应为序列或集合，空元组表示不限制")  # noqa: TRY004
    if any(type(day) is not int or not 0 <= day <= 6 for day in weekdays):
        raise ValueError("weekdays 必须是 0 至 6 的整数，0 表示周一")

    dates = [first + timedelta(days=i) for i in range(14)]
    offsets = {day.isoformat(): i % 7 for i, day in enumerate(dates)}

    def resolve(name, labels):
        if any(not isinstance(d, str) or d not in offsets for d in labels):
            raise ValueError(
                f"{name} 须为 {dates[0]} 至 {dates[-1]} 内的 ISO 日期 YYYY-MM-DD"
            )
        return {offsets[d] for d in labels}

    include = resolve("include_dates", include_dates)
    exclude = resolve("exclude_dates", exclude_dates)
    selected = [
        i
        for i in range(7)
        if (not weekdays or dates[i].weekday() in weekdays)
        and (not include or i in include)
        and i not in exclude
    ]
    if not selected:
        raise ValueError("星期、指定日期及剔除日期筛选后没有可选的日期对")
    return selected, {
        "weekdays": sorted(set(weekdays)),
        "exclude_dates": [dates[i + 7].isoformat() for i in sorted(exclude)],
        "include_dates": [dates[i + 7].isoformat() for i in sorted(include)],
        "previous_dates": [dates[i].isoformat() for i in selected],
        "current_dates": [dates[i + 7].isoformat() for i in selected],
    }


def _check_hours(start_hour, end_hour):
    if (
        type(start_hour) is not int
        or type(end_hour) is not int
        or not 0 <= start_hour < end_hour <= 24
    ):
        raise ValueError("请使用整数小时，要求 0 <= start_hour < end_hour <= 24")


def _road_mapping():
    mapping = json.loads(_ROADS.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not isinstance(mapping.get("by_sensor"), dict):
        raise ValueError("Invalid nearest-road mapping")  # noqa: TRY004
    by_sensor = mapping["by_sensor"]
    if any(
        not isinstance(x, dict) or not isinstance(x.get("name", ""), str)
        for x in by_sensor.values()
    ):
        raise ValueError("Invalid road label")
    return mapping


def _raw_hours():
    """按原始钟面读取最后两周，保留未达标的单侧读数。"""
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
    return first, ids, raw.reshape(2, 7, 24, _PER_HOUR, len(ids))


def _sample_stats(samples, *, axis):
    valid = np.isfinite(samples) & (samples > 0)
    counts = valid.sum(axis=axis)
    totals = samples.sum(axis=axis, where=valid, dtype=np.float64)
    return counts, totals


def _read_stats():
    first, ids, samples = _raw_hours()
    counts, totals = _sample_stats(samples, axis=3)
    mapping = _road_mapping()
    # A compact identity of the actual station-hour evidence and assignment.
    labels = [(s, mapping["by_sensor"].get(s, {}).get("name")) for s in ids]
    revision = sha256(json.dumps([first.isoformat(), labels]).encode())
    for a in counts, totals:
        a.setflags(write=False)
        revision.update(a.tobytes())
    return first, ids, counts, totals, mapping, revision.hexdigest()


@lru_cache(maxsize=1)
def _cached_stats(files):
    return _read_stats()


def _stats():
    # Only the public raw aggregates are cached. No result, selection or
    # calendar is shared, and in-memory streams are always read afresh.
    if not all(isinstance(p, Path) for p in (_SPEEDS, _ROADS)):
        return _read_stats()

    def stamp(p):
        s = p.stat()
        return p, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    return _cached_stats((stamp(_SPEEDS), stamp(_ROADS)))


def _paired_hours(
    start_hour, end_hour, weekdays, exclude_dates, include_dates, *, detail=False
):
    """Return paired means/counts, optionally with unmasked station statistics."""
    _check_hours(start_hour, end_hour)
    first, ids, counts, totals, mapping, revision = _stats()
    selected, calendar = _calendar(first, weekdays, exclude_dates, include_dates)
    counts = counts[:, selected, start_hour:end_hour]
    totals = totals[:, selected, start_hour:end_hour]
    paired = (counts >= _MIN_SAMPLES).all(axis=0)
    means = np.divide(totals, counts, out=np.zeros_like(totals), where=paired)
    data = calendar, ids, means, np.where(paired, counts, 0)
    if detail:
        return (*data, counts, totals, mapping, revision)
    return data


def _station(counts, totals, in_scope=True):
    before, after = map(int, counts)
    previous = float(totals[0]) / before if before else None
    current = float(totals[1]) / after if after else None
    eligible = in_scope and min(before, after) >= _MIN_SAMPLES
    return {
        "previous_count": before,
        "current_count": after,
        "previous": previous,
        "current": current,
        "eligible": eligible,
        "drop": previous - current if eligible else None,
    }


def audit_pairs(
    pairs, *, start_hour=0, end_hour=24, weekdays=(), exclude_dates=(), include_dates=()
) -> list[dict]:
    """逐项审计同站同星期同小时的原始读数，任一周的日期均可定位一对。

    保持输入次序，筛选条件只影响资格。单侧有正读数就报告其均速，
    仅合格对计算降幅。非法输入、未知测点及两周外日期抛出 ValueError。
    """
    _check_hours(start_hour, end_hour)
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= 24:
        raise ValueError("pairs 应为包含 1 至 24 项的列表")
    for item in pairs:
        if not isinstance(item, dict) or set(item) != {"sensor", "day", "hour"}:
            raise ValueError("每项须包含 sensor、day、hour 三个字段")
        sid, day, hour = item["sensor"], item["day"], item["hour"]
        if not (
            isinstance(sid, str) and len(sid) == 6 and sid.isascii() and sid.isdigit()
        ):
            raise ValueError("sensor 必须是六位数字字符串")
        if not isinstance(day, str) or type(hour) is not int or not 0 <= hour < 24:
            raise ValueError("day 应为日期字符串，hour 应为 0 至 23 的整数")

    first, ids, counts, totals, mapping, _ = _stats()
    selected, _ = _calendar(first, weekdays, exclude_dates, include_dates)
    dates = [(first + timedelta(days=i)).isoformat() for i in range(14)]
    offsets = {day: i % 7 for i, day in enumerate(dates)}
    columns = {sid: i for i, sid in enumerate(ids)}
    by_sensor = mapping["by_sensor"]
    rows = []
    for item in pairs:
        sid, day, hour = item["sensor"], item["day"], item["hour"]
        if sid not in columns:
            raise ValueError(f"未知测点 {sid}")
        if day not in offsets:
            raise ValueError(
                f"day 须为 {dates[0]} 至 {dates[-1]} 内的 ISO 日期 YYYY-MM-DD"
            )
        index = offsets[day]
        road = by_sensor.get(sid, {}).get("name") or None
        key = (slice(None), index, hour, columns[sid])
        in_scope = index in selected and start_hour <= hour < end_hour and bool(road)
        rows.append(
            {
                "sensor": sid,
                "road": road,
                "previous_date": dates[index],
                "current_date": dates[index + 7],
                "hour": hour,
                **_station(counts[key], totals[key], in_scope),
            }
        )
    return rows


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


def _daily(date_pairs, means, counts, *, include_empty=False):
    """Keep the legacy comparable rows; only the detailed view is dense."""
    daily = []
    for day, (previous, current) in enumerate(date_pairs):
        row = _summary(means[:, day], counts[:, day])
        if include_empty:
            row["reason"] = None if row["pairs"] else "no_pair"
        if include_empty or row["pairs"]:
            daily.append(dict(previous_date=previous, current_date=current, **row))
    return daily


def _hourly(start, means, counts):
    for index in range(means.shape[2]):
        row = _summary(means[:, :, index], counts[:, :, index])
        yield dict(hour=start + index, eligible=row["coverage"] >= _MIN_COVERAGE, **row)


def _peak(hourly, date_pairs, means, counts):
    # hourly 以钟点升序生成，同降幅选较早的合格小时。
    best = max((h for h in hourly if h["eligible"]), key=lambda h: h["drop"])
    index = best["hour"] - hourly[0]["hour"]
    daily = _daily(date_pairs, means[:, :, index], counts[:, :, index])
    return dict(
        **best,
        days_down=sum(row["drop"] > 0 for row in daily),
        days_total=len(daily),
        daily=daily,
    )


def coverage_status(row, threshold):
    if not row["pairs"]:
        return "no_pair"
    if row["coverage"] < threshold:
        return "insufficient_coverage"
    return None


def _reversals(date_pairs, means, counts):
    """逐次再剔除一对日期，检查路组的正降幅是否消失。"""
    if len(date_pairs) == 1:
        return []
    indices = np.arange(len(date_pairs))
    reversals = []
    for day, (previous, current) in enumerate(date_pairs):
        keep = indices != day
        rest = _summary(means[:, keep], counts[:, keep])
        if rest["pairs"] and rest["drop"] <= 0:
            reversals.append(
                {
                    "excluded_date": current,
                    "excluded_previous": previous,
                    "drop": rest["drop"],
                    "pairs": rest["pairs"],
                    "expected_pairs": rest["expected_pairs"],
                    "coverage": rest["coverage"],
                    "reason": coverage_status(rest, _MIN_COVERAGE),
                }
            )
    return reversals


def weekly_diagnosis(
    *, start_hour=0, end_hour=24, weekdays=(), exclude_dates=(), include_dates=()
) -> dict:
    """按 [start_hour, end_hour) 及所选日期对重算道路排名和峰值。

    weekdays 以周一为 0。两周任一侧的 YYYY-MM-DD 都代表整对日期。
    星期与 include_dates 取交集后减去 exclude_dates，空元组表示不限制。
    参数越界或日期交集为空时抛出 ValueError。返回的日期条件统一为本周日期。
    previous_dates 与 current_dates 按下标配对，含缺测日，start/end 为所选首尾。

    sites 是有配对的去重测点数 (int)，mapped_sites 是覆盖率分母中的全部测点数。
    道路总体纳入所有有效配对，hourly 保留全部小时，eligible 只决定能否参选峰值。
    保留持平和改善的合格道路，只有 drop > 0 表示降速。daily 和 peak.daily 分别
    列出整个时段和峰值小时有配对的日期，峰值 days_total 为可比日数，days_down
    为严格降速日数。reversals 只列出再剔除一对日期后有配对且不再降速的情形。
    """
    calendar, ids, means, counts, raw_counts, _, mapping, revision = _paired_hours(
        start_hour, end_hour, weekdays, exclude_dates, include_dates, detail=True
    )
    date_pairs = list(zip(calendar["previous_dates"], calendar["current_dates"]))
    by_sensor = mapping["by_sensor"]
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
        hourly = list(_hourly(start_hour, speeds, readings))
        road["reversals"] = (
            _reversals(date_pairs, speeds, readings) if road["drop"] > 0 else []
        )
        road["hourly"] = hourly
        road["daily"] = _daily(date_pairs, speeds, readings)
        # A whole-window list cannot establish membership on a particular
        # date. Retain daily membership with the verified aggregates.
        road["daily_sites"] = {
            current: [ids[i] for i, active in zip(columns, valid) if active]
            for (_, current), valid in zip(date_pairs, (readings[0] > 0).any(axis=1))
        }
        road["peak"] = _peak(hourly, date_pairs, speeds, readings)
        # Missing pair is not the same as missing observations on both sides.
        h = road["peak"]["hour"] - start_hour
        # The peak has a different participant set from the whole window.
        # Keep zero-pair days explicit for read-only date/hour audits.
        road["peak_daily_sites"] = {
            current: [ids[i] for i, active in zip(columns, valid) if active]
            for (_, current), valid in zip(date_pairs, readings[0, :, h] > 0)
        }
        station_counts = raw_counts[..., columns]
        road["unpaired"] = {}
        for key, valid, raw in (
            ("window", readings, station_counts),
            ("peak", readings[:, :, h], station_counts[:, :, h]),
        ):
            road["unpaired"][key] = [
                dict(dates=list(pair), previous_readings=int(raw[0, i].sum()),
                     current_readings=int(raw[1, i].sum()))
                for i, pair in enumerate(date_pairs) if not valid[0, i].any()
            ]
        roads.append(road)

    roads.sort(key=lambda r: (-r["drop"], r["name"]))
    for rank, road in enumerate(roads, 1):
        road["rank"] = rank

    mapped_sites = len(ids) - len(unmapped)
    expected_pairs = mapped_sites * len(date_pairs) * (end_hour - start_hour)
    pairs = sum(r["pairs"] for r in roads + excluded)
    time_note = "原始钟面，时区未核实。以最后一个具有完整五分钟时间轴的自然日结束。"
    if len(date_pairs) < 7:
        time_note += "此为两周基准，实际对比限于所选日期对。"
    return {
        **calendar,
        "current_start": calendar["current_dates"][0],
        "current_end": calendar["current_dates"][-1],
        "previous_start": calendar["previous_dates"][0],
        "previous_end": calendar["previous_dates"][-1],
        "start_hour": start_hour,
        "end_hour": end_hour,
        "source": _SPEEDS.name,
        "road_revision": revision,
        "road_algorithm": ROAD_ALGORITHM,
        "unit": "mph",
        "total_sites": len(ids),
        "mapped_sites": mapped_sites,
        "unmapped_site_ids": unmapped,
        "mapping": _ROADS.name,
        "attribution": mapping.get("attribution"),
        "mapping_note": "按测点最近道路名称分组，不能确认实际所属路段、方向或整条道路状况。",
        "time_note": time_note,
        "metric": "同测点、同星期、同小时的均速等权配对，前周减本周。正值是拥堵恶化代理，不能推断成因。",
        "valid_rule": "只计有限正速度，不插值。配对两侧各自达到最低有效读数。",
        "expected_samples_per_hour": _PER_HOUR,
        "min_samples_per_hour": _MIN_SAMPLES,
        "coverage_threshold": _MIN_COVERAGE,
        "coverage_rule": f"配对数 / (全部映射测点数 × {len(date_pairs)} × 小时数)。道路入榜和峰值候选各自检查。",
        "pairs": pairs,
        "expected_pairs": expected_pairs,
        "coverage": pairs / expected_pairs,
        "missing_note": "零值、负值和非有限值按缺测处理。未配对的测点小时不参与均速，集中缺测可能影响排名。",
        "roads": roads,
        "excluded_roads": sorted(excluded, key=lambda r: r["name"]),
    }


def road_cohort(result):
    """Read the analytical cohort, independent of top-K and presentation order."""
    if not isinstance(result, dict) or result.get("road_algorithm") != ROAD_ALGORITHM:
        raise ValueError("Expected a verified road comparison")
    if (
        result.get("coverage_threshold"),
        result.get("min_samples_per_hour"),
        result.get("expected_samples_per_hour"),
        result.get("unit"),
    ) != (_MIN_COVERAGE, _MIN_SAMPLES, _PER_HOUR, "mph"):
        raise ValueError("Incompatible measurement")
    if "roads" in result:
        rows = result["roads"]
    elif "ranking" in result and "other_roads" in result:
        rows = result["ranking"] + result["other_roads"]
    else:
        raise ValueError("Incomplete road cohort")
    rows = rows + result["excluded_roads"]
    by_name = {r["name"]: r for r in rows}
    if (
        not rows
        or len(by_name) != len(rows)
        or sum(r["mapped_sites"] for r in rows) != result["mapped_sites"]
    ):
        raise ValueError("Missing or duplicate road")
    return by_name


def road_detail(result, road, *, sensor=None):
    """Project the entire selected calendar for one group without reranking."""
    row = road_cohort(result).get(road)
    if not row:
        raise ValueError("Unknown road group")
    start, end = result["start_hour"], result["end_hour"]
    calendar, ids, means, counts, raw, totals, mapping, revision = _paired_hours(
        start,
        end,
        result["weekdays"],
        result["exclude_dates"],
        result["include_dates"],
        detail=True,
    )
    if result.get("road_revision") != revision or any(
        result[key] != values for key, values in calendar.items()
    ):
        raise ValueError("Road data or calendar changed")
    members = {
        sid: i
        for i, sid in enumerate(ids)
        if mapping["by_sensor"].get(sid, {}).get("name") == road
    }
    if (
        len(members) != row["mapped_sites"]
        or sensor is not None
        and sensor not in members
    ):
        raise ValueError("Station outside road group")
    cols = list(members.values())
    speeds, paired = means[..., cols], counts[..., cols]
    if any(row[k] != value for k, value in _summary(speeds, paired).items()):
        raise ValueError("Road evidence disagrees with the supplied scope")
    dates = list(zip(calendar["previous_dates"], calendar["current_dates"]))
    cells, stations, hourly = [], [], []
    for d, (before, after) in enumerate(dates):
        for j, hour in enumerate(range(start, end)):
            keys = {"previous_date": before, "current_date": after, "hour": hour}
            cell = _summary(speeds[:, d, j], paired[:, d, j])
            qualified = (raw[:, d, j, :][:, cols] >= _MIN_SAMPLES).sum(axis=1)
            cells.append(
                dict(
                    **keys,
                    **cell,
                    previous_qualified=int(qualified[0]),
                    current_qualified=int(qualified[1]),
                    reason=None if cell["pairs"] else "no_pair",
                )
            )
            if sensor is not None:
                key = (slice(None), d, j, members[sensor])
                sample = _station(raw[key], totals[key])
                stations.append(
                    dict(
                        **keys,
                        sensor=sensor,
                        **sample,
                        reason=None if sample["eligible"] else "insufficient_samples",
                    )
                )
    for j, item in enumerate(_hourly(start, speeds, paired)):
        days = cells[j :: end - start]
        hourly.append(
            dict(
                **item,
                days_total=sum(c["pairs"] > 0 for c in days),
                days_down=sum(c["pairs"] > 0 and c["drop"] > 0 for c in days),
                reason="no_pair"
                if not item["pairs"]
                else None
                if item["eligible"]
                else "insufficient_coverage",
            )
        )
    return {
        "cells": cells,
        "hourly": hourly,
        "daily": _daily(dates, speeds, paired, include_empty=True),
        "sensors": [{"sensor": s} for s in members],
        "stations": stations,
    }
