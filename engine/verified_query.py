"""Materialize the full cohort before selection. No language or UI decisions."""

from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta
from math import ceil, isfinite
from statistics import fmean
from types import SimpleNamespace
from typing import Literal, NamedTuple

import h5py
import numpy as np

from engine import dashboard_data, evidence, weekly_diagnosis
from engine.time_utils import get_windows, possible_slots, to_shanghai, weekday_slot_key
from engine.turn_plan import Query


def speed(query):
    day = query.day.isoformat()
    start, stop = query.hours or (0, 24)
    sql = (
        "SELECT day,sensor,hour,total,n FROM speeds WHERE day=? AND hour>=? AND hour<?"
    )
    args = [day, start, stop]
    if query.sensor:
        sql += " AND sensor=?"
        args.append(query.sensor)
    if query.sensors:
        sql += " AND sensor IN (" + ",".join("?" for _ in query.sensors) + ")"
        args.extend(query.sensors)
    groups = defaultdict(list)
    with closing(evidence.connection()) as db:
        for actual, sensor, hour, total, n in db.execute(sql, args):
            if (
                actual != day
                or not start <= hour < stop
                or (query.sensor and sensor != query.sensor)
            ):
                raise ValueError("scope mismatch")
            if n:
                key = sensor if query.sensor or query.group == "sensors" else None
                groups[key].append((total, n))
    for sensor, values in groups.items():
        n = sum(x[1] for x in values)
        yield {
            "sensor": sensor,
            "day": day,
            "hours": f"{start:02}:00–{stop:02}:00",
            "count": n,
            "speed": sum(x[0] for x in values) / n,
        }


class WeekPair(NamedTuple):
    date0: date
    date1: date
    slot: int
    w0: float | None
    w1: float | None

    @property
    def delta(self):
        if self.w0 is not None and self.w1 is not None:
            return self.w1 - self.w0
        return None


def weekly_dates(ds, query):
    """Chronological date pairs, even when the window doesn't start on Monday."""
    start = get_windows(ds.cutoff)["W0_dates"][0]
    days = query.weekdays or range(7)
    return [
        (day, day + timedelta(days=7))
        for day in (start + timedelta(days=i) for i in range(7))
        if day.weekday() in days
    ]


def weekly_pairs(ds, query):
    """One dense lattice per in-scope sensor, including one-sided and empty slots."""
    dates = weekly_dates(ds, query)
    step = ds.slot_minutes
    start, stop = query.hours or (0, 24)
    slots = range(start * 60 // step, stop * 60 // step)
    selected = {day for pair in dates for day in pair}
    series = defaultdict(dict)
    for record in ds.records:
        sensor = record.road_id.removeprefix("METR-")
        if (query.sensor and query.sensor != sensor) or (
            query.sensors and sensor not in query.sensors
        ):
            continue
        values = series[sensor]
        ts = to_shanghai(record.timestamp)
        if ts.date() not in selected:
            continue
        slot = weekday_slot_key(ts, step)[1]
        score = record.congestion_index
        if slot in slots and score is not None and isfinite(score):
            values[ts.date(), slot] = score
    for sensor, values in series.items():
        yield (
            sensor,
            [
                WeekPair(a, b, slot, values.get((a, slot)), values.get((b, slot)))
                for a, b in dates
                for slot in slots
            ],
        )


def paired_summary(cells):
    matched = [c for c in cells if c.w0 is not None and c.w1 is not None]
    return dict(
        w0=fmean(c.w0 for c in matched) if matched else None,
        w1=fmean(c.w1 for c in matched) if matched else None,
        delta=fmean(c.delta for c in matched) if matched else None,
        pairs=len(matched),
        expected=len(cells),
        reason=None if matched else "no_pair",
    )


def weekly_rows(ds, query):
    # Only cache pure public aggregates. User selection and result handles
    # are never captured. Adapter-owned raw evidence has dataset lifetime.
    sample = getattr(ds, "_score_samples", None)
    if ds.source != "METR-LA" or sample is None:
        yield from _weekly_rows(ds, query)
        return
    from functools import lru_cache
    from copy import deepcopy

    if not hasattr(sample, "summaries"):

        @lru_cache(maxsize=24)
        def summaries(version, cutoff, query):
            return tuple(_weekly_rows(ds, query))

        sample.summaries = summaries
    yield from deepcopy(sample.summaries(ds.version, ds.cutoff, query))


def _weekly_rows(ds, query):
    """All qualifications are for the requested window, never the full archive."""
    for sensor, cells in weekly_pairs(ds, query):
        stats = paired_summary(cells)
        n, total = stats["pairs"], stats["expected"]
        missing = []
        a, b = [], []
        for cell in cells:
            for day, value, values in (
                (cell.date0, cell.w0, a),
                (cell.date1, cell.w1, b),
            ):
                if value is None:
                    hour, minute = divmod(cell.slot * ds.slot_minutes, 60)
                    missing.append(f"{day} {hour:02}:{minute:02}")
                else:
                    values.append(value)
        missing.sort()
        incomplete = query.complete_pairs and n != total
        delta_ok = bool(n) and not incomplete and n * 5 >= total * 4
        support = {"w0": len(a), "w1": len(b), "delta": n}[query.metric]
        eligible = bool(support) and not incomplete and (query.metric != "delta" or delta_ok)
        reason = None
        if not support:
            reason = "no_pair"
        elif incomplete:
            reason = "incomplete_pairs"
        elif not eligible:
            reason = "insufficient_coverage"
        yield dict(
            sensor=sensor,
            w1=fmean(b) if b else None,
            w0=fmean(a) if a else None,
            delta=stats["delta"],
            pairs=n,
            possible=total,
            missing=missing,
            paired_w1=stats["w1"],
            paired_w0=stats["w0"],
            eligible=eligible,
            reason=reason,
            delta_eligible=delta_ok,
        )


def weekly(ds, query, exclusions=None):
    """Preserve the historical query row and complete-pair exclusion contracts."""
    for row in weekly_rows(ds, query):
        if not row["eligible"]:
            if query.complete_pairs and exclusions is not None:
                exclusions[row["sensor"]] = {
                    key: row[key] for key in ("sensor", "pairs", "possible", "missing")
                }
            continue
        yield {
            k: v
            for k, v in row.items()
            if k not in ("eligible", "reason", "delta_eligible")
        }


def order_rows(rows, query):
    sign = -1 if query.order == "desc" else 1
    if query.sensors and query.limit == len(query.sensors):
        rows.sort(key=lambda row: query.sensors.index(row["sensor"]))
    else:
        rows.sort(key=lambda row: (sign * row[query.metric], row["sensor"]))


P85Sort = Literal[
    "p85_change", "p85_w1", "speed_change", "speed_w1", "low35_change", "low35_w1"
]
_P85_COVERAGE = 0.8
_P85_RANKS = {
    "p85_change": ("p85_rank", "desc"),
    "p85_w1": ("p85_levelrank", "desc"),
    "speed_change": ("speed_rank", "asc"),
    "speed_w1": ("speed_levelrank", "asc"),
    "low35_change": ("low35_rank", "desc"),
    "low35_w1": ("low35_levelrank", "desc"),
}


def _quarter_speeds(first, last):
    """Read the public METR-LA clock, independently of the fixed-window index adapter."""
    with h5py.File(weekly_diagnosis._SPEEDS, "r") as source:
        group = source["df"]
        ids = group["block0_items"][:].astype(str).tolist()
        clock = group["axis1"][:].astype("datetime64[ns]")
        matrix = group["block0_values"]
        if len(set(ids)) != len(ids) or matrix.shape != (len(clock), len(ids)):
            raise ValueError("invalid METR-LA sensor axis")
        expected = np.arange(np.datetime64(first), np.datetime64(last + timedelta(days=1)),
                             np.timedelta64(5, "m"))
        start = clock.searchsorted(expected[0])
        stop = start + len(expected)
        if not np.array_equal(clock[start:stop], expected):
            raise ValueError("P85 requires 60 historical days and two complete weeks")
        samples = matrix[start:stop].reshape(-1, 3, len(ids))
    counts, totals = weekly_diagnosis._sample_stats(samples, axis=1)
    return ids, totals / np.where(counts, counts, np.nan)


def _p85_rows(ids, speed, expected):
    """TCA-207 reproduction/run.py ref('p85') and weekly.py loss, mask, stats."""
    prior = speed[:-2 * expected]
    ref_n = np.isfinite(prior).sum(axis=0)
    ref85 = np.full(len(ids), np.nan)
    ref85[ref_n > 0] = np.nanpercentile(prior[:, ref_n > 0], 85, axis=0)
    a = speed[-2 * expected:].reshape(2, expected, len(ids))
    paired = np.isfinite(a).all(axis=0)
    pairs = paired.sum(axis=0)
    coverage = paired.mean(axis=0)
    columns = dict(ref_n=ref_n, ref85=ref85, rawpairs=pairs, coverage=coverage)
    for name, data in (
        ("p85", 100 * np.maximum(0, 1 - a / ref85)),
        ("speed", a),
        ("low35", 100 * (a < 35)),
    ):
        values = np.where(paired, data, np.nan)
        count = np.isfinite(values).sum(axis=1)
        w0, w1 = np.nansum(values, axis=1) / np.where(count, count, np.nan)
        columns.update({name + "_w0": w0, name + "_w1": w1, name + "_change": w1 - w0})
    for i, sensor in enumerate(ids):
        row = {k: v[i].item() if isfinite(v[i]) else None for k, v in columns.items()}
        eligible = row["coverage"] >= _P85_COVERAGE and row["ref85"] is not None
        reason = "insufficient_coverage" if row["ref_n"] else "no_reference"
        yield dict(sensor=sensor, **row, eligible=eligible, pairs=row["rawpairs"], expected_pairs=expected,
                   rank=None, reason=None if eligible else reason)


def p85_weekly(ds, end_date: date | str, *, sort_by: P85Sort = "p85_change",
               sensor: str | None = None, limit: int = 207):
    """Compare two weeks ending on end_date against the same preceding 60-day P85.

    P85 loss and share below 35 mph are percentages. Changes are W1 − W0
    in percentage points or mph. Summary means weight eligible sensors equally.
    """
    if ds.source != "METR-LA":
        raise ValueError("dataset")
    if sort_by not in _P85_RANKS or type(limit) is not int or not 1 <= limit <= 207:
        raise ValueError("invalid P85 sort_by or limit")
    end = date.fromisoformat(str(end_date))
    windows = get_windows(datetime.combine(end + timedelta(days=1), datetime.min.time()))
    first, previous_end = windows["W0_dates"]
    reference_start = first - timedelta(days=60)
    ids, speed = _quarter_speeds(reference_start, end)
    if sensor is not None and sensor not in ids:
        raise ValueError("unknown sensor")
    expected = possible_slots(15)
    rows = list(_p85_rows(ids, speed, expected))
    ranked = [r for r in rows if r["eligible"]]
    exclusions = {r["sensor"]: r for r in rows if not r["eligible"]}
    # weekly.py uses ascending speed, descending loss, and rank(method="min").
    for metric, (field, order) in _P85_RANKS.items():
        order_rows(ranked, SimpleNamespace(metric=metric, order=order, sensors=()))
        positions = {}
        for position, row in enumerate(ranked, 1):
            row[field] = positions.setdefault(row[metric], position)
        for row in exclusions.values():
            row[field] = None
    selected_rank, selected_order = _P85_RANKS[sort_by]
    for row in ranked:
        row["rank"] = row[selected_rank]
    ranked.sort(key=lambda row: (row["rank"], row["sensor"]))
    scope = dict(
        reference_start=reference_start.isoformat(),
        reference_end=(first - timedelta(days=1)).isoformat(),
        previous_start=first.isoformat(), previous_end=previous_end.isoformat(),
        current_start=windows["W1_dates"][0].isoformat(), current_end=end.isoformat(),
        slot_minutes=15, expected_pairs=expected, coverage_threshold=_P85_COVERAGE,
        min_pairs=ceil(expected * _P85_COVERAGE),
        sort_by=sort_by, order=selected_order, sensor=sensor, limit=limit,
    )
    summary = dict(total_sites=len(ids), eligible=len(ranked),
                   pairs=sum(r["pairs"] for r in ranked),
                   all_pairs=sum(r["pairs"] for r in rows),
                   max_pairs=max(r["pairs"] for r in rows),
                   worse=sum(r["p85_change"] > 0 for r in ranked))
    for field in ("p85_w0", "p85_w1", "p85_change"):
        summary[field] = fmean(r[field] for r in ranked) if ranked else None
    selected = ranked[:limit] if sensor is None else [rows[ids.index(sensor)]]
    return dict(scope=scope, rows=selected, summary=summary, exclusions=exclusions,
                cohort=len(ranked), version=ds.version, dataset=ds.source)


def execute(ds, query: Query, *, allow_short=False):
    if ds.source != "METR-LA":
        raise ValueError("dataset")
    if query.day:
        days = dashboard_data.daily()["days"]
        if not days[0] <= query.day.isoformat() <= days[-1]:
            raise ValueError("outside coverage")
    # Exclusions belong to this exact dataset and filter, not another card
    # that happened to be in the conversation before the filter was applied.
    exclusions = {}
    rows = list(
        speed(query) if query.metric == "speed" else weekly(ds, query, exclusions)
    )
    if not rows:
        raise ValueError("no observations")
    if query.sensors and {r["sensor"] for r in rows} != set(query.sensors):
        raise ValueError("incomplete cohort")
    if (
        allow_short
        and query.metric != "speed"
        and not query.sensor
        and not query.sensors
        and len(rows) < query.limit
    ):
        # A display limit inherited from the old cohort is not a minimum.
        query = query.model_copy(update={"limit": len(rows)})
    if len(rows) < query.limit or len({row["sensor"] for row in rows}) != len(rows):
        raise ValueError("insufficient data")
    for row in rows:
        if (
            not isfinite(row[query.metric])
            or (query.sensor and row["sensor"] != query.sensor)
            or (query.complete_pairs and row["pairs"] != row["possible"])
        ):
            raise ValueError("scope mismatch")
    order_rows(rows, query)
    return {
        "scope": query.model_dump(mode="json"),
        "rows": rows,
        "cohort": len(rows),
        "exclusions": exclusions,
        "version": ds.version,
        "dataset": ds.source,
    }


def hourly(scope, stat):
    return [row for _, row in hourly_bins(scope, stat)]


def hourly_bins(scope, stat):
    """Return the actual bin keys alongside the measurements for subsequent reads."""
    if (stat not in ("min", "max", "spread") or scope["metric"] != "speed"
            or scope.get("sensors") or (scope["group"] != "network" and not scope["sensor"])):
        raise ValueError("hourly scope")
    start, stop = scope["hours"] or (0, 24)
    sql = "SELECT hour,sum(total),sum(n) FROM speeds WHERE day=? AND hour>=? AND hour<?"
    args = [scope["day"], start, stop]
    if scope["sensor"]:
        sql += " AND sensor=?"
        args.append(scope["sensor"])
    with closing(evidence.connection()) as db:
        rows = [
            (h, dict(
                sensor=scope["sensor"],
                day=scope["day"],
                hours=f"{h:02}:00–{h + 1:02}:00",
                speed=total / n,
                count=n,
            ))
            for h, total, n in db.execute(
                sql + " GROUP BY hour HAVING sum(n)>0 ORDER BY hour", args
            )
        ]
    if len(rows) < 2:
        raise ValueError("insufficient hours")
    if any(not isfinite(r["speed"]) or not start <= h < stop for h, r in rows):
        raise ValueError("invalid hourly measurement")
    rows.sort(key=lambda item: item[1]["speed"])
    if stat == "spread":
        return [rows[-1], rows[0]]
    return [rows[-1] if stat == "max" else rows[0]]
