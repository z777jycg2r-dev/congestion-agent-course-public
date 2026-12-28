"""Materialize the full cohort before selection. No language or UI decisions."""

from collections import defaultdict
from contextlib import closing
from datetime import date, timedelta
from math import isfinite
from statistics import fmean
from typing import NamedTuple

from engine import dashboard_data, evidence
from engine.time_utils import get_windows, to_shanghai, weekday_slot_key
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
        eligible = bool(n) and not incomplete and (query.metric != "delta" or delta_ok)
        reason = None
        if not n:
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
