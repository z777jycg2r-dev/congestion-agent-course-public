"""Materialize the full cohort before selection. No language or UI decisions."""

from collections import defaultdict
from contextlib import closing
from datetime import timedelta
from math import isfinite
from statistics import fmean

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


def weekly(ds, query, exclusions=None):
    windows = get_windows(ds.cutoff)
    step = ds.slot_minutes
    start, stop = query.hours or (0, 24)
    days = query.weekdays or range(7)
    keys = {
        (day, slot)
        for day in days
        for slot in range(start * 60 // step, stop * 60 // step)
    }
    series = defaultdict(lambda: {"W0": {}, "W1": {}})
    for record in ds.records:
        sensor = record.road_id.removeprefix("METR-")
        if (query.sensor and query.sensor != sensor) or (
            query.sensors and sensor not in query.sensors
        ):
            continue
        ts = to_shanghai(record.timestamp)
        key = weekday_slot_key(ts, step)
        if key not in keys:
            continue
        for name in ("W0", "W1"):
            lo, hi = windows[name]
            if lo <= ts <= hi:
                series[sensor][name][key] = record.congestion_index
    for sensor, data in series.items():
        a, b = data["W0"], data["W1"]
        pairs = a.keys() & b.keys()
        incomplete = query.complete_pairs and pairs != keys
        if not incomplete and (not pairs or (query.metric == "delta" and len(pairs) / len(keys) < 0.8)):
            continue
        missing = []
        for name, slots in data.items():
            for day, slot in sorted(keys - slots.keys()):
                ts = windows[name][0] + timedelta(days=day, minutes=slot * step)
                missing.append(ts.strftime("%Y-%m-%d %H:%M"))
        if incomplete:
            if exclusions is not None:
                exclusions[sensor] = dict(sensor=sensor, pairs=len(pairs), possible=len(keys), missing=missing)
            continue
        yield {
            "sensor": sensor,
            "w1": fmean(b.values()),
            "w0": fmean(a.values()),
            "delta": fmean(b[k] - a[k] for k in pairs),
            "pairs": len(pairs),
            "possible": len(keys),
            "missing": missing,
            "paired_w1": fmean(b[k] for k in pairs),
            "paired_w0": fmean(a[k] for k in pairs),
        }


def execute(ds, query: Query):
    if ds.source != "METR-LA":
        raise ValueError("dataset")
    if query.day:
        days = dashboard_data.daily()["days"]
        if not days[0] <= query.day.isoformat() <= days[-1]:
            raise ValueError("outside coverage")
    # Exclusions belong to this exact dataset and filter, not another card
    # that happened to be in the conversation before the filter was applied.
    exclusions = {}
    rows = list(speed(query) if query.metric == "speed" else weekly(ds, query, exclusions))
    if not rows:
        raise ValueError("no observations")
    if query.sensors and {r["sensor"] for r in rows} != set(query.sensors):
        raise ValueError("incomplete cohort")
    if len(rows) < query.limit or len({row["sensor"] for row in rows}) != len(rows):
        raise ValueError("insufficient data")
    for row in rows:
        if (
            not isfinite(row[query.metric])
            or (query.sensor and row["sensor"] != query.sensor)
            or (query.complete_pairs and row["pairs"] != row["possible"])
        ):
            raise ValueError("scope mismatch")
    sign = -1 if query.order == "desc" else 1
    if query.sensors and query.limit == len(query.sensors):
        rows.sort(key=lambda row: query.sensors.index(row["sensor"]))
    else:
        rows.sort(key=lambda row: (sign * row[query.metric], row["sensor"]))
    return {
        "scope": query.model_dump(mode="json"),
        "rows": rows,
        "cohort": len(rows),
        "exclusions": exclusions,
        "version": ds.version,
        "dataset": ds.source,
    }


def hourly(scope, stat):
    if scope["metric"] != "speed" or (
        scope["group"] != "network" and not scope["sensor"]
    ):
        raise ValueError("hourly scope")
    start, stop = scope["hours"] or (0, 24)
    sql = "SELECT hour,sum(total),sum(n) FROM speeds WHERE day=? AND hour>=? AND hour<?"
    args = [scope["day"], start, stop]
    if scope["sensor"]:
        sql += " AND sensor=?"
        args.append(scope["sensor"])
    with closing(evidence.connection()) as db:
        rows = [
            dict(
                sensor=scope["sensor"],
                day=scope["day"],
                hours=f"{h:02}:00–{h + 1:02}:00",
                speed=total / n,
                count=n,
            )
            for h, total, n in db.execute(
                sql + " GROUP BY hour HAVING sum(n)>0 ORDER BY hour", args
            )
        ]
    if len(rows) < 2:
        raise ValueError("insufficient hours")
    rows.sort(key=lambda r: r["speed"])
    if stat == "spread":
        return [rows[-1], rows[0]]
    return [rows[-1] if stat == "max" else rows[0]]
