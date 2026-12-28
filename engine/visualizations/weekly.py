"""Weekly score views on the same source-clock lattice as verified queries."""

from collections import defaultdict
from math import isfinite
from statistics import fmean

from engine import verified_query as verified
from engine.time_utils import get_windows
from engine.turn_plan import Query


def _query(ds, scope, filters):
    if ds.source != "METR-LA" or ds.slot_minutes not in (5, 10, 15, 20, 30, 60):
        raise ValueError("unsupported weekly dataset")
    if isinstance(scope, Query):
        scope = scope.model_dump()
    query = Query.model_validate({"metric": "delta", **(scope or {}), **filters})
    if query.metric == "speed":
        raise ValueError("weekly scores required")
    return query


def _view(ds, query, kind, sensors, datasets, summary):
    dates = verified.weekly_dates(ds, query)
    windows = get_windows(ds.cutoff)
    rank = kind == "weekly_rank"
    scope = {
        "entity_type": "sensor_set" if rank else "sensor",
        "entity_id": "weekly" if rank else sensors[0],
        "w0": [d.isoformat() for d in windows["W0_dates"]],
        "w1": [d.isoformat() for d in windows["W1_dates"]],
        "date_pairs": [[a.isoformat(), b.isoformat()] for a, b in dates],
        "weekdays": [a.weekday() for a, _ in dates],
        "hours": list(query.hours or (0, 24)),
        "slot_min": ds.slot_minutes,
        "unit": "score_point",
        "direction": "w1_minus_w0",
        "metric": query.metric,
        "order": query.order,
        "limit": query.limit,
        "complete_pairs": query.complete_pairs,
        "min_coverage": 1.0 if query.complete_pairs else 0.8,
        "sensors": sensors,
    }
    return {
        "kind": kind,
        "scope": scope,
        "datasets": datasets,
        "summary": summary,
        "algorithm": "weekday_slot_v1",
    }


def _sensor_cells(ds, sensor, query):
    if (query.sensor and query.sensor != sensor) or (
        query.sensors and sensor not in query.sensors
    ):
        raise ValueError("sensor outside query")
    selected = Query.model_validate(
        dict(query.model_dump(), sensor=sensor, sensors=(), limit=1)
    )
    if selected.sensor is None:
        raise ValueError("missing sensor")
    for _, cells in verified.weekly_pairs(ds, selected):
        return cells
    raise ValueError("unknown weekly sensor")


def _readings(ds, sensor, cells):
    raw = getattr(ds, "_score_samples", None)
    if raw is None or sensor not in raw.columns:
        return {}
    return {
        (date, c.slot): raw.readings(sensor, date, c.slot, ds.slot_minutes)
        for c in cells
        for date in (c.date0, c.date1)
    }


def _speed(cells, readings):
    """Measure speeds independently, without converting or averaging score indices."""

    def side(index):
        samples = [
            v for c in cells for v in readings[c[index], c.slot] if v is not None
        ]
        return (fmean(samples) if samples else None), len(samples)

    a, n0 = side(0)
    b, n1 = side(1)
    expected = sum(len(readings[c.date0, c.slot]) for c in cells)
    drop = 100 * (a - b) / a if n0 and n1 else None
    return {
        "speed0": a,
        "speed1": b,
        "n0": n0,
        "n1": n1,
        "expected": expected,
        "drop_pct": drop,
        "reason": None if drop is not None else "no_observation",
    }


def weekly_profile(ds, sensor, scope=None, **filters):
    """Paired score lines, their signed change and optional raw speed evidence."""
    query = _query(ds, scope, filters)
    cells = _sensor_cells(ds, sensor, query)
    readings = _readings(ds, sensor, cells)
    hours, dates = defaultdict(list), defaultdict(list)
    for c in cells:
        hour = c.slot * ds.slot_minutes // 60
        hours[hour].append(c)
        dates[c.date0, c.date1, hour].append(c)

    datasets = {"hourly": [], "daily": []}
    if readings:
        datasets.update(speed_hourly=[], speed_daily=[])

    def append(name, group, **key):
        datasets[name].append(dict(key, **verified.paired_summary(group)))
        if readings:
            datasets["speed_" + name].append(dict(key, **_speed(group, readings)))

    for hour in sorted(hours):
        append("hourly", hours[hour], hour=hour)
    for (a, b, hour), group in sorted(dates.items()):
        append("daily", group, date0=a.isoformat(), date1=b.isoformat(), hour=hour)

    def peak(metric):
        candidates = [
            r
            for r in datasets["hourly"]
            if r["pairs"] and (metric != "delta" or r["delta"] > 0)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda r: r[metric])["hour"]

    summary = dict(
        verified.paired_summary(cells),
        sensor=sensor,
        peak_hour=peak("w1"),
        largest_increase_hour=peak("delta"),
    )
    return _view(ds, query, "weekly_profile", [sensor], datasets, summary)


def weekly_rank(ds, scope=None, **filters):
    """Keep excluded sensors available for audit, with no rank assigned to them."""
    query = _query(ds, scope, filters)
    rows = list(verified.weekly_rows(ds, query))
    sensors = [r["sensor"] for r in rows]
    if not rows or (query.sensors and set(query.sensors) != set(sensors)):
        raise ValueError("unknown weekly sensor")
    ranked = [r for r in rows if r["eligible"]]
    # A list supplied by the user preserves presentation order in the text.
    # The chart still assigns metric ranks, independently of that list order.
    verified.order_rows(ranked, query.model_copy(update={"sensors":()}))
    excluded = sorted((r for r in rows if not r["eligible"]), key=lambda r: r["sensor"])
    ranking = [
        dict(r, rank=n if r["eligible"] else None)
        for n, r in enumerate(ranked + excluded, 1)
    ]
    summary = {
        "total": len(rows),
        "eligible": len(ranked),
        "increased": sum(r["delta_eligible"] and r["delta"] > 0 for r in rows),
        "leader": ranked[0]["sensor"] if ranked else None,
    }
    return _view(ds, query, "weekly_rank", sensors, {"ranking": ranking}, summary)


def score_pairs(ds, sensor, scope=None, **filters):
    """Inspect every selected slot, including unmatched readings on either side."""
    query = _query(ds, scope, filters)
    cells = _sensor_cells(ds, sensor, query)
    readings = _readings(ds, sensor, cells)
    slots = []
    for c in cells:
        row = {
            "weekday": c.date0.weekday(),
            "slot": c.slot,
            "date0": c.date0.isoformat(),
            "date1": c.date1.isoformat(),
            "w0": c.w0,
            "w1": c.w1,
            "delta": c.delta,
            "reason": None if c.delta is not None else "no_pair",
        }
        if readings:
            row.update(raw0=readings[c.date0, c.slot], raw1=readings[c.date1, c.slot])
        slots.append(row)
    count = sum(r["delta"] is not None for r in slots)
    summary = {
        "sensor": sensor,
        "pairs": count,
        "expected": len(slots),
        "missing": len(slots) - count,
        "v_jam": None,
        "v_free": None,
        "valid_readings": None,
        "raw_step_min": None,
    }
    curve = []
    proxy = ds.meta.get("index_proxy", {})
    lo, hi = proxy.get("v_jam_exact"), proxy.get("v_free_exact")
    if readings:
        summary["raw_step_min"] = ds._score_samples.step
    if (
        proxy.get("mode") == "linear"
        and lo is not None
        and hi is not None
        and isfinite(lo)
        and isfinite(hi)
        and 0 < lo < hi
    ):
        summary.update(v_jam=lo, v_free=hi, valid_readings=proxy.get("valid_readings"))
        vmax = max([hi] + [v for a in readings.values() for v in a if v is not None])
        curve = [
            {"speed": 0, "score": 10},
            {"speed": lo, "score": 10},
            {"speed": hi, "score": 1},
            {"speed": max(hi * 1.05, vmax), "score": 1},
        ]
    return _view(
        ds, query, "score_pairs", [sensor], {"slots": slots, "curve": curve}, summary
    )
