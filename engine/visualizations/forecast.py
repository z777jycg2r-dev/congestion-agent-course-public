"""Read-only projections of the two historical score baselines."""

import re

from engine.forecast import HORIZONS, METHODS, evaluate_forecast

TRACE = "forecast_trace"
METRICS = "forecast_metrics"


def _check_request(sensor, horizon_min, kind):
    if not isinstance(sensor, str) or not re.fullmatch(r"(?:METR-)?[0-9]{6}", sensor):
        raise ValueError("expected a METR-LA sensor")
    if type(horizon_min) is not int or horizon_min not in HORIZONS:
        raise ValueError("unsupported forecast horizon")
    if kind not in (TRACE, METRICS):
        raise ValueError("unsupported forecast view")
    return sensor.removeprefix("METR-")


def project(result, horizon_min=15, *, kind=TRACE):
    """Project a trusted evaluate_forecast result. Never infer points from errors."""
    if result.get("source") != "METR-LA" or result.get("slot_minutes") != 15:
        raise ValueError("expected METR-LA 15-minute scores")
    sensor = _check_request(result["road_id"], horizon_min, kind)
    splits = result["splits"]
    scores = {(row["horizon_min"], row["method"]): row for row in result["metrics"]}
    keys = [(m, method) for m in HORIZONS for method in METHODS]
    if set(scores) != set(keys) or len(result["metrics"]) != len(keys):
        raise ValueError("expected all three horizons and both methods")
    datasets = dict(
        splits=[row.copy() for row in splits], metrics=[scores[k].copy() for k in keys]
    )
    if kind == TRACE:
        points = result.get("points")
        if (
            not points
            or len(points) != scores[horizon_min, METHODS[0]]["possible"]
            or any(row["horizon_min"] != horizon_min for row in points)
        ):
            raise ValueError("no matching test trace")
        datasets["points"] = [row.copy() for row in points]
    scope = dict(
        entity_type="sensor",
        entity_id=sensor,
        slot_min=result["slot_minutes"],
        horizon_min=horizon_min,
        unit="score_point",
        historical_backtest=True,
        calibration=result["calibration"],
        start_time=splits[0]["start_time"],
        end_time=splits[-1]["end_time"],
    )
    return dict(
        kind=kind,
        scope=scope,
        datasets=datasets,
        summary={k: result[k] for k in ("n_train", "n_val", "n_test")},
        algorithm="weekday_slot_backtest_v1",
    )


def build(dataset, sensor, horizon_min=15, *, kind=TRACE):
    """Compute one requested chart from the already bound dataset and sensor."""
    sensor = _check_request(sensor, horizon_min, kind)
    if dataset.source != "METR-LA" or dataset.slot_minutes != 15:
        raise ValueError("expected METR-LA 15-minute scores")
    result = evaluate_forecast(
        dataset, "METR-" + sensor, trace_horizon=horizon_min if kind == TRACE else None
    )
    if "error" in result:
        raise ValueError(result["error"])
    return project(result, horizon_min, kind=kind)


def forecast_trace(dataset, sensor, horizon_min=15):
    return build(dataset, sensor, horizon_min)


def forecast_metrics(dataset, sensor, horizon_min=15):
    return build(dataset, sensor, horizon_min, kind=METRICS)
