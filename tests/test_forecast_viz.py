"""Offline checks for the point/score contract, including unequal target sets."""

import json
from datetime import datetime, timedelta
from math import sqrt
from pathlib import Path

import pytest

from engine.adapters import from_metr_la
from engine.forecast import evaluate_forecast
from engine.schema import CongestionRecord, Dataset
from engine.time_utils import SHANGHAI
from engine.visualizations.forecast import forecast_metrics, forecast_trace, project


@pytest.fixture(scope="module")
def la():
    path = Path(__file__).resolve().parents[1] / "data" / "METR-LA.h5"
    if not path.exists():
        pytest.skip("optional local METR-LA archive")
    return from_metr_la(str(path))


def synthetic(n=100, missing=(), replacements=None):
    start = datetime(2023, 1, 4, 12, 30, tzinfo=SHANGHAI)
    ds = Dataset("LA", "METR-LA", "test", start + timedelta(minutes=n * 15), 15)
    for i in reversed(range(n)):
        if i not in missing:
            ds.add(
                CongestionRecord(
                    "METR-123456",
                    "sample",
                    start + timedelta(minutes=15 * i),
                    (replacements or {}).get(i, 3.0),
                )
            )
    return ds


@pytest.mark.parametrize(
    "minutes,n,expected",
    [
        (15, 538, [(0.5374, 1.4706), (1.5024, 2.6618)]),
        (30, 537, [(0.8767, 2.2295), (1.4942, 2.6520)]),
        (60, 535, [(1.4273, 3.1022), (1.4850, 2.6447)]),
    ],
)
def test_recompute_test_errors(la, minutes, n, expected):
    raw = evaluate_forecast(la, "METR-717462", trace_horizon=minutes)
    v = project(raw, minutes)
    assert v["scope"]["calibration"] == "full_28_days"
    assert v["summary"] == dict(n_train=1612, n_val=537, n_test=539)
    points = v["datasets"]["points"]
    assert len(points) == n
    for i, row in enumerate(points):
        origin = datetime.fromisoformat(row["origin_time"])
        assert origin == datetime(2012, 4, 16) + timedelta(minutes=(2149 + i) * 15)
        assert datetime.fromisoformat(row["target_time"]) == origin + timedelta(
            minutes=minutes
        )
    metrics = project(raw, minutes, kind="forecast_metrics")
    assert "points" not in metrics["datasets"]
    for score, (mae, rmse) in zip(
        [m for m in metrics["datasets"]["metrics"] if m["horizon_min"] == minutes],
        expected,
        strict=True,
    ):
        method = score["method"]
        errors = [abs(row[method] - row["observed"]) for row in points]
        assert errors == [row[method + "_abs_error"] for row in points]
        assert score["mae"] == pytest.approx(sum(errors) / n)
        assert score["rmse"] == pytest.approx(sqrt(sum(e**2 for e in errors) / n))
        assert raw["horizons"][f"{minutes}min"][method] == dict(MAE=mae, RMSE=rmse, n=n)
        assert score["same_sample"] and score["common_n"] == n
    assert len(json.dumps(v, allow_nan=False, separators=(",", ":"))) < 150 * 1024


def test_source_clock_and_real_gaps(la):
    v = forecast_trace(la, "717462")
    row = next(
        x for x in v["datasets"]["points"] if x["target_time"] == "2012-05-11T20:00"
    )
    assert row["origin_time"] == "2012-05-11T19:45"
    assert row["train_n"] == 2
    assert [
        row[k]
        for k in (
            "observed",
            "persistent",
            "hist_mean",
            "persistent_abs_error",
            "hist_mean_abs_error",
        )
    ] == pytest.approx([1.367, 8.937, 9.44, 7.57, 8.073])
    scores = forecast_metrics(la, "METR-767573")["datasets"]["metrics"]
    assert [s["n"] for s in scores[:2]] == [504, 506]
    assert not scores[0]["same_sample"]


def test_missing_target_is_not_a_missing_prediction():
    ds = synthetic(missing={81}, replacements={85: float("nan")})
    v = forecast_trace(ds, "123456")
    p = v["datasets"]["points"]
    assert p[0]["observed"] is None and p[0]["observed_reason"] == "no_observation"
    assert p[0]["persistent"] == 3 and p[0]["persistent_abs_error"] is None
    assert p[1]["persistent"] is None and p[1]["persistent_reason"] == "no_origin"
    assert p[2]["persistent_abs_error"] == 0
    assert p[2]["train_n"] == 0 and p[2]["hist_mean_reason"] == "no_training_match"
    m = v["datasets"]["metrics"]
    assert m[0]["mae"] == m[0]["rmse"] == 0 and m[0]["n"] == 15
    assert m[1]["mae"] is m[1]["rmse"] is None and m[1]["n"] == 0
    json.dumps(v, allow_nan=False)


def test_equal_counts_do_not_guarantee_equal_samples():
    # 1000 slots, test starts at 800. Target 802 has no training match, 804 has no origin.
    ds = synthetic(1000, missing={802 - 672, 803})
    d = forecast_trace(ds, "123456")["datasets"]
    a, b = d["metrics"][:2]
    assert a["n"] == b["n"] == 197 and a["common_n"] == 196
    assert not a["same_sample"] and not b["same_sample"]
    assert d["points"][1]["hist_mean"] is None
    assert d["points"][3]["hist_mean"] == 3


def test_history_never_uses_validation_or_test_values():
    # For target 2700 the 2028 slot is in validation, 1356 and 684 are in training.
    ds = synthetic(
        3000, replacements={12: 2, 684: 3, 1356: 4, 2028: 10, 2699: 8, 2700: 9}
    )
    point = forecast_trace(ds, "123456")["datasets"]["points"][299]
    assert point["train_n"] == 3 and point["hist_mean"] == 3
    assert point["persistent"] == 8 and point["observed"] == 9


def test_no_invented_trace_or_cross_horizon_reuse():
    ds = synthetic()
    raw = evaluate_forecast(ds, "METR-123456")
    assert "points" not in raw
    with pytest.raises(ValueError):
        project(raw)
    raw = evaluate_forecast(ds, "METR-123456", trace_horizon=30)
    with pytest.raises(ValueError):
        project(raw, 15)
    project(raw, 30)["datasets"]["points"].clear()
    assert raw["points"]
    with pytest.raises(ValueError):
        evaluate_forecast(ds, "METR-123456", (17,))
    with pytest.raises(ValueError):
        forecast_trace(synthetic(49), "123456")
    ds.source = "other"
    with pytest.raises(ValueError):
        forecast_metrics(ds, "123456")


@pytest.mark.parametrize(
    "sensor,horizon",
    [
        ("000000", 15),
        ("123456", True),
        ("123456", 15.0),
        ("123456", 45),
        ("123456<script>", 30),
    ],
)
def test_reject_unsupported_scope(sensor, horizon):
    with pytest.raises(ValueError):
        forecast_trace(synthetic(), sensor, horizon)
