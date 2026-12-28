"""Offline checks across the analytical snapshot, hour grid and station audit."""

import json
from copy import deepcopy

import numpy as np
import pytest

from engine import weekly_diagnosis as weekly
from engine.diagnostic_advice import diagnostic_advice
from engine.road_state import Window
from engine.visualizations import roads


def test_profile_and_audit_share_one_read(monkeypatch):
    weekly._cached_stats.cache_clear()
    a = Window().calculate()

    def fail(*args, **kwargs):
        pytest.fail("a projection reopened HDF5 or recalculated the ranking")

    monkeypatch.setattr(weekly, "_raw_hours", fail)
    monkeypatch.setattr(Window, "calculate", fail)
    grid = roads.road_hour_grid(a)
    v = roads.road_coverage(a, sensor="769953")
    assert grid["datasets"]["cells"] == v["datasets"]["cells"]
    assert len(json.dumps(v, allow_nan=False)) < 150 * 1024
    cells = v["datasets"]["cells"]
    assert len(cells) == 168
    assert sum(c["pairs"] for c in cells) == 994
    assert v["summary"]["drop"] == pytest.approx(0.1943291368)
    assert v["summary"]["expected_pairs"] == 1344
    assert (
        v["summary"]["peak_hour"],
        v["summary"]["days_down"],
        v["summary"]["days_total"],
    ) == (1, 4, 5)
    assert [round(c["drop"], 2) if c["pairs"] else None for c in cells[1::24]] == [
        -2.01,
        1.43,
        2.8,
        None,
        None,
        3.07,
        0.48,
    ]
    for h in v["datasets"]["hourly"]:
        col = cells[h["hour"] :: 24]
        assert sum(c["pairs"] for c in col) == h["pairs"]
        if h["pairs"]:
            assert h["drop"] == pytest.approx(
                sum(c["pairs"] * c["drop"] for c in col if c["pairs"]) / h["pairs"]
            )
        if 2 <= h["hour"] < 7:
            assert (h["pairs"], h["expected_pairs"], h["eligible"]) == (32, 56, False)
    item = v["datasets"]["stations"][1]
    audit = weekly.audit_pairs([{"sensor": "769953", "day": "2012-06-14", "hour": 1}])[
        0
    ]
    assert audit["drop"] == pytest.approx(item["drop"])
    assert (item["previous"], item["current"]) == pytest.approx(
        (43.2535, 49.9178), abs=0.0001
    )


@pytest.mark.parametrize("name,n", [("2", 2), ("Zoo Drive", 4)])
def test_saturday_absence_is_not_another_day(name, n):
    all_week = Window((23, 24)).calculate()
    row = weekly.road_cohort(all_week)[name]
    assert "daily_all" not in row and "daily_all" not in row["peak"]
    assert all("reason" not in d for d in row["peak"]["daily"])
    saturday = weekly.road_detail(all_week, name)["daily"][2]
    assert saturday["current_date"] == "2012-06-23"
    assert saturday["drop"] is None and saturday["pairs"] == 0
    assert saturday["reason"] == "no_pair"
    whole = roads.road_hour_grid(all_week, name)
    assert whole["datasets"]["cells"][2]["pairs"] == 0
    part = Window((20, 24), weekdays=(5,)).calculate()
    view = roads.road_coverage(part, name)
    assert view["summary"]["pairs"] == n
    assert view["summary"]["expected_pairs"] == 4 * n
    assert view["summary"]["peak_hour"] is None
    assert [s["previous_count"] for s in view["datasets"]["stations"]] == [12, 6, 0, 0]
    narrow = roads.road_coverage(
        Window((23, 24), include_dates=("2012-06-16",)).calculate(), name
    )
    assert narrow["summary"]["reason"] == "no_pair"
    (c,) = narrow["datasets"]["cells"]
    assert (
        c["previous_qualified"],
        c["current_qualified"],
        c["pairs"],
        c["expected_pairs"],
    ) == (0, n, 0, n)
    (station,) = narrow["datasets"]["stations"]
    assert station["previous"] is None and station["current"] > 0
    assert station["current_count"] == 12 and station["drop"] is None
    assert narrow["datasets"]["hourly"][0]["days_total"] == 0


def test_thresholds_and_zero(monkeypatch):
    raw = np.full((2, 7, 24, 12, 5), 40.0)
    raw[0, :, :, :2, 0] = 0
    raw[0, :, :, :3, 3:] = 0
    raw[1, :, 1, :, :3] = 50
    from datetime import date

    monkeypatch.setattr(
        weekly, "_raw_hours", lambda: (date(2024, 1, 1), list("12345"), raw)
    )
    monkeypatch.setattr(
        weekly,
        "_road_mapping",
        lambda: {"by_sensor": {s: {"name": "Road"} for s in "12345"}},
    )
    monkeypatch.setattr(weekly, "_stats", weekly._read_stats)
    result = weekly.weekly_diagnosis(start_hour=0, end_hour=2)
    v = roads.road_coverage(result, "Road", sensor="4")
    assert v["summary"]["coverage"] == 0.60 and v["summary"]["eligible"]
    assert v["summary"]["rank"] is None and v["summary"]["peak_hour"] is None
    assert v["datasets"]["cells"][0]["drop"] == 0
    assert v["datasets"]["cells"][0]["reason"] is None
    station = v["datasets"]["stations"][0]
    assert station["previous_count"] == 9 and station["drop"] is None
    assert v["datasets"]["hourly"][1]["drop"] == -10


def test_projection_preserves_filters_and_rejects_wrong_identity():
    r = Window(
        (7, 9), weekdays=(0, 1, 2, 3, 4), exclude_dates=("2012-06-19",)
    ).calculate()
    v = roads.road_hour_grid(r, "Hollywood Freeway")
    assert len(v["datasets"]["cells"]) == 8
    assert v["scope"]["current_dates"] == [
        "2012-06-21",
        "2012-06-22",
        "2012-06-25",
        "2012-06-27",
    ]
    with pytest.raises(ValueError):
        roads.road_coverage(r, "Hollywood Freeway", sensor="769953")
    with pytest.raises(ValueError):
        roads.road_hour_grid(r, "not a group")
    with pytest.raises(ValueError):
        roads.road_hour_grid(dict(r, current_dates=[]), "Hollywood Freeway")


def test_scope_comparison_needs_neither_rerank_nor_top_k(monkeypatch):
    a = Window().calculate()
    b = Window((17, 19)).calculate()
    a["items"] = a["ranking"][:1]
    b["items"] = b["ranking"][:1]
    snapshot = roads.road_snapshot(b)
    snapshot["roads"].reverse()
    before = deepcopy(a)
    monkeypatch.setattr(
        weekly, "_stats", lambda: pytest.fail("comparison must be read-only")
    )
    view = roads.scope_compare(a, snapshot)
    assert before == a
    matched = {r["name"]: r for r in view["datasets"]["roads"]}
    assert len(matched) == 17
    for name, start, end, prior, current in [
        ("Foothill Freeway", 1, 2, 0.194329, 0.415497),
        ("Glendale Freeway", 2, 1, 0.128015, 0.582494),
    ]:
        r = matched[name]
        assert r["featured"] and (r["before_rank"], r["after_rank"]) == (start, end)
        assert (r["before_drop"], r["after_drop"]) == pytest.approx(
            (prior, current), abs=0.000001
        )
    assert matched["Stadium Way"]["before_drop"] is None
    assert matched["Stadium Way"]["before_reason"] == "insufficient_coverage"
    with pytest.raises(ValueError):
        roads.scope_compare(a, dict(snapshot, road_revision="other"))


def test_only_bound_graph_evidence_is_projected():
    report = Window().calculate()
    row = report["ranking"][0]
    case = dict(diagnostic_advice(row), road=row["name"], hour=row["peak"]["hour"])
    report["advice"] = [case]
    view = roads.advice_path(report, hour=1)
    assert view["summary"]["actionable"] is False
    assert [list(x.values()) for x in view["datasets"]["paths"]] == case["paths"]
    assert len(view["datasets"]["paths"]) == 2
    assert "href" not in json.dumps(view)
    with pytest.raises(ValueError):
        roads.advice_path(report, hour=2)
    with pytest.raises(ValueError):
        roads.advice_path(report, "Glendale Freeway")
    case["options"][0]["actionable"] = True
    with pytest.raises(ValueError):
        roads.advice_path(report)
    scenario = diagnostic_advice(None)
    assert roads.advice_path(scenario)["summary"]["basis"] == "scenario"
    assert (
        roads.advice_path(dict(scenario, paths=[], options=[], citations=[]))[
            "summary"
        ]["reason"]
        == "no_evidence"
    )
