"""Regression values independently checked by joining speeds to itself seven days apart."""

import json
from datetime import date, timedelta
from io import BytesIO
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from engine import weekly_diagnosis as weekly


def test_full_network_matches_independent_hourly_index():
    result = weekly.weekly_diagnosis()
    json.dumps(result, allow_nan=False)
    assert (result["previous_start"], result["previous_end"]) == (
        "2012-06-14",
        "2012-06-20",
    )
    assert (result["current_start"], result["current_end"]) == (
        "2012-06-21",
        "2012-06-27",
    )
    assert result["total_sites"] == result["mapped_sites"] == 207
    assert result["pairs"] == 24826
    assert result["expected_pairs"] == 207 * 7 * 24
    assert result["min_samples_per_hour"] == 10
    assert result["expected_samples_per_hour"] == 12
    assert result["coverage_threshold"] == 0.6
    assert "最近道路" in result["mapping_note"]
    assert "缺测" in result["missing_note"]
    roads = result["roads"]
    assert len(roads) == 16
    (excluded,) = result["excluded_roads"]
    assert excluded["name"] == "Stadium Way"
    assert excluded["pairs"] == 356
    assert excluded["coverage"] < 0.6
    assert sum(r["mapped_sites"] for r in roads + [excluded]) == 207
    assert roads == sorted(roads, key=lambda r: (-r["drop"], r["name"]))
    assert [r["rank"] for r in roads] == list(range(1, 17))
    assert [r["name"] for r in roads if r["drop"] > 0] == [
        "Foothill Freeway",
        "Glendale Freeway",
    ]
    assert roads[-1]["drop"] < 0  # 改善道路保留，供调用方按需筛选
    for road in roads:
        assert isinstance(road["sites"], int)
        assert road["sites"] == len(set(road["site_ids"])) <= road["mapped_sites"]
        assert road["expected_pairs"] == 168 * road["mapped_sites"]
        assert road["pairs"] == sum(h["pairs"] for h in road["hourly"])
        assert road["coverage"] == road["pairs"] / road["expected_pairs"] >= 0.6
        peak = road["peak"]
        assert peak["coverage"] >= 0.6
        assert peak["drop"] == max(h["drop"] for h in road["hourly"] if h["eligible"])
        assert peak["pairs"] == sum(d["pairs"] for d in peak["daily"])
        assert peak["days_total"] == len(peak["daily"]) <= 7
        assert peak["days_down"] == sum(
            d["previous"] > d["current"] for d in peak["daily"]
        )
        for day in peak["daily"]:
            assert date.fromisoformat(day["current_date"]) - date.fromisoformat(
                day["previous_date"]
            ) == timedelta(days=7)

    foothill, glendale = roads[:2]
    assert (foothill["sites"], foothill["pairs"]) == (8, 994)
    assert foothill["previous"] == pytest.approx(59.5940446170)
    assert foothill["current"] == pytest.approx(59.3997154802)
    assert foothill["drop"] == pytest.approx(0.1943291368)
    assert (glendale["sites"], glendale["pairs"]) == (23, 2815)
    assert glendale["drop"] == pytest.approx(0.1280153561)
    for road, hour, pairs, drop, down in [
        (foothill, 1, 40, 1.1515542328, 4),
        (glendale, 8, 108, 1.9416264441, 2),
    ]:
        peak = road["peak"]
        assert (peak["hour"], peak["pairs"]) == (hour, pairs)
        assert peak["drop"] == pytest.approx(drop)
        assert (peak["days_down"], peak["days_total"]) == (down, 5)


def test_hour_filter_recomputes_ranking_and_peak_coverage_separately():
    result = weekly.weekly_diagnosis(start_hour=7, end_hour=9)
    assert (result["start_hour"], result["end_hour"]) == (7, 9)
    first = result["roads"][0]
    assert first["name"] == "Hollywood Freeway"
    assert first["pairs"] == 402
    assert first["expected_pairs"] == 46 * 7 * 2
    assert first["drop"] == pytest.approx(1.7980455542)
    assert [h["hour"] for h in first["hourly"]] == [7, 8]
    early, late = first["hourly"]
    assert early["drop"] > late["drop"]
    assert not early["eligible"] and late["eligible"]
    assert first["peak"]["hour"] == 8
    assert first["peak"]["drop"] == pytest.approx(0.5687484901)
    assert first["peak"]["pairs"] == 223
    assert all(r["peak"]["hour"] in (7, 8) for r in result["roads"])


def _mount(monkeypatch, values, names, *, missing=()):
    """Build an in-memory seconds-based HDF5 file with an explicit column mapping."""
    n = values.shape[-1]
    rows = values.reshape(-1, n)
    clock = np.datetime64("2024-02-20", "s").astype("int64") + 300 * np.arange(
        len(rows)
    )
    ids = [str(i) for i in range(n)]
    source = BytesIO()
    source.name = "test.h5"
    with h5py.File(source, "w") as file:
        group = file.create_group("data")
        group["axis0"] = np.array(ids, dtype="S")
        group["axis1"] = np.delete(clock, missing)
        group["block0_values"] = np.delete(rows, missing, axis=0)
    mapping = {i: {"name": name} for i, name in zip(ids, names) if name}
    roads = SimpleNamespace(
        name="test.json", read_text=lambda encoding: json.dumps({"by_sensor": mapping})
    )
    monkeypatch.setattr(weekly, "_SPEEDS", source)
    monkeypatch.setattr(weekly, "_ROADS", roads)


def test_pair_before_averaging_and_count_days_not_sensors(monkeypatch):
    values = np.full((14, 24, 12, 3), 50.0)
    hour = values[:, 8]
    hour[0, :2, 0] = [0, np.nan]
    hour[7, :, 0] = 30
    hour[7, :2, 0] = [-1, np.inf]  # 10 samples count as one pair like 12
    hour[7, :, 1] = 60
    hour[1, :3, 0] = 0
    hour[8, :, 0] = 90  # prior has only 9 readings, discard both sides
    hour[2, :, 1] = 80
    hour[9, :3, 1] = [0, np.nan, -1]
    hour[9, :, 0] = 40
    hour[10, :, :2] = [45, 65]  # one site slower, daily road mean faster
    hour[5, :, 0] = 0
    hour[12, :, 1] = 0  # unmatched sites on this date cannot form a pair
    hour[13, :, 1] = 40
    _mount(monkeypatch, values, ["Road", "Road", None])

    result = weekly.weekly_diagnosis(start_hour=8, end_hour=9)
    assert result["unmapped_site_ids"] == ["2"]
    (road,) = result["roads"]
    assert (road["pairs"], road["expected_pairs"]) == (10, 14)
    assert road["previous_samples"] == road["current_samples"] == 118
    assert (road["previous"], road["current"], road["drop"]) == (50, 48, 2)
    peak = road["peak"]
    assert (peak["days_down"], peak["days_total"]) == (3, 6)
    assert [d["drop"] for d in peak["daily"]] == [5, 0, 10, -5, 0, 5]
    assert [d["pairs"] for d in peak["daily"]] == [2, 1, 1, 2, 2, 2]


def test_coverage_includes_unavailable_sites_and_accepts_exact_threshold(monkeypatch):
    values = np.full((14, 24, 12, 5), 50.0)
    values[7:, 9, :, :3] = 40
    values[7:, 9, :, 3:] = 0
    values[7:, 10, :, :] = 0
    _mount(monkeypatch, values, ["A"] * 5)
    (road,) = weekly.weekly_diagnosis(start_hour=9, end_hour=10)["roads"]
    assert (road["sites"], road["mapped_sites"]) == (3, 5)
    assert road["coverage"] == road["peak"]["coverage"] == 0.6
    assert road["pairs"] == 21
    result = weekly.weekly_diagnosis(start_hour=10, end_hour=11)
    assert result["roads"] == []
    (excluded,) = result["excluded_roads"]
    assert excluded["pairs"] == excluded["sites"] == 0
    assert excluded["drop"] is None
    json.dumps(result, allow_nan=False)


def test_ignore_partial_tail_align_interior_gap_and_break_ties(monkeypatch):
    values = np.full((15, 24, 12, 2), 60.0)
    values[7:14, 22:, :, :] = 50
    values[-1] = 1
    # An interior missing row, and a final day ending at 23:50.
    _mount(monkeypatch, values, ["Z", "A"], missing=[12, len(values) * 288 - 1])
    result = weekly.weekly_diagnosis(start_hour=22)
    assert (result["previous_start"], result["current_end"]) == (
        "2024-02-20",
        "2024-03-04",
    )
    assert [road["name"] for road in result["roads"]] == ["A", "Z"]
    for road in result["roads"]:
        assert road["pairs"] == 14
        assert road["drop"] == 10
        assert road["peak"]["hour"] == 22
        assert road["peak"]["days_down"] == 7


@pytest.mark.parametrize(
    "hours", [(-1, 24), (0, 25), (7, 7), (23, 1), (False, 1), (1, 2.0)]
)
def test_reject_invalid_hours(hours):
    with pytest.raises(ValueError, match="start_hour"):
        weekly.weekly_diagnosis(start_hour=hours[0], end_hour=hours[1])


def test_insufficient_history_or_missing_mapping_never_falls_back(monkeypatch):
    _mount(monkeypatch, np.ones((13, 24, 12, 1)), ["A"])
    with pytest.raises(ValueError, match="14"):
        weekly.weekly_diagnosis()
    _mount(monkeypatch, np.ones((14, 24, 12, 1)), [None])
    with pytest.raises(ValueError, match="映射"):
        weekly.weekly_diagnosis()
