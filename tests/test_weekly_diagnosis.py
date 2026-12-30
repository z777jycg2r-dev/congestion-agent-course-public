"""Regression values independently checked by joining speeds to itself seven days apart."""

import json
from datetime import date, timedelta
from io import BytesIO
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from engine import verified_query, weekly_diagnosis as weekly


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


@pytest.mark.parametrize("hours,weekdays,excluded", [
    ((0, 24), (), ()),
    ((17, 19), (0, 1, 2, 3, 4), ("2012-06-22",)),
    ((7, 21), (1, 2, 3, 5), ()),
])
def test_native_directions_match_every_eligible_hour(hours, weekdays, excluded):
    """Both tools must expose identical direction sets, including small changes."""
    from engine.road_state import weekly_road_diagnosis, road_evidence
    ds = SimpleNamespace(source="METR-LA", version="offline")
    runtime = SimpleNamespace(context={"agent": SimpleNamespace(ds=ds)})
    scope = (hours, weekdays, (), excluded)
    ranking, _ = weekly_road_diagnosis.func(runtime, *scope, limit=207)
    assert ranking["items"]
    for item in ranking["items"]:
        data, _ = road_evidence.func(runtime, item["name"], ["hourly"], *scope)
        losses = sorted((r["previous"]-r["current"] for r in data["hourly"]
                         if r["eligible"] and r["previous"] > r["current"]), reverse=True)
        assert [r["drop"] for r in item["largest_hourly_losses"]] == pytest.approx(losses[:3])
        assert all(r["hour"] in data["hours_by_speed_change"]["slower"]
                   for r in item["largest_hourly_losses"])
        by_hour = {r["hour"]: r for r in data["hourly"]}
        for peak in item["largest_hourly_losses"]:
            original = by_hour[peak["hour"]]
            assert 0 <= peak["days_down"] == original["days_down"]
            assert peak["days_total"] == original["days_total"] > 0
        groups = data["hours_by_speed_change"]
        assert groups == item["hours_by_speed_change"]
        assert sorted(h for group in groups.values() for h in group) == list(range(*hours))
        assert len(groups["slower"]) == item["eligible_declining_hours"]
        for row in data["hourly"]:
            h = row["hour"]
            if not row["eligible"]:
                assert h in groups["insufficient_coverage"]
            elif row["current"] > row["previous"]:
                assert h in groups["faster"]
            elif row["current"] < row["previous"]:
                assert h in groups["slower"]
            else:
                assert h in groups["equal"]
        if hours == (0, 24) and item["name"] == "Foothill Freeway":
            assert groups["faster"] == [0, 8, 18]
        if hours == (0, 24) and item["name"] == "Glendale Freeway":
            assert 12 in groups["faster"]


_METR = SimpleNamespace(source="METR-LA", version="offline")


@pytest.mark.parametrize("end", [
    date(2012, 5, 13), date(2012, 5, 28), date(2012, 6, 9), date(2012, 6, 27)
])
def test_p85_full_network_independent_raw_pairs(end):
    """Reconstruct each site separately, using raw H5 values and calendar dates."""
    from statistics import fmean

    report = verified_query.p85_weekly(_METR, end)
    json.dumps(report, allow_nan=False)
    scope = report["scope"]
    dates = ["reference_start", "reference_end", "previous_start", "previous_end",
             "current_start", "current_end"]
    assert [scope[k] for k in dates] == [
        (end - timedelta(days=n)).isoformat() for n in (73, 14, 13, 7, 6, 0)
    ]
    assert (scope["slot_minutes"], scope["expected_pairs"], scope["min_pairs"]) == (15, 672, 538)
    rows = {r["sensor"]: r for r in report["rows"]}
    assert not rows.keys() & report["exclusions"].keys()
    rows.update(report["exclusions"])
    with h5py.File(weekly._SPEEDS, "r") as h5:
        group = h5["df"]
        ids = [s.decode() for s in group["axis0"][:]]
        days = group["axis1"][:].astype("datetime64[ns]").astype("datetime64[D]")
        mask = (days > np.datetime64(end - timedelta(days=74))) & (days <= np.datetime64(end))
        raw = group["block0_values"][:][mask]
    assert set(ids) == set(rows) and len(rows) == 207
    for sensor, column in zip(ids, raw.T):
        row = rows[sensor]
        slots = np.ma.masked_invalid(np.ma.masked_less_equal(column, 0))
        quarters = slots.reshape(-1, 3).mean(axis=1).filled(np.nan)
        history = quarters[:5760]
        valid = history[np.isfinite(history)]
        ref = np.quantile(valid, 0.85)
        assert row["ref_n"] == len(valid)
        assert row["ref85"] == pytest.approx(ref, abs=1e-12)
        before, after = quarters[5760:].reshape(2, 672)
        pairs = np.isfinite(before + after)
        assert row["pairs"] == row["rawpairs"] == pairs.sum()
        assert row["coverage"] == pairs.sum() / 672
        assert row["eligible"] == (pairs.sum() >= 538)
        assert (sensor in report["exclusions"]) == (pairs.sum() < 538)
        for metric, transform in (
            ("p85", lambda v: np.clip(ref - v, 0, None) * 100 / ref),
            ("speed", lambda v: v),
            ("low35", lambda v: (v < 35) * 100),
        ):
            a, b = transform(before[pairs]), transform(after[pairs])
            assert row[metric + "_w0"] == pytest.approx(fmean(a), abs=1e-10)
            assert row[metric + "_w1"] == pytest.approx(fmean(b), abs=1e-10)
            assert row[metric + "_change"] == pytest.approx(fmean(b - a), abs=1e-10)
    summary = report["summary"]
    if end == date(2012, 5, 13):
        assert (summary["total_sites"], summary["eligible"], summary["worse"]) == (207, 202, 129)
        assert (summary["pairs"], summary["all_pairs"]) == (134076, 136067)
        assert summary["p85_change"] == pytest.approx(0.8074583424082922, abs=1e-12)
    if end == date(2012, 6, 9):
        assert rows["767495"]["pairs"] == 537 and rows["767495"]["rank"] is None
        assert rows["767610"]["pairs"] == 538 and rows["767610"]["rank"] is not None
    if end == date(2012, 6, 27):
        assert report["rows"] == [] and summary["max_pairs"] == 525
        assert summary["p85_change"] is None


@pytest.mark.parametrize("sort_by,rank,first,value", [
    ("p85_change", "p85_rank", "718045", 7.827592256703941),
    ("p85_w1", "p85_levelrank", "716339", 37.57113424058862),
    ("speed_w1", "speed_levelrank", "771667", 30.53049099269338),
    ("speed_change", "speed_rank", "718045", -4.991105143811922),
    ("low35_w1", "low35_levelrank", "771667", 72.02380952380952),
    ("low35_change", "low35_rank", "718045", 11.127819548872179),
])
def test_p85_csv_ranks_include_ties_and_keep_exclusions(sort_by, rank, first, value):
    report = verified_query.p85_weekly(_METR, "2012-05-13", sort_by=sort_by)
    rows = report["rows"]
    assert len(rows) == 202 and rows[0]["sensor"] == first
    assert rows[0][sort_by] == pytest.approx(value, abs=1e-12)
    sign = 1 if sort_by in {"speed_w1", "speed_change"} else -1
    assert rows == sorted(rows, key=lambda r: (sign * r[sort_by], r["sensor"]))
    for row in rows:
        better = sum(sign * other[sort_by] < sign * row[sort_by] for other in rows)
        assert row["rank"] == row[rank] == better + 1
    assert all(r[rank] is r["rank"] is None for r in report["exclusions"].values())


def test_p85_single_sensor_preserves_full_cohort_and_unranked_measurements():
    query = verified_query.p85_weekly
    top = query(_METR, "2012-05-13", limit=2)
    assert len(top["rows"]) == 2
    point = query(_METR, "2012-05-13", sensor="717462")
    assert point["summary"] == top["summary"]
    (row,) = point["rows"]
    assert (row["sensor"], row["pairs"], row["rank"], row["p85_levelrank"]) == ("717462", 671, 8, 13)
    assert row["p85_change"] == pytest.approx(5.175629959698707, abs=1e-12)
    (excluded,) = query(_METR, "2012-05-13", sensor="716939")["rows"]
    assert excluded == top["exclusions"]["716939"]
    assert excluded["pairs"] == 517 and excluded["reason"] == "insufficient_coverage"
    assert excluded["p85_w1"] is not None and excluded["rank"] is None
    for day in ("2012-05-12", "2012-06-28"):
        with pytest.raises(ValueError, match="60 historical days"):
            query(_METR, day)
    for kwargs in (dict(sensor="000000"), dict(sort_by="delta"), dict(limit=0), dict(limit=208)):
        with pytest.raises(ValueError):
            query(_METR, "2012-05-13", **kwargs)
    with pytest.raises(ValueError, match="dataset"):
        query(SimpleNamespace(source="uploaded"), "2012-05-13")
