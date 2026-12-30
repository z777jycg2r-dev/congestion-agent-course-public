"""Offline invariants across the score query, projected views and raw slice."""

import json
from datetime import datetime, timedelta
from math import fsum

import pytest

from engine.adapters import from_metr_la
from engine.schema import CongestionRecord, Dataset
from engine.time_utils import to_shanghai
from engine.turn_plan import Query
from engine.verified_query import execute
from engine.visualizations.weekly import score_pairs, weekly_profile, weekly_rank


@pytest.fixture(scope="module")
def ds():
    return from_metr_la("data/METR-LA.h5")


def test_hourly_profile_and_raw_speed(ds):
    result = execute(ds, Query(metric="delta", sensor="717462"))
    v = weekly_profile(ds, result["rows"][0]["sensor"], result["scope"])
    s, d = v["summary"], v["datasets"]
    assert (s["peak_hour"], s["largest_increase_hour"]) == (16, 19)
    assert (s["pairs"], s["expected"]) == (671, 672)
    assert [r["hour"] for r in d["hourly"]] == list(range(24))
    assert len(d["daily"]) == len(d["speed_daily"]) == 168
    for h, a, b, delta in [
        (16, 4.87725, 7.54475, 2.66750),
        (19, 1.92214, 4.92121, 2.99907),
    ]:
        r = d["hourly"][h]
        assert r["pairs"] == r["expected"] == 28
        assert (r["w0"], r["w1"], r["delta"]) == pytest.approx((a, b, delta), abs=5e-6)
    for level in ("hourly", "daily"):
        back = fsum(r["delta"] * r["pairs"] for r in d[level]) / s["pairs"]
        assert back == pytest.approx(result["rows"][0]["delta"])
    speed = d["speed_hourly"][19]
    assert speed["n0"] == speed["n1"] == speed["expected"] == 84
    assert (speed["speed0"], speed["speed1"], speed["drop_pct"]) == pytest.approx(
        (64.74, 47.06, 27.315), abs=0.005
    )
    assert [
        r["speed1"]
        for r in d["speed_daily"]
        if r["hour"] == 19 and r["date1"][-2:] in ("07", "11", "12")
    ] == pytest.approx([18.01, 22.71, 16.77], abs=0.005)
    json.dumps(v, allow_nan=False)


def test_rank_and_legacy_contract(ds):
    v = weekly_rank(ds)
    assert v["summary"] == {
        "total": 207,
        "eligible": 202,
        "increased": 130,
        "leader": "718045",
    }
    rows = v["datasets"]["ranking"]
    assert [r["sensor"] for r in rows[:3]] == ["718045", "772178", "717458"]
    assert [r["delta"] for r in rows[:3]] == pytest.approx(
        [0.8197, 0.7146, 0.7118], abs=0.00005
    )
    assert rows[8]["sensor"] == "717462" and rows[8]["pairs"] == 671
    assert [rows[8][k] for k in ("w1", "paired_w1", "paired_w0")] == pytest.approx(
        [3.929176, 3.930799, 3.270821], abs=0.000005
    )
    assert weekly_rank(ds, metric="w1")["summary"]["leader"] == "771667"
    for query in (
        Query(metric="delta", complete_pairs=True),
        Query(metric="w0", hours=(9, 14), weekdays=(2, 3), order="asc"),
        Query(metric="delta", sensors=("716958", "717462"), limit=2),
    ):
        legacy = execute(ds, query)
        current = weekly_rank(ds, legacy["scope"])
        ranked = current["datasets"]["ranking"]
        by_sensor = {r["sensor"]: r for r in ranked}
        for old in legacy["rows"]:
            assert {k: by_sensor[old["sensor"]][k] for k in old} == old
        if query.sensors:
            assert legacy["rows"][0]["sensor"] == "716958"
            assert current["summary"]["leader"] == "717462"
            assert [r["rank"] for r in ranked] == [1, 2]
        else:
            assert [r["sensor"] for r in ranked if r["eligible"]] == [
                r["sensor"] for r in legacy["rows"]
            ]
        assert current["summary"]["eligible"] == legacy["cohort"]
        if query.complete_pairs:
            assert current["summary"]["leader"] == "772178"
            assert legacy["cohort"] == 118
            assert all(r["rank"] is None and not r["eligible"] for r in ranked[118:])
            assert legacy["exclusions"]["717462"]["missing"] == ["2012-05-05 09:45"]


def test_raw_proof_missing_and_both_sides(ds):
    v = score_pairs(ds, "717462")
    s = v["summary"]
    assert (s["v_jam"], s["v_free"], s["valid_readings"]) == pytest.approx(
        (26.25, 68.88888889, 1595245)
    )
    rows = v["datasets"]["slots"]
    assert len(rows) == 672
    (missing,) = [r for r in rows if r["reason"]]
    assert (missing["date0"], missing["date1"], missing["slot"]) == (
        "2012-05-05",
        "2012-05-12",
        39,
    )
    assert missing["raw0"] == [None] * 3 and missing["w1"] is not None
    assert rows[65]["raw1"] == pytest.approx([67.889, 69.125, 43.889], abs=0.0005)
    assert rows[65]["w1"] == 2.813
    for r in rows:
        for side in ("0", "1"):
            valid = [x for x in r["raw" + side] if x is not None]
            if valid:
                speed = sum(valid) / len(valid)
                score = 1 + 9 * (s["v_free"] - speed) / (s["v_free"] - s["v_jam"])
                assert r["w" + side] == round(min(10, max(1, score)), 3)
        if not r["reason"]:
            assert r["delta"] == r["w1"] - r["w0"]
    json.dumps(v, allow_nan=False)


def test_alternate_sensor_and_scope(ds):
    q = Query(metric="delta", weekdays=(6, 5, 5), hours=(17, 20), sensor="716958")
    v = weekly_profile(ds, "716958", q)
    assert v["scope"]["date_pairs"] == [
        ["2012-05-05", "2012-05-12"],
        ["2012-05-06", "2012-05-13"],
    ]
    assert v["summary"]["expected"] == 24
    assert v["summary"]["delta"] == execute(ds, q)["rows"][0]["delta"]
    assert len(score_pairs(ds, "716958", q)["datasets"]["slots"]) == 24
    with pytest.raises(ValueError):
        weekly_profile(ds, "717462", q)
    with pytest.raises(ValueError):
        weekly_profile(ds, "999999")
    with pytest.raises(ValueError):
        weekly_rank(ds, metric="speed", day="2012-05-12")
    with pytest.raises(ValueError):
        score_pairs(ds, "716958", hours=(18, 18))


def sample(values):
    start = to_shanghai(datetime(2024, 1, 3))
    ds = Dataset("test", "METR-LA", "v1", start + timedelta(days=14), 15)
    for i, (a, b) in enumerate(values):
        for week, v in enumerate((a, b)):
            if v is not None:
                t = start + timedelta(days=7 * week, minutes=15 * i)
                ds.add(CongestionRecord("METR-111111", "sample", t, v))
    ds.records.reverse()
    return ds


def test_boundary_holes_ties_and_non_monday_windows():
    ds = sample([(4, 3)] * 8 + [(3, 3)] * 8 + [(None, 5)] * 4)
    filters = {"weekdays": (2,), "hours": (0, 5)}
    v = weekly_profile(ds, "111111", **filters)
    assert [r["hour"] for r in v["datasets"]["hourly"]] == [0, 1, 2, 3, 4]
    assert "speed_hourly" not in v["datasets"]
    assert v["summary"]["peak_hour"] == 0
    assert v["summary"]["largest_increase_hour"] is None
    assert v["datasets"]["hourly"][2]["delta"] == 0
    assert v["datasets"]["hourly"][4]["reason"] == "no_pair"
    assert v["datasets"]["hourly"][4]["delta"] is None
    (row,) = weekly_rank(ds, **filters)["datasets"]["ranking"]
    assert row["eligible"] and row["pairs"] == 16 and row["possible"] == 20
    assert row["missing"][0] == "2024-01-03 04:00"
    assert not weekly_rank(ds, complete_pairs=True, **filters)["summary"]["eligible"]
    ds.records.pop()
    assert not weekly_rank(ds, **filters)["summary"]["eligible"]
    (row,) = weekly_rank(ds, metric="w1", **filters)["datasets"]["ranking"]
    assert row["eligible"] and not row["delta_eligible"]
    empty = weekly_profile(ds, "111111", hours=(4, 5), weekdays=(2,))
    assert empty["summary"]["peak_hour"] is None
    assert empty["summary"]["delta"] is None
    assert not score_pairs(ds, "111111", **filters)["datasets"]["curve"]
    tied = weekly_profile(sample([(1, 2)] * 8), "111111", hours=(0, 2), weekdays=(2,))
    assert tied["summary"]["peak_hour"] == tied["summary"]["largest_increase_hour"] == 0


def test_full_list_limit_is_not_a_minimum_after_filtering(ds):
    query = Query(metric="delta", limit=207, complete_pairs=True)
    with pytest.raises(ValueError):
        execute(ds, query)
    filtered = execute(ds, query, allow_short=True)
    assert filtered["scope"]["limit"] == len(filtered["rows"]) == 118
    assert filtered["rows"][0]["sensor"] == "772178"
