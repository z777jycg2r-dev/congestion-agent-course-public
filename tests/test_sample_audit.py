"""逐对审计应忠实反映原始 HDF5，不能使用周排名已清零的计数。"""

import importlib
import json
import math
from contextlib import contextmanager
from datetime import date, timedelta
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

weekly = importlib.import_module("engine.weekly_diagnosis")
audit_pairs = weekly.audit_pairs
FIRST = date(2024, 2, 26)


def pair(offset=0, hour=0, sensor="123456"):
    return {
        "sensor": sensor,
        "day": (FIRST + timedelta(days=offset)).isoformat(),
        "hour": hour,
    }


@pytest.fixture
def source(monkeypatch):
    """内存 HDF5 跨闰日，末尾不是完整日，第三个测点不映射道路。"""
    block = np.full((14 * 288 + 3, 3), 50.0)
    block[7 * 288 :, :] = 44.0
    state = {
        "clock": (FIRST - date(1970, 1, 1)).days * 86400 + np.arange(len(block)) * 300,
        "values": block,
    }
    open_h5 = h5py.File

    @contextmanager
    def read(path, mode):
        assert path == weekly._SPEEDS and mode == "r"
        with open_h5("audit.h5", "w", driver="core", backing_store=False) as file:
            group = file.create_group("speed")
            group["axis0"] = [b"123456", b"234567", b"345678"]
            group["axis1"] = state["clock"]
            group["block0_values"] = state["values"]
            yield file

    roads = {"123456": {"name": "Oak"}, "234567": {"name": "Pine"}}
    mapping = SimpleNamespace(
        name="roads.json", read_text=lambda encoding: json.dumps({"by_sensor": roads})
    )
    monkeypatch.setattr(weekly.h5py, "File", read)
    monkeypatch.setattr(weekly, "_ROADS", mapping)
    return state


def test_real_hdf5():
    """独立从真实时间轴和列标签取值，逐小时比对，不固定任何测点或盲测日期。"""
    roads = json.loads(weekly._ROADS.read_text(encoding="utf-8"))["by_sensor"]
    with h5py.File(weekly._SPEEDS, "r") as file:
        group = file["df"]
        clock = group["axis1"][:]
        slots = clock // np.diff(clock).min()
        days, frequencies = np.unique(slots // 288, return_counts=True)
        start = int(days[frequencies == 288][-1]) - 13
        first = date(1970, 1, 1) + timedelta(days=start)
        labels = group["block0_items"].asstr()[:]
        data = group["block0_values"]
        requests, expected = [], []
        for hour in range(24):
            col = hour * 7 % len(labels)
            sid = str(labels[col])
            day = hour % 7
            dates = [
                (first + timedelta(days=day + delta)).isoformat() for delta in (0, 7)
            ]
            requests.append({"sensor": sid, "day": dates[hour % 2], "hour": hour})
            sides = []
            for delta in (0, 7):
                t = (start + day + delta) * 288 + hour * 12
                lo, hi = np.searchsorted(slots, [t, t + 12])
                sides.append(
                    [x for x in data[lo:hi, col] if math.isfinite(x) and x > 0]
                )
            counts = [len(v) for v in sides]
            prev, curr = [math.fsum(v) / len(v) if v else None for v in sides]
            road = roads.get(sid, {}).get("name")
            ok = bool(road) and min(counts) >= 10
            expected.append(
                {
                    "sensor": sid,
                    "road": road,
                    "hour": hour,
                    "previous_date": dates[0],
                    "current_date": dates[1],
                    "previous_count": counts[0],
                    "current_count": counts[1],
                    "previous": pytest.approx(prev),
                    "current": pytest.approx(curr),
                    "eligible": ok,
                    "drop": pytest.approx(prev - curr if ok else None),
                }
            )
    actual = audit_pairs(requests)
    assert actual == expected
    json.dumps(actual, allow_nan=False)


def test_thresholds_and_missing_sides(source):
    v = source["values"]
    v[:2, 0] = [0, np.inf]
    v[12:15, 0] = [-4, np.nan, -np.inf]
    v[7 * 288 + 24 : 7 * 288 + 36, 0] = 0
    v[36:48, 0] = np.nan
    v[48:60, 0] = np.arange(1, 13)
    a, b, c, d, e = audit_pairs([pair(hour=h) for h in range(5)])
    assert (a["previous_count"], a["current_count"], a["drop"]) == (10, 12, 6)
    assert a["eligible"] is True
    assert (b["previous_count"], b["current_count"], b["previous"], b["current"]) == (
        9,
        12,
        50,
        44,
    )
    assert (c["previous_count"], c["current_count"], c["previous"], c["current"]) == (
        12,
        0,
        50,
        None,
    )
    assert (d["previous_count"], d["current_count"], d["previous"], d["current"]) == (
        0,
        12,
        None,
        44,
    )
    for r in (b, c, d):
        assert r["eligible"] is False and r["drop"] is None
    assert e["previous"] == 6.5 and e["drop"] == -37.5
    summary = weekly.weekly_diagnosis(start_hour=0, end_hour=5, weekdays=[0])
    oak = next(r for r in summary["excluded_roads"] if r["name"] == "Oak")
    assert (oak["pairs"], oak["previous_samples"], oak["current_samples"]) == (
        2,
        22,
        24,
    )
    assert oak["drop"] == (a["drop"] + e["drop"]) / 2


def test_filters_both_weeks_order_and_unmapped(source):
    batch = [
        pair(10, 23),
        pair(3, 23),
        pair(10, 22),
        pair(11, 23),
        pair(5, 23),
        pair(3, 23, "345678"),
    ]
    rows = audit_pairs(
        batch,
        start_hour=23,
        weekdays=[3, 4],
        include_dates=[pair(i)["day"] for i in [3, 11, 5]],
        exclude_dates=[pair(4)["day"]],
    )
    assert rows[0] == rows[1]
    assert (
        rows[0]["previous_date"] == "2024-02-29"
        and rows[0]["current_date"] == "2024-03-07"
    )
    assert [r["eligible"] for r in rows] == [True, True, False, False, False, False]
    assert rows[-1]["road"] is None
    for r in rows[2:]:
        assert (
            r["previous_count"],
            r["current_count"],
            r["previous"],
            r["current"],
            r["drop"],
        ) == (12, 12, 50, 44, None)
    assert not audit_pairs([pair(hour=4)], end_hour=4)[0]["eligible"]
    assert not audit_pairs([pair(1)], include_dates=[pair(7)["day"]])[0]["eligible"]
    assert not audit_pairs([pair(1)], exclude_dates=[pair(8)["day"]])[0]["eligible"]


@pytest.mark.parametrize("scale", [1, 1000, 10**6, 10**9])
def test_raw_clock_gap_and_fresh_reads(source, scale):
    source["clock"] = np.delete(source["clock"], 12) * scale
    source["values"] = np.delete(source["values"], 12, axis=0)
    source["values"][23:35, 1] = 81
    requests = [pair(hour=1), pair(hour=2, sensor="234567")]
    a, b = audit_pairs(requests)
    assert (a["previous_count"], a["current_count"]) == (11, 12)
    assert b["previous"] == 81 and b["road"] == "Pine"
    source["values"][23:35, 1] = 7
    assert audit_pairs(requests)[1]["previous"] == 7


@pytest.mark.parametrize(
    "bad",
    [
        None,
        (),
        [],
        [pair()] * 25,
        [None],
        [{}],
        [pair() | {"extra": 0}],
        *[
            [pair(sensor=x)]
            for x in ("999999", "12345", "１２３４５６", "abcdef", 123456, None)
        ],
        *[[pair(hour=x)] for x in (-1, 24, True, 1.0, "1", None)],
        *[
            [pair() | {"day": x}]
            for x in (None, FIRST, "2024-02-30", "20240226", "2024-03-11", "2024-02-25")
        ],
    ],
)
def test_invalid_pairs(source, bad):
    with pytest.raises(ValueError):
        audit_pairs(bad)


@pytest.mark.parametrize(
    "options",
    [
        {"start_hour": False},
        {"end_hour": 25},
        {"start_hour": -1},
        {"end_hour": 0},
        {"start_hour": 9, "end_hour": 9},
        {"weekdays": [True]},
        {"weekdays": [7]},
        {"include_dates": "2024-02-26"},
        {"exclude_dates": ["bad"]},
        {"weekdays": [1], "include_dates": ["2024-02-26"]},
    ],
)
def test_invalid_window(source, options):
    with pytest.raises(ValueError):
        audit_pairs([pair()], **options)
