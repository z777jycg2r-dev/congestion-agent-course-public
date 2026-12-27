"""按原始时间戳独立关联相隔七天的测点小时，核对筛选后的道路周对比。"""

import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from math import isfinite
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

import h5py
import pytest

from engine.weekly_diagnosis import weekly_diagnosis

DATA = Path(__file__).resolve().parents[1] / "data"
WEEK = timedelta(days=7)


class Pair(NamedTuple):
    day: date
    hour: int
    site: str
    previous: float
    current: float
    previous_samples: int
    current_samples: int


@pytest.fixture(scope="module")
def raw_pairs():
    """直接按源文件的纳秒时间戳分桶，不按行号推算星期或小时。"""
    mapping = json.loads(
        (DATA / "metr_la_tsl/nearest_roads.json").read_text(encoding="utf-8")
    )["by_sensor"]
    with h5py.File(DATA / "METR-LA.h5", "r") as source:
        frame = source["df"]
        ids = [v.decode() for v in frame["block0_items"][:]]
        times = (
            frame["axis1"][:].astype("datetime64[ns]").astype("datetime64[s]").tolist()
        )
        counts = Counter(t.date() for t in times)
        last = max(d for d, n in counts.items() if n == 288)
        days = sorted(d for d in counts if last - WEEK < d <= last)
        lo = next(i for i, t in enumerate(times) if t.date() >= days[0] - WEEK)
        readings = defaultdict(list)
        for t, row in zip(times[lo:], frame["block0_values"][lo:]):
            for site, speed in zip(ids, row):
                if isfinite(speed) and speed > 0:
                    readings[t.date(), t.hour, site].append(float(speed))

    sites = defaultdict(set)
    pairs = defaultdict(list)
    for site in ids:
        name = mapping.get(site, {}).get("name")
        if not name:
            continue
        sites[name].add(site)
        for d in days:
            for h in range(24):
                a = readings[d - WEEK, h, site]
                b = readings[d, h, site]
                if min(len(a), len(b)) >= 10:
                    pairs[name].append(
                        Pair(d, h, site, fmean(a), fmean(b), len(a), len(b))
                    )
    return days, sites, pairs


def _drop(rows):
    return fmean(p.previous for p in rows) - fmean(p.current for p in rows)


def _check_summary(row, pairs, expected):
    assert row["pairs"] == len(pairs)
    assert row["expected_pairs"] == expected
    assert row["coverage"] == len(pairs) / expected
    assert row["previous_samples"] == sum(p.previous_samples for p in pairs)
    assert row["current_samples"] == sum(p.current_samples for p in pairs)
    if pairs:
        assert row["previous"] == pytest.approx(
            fmean(p.previous for p in pairs), abs=1e-10
        )
        assert row["current"] == pytest.approx(
            fmean(p.current for p in pairs), abs=1e-10
        )
        assert row["drop"] == pytest.approx(_drop(pairs), abs=1e-10)
    else:
        assert row["previous"] is row["current"] is row["drop"] is None


def _check_daily(daily, pairs, expected):
    comparable = sorted({p.day for p in pairs})
    assert [d["current_date"] for d in daily] == [d.isoformat() for d in comparable]
    for row, day in zip(daily, comparable):
        assert row["previous_date"] == (day - WEEK).isoformat()
        _check_summary(row, [p for p in pairs if p.day == day], expected)


def _check_reversals(road, pairs, days):
    expected = {}
    if _drop(pairs) > 0:
        for day in days:
            rest = [p for p in pairs if p.day != day]
            if rest and _drop(rest) <= 0:
                expected[day] = rest
    assert [r["excluded_date"] for r in road["reversals"]] == [
        d.isoformat() for d in expected
    ]
    for row, (day, rest) in zip(road["reversals"], expected.items()):
        assert row["excluded_previous"] == (day - WEEK).isoformat()
        assert row["pairs"] == len(rest)
        assert row["drop"] == pytest.approx(_drop(rest), abs=1e-10)


def _check_hours(road, pairs, hours, sites, days):
    by_hour = {h: [p for p in pairs if p.hour == h] for h in hours}
    assert [row["hour"] for row in road["hourly"]] == list(hours)
    eligible = []
    for row in road["hourly"]:
        h = row["hour"]
        expected = sites * len(days)
        _check_summary(row, by_hour[h], expected)
        assert row["eligible"] == (len(by_hour[h]) / expected >= 0.60)
        if row["eligible"]:
            eligible.append(h)
    best = max(eligible, key=lambda h: _drop(by_hour[h]))
    peak = road["peak"]
    assert peak["hour"] == best
    _check_summary(peak, by_hour[best], sites * len(days))
    _check_daily(peak["daily"], by_hour[best], sites)
    assert peak["days_total"] == len(peak["daily"])
    assert peak["days_down"] == sum(row["drop"] > 0 for row in peak["daily"])


@pytest.mark.parametrize(
    "start,end,weekdays,include,exclude,selected",
    [
        (0, 24, (), (), (), range(7)),
        (7, 9, range(5), (), (), range(5)),
        (0, 24, (), (), (2,), (0, 1, 3, 4, 5, 6)),
        (18, 21, (), (), (), range(7)),
        (6, 13, (0, 2, 3, 5), (1, 2, 3, 5), (5,), (2, 3)),
        (8, 9, (), (2,), (), (2,)),
        (0, 24, (5, 6), (), (6,), (5,)),  # 路组达标，但个别小时完全缺测
        (7, 8, (6,), (), (), (6,)),
    ],
)
def test_raw_calendar(raw_pairs, start, end, weekdays, include, exclude, selected):
    dates, sites, pairs = raw_pairs
    days = [d for d in dates if d.weekday() in selected]
    hours = range(start, end)
    report = weekly_diagnosis(
        start_hour=start,
        end_hour=end,
        weekdays=weekdays,
        include_dates=tuple(
            (d - WEEK).isoformat() for d in dates if d.weekday() in include
        ),
        exclude_dates=tuple(d.isoformat() for d in dates if d.weekday() in exclude),
    )
    json.dumps(report, allow_nan=False)
    for key, offset in (("previous", WEEK), ("current", timedelta())):
        labels = [(d - offset).isoformat() for d in days]
        assert report[key + "_dates"] == labels
        assert report[key + "_start"] == labels[0]
        assert report[key + "_end"] == labels[-1]

    all_roads = report["roads"] + report["excluded_roads"]
    by_name = {row["name"]: row for row in all_roads}
    assert len(all_roads) == len(sites)
    assert by_name.keys() == sites.keys()
    expected_pairs = sum(map(len, sites.values())) * len(days) * len(hours)
    total = 0
    ranking = {}
    for name, members in sites.items():
        road = by_name[name]
        n = len(members)
        data = [p for p in pairs[name] if p.day in days and p.hour in hours]
        total += len(data)
        assert road["mapped_sites"] == n
        assert set(road["site_ids"]) == {p.site for p in data}
        assert road["sites"] == len(road["site_ids"])
        expected = n * len(days) * len(hours)
        _check_summary(road, data, expected)
        if len(data) / expected < 0.60:
            assert road in report["excluded_roads"]
            continue
        ranking[name] = _drop(data)
        _check_daily(road["daily"], data, n * len(hours))
        _check_hours(road, data, hours, n, days)
        _check_reversals(road, data, days)

    assert report["pairs"] == total
    assert report["expected_pairs"] == expected_pairs
    assert report["coverage"] == total / expected_pairs
    ordered = sorted(ranking, key=lambda name: (-ranking[name], name))
    assert [(r["rank"], r["name"]) for r in report["roads"]] == list(
        enumerate(ordered, 1)
    )


def test_either_side_of_a_pair_and_duplicates_are_equivalent(raw_pairs):
    days, _, _ = raw_pairs
    first, middle, last = days[0], days[3], days[-1]
    result = weekly_diagnosis(
        weekdays=[last.weekday(), first.weekday(), first.weekday(), middle.weekday()],
        include_dates=[
            d.isoformat() for d in (last - WEEK, middle, first, last, first - WEEK)
        ],
        exclude_dates=[middle.isoformat(), (middle - WEEK).isoformat()],
    )
    assert result["include_dates"] == [d.isoformat() for d in (first, middle, last)]
    assert result["exclude_dates"] == [middle.isoformat()]
    assert result["current_dates"] == [first.isoformat(), last.isoformat()]
    assert result == weekly_diagnosis(
        weekdays=tuple(d.weekday() for d in (first, middle, last)),
        include_dates=tuple(d.isoformat() for d in (first, middle, last)),
        exclude_dates=((middle - WEEK).isoformat(),),
    )


@pytest.mark.parametrize("invalid", [(-1,), (7,), (False,), (1.0,), ("2",), 0, None])
def test_invalid_weekdays(invalid):
    with pytest.raises(ValueError, match="weekdays"):
        weekly_diagnosis(weekdays=invalid)


@pytest.mark.parametrize("field", ["include_dates", "exclude_dates"])
def test_reject_invalid_dates_even_alongside_valid_dates(raw_pairs, field):
    days, _, _ = raw_pairs
    before = days[0] - WEEK - timedelta(days=1)
    after = days[-1] + timedelta(days=1)
    valid = days[0].isoformat()
    for bad in (
        before.isoformat(),
        after.isoformat(),
        valid.replace("-", ""),
        days[0],
        None,
    ):
        with pytest.raises(ValueError, match=field):
            weekly_diagnosis(**{field: (valid, bad)})
    with pytest.raises(ValueError, match=field):
        weekly_diagnosis(**{field: valid})


def test_empty_calendar_is_rejected(raw_pairs):
    days, _, _ = raw_pairs
    d = days[0]
    with pytest.raises(ValueError, match="日期对"):
        weekly_diagnosis(weekdays=(days[1].weekday(),), include_dates=(d.isoformat(),))
    with pytest.raises(ValueError, match="日期对"):
        weekly_diagnosis(
            include_dates=(d.isoformat(),), exclude_dates=((d - WEEK).isoformat(),)
        )
    with pytest.raises(ValueError, match="日期对"):
        weekly_diagnosis(exclude_dates=tuple(day.isoformat() for day in days))
