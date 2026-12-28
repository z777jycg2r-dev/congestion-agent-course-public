"""Offline record generation from the writer's projected facts."""
from copy import deepcopy

import pytest

from engine.road_draft import MAX_EVIDENCE_LINES, evidence_lines, read_records


def lines(book, lang="zh"):
    return [line.text for line in evidence_lines(book, lang).values()]


def test_filtered_former_ranks_use_retained_speeds_and_scope_only():
    first = dict(road="A", rank=1, before=59.88, after=59.67, drop=.21)
    second = dict(road="B", rank=None, before=64.95, after=65.02, drop=-.07)
    book = dict(window=dict(hours=[0, 24]), focus_basis="window", selected=[first],
                previous_ranks={"A": 1, "B": 2}, prior_roads_now=[second, first],
                prior=[dict(road="A", before=999, rank=1)],
                excluded_pairs=[["2012-06-20", "2012-06-27"]])
    a, b = lines(book)
    assert "原第1名 → 现第1名" in a and "59.88 → 59.67 mph" in a and "999" not in a
    assert all(s in b for s in ("原第2名", "未进入降速榜", "快 0.07 mph",
                                 "64.95 → 65.02 mph", "2012-06-20 ↔ 2012-06-27"))
    book["window"]["selected"] = ["B"]
    book["selected"] = []
    assert lines(book) == [b]
    assert not lines(dict(book, focus_basis="peak"))
    assert not lines(dict(book, outside_subjects=["B"]))


def test_recurrence_dates_and_daily_exception_stay_on_their_own_peak():
    def day(d, drop):
        return dict(dates=[f"2012-06-{d-7}", f"2012-06-{d}"], drop=drop,
                    before=60.21 if drop is not None else None,
                    after=60.21-drop if drop is not None else None,
                    pairs="2/2" if drop is not None else "0/2")
    days = [day(21, 1), day(22, 1), day(23, 1), day(24, None), day(25, -.92),
            day(26, 1), day(27, 0)]
    peak = dict(hour=20, slower=4, comparable=6, drop=.51, calendar_evidence=days)
    row = dict(road="West", peak=peak, drop=-7, daily=[day(25, 7)], comparable_days=1, days_slower=1)
    book = dict(window=dict(hours=[16, 24]), selected=[row], focus_basis="peak")
    facts = lines(book)
    assert all("20:00–21:00" in s and "7.00 mph" not in s for s in facts)
    [summary] = [s for s in facts if "无有效配对" in s and "4/6" in s]
    assert any("0/2" in s and "无有效配对" in s and "mph" not in s for s in facts)
    assert all(k in summary for k in ("4/6", "无有效配对 2012-06-24", "变快 2012-06-25",
                                      "持平 2012-06-27", "2012-06-23, 2012-06-26"))
    [exception] = [s for s in facts if "2012-06-18 → 2012-06-25" in s]
    assert "60.21 → 61.13 mph" in exception and "快 0.92 mph" in exception
    assert any("nhanh hơn 0.92 mph" in s for s in lines(book, "vi"))
    assert all("20:00" not in s for s in lines(dict(book, focus_basis="window")))


def test_peak_comparison_and_excluded_candidate_hour():
    a = dict(road="North", drop=.5, peak=dict(hour=10, drop=2.67, slower=4, comparable=6,
                                             pairs="224/322", coverage="69.57%"),
             hourly=[[7, 3.33, "slower", "179/322", "55.6%", False],
                     [10, 2.67, "slower", "224/322", "69.6%", True]])
    b = dict(road="South", drop=.2, peak=dict(hour=11, drop=7.76, slower=2, comparable=3))
    book = dict(window=dict(hours=[7, 12], sections=["hours"]), selected=[a, b], focus_basis="peak")
    facts = lines(book, "en")
    assert sum("224/322" in s for s in facts) == 1
    assert any(all(x in s for x in ("07:00–08:00", "Insufficient coverage", "179/322", "55.6%"))
               for s in facts)
    assert any(all(x in s for x in ("North 10:00–11:00", "South 11:00–12:00", "5.09 mph"))
               for s in facts)
    assert any("4/6 = South 11:00–12:00 2/3" in s for s in facts)
    assert all("Window" not in s for s in facts)


def test_omission_has_separate_denominators_and_directions():
    removal = dict(removed_date_pair=["2012-06-20", "2012-06-27"],
                   window_mean=dict(change_mph=.07, direction="faster", pairs=800),
                   same_hour=dict(hour=8, change_mph=.34, direction="slower", pairs=34, expected_pairs=48))
    book = dict(window=dict(hours=[0, 24]), selected=[dict(road="East", reversals=[removal])])
    w, h = lines(book)
    assert "整段" in w and "快 0.07 mph" in w and "800" in w and "08:00" not in w
    assert "08:00–09:00" in h and "慢 0.34 mph" in h and "34/48" in h and "800" not in h


def test_stable_bounded_selection_keeps_late_subject_low_coverage():
    hours = [[h, 1, "slower", "1/2", "50%", h != 23] for h in range(24)]
    book = dict(window=dict(hours=[0, 24]), selected=[
        dict(road=name, drop=1, hourly=hours + hours) for name in "ABCD"])
    before = deepcopy(book)
    options = evidence_lines(book, "en")
    assert len(options) == len(set(options.values())) == MAX_EVIDENCE_LINES
    assert book == before and options == evidence_lines(book, "en")
    assert any(r.subjects == ("D",) and "Insufficient coverage" in r.text for r in options.values())
    with pytest.raises(ValueError):
        read_records('{"records":["r1","r2","r3","r4","r5","r6","r7","r8","r9"]}', options)


def test_projected_date_sets_cannot_restore_filtered_days_or_invent_levels():
    peak = dict(hour=1, drop=1.15, slower=1, comparable=2,
                slower_dates=["2012-06-22", "2012-06-22", "2012-06-27"],
                faster_dates=["2012-06-21"])
    book = dict(window=dict(hours=[0, 6]), selected=[dict(road="South", peak=peak)],
                focus_basis="peak", excluded_pairs=[["2012-06-20", "2012-06-27"]])
    [text] = lines(book)
    assert "变慢 2012-06-22" in text and "变快 2012-06-21" in text
    assert text.count("2012-06-22") == 1 and text.count("2012-06-27") == 1
    assert "剔除 2012-06-20 ↔ 2012-06-27" in text and text.count("mph") == 1
