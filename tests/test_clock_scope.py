"""Clock spelling must not change the observation scope."""
from datetime import date

import pytest

from engine import dialogue
from engine.query_scope import extract


@pytest.mark.parametrize("text, hours", [
    ("早上 8 到 9 点", (8, 9)),
    ("上午 ８　至　９　时", (8, 9)),
    ("下午 二 至 四 点", (14, 16)),
    ("下午 2 点 到 4 点", (14, 16)),
    ("早上八点 至 下午 2 时", (8, 14)),
    ("上午 10 到 下午 2 点", (10, 14)),
    ("下午 2 — 4 时整", (14, 16)),
    ("08 : 00 到 09 : 00", (8, 9)),
    ("时段：08:00 到 09:00", (8, 9)),
    ("时段：8 至 9 点", (8, 9)),
    ("早上 8 到 9:00", (8, 9)),
    ("08:00–08:59", (8, 9)),
    ("0 到 1 点", (0, 1)),
    ("23 至 24 时", (23, 24)),
    ("4 to 6 pm", (16, 18)),
])
def test_clock_forms(text, hours):
    s = extract(f"测点编号 717462 在 2012-04-10 {text} 的有效观测数和均速")
    assert not s.issue
    assert s.start == s.end == date(2012, 4, 10)
    assert s.hours == hours
    assert s.sensor == "717462"


@pytest.mark.parametrize("text", [
    "下午 2 点 半 到 4 点", "八 点 三十 分", "8 时 30 分", "8.5 点", "下午 3 . 5 点",
    "08 : 30 到 09 : 00", "早上 8 到 9 点半", "9 到 8 点", "下午 3 点 和 4 点",
])
def test_incomplete_or_ambiguous_hours(text):
    s = extract(f"全网 {text} 的平均速度")
    assert s.issue == "time" and s.hours is None


def test_station_id_is_not_a_clock():
    s = extract("2012-04-10 测点号 717462 的全天均速")
    assert s.sensor == "717462" and s.hours is None and not s.issue


def test_clock_only_followup():
    q = "那下午 三 点呢"
    previous = dict(kind="observed_speed", date="2012-04-10", sensor_id="717462", hours_filter=[6, 7])
    s = dialogue.resolve(dict(question=q, scope=extract(q), plan=dict(act="edit_speed"),
                              signals={}, last=dict(result=previous)))
    assert s.hours == (15, 16) and s.sensor == previous["sensor_id"]
