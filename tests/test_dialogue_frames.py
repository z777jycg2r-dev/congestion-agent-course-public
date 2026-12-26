"""State transitions independent of planner sampling and network availability."""

from datetime import date

import pytest

from engine import dialogue, result_tools
from engine.query_scope import extract


def resolve(q, old=None, draft=None, act="edit_speed", **extra):
    return dialogue.resolve(
        dict(
            question=q,
            scope=extract(q),
            plan=dict(act=act),
            signals={},
            last=dict(result=old or {}, speed_draft=draft, **extra),
        )
    )


PRIOR = dict(kind="observed_speed", date="2012-03-31", sensor_id="764858", hours_filter=[19, 21])


@pytest.mark.parametrize(
    "text, day, sensor, hours",
    [
        ("次日只看全网", "2012-04-01", None, (19, 21)),
        ("挪到前一天，换成717513", "2012-03-30", "717513", (19, 21)),
        ("再晚一小时", "2012-03-31", "764858", (20, 22)),
        ("那上午十点到下午两点呢", "2012-03-31", "764858", (10, 14)),
        ("那五点钟如果只看全网呢，我说下午", "2012-03-31", None, (17, 18)),
        ("不看五点了，改全天，换成717513", "2012-03-31", "717513", None),
        ("the next day, 4 to 6 pm", "2012-04-01", "764858", (16, 18)),
    ],
)
def test_edit(text, day, sensor, hours):
    s = resolve(text, PRIOR)
    assert not s.issue and s.mean and s.sensor == sensor and s.hours == hours
    assert s.bounds == (day, day)


def test_new_frame_discards_previous_slots():
    s = resolve("5月1号全网平均时速怎么样", PRIOR, act="new")
    assert s.bounds == ("2012-05-01",) * 2 and s.hours is None and s.sensor is None


def test_unfinished_turn_is_distinct_from_last_result():
    s = resolve("5月29号早高峰全网均速", PRIOR, act="new")
    assert s.issue == "time"
    draft = dialogue.ask_for_slot(s, "zh")["result"]["speed_draft"]
    s = resolve("七到九点", PRIOR, draft)
    assert s.start == date(2012, 5, 29) and s.hours == (7, 9) and not s.sensor
    assert resolve("我想看全网", PRIOR, draft).issue == "time"


def test_calendar_positions_and_coverage():
    assert resolve("五月最后一天大家开车速度平均有多少", PRIOR, act="new").bounds == ("2012-05-31",) * 2
    assert resolve("就是5月1号嘛", PRIOR, act="new").hours == (19, 21)
    assert resolve("五一那天全网平均时速怎么样？").bounds == ("2012-05-01",) * 2
    assert extract("五月最后一天大家开车速度平均有多少").bounds == ("2012-05-31",) * 2
    assert extract("六月最后一天的平均时速").issue == "date"
    assert resolve("前一天", dict(PRIOR, date="2012-03-01")).issue == "date"
    assert resolve("次日", dict(PRIOR, date="2012-06-27")).issue == "date"
    assert resolve("晚四小时", PRIOR).issue == "time"
    assert resolve("早上七点半", PRIOR).issue == "time"


@pytest.mark.parametrize(
    "text,days",
    [
        ("周末已经算进去了，把周末去掉再排", tuple(range(5))),
        ("只留周二和周四", (1, 3)),
        ("周一到周五", (0, 1, 2, 3, 4)),
        ("excluding weekdays", (5, 6)),
        ("周五到周日", (4, 5, 6)),
    ],
)
def test_weekday_sets(text, days):
    assert extract(text).weekdays == days


def test_rank_and_date_binding():
    old = dict(
        date_from="2012-04-01",
        date_to="2012-04-30",
        order="desc",
        select_n=5,
        ranked_days=[dict(date="2012-04-01"), dict(date="2012-04-05")],
        weekdays=[1, 3],
    )
    edited = resolve("按这个口径换到五月，给前三", old, act="edit_rank")
    assert edited.rank_count == 3 and edited.weekdays == (1, 3) and edited.rank_order == "desc"
    assert edited.bounds == ("2012-05-01", "2012-05-31")
    assert resolve("那天早上呢", old).issue
    assert resolve("第二名那天下午3到5点", old).start == date(2012, 4, 5)
    assert resolve("第七名那天8到9点", old).issue


def test_measurement_pair_cannot_be_invented():
    value = dict(date="2012-05-10", scope_label="全网", mean_mph=50, n_valid=12)
    last = dict(prior_mean=dict(value, result_id="old"), result=dict(value, mean_mph=51))
    assert not result_tools.recent_means(last)
    last["result_id"] = "old"
    assert not result_tools.recent_means(last)
    last["result_id"] = "fresh"
    pair = result_tools.recent_means(last)["recent"]
    assert [x["result_id"] for x in pair] == ["old", "fresh"]


def test_sensor_count_and_reverse_positions():
    s = extract("5月12号最慢的五个传感器")
    assert s.site_count == 5
    assert extract("5月12号最慢的十二个传感器").issue == "filter"
    request = result_tools.bind(
        dict(view="sensors", op="gap", positions=[2, 3]), {"sensors": [{}] * 5}, "倒数第二和第二差多少"
    )
    assert request.positions == [4, 2]


def test_pending_day_beats_previous_success():
    assert resolve("764858", PRIOR, pending_day="2012-04-02").bounds == ("2012-04-02",) * 2
    s = resolve("5月14日传感器12345的均速", PRIOR)
    assert s.issue == "subject"
    draft = dialogue.ask_for_slot(s, "zh")["result"]["speed_draft"]
    corrected = resolve("717462", PRIOR, draft)
    assert corrected.bounds == ("2012-05-14",) * 2 and corrected.sensor == "717462"


def test_repeated_hour_is_not_an_extra_window():
    assert resolve("8点开始最慢啊，那就只看8到10点好了", PRIOR).hours == (8, 10)
    assert resolve("8点和8到10点差多少", PRIOR).issue == "time"
    assert resolve("分别查7点和8到10点", PRIOR).issue == "time"
