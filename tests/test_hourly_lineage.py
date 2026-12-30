"""Check the public planner boundary, query lineage and action isolation offline."""

from unittest.mock import Mock

import pytest

from engine.adapters import from_metr_la
from engine.agent import TrafficAgent


@pytest.fixture(scope="module")
def ds():
    return from_metr_la("data/METR-LA.h5")


@pytest.fixture
def ask(ds, monkeypatch):
    monkeypatch.delenv("SESSION_DB", raising=False)
    monkeypatch.setenv("UNIFIED_GRAPH", "1")
    model = Mock(spec=["chat_json"])
    agent = TrafficAgent(ds, llm=model)

    def call(q, lang="zh", **proposal):
        model.chat_json.return_value = (proposal if "intent_type" in proposal
                                        else {"turn": proposal})
        return agent.answer(q, lang=lang, lang_mode="manual", session_id="lineage")
    return call


def ranking(ask):
    return ask("2012-06-18 哪个测点的平均速度最低？", op="query",
               change=dict(metric="speed", day="2012-06-18", order="asc", limit=1))


def legacy(*ids):
    return dict(intent_type="query_tool", tool="analyze_time_slots",
                params={"road_ids": list(ids)} if ids else {}, confidence=.98)


def test_extrema_use_original_population_but_replay_and_map_use_exact_bin(ask):
    first = ranking(ask)
    original = first["result_id"]
    low = ask("这个点那天最堵是几点？", **legacy())
    assert low["tool"] == "verified_query"
    assert low["result_id"] != original
    measurement = low["result"]
    assert measurement["hourly_analysis"]["parents"] == [original]
    assert measurement["scope"]["sensor"] == "771667"
    assert measurement["scope"]["hours"] == [16, 17]
    assert measurement["mean_mph"] == pytest.approx(18.45568783)
    assert not low.get("actions")
    replay = ask("用表格再给我看一下。", op="reformat", layout={"style": "table"})
    assert replay["result"]["items"] == measurement["items"]
    assert replay["result_id"] == low["result_id"] and not replay["trace"]["query_executed"]
    assert "16:00–17:00" in replay["answer"] and "18.46" in replay["answer"]
    ui = ask("刚才选中的小时能定位吗？先别打开。", op="ui",
             ui=dict(target="map", mode="ask", detail="target"))
    assert not ui.get("actions") and "16:00" in ui["answer"]
    high = ask("What about the fastest hour at that site?", lang="en", op="hours", stat="max")
    assert high["result"]["mean_mph"] > measurement["mean_mph"]
    assert high["result"]["hourly_analysis"]["scope"] == measurement["hourly_analysis"]["scope"]
    back = ask("回到最初的排名", op="read", source="first")
    assert back["result"]["items"] == first["result"]["items"]


@pytest.mark.parametrize("probe,plan", [
    ("2012-06-20 呢？", dict(op="hours", stat="min")),
    ("查次日最慢时段", dict(op="hours", stat="min")),
    ("08:00–10:00 哪个小时最低？", dict(op="hours", stat="min")),
    ("刚才这个站的早高峰？", legacy("METR-777777")),
    ("Giờ nào chậm nhất?", dict(legacy(), params={"output": "map"})),
])
def test_conflicting_dimensions_never_dispatch_unscoped_tool(ask, probe, plan):
    rank = ranking(ask)
    out = ask(probe, **plan)
    assert not out.get("actions") and out["tool"] != "analyze_time_slots"
    assert not out["result"].get("items") and not out["trace"].get("query_executed")
    again = ask("原来的最低速测点", op="read")
    assert again["result"]["items"] == rank["result"]["items"]


@pytest.mark.parametrize("proposal", [legacy("METR-717462"), dict(op="hours", stat="max"),
                                      dict(op="read", view="weekly_profile")])
def test_weekly_profile_survives_language_and_style_changes(ask, proposal):
    ask("717462 这周拥堵指数均值？", op="query", change=dict(metric="w1", sensor="717462"))
    peak = ask("那它几点最堵，几点恶化最多？", **proposal)
    assert peak["result"]["profile_summary"]["peak_hour"] == 16
    for lang, text, style in [
        ("zh", "简短一点", "lines"), ("en", "Translate into a table", "table"),
        ("vi", "Tóm tắt trong một câu.", "sentence"),
    ]:
        out = ask(text, lang=lang, op="reformat", layout=dict(style=style))
        assert out["result"]["profile_summary"] == peak["result"]["profile_summary"]
        assert all(x in out["answer"] for x in ("717462", "16:00", "19:00", "2.99907"))
        assert ("\n" in out["answer"]) == (style == "table")
        assert not out["trace"]["query_executed"] and not out.get("actions")
    stale = ask("把凌晨一点的数据改成表格", op="reformat", layout={"style":"table"})
    assert stale["result"].get("needs_user")


def test_extremum_of_a_series_is_over_all_its_hours(ask):
    out = ask("Show 717458 on 2012-06-19 from 11:00 to 15:00 by hour.", lang="en",
              op="query", change=dict(day="2012-06-19", metric="speed", hours=[11, 15],
                                     sensor="717458"), layout=dict(grain="hour"))
    rows = out["result"]["items"]
    assert len(rows) == 4
    low = ask("Which was slowest?", lang="en", op="hours", stat="min")
    assert low["result"]["items"] == [min(rows, key=lambda r: r["speed"])]
    assert low["result"]["hourly_analysis"]["parents"] == out["result"]["parents"]


def test_spread_keeps_both_sources(ask):
    ranking(ask)
    diff = ask("最快和最慢的小时均速差多少？", op="hours", stat="spread")
    high, low = diff["result"]["items"]
    assert high["speed"] > low["speed"]
    assert len(diff["result"]["compared_scopes"]) == 2
    table = ask("列出这两行。", op="reformat", layout=dict(style="table"))
    assert table["result"]["items"] == [high, low] and not table["trace"]["query_executed"]


def test_weekly_comparison_columns_share_the_delta_denominator(ask):
    change = dict(sensor="717462", metric="delta")
    layout = dict(columns=["sensor", "w0", "w1", "delta", "pairs"], style="table")
    answer = ask("717462 两周均值和变化是多少？", op="query", change=change, layout=layout)
    row = answer["result"]["items"][0]
    assert row["paired_w1"] - row["paired_w0"] == pytest.approx(row["delta"])
    assert "配对 W1" in answer["answer"] and "| 717462 | 3.271 | 3.931 | +0.6600 | 671 |" in answer["answer"]
    again = ask("Put that in one sentence.", lang="en", op="reformat",
                layout=dict(layout, style="sentence"))
    assert "Paired W1 3.931" in again["answer"]
    level = ask("只看这个点本周独立均值。", op="edit", change=dict(metric="w1"))
    assert "3.929" in level["answer"] and level["result"]["items"][0]["w1"] == row["w1"]


def test_a_dated_question_without_a_card_cannot_be_answered_by_all_history(ask):
    out = ask("2012-06-10 08:00–12:00 哪个时段最拥堵？", **legacy())
    assert out["result"].get("needs_user") and not out["trace"]["query_executed"]
    assert not out.get("actions")


def test_hourly_columns_come_from_the_profile_not_the_weekly_row(ask):
    ask("看测点 717462 的周指数增幅", op="query", change=dict(metric="delta", sensor="717462", limit=1))
    detail = ask("看这一站最堵和增幅最大的两个小时", op="read", view="weekly_profile")
    short = ask("只要两个时段", op="reformat", layout=dict(columns=["hours"], style="lines"))
    assert short["answer"].splitlines() == ["16:00–17:00", "19:00–20:00"]
    table = ask("加上本周均值和增幅，做成表格", op="reformat",
                layout=dict(columns=["hours", "w1", "delta"], style="table", digits=5))
    assert "7.54475" in table["answer"] and "2.99907" in table["answer"]
    assert table["result_id"] == detail["result_id"] and not table["trace"]["query_executed"]


@pytest.mark.parametrize("sensor,hour,speed", [("771667",16,18.46),("716339",16,11.26),(None,17,44.11)])
def test_one_step_extrema_use_valid_hours_on_partial_days(ask,sensor,hour,speed):
    change = dict(day="2012-06-18",metric="speed",hours=[0,24])
    change.update(dict(sensor=sensor) if sensor else dict(group="network"))
    out = ask(f"2012年6月18日 {sensor or '全网'} 几点最堵？不要切页面。", op="query",
              change=change,stat="min",ui=dict(mode="forbid",target="map"))
    row, = out["result"]["items"]
    assert row["sensor"] == sensor and round(row["speed"],2) == speed
    assert out["result"]["scope"]["hours"] == [hour,hour+1]
    assert not out["actions"]
    assert out["result"]["hourly_analysis"]["scope"]["hours"] == [0,24]
