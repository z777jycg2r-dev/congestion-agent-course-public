"""Paired behavioral checks. Inject plans, not answers or computed values."""

from unittest.mock import Mock
from uuid import uuid4

import pytest

from engine.adapters import from_metr_la
from engine.agent import TrafficAgent
from engine.unified_graph import present


@pytest.fixture(scope="module")
def ds():
    return from_metr_la("data/METR-LA.h5")


@pytest.fixture
def ask(ds):
    agent = TrafficAgent(ds, llm=Mock())
    session = uuid4().hex

    def invoke(q, lang="zh", **turn):
        agent.llm.chat_json.side_effect = lambda messages, **kw: (
            {"grant": "open_map"}
            if '"grant"' in messages[0]["content"]
            else {"turn": turn}
        )
        return agent.answer(q, lang=lang, lang_mode="manual", session_id=session)

    return invoke


def test_index_recall(ask):
    x = ask("W1 指数前三", op="query", change={"metric": "w1", "limit": 3})
    assert [r["sensor"] for r in x["result"]["items"]] == ["771667", "771673", "716955"]
    gap = ask(
        "二三差值四位",
        op="gap",
        positions=[2, 3],
        layout={"style": "value", "digits": 4},
    )
    # HDF5 W1 slot totals in thousandths of a point. Subtract before formatting.
    assert gap["answer"] == f"{5728763 / 672000 - 2380741 / 332500:.4f}"
    a = ask("改看恶化前三", op="edit", change={"metric": "delta"})
    assert a["result"]["items"][0]["sensor"] == "718045"
    b = ask("它缺了哪个槽", op="explain")
    assert "2012-05-13 22:15" in b["answer"]
    full = ask("只看配对完整的", op="edit", change={"complete_pairs": True})
    assert full["result"]["eligible"] == 118
    items = full["result"]["items"]
    assert all(r["pairs"] == 672 for r in items)
    assert [r["sensor"] for r in items] == ["772178", "717458", "764794"]
    back = ask(
        "最开始的前三名",
        op="read",
        source="first",
        layout={
            "style": "table",
            "columns": ["sensor", "w1"],
            "labels": ["编号", "指数"],
        },
    )
    assert back["answer"].splitlines() == [
        "| 编号 | 指数 |",
        "| --- | --- |",
        "| 771667 | 8.892 |",
        "| 771673 | 8.525 |",
        "| 716955 | 7.160 |",
    ]


def test_weekday_hour(ask):
    x = ask(
        "工作日17点W1",
        op="query",
        change={"metric": "w1", "hours": [17, 18], "weekdays": list(range(5))},
    )
    assert x["result"]["items"][0]["sensor"] == "716942"
    y = ask("周末", op="edit", change={"weekdays": [5, 6]})
    assert y["result"]["items"][0]["sensor"] == "771667"


@pytest.mark.parametrize("prefix", ["", "不打开地图，也不要跳页面。"])
def test_hour_edit_and_action(ask, prefix):
    a = ask(
        prefix + "5月12日早上8点到9点，764949均速多少？",
        op="query",
        change={
            "metric": "speed",
            "sensor": "764949",
            "day": "2012-05-12",
            "hours": [8, 9],
        },
        ui={"mode": "forbid"},
    )
    assert not a["actions"] and "58.10" in a["answer"]
    b = ask("前一天呢", op="edit", change={"offset": -1})
    assert "59.78" in b["answer"]
    assert b["result"]["scope"]["sensor"] == "764949"
    c = ask("只改成下午5点到6点。", op="edit", change={"hours": [17, 18]})
    assert "28.49" in c["answer"]
    d = ask("相差多少", op="gap", other="previous")
    assert "31.2905" in d["answer"]
    e = ask("只改为次日", op="edit", change={"offset": 1})
    assert "59.53" in e["answer"]
    for mode in ("forbid", "ask"):
        f = ask("不要打开地图，只说能不能", op="ui", ui={"mode": mode})
        assert f["actions"] == [] and f["answer"] == "能"
    g = ask(
        "现在请在地图上标出764949", op="ui", ui={"mode": "execute", "sensor": "764949"}
    )
    target = g["actions"][0]
    assert (target["sensor_id"], target["hour"], target["date"]) == (
        "764949",
        17,
        "2012-05-12",
    )
    assert target["result_id"] == e["result_id"]


def test_slowest(ask):
    x = ask(
        "5月12日 08:00–09:00，平均速度最慢的传感器是哪个？",
        op="query",
        change={
            "metric": "speed",
            "day": "2012-05-12",
            "hours": [8, 9],
            "order": "asc",
        },
    )
    assert "717486" in x["answer"]
    y = ask(
        "Ngày 11 tháng 5 năm 2012, hai cảm biến nào có tốc độ trung bình thấp nhất?",
        lang="vi",
        op="query",
        change={"metric": "speed", "day": "2012-05-11", "order": "asc", "limit": 2},
    )
    assert "771667" in y["answer"] and "771673" in y["answer"]
    z = ask(
        "second id",
        lang="en",
        op="read",
        positions=[2],
        layout={"style": "value", "columns": ["sensor"]},
    )
    assert z["answer"] == "771673"


def test_dropped_sensor(ask):
    d = ask(
        "2012年5月11日8点到9点，测点764949的平均速度是多少？",
        op="query",
        change={"metric": "speed", "day": "2012-05-11", "group": "network"},
    )
    assert not d["actions"] and d["result"]["needs_user"]


def test_keep_draft():
    result = {
        "ranking_top": [
            {"road_id": "METR-717462", "road_name": "717462", "delta_c": 0.6583}
        ],
        "n_ranked": 12,
        "windows": {
            "W1": ["2012-05-07", "2012-05-13"],
            "W0": ["2012-04-30", "2012-05-06"],
        },
    }
    out = present(
        {
            "output": {
                "answer": "W1 top three",
                "tool": "compare_periods",
                "result": result,
                "trace": {"query_executed": True},
            },
            "question": "List the top 3",
            "lang": "en",
        }
    )
    assert out["output"]["answer"] == "W1 top three"


def test_clock_tokens(ask):
    one = ask(
        "2012-05-12 08:00-09:00，传感器764949的平均速度是多少 mph？",
        op="query",
        change={
            "metric": "speed",
            "day": "2012-05-12",
            "sensor": "764949",
            "hours": [8, 9],
        },
    )
    assert "58.10" in one["answer"]
    two = ask(
        "工作日17:00到17:59的W1指数第一名",
        op="query",
        change={"metric": "w1", "weekdays": list(range(5)), "hours": [17, 18]},
    )
    assert "716942" in two["answer"]
    three = ask(
        "5月12日08:15-09:30的平均速度",
        op="query",
        change={"metric": "speed", "day": "2012-05-12", "hours": [8, 10]},
    )
    assert three["result"]["needs_user"]
    assert ask("一天之前", op="edit", change={"offset": -1})["result"]["needs_user"]


def test_layout_cannot_expand_selection(ask):
    ask("增幅第一名", op="query", change={"metric": "delta"})
    ask("第二第三名", op="read", positions=[2, 3], selection_quote="第二第三名")
    d = ask(
        "翻译成越南语表格",
        lang="vi",
        op="reformat",
        positions=[1, 2, 3],
        layout={"style": "table", "columns": ["sensor", "delta"]},
    )
    assert d["result"]["selected"] == [2, 3]
    assert "717462" not in d["answer"]


def test_restart_and_isolation(ds, tmp_path, monkeypatch):
    monkeypatch.setenv("SESSION_DB", str(tmp_path / "memory.sqlite"))

    def request(sid, q, *plans):
        a = TrafficAgent(ds, llm=Mock())
        a.llm.chat_json.side_effect = [{"turn": p} for p in plans]
        return a.answer(q, session_id=sid, lang="zh", lang_mode="manual")

    a = request(
        "a",
        "5月11日8点到9点，测点764949的平均速度是多少？",
        {
            "op": "query",
            "change": {
                "metric": "speed",
                "day": "2012-05-11",
                "hours": [8, 9],
                "sensor": "764949",
            },
        },
    )
    x = request("b", "这条记录", {"op": "read", "source": a["result_id"]})
    assert x["result"].get("needs_user") and "58.10" not in x["answer"]
    b = request(
        "a", "只改成下午5点到6点", {"op": "edit", "change": {"hours": [17, 18]}}
    )
    c = request(
        "a",
        "相差多少",
        {"op": "gap", "source": "previous", "other": "first"},
        {"op": "gap", "source": "previous", "other": "active"},
    )
    assert c["result"]["parents"] == [a["result_id"], b["result_id"]]
    assert "31.2905" in c["answer"]


@pytest.mark.parametrize(
    "verdict",
    [{"grant": "none"}, {"grant": "open_dashboard"}, None, RuntimeError("timeout")],
)
def test_veto(ds, verdict):
    a = TrafficAgent(ds, llm=Mock())
    a.llm.chat_json.side_effect = [
        {
            "turn": {
                "op": "query",
                "change": {
                    "metric": "speed",
                    "sensor": "764949",
                    "day": "2012-05-12",
                    "hours": [8, 9],
                },
                "ui": {"mode": "execute", "target": "map"},
            }
        },
        {"reply": "number", "quote": "测点764949的平均速度是多少"},
        verdict,
    ]
    d = a.answer(
        "不要打开地图。5月12日8点到9点，测点764949的平均速度是多少？", session_id="veto"
    )
    assert "58.10" in d["answer"] and "正在" not in d["answer"] and d["actions"] == []
    assert not d["trace"]["action_authorized"]


def test_tie(ask):
    ask(
        "5月12日最慢的三个传感器",
        op="query",
        change={"metric": "speed", "day": "2012-05-12", "order": "asc", "limit": 3},
    )
    d = ask(
        "Show ranks 3 and 4. Are they tied?",
        lang="en",
        op="read",
        positions=[3, 4],
        layout={"columns": ["speed"], "digits": 4, "check_tie": True},
    )
    assert "Not exactly tied" in d["answer"] and d["answer"].count("36.2997") == 2


def test_rank_is_not_a_snapshot(ask):
    ask(
        "测点764949的速度",
        op="query",
        change={
            "metric": "speed",
            "day": "2012-05-12",
            "sensor": "764949",
            "hours": [8, 9],
        },
    )
    ask(
        "5月11日全天最慢的传感器",
        op="query",
        change={"metric": "speed", "day": "2012-05-11", "order": "asc"},
    )
    bad = ask("第二比第一快多少？", op="gap", positions=[1], other="first")
    assert "28.4369" not in bad["answer"]
    assert not bad.get("actions")
    correct = ask("第二比第一快多少？", op="gap", positions=[2, 1])
    assert "1.9804" in correct["answer"]


def test_extreme_subset(ask):
    ask("W1前三", op="query", change={"metric": "w1", "limit": 3})
    d = ask(
        "Of 717462 and 716958, which had the higher W1 mean?",
        lang="en",
        op="read",
        subjects=["717462", "716958"],
        extreme="max",
        layout={"style": "value", "columns": ["sensor"]},
    )
    assert d["answer"] == "717462"
    old = ask(
        "最开始的表格",
        op="reformat",
        source="first",
        layout={"style": "table", "columns": ["sensor", "w1"]},
    )
    assert len(old["result"]["items"]) == 3


def test_capability_cannot_requery(ask):
    q = {"metric": "speed", "day": "2012-05-12", "sensor": "764949", "hours": [8, 9]}
    a = ask("5月12日8点到9点764949均速", op="query", change=q)
    b = ask("只问能否标图", op="query", change=q, ui={"mode": "ask", "target": "map"})
    assert b["answer"] == "能" and b["actions"] == []
    assert not b["trace"]["query_executed"] and b["result_id"] == a["result_id"]


def test_row_key(ask):
    ask("W1前三", op="query", change={"metric": "w1", "limit": 3})
    d = ask(
        "那第一呢？",
        op="read",
        positions=[1],
        layout={"style": "value", "columns": ["w1"]},
    )
    assert "771667" in d["answer"]
    e = ask(
        "只给数值",
        op="read",
        positions=[1],
        layout={"style": "value", "columns": ["w1"], "value_quote": "只给数值"},
    )
    assert e["answer"] == "8.892"


def test_readonly_ui_contract():
    from engine.turn_plan import Turn

    assert (
        Turn.model_validate(
            {"op": "ui", "mode": "ask", "ui": {"target": "map"}}
        ).ui.mode
        == "ask"
    )
    with pytest.raises(ValueError):
        Turn.model_validate({"op": "ui", "mode": "execute", "ui": {"target": "map"}})
    with pytest.raises(ValueError):
        Turn.model_validate({"op": "ui", "mode": "forbid", "ui": {"mode": "execute"}})


def test_bind_before_execution(ds):
    a = TrafficAgent(ds, llm=Mock())
    a.llm.chat_json.side_effect = [
        {
            "turn": {
                "op": "query",
                "change": {
                    "metric": "speed",
                    "sensor": "764949",
                    "day": "2012-05-11",
                    "hours": [8, 9],
                },
            }
        },
        {"turn": {"op": "edit", "change": {"hours": [17, 18]}}},
        {"turn": {"op": "gap", "positions": [2, 1]}},
        {"turn": {"op": "gap", "source": "previous", "other": "active"}},
    ]
    for q in ("查5月11日8点到9点的764949均速", "改成下午5点到6点", "下午慢多少？"):
        d = a.answer(q, session_id="bind")
    assert d["trace"]["planner_attempts"] == 2 and not d["trace"]["query_executed"]
    assert "31.2905" in d["answer"]


def test_disambiguate_nonunique_time(ask):
    morning = ask(
        "5月11日8点到9点764949均速",
        op="query",
        change={
            "metric": "speed",
            "day": "2012-05-11",
            "sensor": "764949",
            "hours": [8, 9],
        },
    )
    afternoon = ask("下午5点到6点", op="edit", change={"hours": [17, 18]})
    ask("次日", op="edit", change={"offset": 1})
    x = ask("对比早上和下午", op="compare", source=morning["result_id"], other="active")
    assert x["result"]["needs_user"] and not x["actions"]
    assert all(k in x["answer"] for k in ("17:00", "2012-05-11", "2012-05-12"))
    y = ask(
        "都用5月11日",
        op="compare",
        source=morning["result_id"],
        other=afternoon["result_id"],
    )
    assert "59.78" in y["answer"] and "28.49" in y["answer"]


def test_speed_conversion_projects_the_unrounded_checkpoint(ask):
    from engine.turn_plan import Request

    q = "2012年4月12日早上8点到9点，测点717462的平均车速折合多少公里每小时？"
    change = dict(metric="speed", day="2012-04-12", hours=[8, 9], sensor="717462")
    plan = Request(task="data", answer="number", speed_unit="km/h").bind(
        {"turn": {"op": "query", "change": change}}, q
    )
    out = ask(q, **plan["turn"])
    result = out["result"]
    assert result["n_valid"] == 12 and result["mean_mph"] == pytest.approx(13.3900462963)
    assert result["items"][0]["speed"] == result["mean_mph"]
    assert out["answer"] == "21.55 km/h"
    for unit, digits in (("mph", 2), ("km/h", 5)):
        again = ask("同一结果改用 " + unit, op="reformat",
                    layout=dict(speed_unit=unit, style="value", digits=digits))
        assert not again["trace"]["query_executed"] and not again.get("actions")
        assert again["result"]["items"] == result["items"]
        scale = 1.609344 if unit == "km/h" else 1
        assert again["answer"] == f"{result['mean_mph'] * scale:.{digits}f} {unit}"


@pytest.mark.parametrize("lang", ["zh", "en", "vi"])
def test_speed_units_in_tables_and_differences(lang):
    from engine import turn_view
    from engine.turn_plan import Layout

    row = dict(sensor="717462", day="2012-04-12", hours="08:00–09:00", speed=10.0, count=12)
    other = dict(row, speed=15.0, sensor="717804")
    for style in ("table", "auto", "lines", "sentence"):
        layout = Layout(style=style, speed_unit="km/h")
        rendered = (turn_view.narrative({"lang": lang}, [row], [], "speed", layout)
                    if style == "sentence" else turn_view.project([row], "speed", layout, lang))
        assert "16.09" in rendered and rendered.count("km/h") == 1 and "mph" not in rendered
    layout = Layout(style="value", digits=3, speed_unit="km/h")
    assert turn_view.gap(row, other, "speed", layout, lang, signed=True) == "-8.047 km/h"
    assert turn_view.gap(row, other, "speed", layout, lang) == "8.047 km/h"
    assert turn_view.project([row], "speed", Layout(style="value", with_unit=True), lang) == "10.00 mph"
    assert turn_view.project([row], "speed", Layout(style="value"), lang) == "10.00"
    assert turn_view.project([{"w1": 1.2}], "w1", layout, lang) == "1.200"


@pytest.mark.parametrize("lang", ["zh", "en", "vi"])
@pytest.mark.parametrize("unit,old,want", [("km/h", "mph", "21.55"), ("mph", "km/h", "13.39")])
def test_requested_speed_unit_owns_its_heading(lang, unit, old, want):
    from engine.turn_plan import Layout
    from engine.turn_view import project

    row = {"sensor": "717462", "speed": 13.390046296296296}
    layout = Layout(style="table", columns=["sensor", "speed"], speed_unit=unit,
                    labels=["ID", f"Speed ({old})"])
    table = project([row], "speed", layout, lang)
    header, _, line = table.splitlines()
    assert old not in table and "ID" in header and unit in header and table.count(unit) == 1
    assert line == f"| 717462 | {want} |"
    assert layout.labels == ["ID", f"Speed ({old})"]
    with pytest.raises(ValueError, match="unsafe label"):
        project([row], "speed", layout.model_copy(update={"labels": ["ID", "<unsafe>"]}), lang)
