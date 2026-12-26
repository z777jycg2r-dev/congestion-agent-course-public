"""End-to-end contracts, from semantic plans to observations and retained state."""

from unittest.mock import Mock
from uuid import uuid4

import pytest

from engine.adapters import from_metr_la
from engine.agent import TrafficAgent
from engine.query_scope import extract


@pytest.fixture(scope="module")
def ds():
    return from_metr_la("data/METR-LA.h5")


@pytest.fixture
def ask(ds):
    agent = TrafficAgent(ds, llm=Mock())
    sid = uuid4().hex

    def run(question, op, **fields):
        agent.llm.chat_json.return_value = {"turn": dict(op=op, **fields)}
        return agent.answer(question, session_id=sid, lang="zh", lang_mode="manual")

    return run


def test_edit_selection_across_days(ask):
    ask(
        "4月17日17点到19点最慢四个测点",
        "query",
        change=dict(
            metric="speed", day="2012-04-17", hours=[17, 19], order="asc", limit=4
        ),
    )
    ask("第2名与第4名相差多少", "gap", positions=[2, 4])
    answer = ask(
        "推迟一天，仍是这两点", "edit", change={"offset": 1}, cohort="selected"
    )
    rows = answer["result"]["items"]
    assert {r["sensor"]: r["speed"] for r in rows} == pytest.approx(
        {"718045": 30.5615575, "773939": 19.6898148}
    )
    assert all(r["day"] == "2012-04-18" for r in rows)
    later = ask("只看718045", "edit", change={"sensor": "718045"})
    assert [r["sensor"] for r in later["result"]["items"]] == ["718045"]


def test_no_stale_multi_read(ask):
    ask(
        "4月17日最慢四个",
        "query",
        change=dict(
            metric="speed", day="2012-04-17", hours=[17, 19], order="asc", limit=4
        ),
    )
    out = ask(
        "4月18日17点到19点查718045和773939", "read", subjects=["718045", "773939"]
    )
    assert "2012-04-17" not in out["answer"]
    assert out["result"]["needs_user"]


def test_dated_export_is_not_a_query():
    scope = extract("请把5月12日这条速度结果导出成CSV文件。")
    p = {"intent_type": "result_action", "command": {"action": "export_result"}}
    assert scope.resolve_plan(p, "", {"dated_observation": True}) == p


def test_missing_edit_recovery(ask):
    ask(
        "5月31日7点至9点查771667",
        "query",
        change=dict(metric="speed", day="2012-05-31", hours=[7, 9], sensor="771667"),
    )
    missing = ask("后一天呢", "edit", change={"offset": 1})
    assert "2012-06-01" in missing["answer"] and "观测" in missing["answer"]
    out = ask("换到16点至18点", "edit", change={"hours": [16, 18]})
    assert out["result"]["items"][0]["speed"] == pytest.approx(22.6782407)


def test_ordered_difference_and_gap(ask):
    ask(
        "4月17日测点718045",
        "query",
        change=dict(metric="speed", day="2012-04-17", hours=[17, 19], sensor="718045"),
    )
    ask("换成773939", "edit", change={"sensor": "773939"})
    for a, b, op, expected in [
        ("first", "active", "subtract", "-3.4774"),
        ("active", "first", "subtract", "+3.4774"),
        ("first", "active", "gap", "3.4774"),
    ]:
        answer = ask(
            "相减" if op == "subtract" else "相差多少",
            op,
            source=a,
            other=b,
            layout=dict(style="value", digits=4, show_sign=op == "subtract"),
        )
        assert answer["answer"] == expected


@pytest.mark.parametrize(
    "op,threshold,met", [("lt", 30, False), ("gt", 30, True), ("lt", 59.78, True)]
)
def test_condition_uses_actual_target(ds, op, threshold, met):
    agent = TrafficAgent(ds, llm=Mock())
    session = uuid4().hex
    agent.llm.chat_json.return_value = dict(
        turn=dict(
            op="query",
            change=dict(
                metric="speed", day="2012-05-11", hours=[8, 9], sensor="764949"
            ),
        )
    )
    card = agent.answer("5月11日8点到9点测点764949", session_id=session)
    speed = card["result"]["items"][0]["speed"]
    condition = dict(comparator=op, mph=threshold)
    agent.llm.chat_json.side_effect = lambda messages, **kw: (
        dict(grant="open_map", **condition)
        if '"grant"' in messages[0]["content"]
        else dict(turn=dict(op="ui", ui=dict(mode="execute", condition=condition)))
    )
    response = agent.answer(f"达到条件 {op} {threshold} mph 就定位", session_id=session)
    if threshold == 59.78:
        met = speed < threshold
    assert bool(response["actions"]) is met
    assert response["trace"]["condition"]["speed"] == speed
    if met:
        assert response["actions"][0]["sensor_id"] == "764949"


def test_condition_authorization_cannot_ignore_threshold():
    from engine.action_plan import authorized

    model = Mock()
    condition = dict(met=True, comparator="gt", mph=35)
    for grant in [
        dict(grant="open_map"),
        dict(grant="open_map", comparator="gt", mph=36),
        dict(grant="open_map", comparator="lt", mph=35),
        dict(grant="none"),
    ]:
        model.chat_json.return_value = grant
        assert not authorized(model, "test", "open_map", condition=condition)
    model.chat_json.return_value = dict(grant="open_map", comparator="gt", mph=35)
    assert authorized(model, "test", "open_map", condition=condition)


def test_export_qualifiers_are_checked():
    from engine.action_plan import matches_card

    result = dict(
        scope=dict(day="2012-05-12", hours=[8, 9]), items=[dict(sensor="764949")]
    )
    assert matches_card(extract("5月12日的764949"), result)
    assert not matches_card(extract("5月11日的764949"), result)
    assert not matches_card(extract("5月12日的771667"), result)
    assert not matches_card(extract("5月12日9点至10点"), result)


def test_boundaries_and_partial_edits(ask):
    ask(
        "6月27日测点764949",
        "query",
        change=dict(metric="speed", day="2012-06-27", sensor="764949", hours=[0, 1]),
    )
    out = ask("次日呢", "edit", change={"offset": 1})
    assert "超出" in out["answer"]
    next_result = ask("3月1日呢", "edit", change={"day": "2012-03-01"})
    assert next_result["result"]["scope"]["sensor"] == "764949"
    assert next_result["result"]["items"][0]["speed"] == pytest.approx(62.35, abs=0.005)


def test_comparison_keeps_both_sources(ask):
    ask(
        "6月1日771667",
        "query",
        change=dict(metric="speed", day="2012-06-01", sensor="771667", hours=[16, 18]),
    )
    comparison = ask(
        "和前一天比较",
        "compare",
        compare_offset=-1,
        layout={"summary": "higher", "with_gap": True},
    )
    assert "1.0994" in comparison["answer"]
    view = ask(
        "时间排序",
        "reformat",
        source="displayed",
        layout={"columns": ["day", "speed"], "sort_by": "time"},
    )
    assert [r["day"] for r in view["result"]["items"]] == ["2012-05-31", "2012-06-01"]
    assert not view["trace"]["query_executed"]


def test_project_two_windows_without_requery(ask):
    ask(
        "5月11日764949",
        "query",
        change=dict(metric="speed", day="2012-05-11", hours=[8, 9], sensor="764949"),
    )
    ask("换成下午", "edit", change=dict(hours=[17, 18]))
    ask("差多少", "gap", source="active", other="previous")
    out = ask(
        "把上午和下午的数据按时间排成表格，每行只要时间、均速。",
        "reformat",
        source="displayed",
        layout=dict(style="table", sort_by="time", columns=["hours", "speed"]),
    )
    assert out["answer"].index("59.78") < out["answer"].index("28.49")
    assert not out["trace"]["query_executed"]


def test_translation_must_bind_a_source():
    from engine.turn_plan import Request

    request = Request(task="translation", translation="Open the map")
    assert not request.complete("用英语改写上一条")
    literal = request.complete("翻译“打开地图”")
    assert literal["turn"]["op"] == "info"
    assert "ui" not in literal["turn"]


def test_card_identifiers_preserve_spaced_date():
    scope = extract("查 4 月 18 日的 718045 和 773939")
    assert scope.bounds == ("2012-04-18", "2012-04-18")
    assert scope.sensors == ("718045", "773939")
    assert not scope.can_replay()


def test_presentation_cannot_drop_selected_fields():
    from engine.turn_plan import Request

    contract = Request(task="data", answer="timestamps")
    selected = ["day", "hours", "sensor", "speed"]
    response = contract.bind(
        {"turn": {"op": "read", "layout": {"columns": selected}}}, "看这四列"
    )
    assert response["turn"]["layout"]["columns"] == selected


def test_scope_provenance_and_column_order(ask):
    answer = ask(
        "查4月18日测点773939和718045的平均时速",
        "query",
        change={
            "metric": "speed",
            "day": "2012-04-18",
            "sensors": ["773939", "718045"],
            "hours": [17, 19],
        },
        layout={"sort_by": "sensor", "style": "table"},
    )
    assert [r["sensor"] for r in answer["result"]["items"]] == ["718045", "773939"]
    answer = ask(
        "只列编号",
        "reformat",
        layout={"style": "lines", "columns": ["sensor"], "row_separator": ","},
    )
    assert answer["answer"] == "718045,773939" and not answer["trace"]["query_executed"]


def test_ranked_view_survives_reformat(ds):
    model = Mock()
    agent = TrafficAgent(ds, llm=model)
    sid = uuid4().hex
    model.chat_json.return_value = dict(
        intent_type="query_tool",
        tool="dashboard_stats",
        params=dict(
            metric="day_rank",
            date_from="2012-05-01",
            date_to="2012-05-31",
            order="asc",
            select_n=3,
        ),
        confidence=0.98,
    )
    days = agent.answer("5月最慢三天", session_id=sid)
    assert len(days["result"]["ranked_days"]) == 3
    agent.remember_result_id("day-card", "5月最慢三天", session_id=sid)
    model.chat_json.return_value = {"request": {"task": "revise", "format": "numbered"}}
    revision = agent.answer("按顺序编号分行", session_id=sid)
    assert (
        "2012-05-24" in revision["answer"] and not revision["trace"]["query_executed"]
    )
    model.chat_json.side_effect = [
        {"request": {"task": "data", "operation": "gap"}},
        {"turn": {"op": "gap", "positions": [1, 3]}},
    ]
    gap = agent.answer("第一名与第三名日均速度相差多少？", session_id=sid)
    assert gap["result"]["source_result_id"] == "day-card"
    assert gap["result"]["gap"] == pytest.approx(0.5938)


def test_exclusion_retains_evidence_for_cohort_filter(ask):
    ask("按恶化取前三", "query", change={"metric": "delta", "limit": 3})
    ask("只保留完整配对", "edit", change={"complete_pairs": True})
    answer = ask(
        "717462只有671对，为什么还在榜单上？我要全部配对的。",
        "edit",
        excluded_quotes=["717462只有671对，为什么还在榜单上？"],
        change={"complete_pairs": True},
    )
    assert "671/672" in answer["answer"]
    assert all(
        r["sensor"] != "717462" and r["pairs"] == 672 for r in answer["result"]["items"]
    )


def test_unsupported_sort_rejected(ask):
    ask("W1前三", "query", change={"metric": "w1", "limit": 3})
    out = ask("按时间顺序", "reformat", layout={"sort_by": "time"})
    assert not out["actions"] and out["result"]["needs_user"]


def test_cancel_only_vetoes_navigation(ask):
    ask(
        "5月12日8点到9点764949",
        "query",
        change=dict(metric="speed", day="2012-05-12", sensor="764949", hours=[8, 9]),
    )
    answer = ask(
        "帮我定位。算了，取消定位，只要数值。",
        "ui",
        ui={"target": "map", "mode": "forbid", "sensor": "764949"},
        layout={"style": "value"},
    )
    assert not answer["actions"]
    assert not answer["trace"]["query_executed"]
    assert answer["answer"] == "58.10"


def test_pair_evidence_is_a_projection(ask):
    from engine.turn_plan import Request

    ask("按恶化取前三", "query", change={"metric": "delta", "limit": 3})
    method = ask("717462为什么有差异", "explain", subject="717462")
    assert "W0" in method["answer"]
    question = "具体缺几个配对，什么时间？"
    request = Request(task="missing_slots").complete(question)
    detail = ask(question, **request["turn"])
    assert detail["answer"] == "717462 · 缺少 1 对 · 2012-05-05 09:45"
    assert not detail["trace"]["query_executed"]
    full = ask("只保留完整配对", "edit", change={"complete_pairs": True})
    assert full["answer"].count("672") == 3
    ids = ask("只显示编号", "reformat", layout={"columns": ["sensor"]})
    assert "672" not in ids["answer"] and "716958" in ids["answer"]


def test_two_missing_timestamps_can_correspond_to_one_unmatched_pair():
    from engine.turn_view import explain

    row = dict(
        sensor="717462", pairs=671, possible=672, missing=["2012-05-05 09:45", "2012-05-12 09:45"]
    )
    text = explain(row, "en", "missing_slots")
    assert "Unmatched pairs: 1" in text and text.count("09:45") == 2


@pytest.mark.parametrize("explicit", [True, False])
def test_dashboard_binds_a_network_day_not_a_sensor_reading(ds, explicit):
    model = Mock()
    agent = TrafficAgent(ds, llm=model)
    session = uuid4().hex
    model.chat_json.return_value = dict(
        turn=dict(
            op="query",
            change=dict(metric="speed", day="2012-05-12", hours=[8, 9], sensor="764949"),
        )
    )
    prior = agent.answer("5月12日8至9点测点764949", session_id=session)
    assert prior["result"]["items"][0]["count"] == 12
    target = dict(mode="execute", target="dashboard", day="2012-05-12")
    model.chat_json.side_effect = lambda messages, **kw: (
        dict(grant="open_dashboard")
        if '"grant"' in messages[0]["content"]
        else {"turn": dict(op="ui", ui=target)}
    )
    text = "打开5月12日的看板" if explicit else "打开当天的分析看板"
    out = agent.answer(text, session_id=session)
    assert out["result"]["scope"]["group"] == "network"
    row = out["result"]["items"][0]
    assert not row["sensor"] and row["count"] == 58744
    assert row["hours"] == "00:00–24:00"
    assert out["actions"][0]["result_id"] == out["result_id"] != prior["result_id"]
    assert out["actions"][0]["date"] == row["day"] == "2012-05-12"


def test_dashboard_rejects_conflicting_filters():
    from engine.turns import view_query
    from engine.turn_plan import Turn

    plan = Turn(op="ui", ui=dict(mode="execute", target="dashboard", day="2012-05-12"))
    for text in ["看5月11日的看板", "看5月12日8到9点的看板", "看5月12日测点764949的看板"]:
        with pytest.raises(ValueError):
            view_query({}, plan, extract(text))


@pytest.mark.parametrize("task,shape", [("data", "number"), ("data", "normal"), ("other", "normal")])
def test_veto_preserves_data_task_when_binding_omits_output_shape(ds, task, shape):
    model = Mock()
    agent = TrafficAgent(ds, llm=model)
    session = uuid4().hex
    model.chat_json.side_effect = [
        {"turn": dict(op="query", change=dict(metric="speed", day="2012-05-12",
                                              sensor="764949", hours=[8, 9]))},
        {"request": {"task": task, "answer": shape}},
        {"turn": {"op": "ui", "layout": {}, "source": "active",
                  "ui": {"mode": "forbid", "target": "map", "sensor": "764949"}}},
        *([{"quote": "换成一个数字回答", "reply": "number"}] if shape == "normal" else []),
        {"request": {"task": "map_ability", "answer": "yes_no"}},
        {"turn": {"op": "ui", "ui": {"mode": "forbid", "target": "map"}}},
    ]
    original = agent.answer("5月12日8到9点测点764949均速", session_id=session)
    data = agent.answer("先不要开图，换成一个数字回答", session_id=session)
    assert data["answer"] == "58.10"
    assert not data["actions"] and not data["trace"]["query_executed"]
    assert data["result_id"] == original["result_id"]
    ability = agent.answer("不要开图，只告诉我能不能", session_id=session)
    assert ability["answer"] == "能" and not ability["actions"]


def test_unresolved_veto_can_never_grant_navigation():
    from engine.intent_planner import _readonly_reply
    from engine.turn_plan import Request, Turn

    model = Mock()
    model.chat_json.return_value = {"reply": "number", "quote": "算了", "grant": "open_map"}
    request = Request(task="other")
    raw = {"turn": {"op": "ui", "ui": {"mode": "forbid"}}}
    bound = request.bind(raw, "算了", resolve_reply=lambda q: _readonly_reply(model, q))
    ui = Turn.model_validate(bound["turn"]).ui
    assert ui.mode == "forbid" and ui.detail == "cancel"
    with pytest.raises(ValueError):
        Turn(op="ui", ui={"mode": "execute", "detail": "cancel"})


def test_projection_after_veto_needs_verbatim_evidence():
    from engine.intent_planner import _readonly_reply

    model = Mock()
    q = "Cancel that. Just the number."
    model.chat_json.return_value = {"quote": "Just the number", "reply": "number"}
    assert _readonly_reply(model, q) == "number"
    model.chat_json.return_value = {"quote": "Which location?", "reply": "target"}
    assert _readonly_reply(model, q) == "cancel"
