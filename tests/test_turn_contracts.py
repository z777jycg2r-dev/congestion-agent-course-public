"""End-to-end contracts, from semantic plans to observations and retained state."""

import json
from io import BytesIO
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


@pytest.mark.parametrize("shape", ["timestamps", "number"])
def test_presentation_cannot_drop_selected_fields(shape):
    from engine.turn_plan import Request

    contract = Request(task="data", answer=shape)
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
    assert [line.split()[-1] for line in ids["answer"].splitlines() if line] == ["772178", "717458", "764794"]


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


@pytest.mark.parametrize("subject", [None, "764949"])
def test_observation_filters_survive_planner_change(ds, subject):
    agent = TrafficAgent(ds, llm=Mock())
    sid = uuid4().hex
    desc = "全网" if not subject else "测点764949"
    change = {"metric": "speed", "day": "2012-05-12", "group": "sensors" if subject else "network",
              "sensor": subject, "hours": [8, 9] if subject else None}
    agent.llm.chat_json.return_value = {"turn": {"op": "query", "change": change}}
    first = agent.answer(f"查5月12日{desc}均速", session_id=sid)
    agent.llm.chat_json.return_value = {"intent_type": "query_tool", "tool": "dashboard_stats",
                                        "params": {"metric": "daily"}, "confidence": .98}
    reread = agent.answer(f"我想看分析看板——等等，取消，先只报{desc}均速。", session_id=sid)
    assert reread["result"]["items"] == first["result"]["items"]
    assert not reread.get("actions") and not reread["trace"]["query_executed"]
    assert ("58.10" if subject else "59.36") in reread["answer"]
    update = agent.answer(f"只改到17点至18点，报{desc}均速。", session_id=sid)
    assert update["result"]["scope"]["hours"] == [17, 18]
    assert update["result"]["scope"]["day"] == "2012-05-12"
    assert update["result"]["scope"]["sensor"] == subject
    assert not update.get("actions") and update["trace"]["query_executed"]
    stale = agent.answer("只给全网均速", session_id=sid, action_context={"result_id": "other"})
    assert not stale.get("actions") and not stale["trace"]["query_executed"]
    assert not stale["result"].get("items")


def test_pending_query_describes_blocked_action_without_replaying_old_map(ask):
    ask("6月10日9点到10点的771673均速", "query",
        change=dict(metric="speed", sensor="771673", day="2012-06-10", hours=[9, 10]))
    missing = ask("改成前一天", "edit", change={"offset": -1})
    assert missing["trace"]["constraint_error"] == "no observations"
    denied = ask("没有可用观测的话，就告诉我是数据为空还是别的问题。", "ui",
                 ui=dict(mode="execute", target="map", sensor="771673",
                         day="2012-06-10", position=1, otherwise="no"))
    assert not denied.get("actions") and not denied["trace"]["query_executed"]
    assert denied["trace"]["blocked_by"] == "pending scope"
    assert all(t in denied["answer"] for t in ("没有有效观测", "771673", "2012-06-09"))
    assert "35.72" not in denied["answer"]
    assert ask("有没有数据？", "info", info="availability")["answer"] == denied["answer"]
    restored = ask("回到6月10日的结果", "read")
    assert "35.72" in restored["answer"] and not restored.get("actions")


@pytest.fixture
def native_web_model(ds, monkeypatch):
    import agent_web as web
    from langchain_deepseek import ChatDeepSeek

    monkeypatch.delenv("SESSION_DB", raising=False)
    monkeypatch.setattr(web, "_RESULT_STORE", {})
    monkeypatch.setattr("socket.socket.connect", Mock(side_effect=AssertionError("offline")))
    generate = Mock()
    monkeypatch.setattr(ChatDeepSeek, "_generate", generate)
    llm = Mock(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid", chat_json=Mock())
    agent = TrafficAgent(ds, llm=llm)
    monkeypatch.setattr(web.Handler, "agent", agent)
    handler = web.Handler.__new__(web.Handler)
    handler.path = "/api/ask"
    handler._send = Mock()

    def post(sid, query, **payload):
        body = json.dumps(dict(q=query, session_id=sid, lang="zh", lang_mode="manual", **payload)).encode()
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = BytesIO(body)
        handler._send.reset_mock()
        handler.do_POST()
        handler._send.assert_called_once()
        return handler._send.call_args.args

    graph = web._web_graph(agent)
    yield post, generate, graph
    graph.checkpointer.conn.close()
    web._web_graph.cache_clear()
    llm.chat_json.assert_not_called()
    llm.chat.assert_not_called()


@pytest.fixture
def native_web(native_web_model, monkeypatch):
    import agent_web as web
    from langchain_deepseek import ChatDeepSeek

    structured = ChatDeepSeek.with_structured_output

    def evaluate(self, schema, **options):
        if schema is web.ScopeVerdict:
            return Mock(invoke=Mock(return_value=schema(supported=True, unstated_assumptions=[])))
        return structured(self, schema, **options)

    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", evaluate)
    return native_web_model


def _web_reply(text, *calls):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    message = AIMessage(content=text, tool_calls=list(calls))
    return ChatResult(generations=[ChatGeneration(message=message)])


def _web_tool(native_web, sid, question, name, args, reply_field, **payload):
    """Script only the model's tool call and quote the actual tool evidence."""
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    post, generate, _ = native_web
    call = dict(name=name, args=args, id=uuid4().hex)

    def quote(messages, **kwargs):
        evidence = messages[-1]
        assert evidence.tool_call_id == call["id"] and evidence.status == "success"
        text = str(json.loads(evidence.content)[reply_field])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def propose(messages, **kwargs):
        generate.side_effect = quote
        message = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=message)])

    generate.reset_mock()
    generate.side_effect = propose
    status, answer = post(sid, question, **payload)
    assert status == 200 and not answer.get("actions"), answer
    assert generate.call_count == 2
    assert answer["trace"]["tool_calls"] == [dict(name=name, status="success")]
    return answer


@pytest.mark.parametrize("query", [False, True], ids=["first-question", "successful-read"])
def test_web_registered_capabilities_are_read_only_during_repair(native_web_model, query):
    post, generate, _ = native_web_model
    question = "历史预测支持哪些时长？"
    replies = []
    if query:
        question = "先查一刻钟的历史预测回测，再说明还支持哪些时长。"
        replies.append(_web_reply("", dict(name="historical_forecast", id="forecast",
                                           args=dict(horizon_min=15, view="none"))))
    generate.side_effect = [
        *replies,
        _web_reply("只支持一种时长。"),
        _web_reply(json.dumps(dict(supported=False, unstated_assumptions=["核对支持的时长"]))),
        _web_reply("支持多种时长。"),
        _web_reply(json.dumps(dict(supported=True, unstated_assumptions=[]))),
    ]
    status, answer = post(uuid4().hex, question)
    assert status == 200 and not answer["actions"]
    assert answer["trace"]["query_executed"] is query
    expected = [dict(name="historical_forecast", status="success")] if query else []
    assert answer["trace"]["tool_calls"] == expected

    # Compare structured contracts, so unrelated numbers in the observation cannot supply a missing horizon.
    registered = {t["function"]["name"]: t["function"] for t in generate.call_args_list[0].kwargs["tools"]}
    review, edit, recheck = generate.call_args_list[len(replies) + 1:]
    for stage, call in (("review", review), ("edit", edit), ("recheck", recheck)):
        assert not call.kwargs.get("tools"), stage
        body = call.args[0][-1].content
        if call is edit:
            context = json.loads(body)["evidence"]
        else:
            context = json.loads(body.split("<context>")[1].split("</context>")[0])
        assert bool(context["current"]) is query, stage
        contracts = context.get("tool_contracts", {})
        assert contracts.keys() == registered.keys(), stage
        for name, spec in registered.items():
            assert contracts[name]["parameters"] == spec["parameters"], (stage, name)


def test_web_export_keeps_displayed_observation_reusable(native_web, monkeypatch):
    import agent_web as web

    post, generate, _ = native_web
    sid = uuid4().hex
    original = _web_tool(native_web, sid, "查6月1日测点773062的均速", "observed_speed",
                         dict(date="2012-06-01", sensor_id="773062"), "mean_mph")
    context = {"result_id": original["result_id"]}
    grant = Mock(return_value={"grant": "export_chat"})
    generate.side_effect = [
        _web_reply("", dict(name="export_chat", id="export", args={})),
        _web_reply("已发起导出。"),
    ]
    with monkeypatch.context() as patch:
        patch.setattr(web.Handler.agent.llm, "chat_json", grant)
        status, exported = post(sid, "立即导出整段会话诊断。", context=context)
    grant.assert_called_once()
    assert status == 200 and exported["trace"]["action_authorized"]
    assert not exported["trace"]["query_executed"]
    action, = exported["actions"]
    assert action["type"] == "export_chat" and action["action_id"]
    reused = _web_tool(native_web, sid, "再显示刚才的测点结果。", "reuse_result",
                       {"view": "card"}, "mean_mph", context=context)
    assert exported.get("result_id") in (None, original["result_id"])
    assert not reused["trace"]["query_executed"]
    assert reused["result_id"] == original["result_id"]
    assert reused["result"] == original["result"] and reused["filters"] == original["filters"]


@pytest.mark.parametrize("view", ["card", "none"])
def test_web_forecast_card_and_supplemental_observation(native_web, view):
    post, generate, _ = native_web
    sid = uuid4().hex
    forecast = dict(name="historical_forecast", id="forecast", args=dict(
        sensor="773062", issued_at="2012-06-01T00:00", horizon_min=15, view=view))
    observation = dict(name="observed_speed", id="observed", args=dict(
        date="2012-06-01", sensor_id="773062", hours=[0, 1], view="hourly"))
    generate.side_effect = [_web_reply("", forecast, observation), _web_reply("已查到预测和小时实测。")]
    request = "显示预测卡片" if view == "card" else "预测只用文字回答"
    status, answer = post(sid, f"查773062在6月1日零点发出的15分钟预测，{request}，补查首小时实测。")
    assert status == 200 and not answer["actions"]
    assert answer["trace"]["tool_calls"] == [
        dict(name=call["name"], status="success") for call in (forecast, observation)
    ]
    if view == "card":
        assert answer["tool"] == "historical_forecast" and answer["trace"]["view"] == "card"
        assert answer["result"]["target_bucket_end"] == "2012-06-01T00:15"
        assert answer["trace"]["delivery"]["ui_source"] == forecast["id"]
        reused = _web_tool(native_web, sid, "再看上一张卡。", "reuse_result", {"view": "card"},
                           "target_bucket_end", context={"result_id": answer["result_id"]})
        assert reused["result"] == answer["result"] and reused["result_id"] == answer["result_id"]
    else:
        assert answer["trace"]["view"] == "hourly"
        assert answer["result"]["sensor_id"] == "773062" and answer["result"]["hourly"]


@pytest.mark.parametrize("invalid", ["expired", "unknown", "previous", "foreign"])
def test_web_rejected_reference_cannot_read_another_network_day(native_web, monkeypatch, invalid):
    import agent_web as web
    from engine import dashboard_data, evidence

    post, generate, graph = native_web
    sid = uuid4().hex

    cards = []
    for day, speed in [("11", 56.21), ("12", 59.36)]:
        first = _web_tool(native_web, sid, f"5月{day}日全网均速", "observed_speed",
                          {"date": "2012-05-" + day}, "mean_mph")
        assert first["result"]["mean_mph"] == pytest.approx(speed, abs=.005)
        cards.append(first["result_id"])
    assert cards[0] != cards[1]
    rid = cards[-1]
    if invalid == "expired":
        monkeypatch.setattr(web, "_time", Mock(time=Mock(return_value=web._time.time() + web._RESULT_TTL_SEC + 30)))
    elif invalid == "previous":
        rid = cards[0]
    elif invalid == "foreign":
        other = _web_tool(native_web, uuid4().hex, "5月11日全网均速", "observed_speed",
                          {"date": "2012-05-11"}, "mean_mph")
        rid = other["result_id"]
        assert web._get_result(rid)["session_id"] != sid
    else:
        rid = uuid4().hex

    config = {"configurable": {"thread_id": sid}}
    before = graph.get_state(config)
    stream = Mock(wraps=graph.stream)
    monkeypatch.setattr(graph, "stream", stream)
    dashboard = Mock(wraps=dashboard_data.query)
    speed = Mock(wraps=evidence.hourly_summary)
    monkeypatch.setattr(dashboard_data, "query", dashboard)
    monkeypatch.setattr(evidence, "hourly_summary", speed)
    generate.reset_mock()
    status, result = post(sid, "取消看板，先只报全网均速。", context={"result_id": rid})
    assert status == 409 and result == {"error": "stale_result"}
    generate.assert_not_called()
    stream.assert_not_called()
    dashboard.assert_not_called()
    speed.assert_not_called()
    assert graph.get_state(config).config == before.config
    assert not result.get("actions") and not result.get("result")
    assert "59.36" not in json.dumps(result) and "56.21" not in json.dumps(result)


def test_format_coverage_from_source_without_a_snapshot(ask):
    ask("历史数据覆盖哪一段？", "info", info="coverage")
    answer = ask("改成美式日期", "reformat", source="displayed",
                 translation="12/31/2030 – 01/01/2040", layout={"style": "sentence"})
    assert answer["answer"] == "03/01/2012 – 06/27/2012"
    assert not answer.get("actions") and not answer["trace"]["query_executed"]


@pytest.mark.parametrize("mixed", [False, True], ids=["reuse", "reuse-with-failed-lookup"])
def test_web_reuse_preserves_original_ranking_card(native_web, mixed):
    from copy import deepcopy

    import agent_web as web
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    post, generate, graph = native_web
    sid = uuid4().hex
    scope = dict(hours=[0, 24], weekdays=[], include_dates=[], exclude_dates=[])

    def reply(text, *calls):
        message = AIMessage(content=text, tool_calls=list(calls))
        return ChatResult(generations=[ChatGeneration(message=message)])

    generate.side_effect = [
        reply("", dict(name="weekly_road_diagnosis", id="week", args=scope)),
        reply("Foothill Freeway 排第一。"),
        reply(json.dumps(dict(score=True, reasoning="", source="week", query=scope))),
    ]
    status, ranking = post(sid, "最近一周道路降速排名？")
    assert status == 200 and ranking["result"]["items"][0]["name"] == "Foothill Freeway"
    assert generate.call_count == 3
    citation = ranking["trace"]["delivery"]["citation"]
    assert citation["score"] is True and citation["source"] == "week"
    assert {key: citation["query"][key] for key in scope} == scope
    rid = ranking["result_id"]
    original = deepcopy(web._get_result(rid))
    assert original["trace"]["evidence"][0]["tool_call_id"] == "week"
    assert original["trace"]["query_executed"]

    calls = [dict(name="reuse_result", id="reuse", args={})]
    expected = [dict(name="reuse_result", status="success")]
    question, answer = "再看刚才的排名。", "已调出原排名。"
    if mixed:
        calls.append(dict(name="road_evidence", id="missing",
                          args=dict(scope, road="Unknown Road", breakdown=["hourly"])))
        expected.append(dict(name="road_evidence", status="error"))
        question, answer = "保留原排名并补查 Unknown Road。", "补查失败，已保留原排名。"
    generate.reset_mock()
    generate.side_effect = [reply("", *calls), reply(answer)]
    status, reused = post(sid, question, context={"result_id": rid})
    assert status == 200 and generate.call_count == 2
    assert reused["answer"] == answer and reused["result_id"] == rid
    assert reused["result"] == ranking["result"] and reused["filters"] == ranking["filters"]
    assert reused["trace"]["tool_calls"] == expected
    assert not reused["actions"] and not reused["trace"]["effect_count"]
    assert not reused["trace"]["action_authorized"]
    state = graph.get_state({"configurable": {"thread_id": sid}})
    assert not state.next and state.values["messages"][-1].text == answer
    assert web._RESULT_STORE == {rid: original}

    selected = _web_tool(native_web, sid, "只看第一名", "read_rank", {"position": 1},
                         "position", context={"result_id": rid})
    assert selected["result_id"] == rid and not selected["trace"]["query_executed"]
    assert selected["result"]["items"] == ranking["result"]["items"][:1]
    assert web._RESULT_STORE == {rid: original}

    # With only a failed read, the prior weekly evidence still triggers review.
    generate.reset_mock()
    generate.side_effect = [
        reply("", dict(name="read_rank", id="absent", args={"position": 207})),
        reply("无法读取该名次。"),
        reply(json.dumps(dict(score=True, reasoning="", source=None, query=None))),
    ]
    status, failed = post(sid, "再看第207名", context={"result_id": rid})
    assert status == 200 and generate.call_count == 3
    assert failed["answer"] == "无法读取该名次。"
    assert failed["trace"]["tool_calls"] == [dict(name="read_rank", status="error")]
    assert not failed["actions"] and not failed.get("result_id")
    audit = failed["trace"]["delivery"]
    assert audit["references"] == ["week"] and audit["evidence_ids"] == []
    assert audit["citation"]["source"] is None and audit["citation"]["query"] is None
    assert web._RESULT_STORE == {rid: original}


def test_web_displayed_comparison_is_a_read_only_reference(native_web, monkeypatch):
    from copy import deepcopy

    import agent_web as web
    from engine import evidence

    _, generate, _ = native_web
    sid = uuid4().hex
    ids = []
    for sensor in ("718045", "773939"):
        ans = _web_tool(native_web, sid, f"查2012年4月17日下午5点到7点，{sensor}均速多少？",
                        "observed_speed", dict(date="2012-04-17", sensor_id=sensor, hours=[17, 19]),
                        "mean_mph")
        assert ans.get("result_id"), (ans["answer"], ans["trace"])
        assert ans["result"]["sensor_id"] == sensor and ans["trace"]["query_executed"]
        ids.append(ans["result_id"])
    assert ids[0] != ids[1]
    originals = deepcopy(web._RESULT_STORE)
    read = Mock(wraps=evidence.hourly_summary)
    monkeypatch.setattr(evidence, "hourly_summary", read)
    displayed = ids[1]
    for question, left, right, expected in [
        ("718045 减 773939", ids[0], ids[1], "-3.4774"),
        ("反过来减呢", ids[1], ids[0], "+3.4774"),
    ]:
        compared = _web_tool(native_web, sid, question, "compare_results",
                             dict(left=left, right=right), "difference_mph",
                             context={"result_id": displayed})
        prompt = generate.call_args_list[0].args[0][0].content
        assert left in prompt and right in prompt
        assert compared["result"] == dict(left=left, right=right, difference_mph=expected)
        assert compared["result_id"] == left and compared["answer"] == expected
        assert not compared["trace"]["query_executed"]
        read.assert_not_called()
        displayed = compared["result_id"]
    assert [web._get_result(rid)["result"]["sensor_id"] for rid in ids] == ["718045", "773939"]
    for rid in ids:
        current = web._get_result(rid)
        assert current == dict(originals[rid], created_at=current["created_at"])


def test_filter_keeps_its_own_exclusion_evidence_without_an_earlier_query(ask):
    first = ask("只保留配对完整的测点，按恶化排前三。", "query",
                change={"metric": "delta", "complete_pairs": True, "limit": 3})
    answer = ask("717462只有671对，你怎么还把它算进去了？我要672对的。",
                 "explain", subject="717462")
    assert not answer["trace"]["query_executed"]
    assert answer["result"]["items"] == first["result"]["items"]
    assert answer["result"]["excluded"]["missing"] == ["2012-05-05 09:45"]
    assert "671/672" in answer["answer"] and "已排除" in answer["answer"]
    assert "717462" not in [r["sensor"] for r in answer["result"]["items"]]
    missing = ask("717462具体缺哪一格？", "explain", subject="717462", focus="missing_slots")
    assert "2012-05-05 09:45" in missing["answer"]
    unknown = ask("999999 为什么不在榜单中？", "explain", subject="999999")
    assert unknown["result"].get("needs_user") and "已排除" not in unknown["answer"]


def test_projection_conflict_requires_evidence_for_a_scalar():
    from engine.intent_planner import _readonly_reply
    from engine.turn_plan import Request

    model = Mock()
    request = Request(task="data", answer="number")
    for text, reply in [("只给日期、小时、测点和均速", "fields"), ("只要一个数字", "number")]:
        model.chat_json.return_value = {"quote": text, "reply": reply}
        cols = ["day", "hours", "sensor", "speed"]
        output = request.bind({"turn": {"op": "read", "layout": {"columns": cols}}},
                              text, resolve_reply=lambda q: _readonly_reply(model, q))
        assert output["turn"]["layout"]["columns"] == (cols if reply == "fields" else [])


def test_repair_preserves_explicit_delivery_and_cannot_create_effects(ds):
    model = Mock(spec=["chat_json"])
    actor = TrafficAgent(ds, llm=model)
    facts = {"day": "2012-04-12", "sensor": "717462", "hours": [8, 9]}
    model.chat_json.side_effect = [
        {"request": dict(task="data", answer="number", speed_unit="km/h")},
        {"turn": dict(op="query", change=facts)},
        {"turn": dict(op="query", change=dict(facts, metric="speed"),
                      layout=dict(style="value"))},
    ]
    out = actor.answer("测点717462在2012年4月12日8时到9时平均车速，换算成公里每小时。",
                       session_id=uuid4().hex)
    trace = out["trace"]
    assert "repair_plan" in trace["graph_nodes"]
    assert trace["graph_nodes"][-1] == "publish"
    assert trace["effect_count"] == 0
    assert out["answer"] == "21.55 km/h"


@pytest.mark.parametrize("draft", [
    "已下载整段对话。",
    "所有207个抽样测点都支持回测。",
])
def test_unsupported_product_claim_requires_verified_correction(ds, draft):
    from engine.grounded import ScopeVerdict

    model = Mock(spec=["chat_json"])
    actor = TrafficAgent(ds, llm=model)
    corrected = "支持历史回测，未执行下载。"
    model.chat_json.side_effect = [
        {"request": {"task":"capabilities", "response":draft}},
        {"supported":False, "unstated_assumptions":["unverified"]},
        {"answer":corrected},
        {"supported":True, "unstated_assumptions":[]},
    ]
    out = actor.answer("我只是问能回测吗？不需要下载。", session_id=uuid4().hex)
    assert out["answer"] == corrected
    assert not out.get("actions") and not out["trace"]["query_executed"]
    assert out["trace"]["review_issue"] == "unverified_scope"
    assert model.chat_json.call_args_list[1].kwargs["schema"] is ScopeVerdict
    assert model.chat_json.call_args_list[3].kwargs["schema"] is ScopeVerdict


def test_daily_measured_coverage_and_spatial_labels(ds):
    from engine import speed_metrics, result_tools, dashboard_data

    result = dashboard_data.query(metric="top_lowest", date="2012-06-18")
    text = result_tools.ranked_answer(result, "zh", "normal")
    assert "Stadium Way" in text and "771667" in text
    answer = speed_metrics._summary("2012-06-18", None, None, "zh", {"params": {}})
    assert "44.11" in answer["answer"]
    assert "缺测" in answer["answer"]
    assert all(f"{hour:02}:00" in answer["answer"] for hour in range(11))


@pytest.mark.parametrize(("intent", "topic", "question", "answer"), [
    ("chat", "auto", "我刚才说“4月10日的平均速度”是在举例，别查询。", "明白，这只是例子，本轮不查询。"),
    ("system_meta", "feedback", "4月10日的平均速度只是举例，别去查。", "明白，这只是例子。"),
    ("scope_answer", "coverage", "能看单日地图吗？只问功能，不要打开。", "可以在历史日期范围内查看单日实测地图。"),
])
def test_conversation_cannot_open_a_query_or_pending_view(ds, intent, topic, question, answer):
    model = Mock(spec=["chat_json"])
    actor = TrafficAgent(ds, llm=model)
    model.chat_json.side_effect = [
        {"request": {"task": "other"}},
        {"intent_type": intent, "topic": topic, "response": answer, "confidence": .98},
        {"supported": True, "unstated_assumptions": []},
    ]
    out = actor.answer(question, session_id=uuid4().hex)
    t = out["trace"]
    assert t["decision"]["route"] == "conversation"
    assert t["decision"]["accepted_intent"] == intent
    assert not t["query_executed"] and not out.get("actions")
    assert not out["result"].get("pending_map")
    assert out["answer"] == answer


def test_unbound_card_consultation_uses_only_product_facts(ds):
    model = Mock(spec=["chat_json"])
    model.chat_json.side_effect = [
        {"request": {"task": "export", "format": "csv"}},
        {"quote": "能下载电子表格吗", "reply": "ability"},
        {"answer": "可以在单张结果下方导出 CSV 表格。"},
        {"supported": True, "unstated_assumptions": []},
    ]
    out = TrafficAgent(ds, llm=model).answer("我分析结束后能下载电子表格吗？", session_id=uuid4().hex)
    assert "CSV" in out["answer"]
    assert not out.get("actions") and not out["trace"]["query_executed"]
    assert out["trace"]["decision"]["accepted_intent"] == "scope_answer"
    assert not out.get("result_id")


@pytest.mark.parametrize("reply, quote, authorized", [
    ("fields", "哪里通行缓慢", True),
    ("fields", "不存在的用户指令", False),
    ("ability", "能不能查", False),
    ("cancel", "", False),
])
def test_mixed_query_consultation_requires_verbatim_read(ds, reply, quote, authorized):
    model = Mock(spec=["chat_json"])
    question = ("5月16日哪里通行缓慢？" if authorized else "我只想知道能不能查5月16日的路况。")
    model.chat_json.side_effect = [
        {"request": {"task": "data"}},
        {"turn": {"op": "query", "change": {"day": "2012-05-16", "metric": "speed",
                     "group": "sensors", "order": "asc"}, "ui": {"mode": "ask", "target": "map"}}},
        {"quote": quote, "reply": reply},
    ]
    out = TrafficAgent(ds, llm=model).answer(question, session_id=uuid4().hex)
    assert not out.get("actions") and not out["result"].get("show_map")
    if authorized:
        assert out["tool"] == "dashboard_stats" and out["result"]["metric"] == "top_lowest"
        assert out["result"]["date_from"] == out["result"]["date_to"] == "2012-05-16"
        assert out["result"]["top10"]
    else:
        assert not out["trace"]["query_executed"] and not out.get("result_id")


@pytest.mark.parametrize("shape", ["hours", "query", "edit"])
def test_ranked_table_owns_day_not_first_sensor(ds, shape):
    model = Mock(spec=["chat_json"])
    actor, sid = TrafficAgent(ds, llm=model), uuid4().hex
    turn = {"op": shape, "stat": "min", "layout": {"style": "value"}}
    if shape != "hours":
        turn["change"] = dict(metric="speed", day="2012-06-18", sensor="771667", group="sensors")
    model.chat_json.side_effect = [
        {"intent_type":"query_tool", "tool":"dashboard_stats", "confidence": .99,
         "params":{"metric":"top_lowest", "date":"2012-06-18"}},
        {"request":{"task":"data"}}, {"turn":turn},
    ]
    first = actor.answer("6月18日有哪些低速测点？", session_id=sid)
    assert first["result"]["top10"]
    out = actor.answer("那天哪个小时的均速最低？", session_id=sid)
    assert "17:00" in out["answer"] and "44.11" in out["answer"]
    assert not out.get("actions") and "771667" not in out["answer"]


@pytest.mark.parametrize("number", [False, True])
def test_time_extremum_layout_cannot_drop_time_without_user_evidence(number):
    from engine.turn_plan import Request
    req = Request(task="data", answer="number" if number else "normal")
    raw = {"turn":{"op":"hours","stat":"max","layout":{"style":"value"}}}
    plan = req.bind(raw, "只要最高均速数字" if number else "最快是几点")
    assert (plan["turn"]["layout"].get("style") == "value") == number


@pytest.mark.parametrize("view", ["none", "auto"])
def test_optional_view_does_not_lose_geographic_context(ds, view):
    model = Mock(spec=["chat_json"])
    model.chat_json.side_effect = [
        {"request":{"task":"data"}},
        {"turn":{"op":"query","change":{"metric":"speed","group":"sensors",
                  "day":"2012-06-19","order":"asc"},"view":view}},
    ]
    out = TrafficAgent(ds, llm=model).answer("6月19日哪些地方比较堵？不用作图", session_id=uuid4().hex)
    assert "Stadium Way" in out["answer"] and "771667" in out["answer"]
    assert "31.26 mph" in out["answer"] and not out.get("actions")


@pytest.mark.parametrize("number", [True, False])
def test_speed_value_without_numeric_only_request_retains_unit(ds, number):
    model = Mock(spec=["chat_json"])
    model.chat_json.side_effect = [
        {"request":{"task":"data", "answer":"number" if number else "normal"}},
        {"turn":{"op":"query","change":{"metric":"speed","day":"2012-04-12",
                   "hours":[8,9],"sensor":"717462"}, "layout":{"style":"value"}}},
    ]
    q = "4月12日8到9点717462平均多快" + ("，只给数字" if number else "？")
    out = TrafficAgent(ds, llm=model).answer(q, session_id=uuid4().hex)
    assert out["answer"] == ("13.39" if number else "13.39 mph")


@pytest.mark.parametrize(("left", "right"), [
    ("current", "current"),
    ("expired", "current"),
    ("current", "expired"),
    ("foreign", "current"),
    ("current", "foreign"),
])
def test_web_compare_results_rejects_invalid_operands(native_web, monkeypatch, left, right):
    import agent_web as web
    from engine import dashboard_data, evidence
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    post, generate, _ = native_web
    sid = uuid4().hex

    def observe(session, sensor):
        answer = _web_tool(native_web, session, f"查4月17日17到19点{sensor}均速", "observed_speed",
                           dict(date="2012-04-17", sensor_id=sensor, hours=[17, 19]), "mean_mph")
        return answer["result_id"]

    expired = observe(sid, "773939")
    monkeypatch.setattr(web, "_time", Mock(time=Mock(return_value=web._time.time() + web._RESULT_TTL_SEC + 30)))
    ids = dict(expired=expired, foreign=observe(uuid4().hex, "773939"),
               current=observe(sid, "718045"))
    assert len(set(ids.values())) == 3
    speed = Mock(wraps=evidence.hourly_summary)
    dashboard = Mock(wraps=dashboard_data.query)
    monkeypatch.setattr(evidence, "hourly_summary", speed)
    monkeypatch.setattr(dashboard_data, "query", dashboard)

    call = dict(name="compare_results", args=dict(left=ids[left], right=ids[right]), id=uuid4().hex)
    generate.reset_mock()
    generate.side_effect = [
        ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))]),
        ChatResult(generations=[ChatGeneration(message=AIMessage(content="无法比较。"))]),
    ]
    # Keep the displayed reference valid so the tool itself must reject the operands.
    status, answer = post(sid, "这两张卡的均速相差多少？", context={"result_id": ids["current"]})
    assert status == 200 and generate.call_count == 2
    message = generate.call_args.args[0][-1]
    assert isinstance(message, ToolMessage) and message.tool_call_id == call["id"]
    assert message.status == "error" and message.artifact is None
    assert answer["trace"]["tool_calls"] == [dict(name="compare_results", status="error")]
    assert answer["trace"]["query_executed"] is False
    speed.assert_not_called()
    dashboard.assert_not_called()
    assert "result_id" not in answer and not answer["result"] and not answer["actions"]
    assert set(web._RESULT_STORE) <= set(ids.values())
