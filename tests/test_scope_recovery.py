"""Replays of reported planner errors. No network model or model credentials."""
from http.server import ThreadingHTTPServer
import json
import socket
from threading import Thread
from unittest.mock import Mock
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest
from langchain_deepseek import ChatDeepSeek

import agent_web
from agent_web import Handler
from engine.adapters import from_metr_la
from engine.agent import TrafficAgent


@pytest.fixture(scope="module")
def agent():
    return TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=Mock())


def plan(agent, intent="query_tool", command=None, *, repair=None):
    responses = [intent, repair or intent]

    def reply(messages, **kw):
        if '"grant"' in messages[0]["content"]:
            return {"grant": command}
        pick = responses.pop(0) if responses else intent
        if isinstance(pick, Exception):
            raise pick
        return dict(intent_type=pick, tool="visualize_map", params={"hour": 17}, confidence=.97,
                    command={"action": command, "arguments": {}} if command else None)

    agent.llm.chat_json.side_effect = reply


_structured_output = ChatDeepSeek.with_structured_output


def _observation_review(self, schema, **kwargs):
    if schema is agent_web.ScopeVerdict:
        return Mock(invoke=Mock(return_value=schema(supported=True, unstated_assumptions=[])))
    return _structured_output(self, schema, **kwargs)


@pytest.fixture
def ask(agent, monkeypatch):
    # Keep the HTTP handler, graph, checkpointer, tool execution and grants real.
    llm = Mock(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid")
    current = TrafficAgent(agent.ds, llm=llm)
    generate = Mock()
    monkeypatch.setattr(ChatDeepSeek, "_generate", generate)
    # This HTTP fixture scripts the action and retrieval model separately from delivery review.
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _observation_review)
    monkeypatch.setattr(Handler, "agent", current)
    monkeypatch.setattr(Handler, "llm", None)
    monkeypatch.setattr(agent_web, "_RESULT_STORE", {})
    graph = agent_web._web_graph(current)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        connect = socket.socket.connect

        def local_connect(sock, address):
            assert address == server.server_address
            return connect(sock, address)

        monkeypatch.setattr(socket.socket, "connect", local_connect)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        sid = uuid4().hex

        def post(question, *calls, reply=lambda messages: "已收到。", grants=(), session_id=sid):
            steps = iter([*calls, lambda messages: _native_reply(reply(messages))])
            generate.reset_mock()
            generate.side_effect = lambda messages, **kw: next(steps)(messages)
            llm.chat_json.reset_mock()
            llm.chat_json.side_effect = grants
            body = json.dumps(dict(q=question, session_id=session_id, lang="zh")).encode()
            req = Request(f"http://127.0.0.1:{server.server_port}/api/ask", body,
                          {"Content-Type": "application/json"})
            with urlopen(req, timeout=15) as response:
                out = json.load(response)
            assert generate.call_count == len(calls) + 1
            post.messages = generate.call_args_list[0].args[0]
            assert post.messages[-1].content == question
            assert llm.chat_json.call_count == len(grants)
            for grant in llm.chat_json.call_args_list:
                assert grant.args[0][-1] == {"role": "user", "content": question}
            trace = out["trace"]
            assert trace["orchestrator"] == "langchain.create_agent" and trace["model_judged"]
            assert len(trace["tool_calls"]) == len(trace["evidence"]) == len(calls)
            for step, record in zip(generate.call_args_list[1:], trace["evidence"], strict=True):
                proposal, observation = step.args[0][-2:]
                call, = proposal.tool_calls
                assert observation.type == "tool"
                assert call["id"] == observation.tool_call_id == record["tool_call_id"]
                assert call["name"] == observation.name == record["name"]
                assert observation.content == record["content"]
            return out

        try:
            yield post
        finally:
            server.shutdown()
            thread.join()
            graph.checkpointer.conn.close()
            agent_web._web_graph.cache_clear()
            llm.chat.assert_not_called()


def _call(name, **args):
    return lambda messages: _native_reply("", dict(name=name, args=args, id=uuid4().hex))


def _no_effects(out):
    assert not out["actions"] and not out.get("result_id") and not out["result"]
    assert not out["trace"]["query_executed"] and not out["trace"]["action_authorized"]
    assert out["trace"]["effect_count"] == 0


def _map(ask, question, original, date, **args):
    out = ask(question, _call("map_result", **args), grants=[{"grant": "open_map"}])
    assert out["trace"]["tool_calls"] == [{"name": "map_result", "status": "success"}]
    assert not out["trace"]["query_executed"] and out["trace"]["action_authorized"]
    action, = out["actions"]
    assert action["type"] == "open_map" and action["date"] == date
    assert action["result_id"] == out["result_id"] == original["result_id"]
    return out


def test_map_replay(ask):
    first = ask("2012年5月12号的拥堵情况可以在地图上标一下吗",
                _call("daily_slowest_sensor", date="2012-05-12", show_map=True))
    assert first["tool"] == "daily_slowest_sensor" and first["result"]["show_map"]
    assert first["trace"]["query_executed"] and not first["actions"]
    assert first["result"]["date"] == "2012-05-12"
    assert "requested_hour" not in first["result"]
    assert first["result"]["evidence"]["sensor_id"] == "718090"
    assert first["result"]["evidence"]["hour"] == 15
    assert first["result"]["mean_mph"] == pytest.approx(8.5119, abs=.0001)
    for question, name in [("解释上一张卡", "reuse_result"), ("把它画出来", "map_result")]:
        other = ask(question, _call(name), session_id=uuid4().hex)
        _no_effects(other)
        assert [m.type for m in ask.messages] == ["system", "human"]
        assert other["trace"]["tool_calls"] == [{"name": name, "status": "error"}]
        assert first["result_id"] not in json.dumps(other)
        assert set(agent_web._RESULT_STORE) == {first["result_id"]}
    for q in ["这天最堵的是哪个传感器你标出来", "把它画出来", "刚才那个再标一下"]:
        again = _map(ask, q, first, "2012-05-12")
        assert again["result"]["evidence"] == first["result"]["evidence"]


@pytest.mark.parametrize("q,day,count", [
    ("五月第一周只挑周六周日最堵的那天画出来", "2012-05-05", 2),
    ("Show me the least congested day between May 1 and May 7 2012 on a map", "2012-05-06", 7),
    ("Show the least congested day in the first week of May on a map", "2012-05-06", 7),
    ("Ngày nào ít ùn tắc nhất trong tuần đầu tiên tháng 5 trên bản đồ?", "2012-05-06", 7),
])
def test_calendar(agent, q, day, count):
    plan(agent, "clarify", repair="query_tool")
    r = agent.answer(q, session_id=q)["result"]
    assert r["date"] == day and r["ranking_days"] == count
    assert r["ranking_range"] == ["2012-05-01", "2012-05-07"]


def test_filter_after_map(ask):
    args = dict(date_from="2012-05-01", date_to="2012-05-07", order="desc", select_n=1)
    first = ask("五月第一周哪一天最不堵", _call("day_rank", **args))
    assert first["result"]["ranked_days"][0]["date"] == "2012-05-06"
    assert first["result"]["ranking_days"] == 7
    _map(ask, "把它画出来", first, "2012-05-06", position=1)

    def count_days(messages):
        return "共 {ranking_days} 天".format(**json.loads(messages[-1].content))

    filtered = ask("那只看工作日呢", _call("day_rank", **args, weekdays=[0, 1, 2, 3, 4]),
                   reply=count_days)
    ranking, mapped = [m for m in ask.messages if m.type == "tool"]
    assert json.loads(ranking.content)["ranked_days"] == first["result"]["ranked_days"]
    assert json.loads(mapped.content)["target"]["result_id"] == first["result_id"]
    assert "共 5 天" in filtered["answer"]
    assert filtered["result_id"] != first["result_id"] and not filtered["actions"]
    assert filtered["trace"]["query_executed"]
    r = filtered["result"]
    assert r["ranking_days"] == 5 and r["order"] == "desc"
    assert r["date_from"] == "2012-05-01" and r["date_to"] == "2012-05-07"
    assert r["ranked_days"][0]["date"] == "2012-05-07"
    assert r["ranked_days"][0]["n_valid"] == 59008


@pytest.mark.parametrize("q", [
    "What is the average speed across the network on May 12 2012?",
    "Bạn có thể cho tôi tốc độ trung bình toàn mạng vào ngày 12/05/2012 không?",
])
def test_network(agent, q):
    plan(agent, "clarify", repair="query_tool")
    r = agent.answer(q, session_id=q)["result"]
    assert (r["date"], r["sensors"], r["n_valid"]) == ("2012-05-12", 207, 58744)


def test_hour_boundaries(agent):
    plan(agent)
    r = agent.answer("2012年5月11日凌晨三点全网平均车速", session_id="cn-hour")["result"]
    assert r["n_valid"] == 2454 and r["mean_mph"] == pytest.approx(58.7406, abs=.0001)
    r = agent.answer("给我算5月11日全网均速……改成12日，还要8到9点", session_id="cn-hour")["result"]
    assert r["date"] == "2012-05-12" and list(r["hours_filter"]) == [8, 9]


def test_sensor_correction(ask):
    r = ask("Can you show the observed speed for sensor 764858 on May 8?",
            _call("observed_speed", sensor_id="764858", date="2012-05-08"), reply=lambda _: "Received.")["result"]
    assert r["sensor_id"] == "764858" and r["date"] == "2012-05-08"
    assert r["n_valid"] == 288 and r["mean_mph"] == pytest.approx(60.53575, abs=.00001)
    corrected = ask("说错了，是13日", _call("observed_speed", sensor_id=r["sensor_id"], date="2012-05-13"))
    original, = [m for m in ask.messages if m.type == "tool"]
    assert json.loads(original.content)["sensor_id"] == "764858"
    assert corrected["result"]["date"] == "2012-05-13"
    assert corrected["result"]["sensor_id"] == "764858"
    assert corrected["result"]["mean_mph"] == pytest.approx(63.61124, abs=.00001)
    scope = {k: corrected["result"][k] for k in ("sensor_id", "date")}
    filtered = ask("只看早上8点到9点", _call("observed_speed", **scope, hours=[8, 9]))
    assert filtered["result_id"] != corrected["result_id"]
    assert filtered["result"]["hours_filter"] == [8, 9]
    assert filtered["result"]["n_valid"] == 12
    assert filtered["result"]["mean_mph"] == pytest.approx(67.92493, abs=.00001)

    def explain(messages):
        card = json.loads(messages[-1].content)
        return "{sensor_id} {hours_filter[0]:02d}:00 均速 {mean_mph:.2f} mph".format(**card)

    repeated = ask("把刚才的结果解释一下", _call("reuse_result"), reply=explain)
    assert repeated["result_id"] == filtered["result_id"]
    assert repeated["result"] == filtered["result"] and repeated["filters"] == filtered["filters"]
    assert not repeated["trace"]["query_executed"] and not repeated["actions"]
    assert "08:00" in repeated["answer"] and "764858" in repeated["answer"]
    assert "67.92 mph" in repeated["answer"]
    mapped = _map(ask, "把它画出来", repeated, "2012-05-13")
    assert mapped["actions"][0]["sensor_id"] == "764858"
    zero = ask("那凌晨0点呢", _call("observed_speed", **scope, hours=[0, 1]))["result"]
    assert (zero["sensor_id"], zero["date"]) == ("764858", "2012-05-13")
    assert zero["hours_filter"] == [0, 1] and zero["mean_mph"] == pytest.approx(65.28, abs=.005)


def test_fact_boundaries(ask):
    outside = ask("有没有 2500 年的速度数据", _call("daily_slowest_sensor", date="2500-01-01"))
    assert outside["result"]["reason"] == "out_of_range" and not outside["result"]["available"]
    assert outside["result"]["coverage"] == ["2012-03-01", "2012-06-27"]
    assert not outside["trace"]["query_executed"] and not outside["actions"]
    region = ask("芝加哥 2025 年下雨天的事故有多少", reply=lambda _: "只有洛杉矶历史观测。")
    _no_effects(region)
    assert not region["trace"]["tool_calls"]
    system = ask.messages[0].content
    assert "METR-LA" in system and "2012-03-01" in system and "2012-06-27" in system

    weather = "洛杉矶拥堵是不是天气造成的"
    note = ask(weather, _call("reference", query=weather))
    assert not note["actions"] and not note["trace"]["query_executed"]
    assert "recurring" in note["trace"]["sources"]
    assert any("天气记录" in n["text"][1] for n in note["result"]["notes"])
    live = ask("今天洛杉矶哪里最堵", reply=lambda _: "没有查询实时数据，只有历史观测。")
    live_reply_index = len(ask.messages)
    _no_effects(live)
    assert not live["trace"]["evidence"]
    accident = "这里是不是发生了车祸"
    incident = ask(accident, _call("reference", query=accident))
    assert not incident["actions"] and not incident["trace"]["query_executed"]
    assert "incident" in incident["trace"]["sources"]
    assert "没有事故标签" in incident["result"]["notes"][0]["text"][1]
    for q in ("你刚才用了哪些数据", "为什么你认为这里拥堵"):
        # Read the checkpoint actually supplied to the model on this turn.
        out = ask(q, reply=lambda messages: messages[live_reply_index].content)
        _no_effects(out)
        assert not out["trace"]["tool_calls"]
        assert ask.messages[live_reply_index].type == "ai"
        assert out["answer"] == live["answer"]
        history = [m for m in ask.messages if m.type == "tool"]
        assert [m.name for m in history] == ["daily_slowest_sensor", "reference", "reference"]
        assert all(not m.artifact["trace"]["query_executed"] for m in history)
        assert "没有查询实时数据" in out["answer"] and not out["trace"]["query_executed"]


def test_road_minimum_hour_after_map(ask):
    _no_effects(ask("洛杉矶101附近哪里比较慢", reply=lambda _: "请确认道路。"))
    _no_effects(ask("101", reply=lambda _: "请选择日期。"))
    first = ask("2012-05-13", _call("daily_slowest_sensor", road="101", date="2012-05-13"))
    assert [m.content for m in ask.messages if m.type == "human"] == [
        "洛杉矶101附近哪里比较慢", "101", "2012-05-13"
    ]
    assert first["result"]["road"] == "101"
    assert first["result"]["mean_mph"] == pytest.approx(45.56, abs=.005)
    match, = first["result"]["matches"]
    assert (match["sensor_id"], match["hour"]) == ("764858", 13)
    mapped = _map(ask, "把它画出来", first, "2012-05-13")
    assert mapped["actions"][0]["road"] == "101"

    def midnight(messages):
        minimum, navigation = [m for m in messages if m.type == "tool"]
        sensor = json.loads(minimum.content)["matches"][0]["sensor_id"]
        date = json.loads(navigation.content)["target"]["date"]
        return _native_reply("", dict(name="observed_speed", id=uuid4().hex,
                                      args=dict(date=date, sensor_id=sensor, hours=[0, 1])))

    r = ask("那凌晨0点呢", midnight)["result"]
    assert r["date"] == "2012-05-13"
    assert r["sensor_id"] == "764858" and r["hours_filter"] == [0, 1]
    assert r["mean_mph"] == pytest.approx(65.28, abs=.005)


def test_offline_calendar(agent, monkeypatch):
    monkeypatch.setenv("REQUIRE_MODEL", "0")
    offline = TrafficAgent(agent.ds)
    r = offline.answer("五月第一周只挑周六周日最堵的那天画出来")["result"]
    assert r["date"] == "2012-05-05" and r["ranking_days"] == 2
    r = offline.answer("2012年5月11日凌晨三点全网平均车速")["result"]
    assert r["n_valid"] == 2454


@pytest.mark.parametrize("question,metric,expected", [
    ("2012年5月12号的拥堵情况可以在地图上标一下吗", "daily", "daily_speed_map"),
    ("2012年5月12号哪条路最堵", "top_lowest", "road_daily_min"),
    ("2012年5月12号最堵的传感器", "day_rank", "matches"),
])
def test_dated_observation_with_rank_map_fields(agent, question, metric, expected):
    params = dict(metric=metric, date="2012-05-12", output="map")
    if metric == "day_rank":
        params.update(select_n=1, order="asc")
    agent.llm.chat_json.side_effect = lambda *a, **kw: {"grant":command} if '"grant"' in a[0][0]["content"] else dict(
        intent_type="query_tool", tool="dashboard_stats", params=params, confidence=.9)
    answer = agent.answer(question, session_id=uuid4().hex)
    r = answer["result"]
    assert answer["tool"] == "daily_slowest_sensor"
    assert r["date"] == "2012-05-12" and not r.get("ranked_days")
    assert r.get("kind") == expected or r.get(expected)
    assert answer["trace"]["planner_attempts"] == 1


def test_map_question_is_not_a_replay(ask):
    first = ask("2012年5月12号的拥堵情况可以在地图上标一下吗",
                _call("daily_slowest_sensor", date="2012-05-12", show_map=True))
    assert first["result"]["show_map"] and first["result"]["date"] == "2012-05-12"
    out = ask("这个是什么地图", _call("reference", query="这个是什么地图"))
    assert out["trace"]["model_judged"] and not out.get("actions")
    assert out["trace"]["tool_calls"] == [{"name": "reference", "status": "success"}]
    assert out["tool"] == "knowledge" and not out["trace"]["query_executed"]
    assert "daymap" in out["trace"]["sources"]
    notes = {item["id"]: item for item in out["result"]["notes"]}
    assert notes["daymap"]["source"] == "/knowledge/source?id=speed"
    assert out["result_id"] != first["result_id"] and not out["result"].get("show_map")


@pytest.mark.parametrize("verdict", [{"grant": "none"}, TimeoutError("timeout")])
def test_unconfirmed_result_action_cannot_start_a_new_measurement(ask, verdict):
    first = ask("Can you show the observed speed for sensor 764858 on May 8?",
                _call("observed_speed", date="2012-05-08", sensor_id="764858"), reply=lambda _: "Received.")
    _map(ask, "把它画出来", first, "2012-05-08")
    before = agent_web._get_result(first["result_id"])
    denied = ask("那凌晨0点呢", _call("map_result"), grants=[verdict],
                 reply=lambda _: "请确认是否需要重新查询。")
    _no_effects(denied)
    assert denied["trace"]["tool_calls"] == [{"name": "map_result", "status": "error"}]
    assert denied["trace"]["evidence"][0]["artifact"] is None
    assert agent_web._get_result(first["result_id"]) == before
    assert set(agent_web._RESULT_STORE) == {first["result_id"]}
    stored = ask("把刚才的结果解释一下", _call("reuse_result"))
    assert not stored["actions"] and not stored["trace"]["query_executed"]
    assert stored["result_id"] == first["result_id"] and stored["result"] == first["result"]


@pytest.mark.parametrize("tool", [None, "visualize_map"])
def test_clarification_cannot_run_a_map_query(agent, tool):
    agent.llm.chat_json.side_effect = None
    agent.llm.chat_json.return_value = dict(intent_type="clarify", tool=tool, params={}, confidence=.97)
    out = agent.answer("2012年5月12号拥堵地图，不要查也别画，只说能否查看。", session_id=uuid4().hex)
    assert not out["trace"]["query_executed"] and not out.get("actions")
    assert not out["result"].get("show_map") and not out.get("result_id")


@pytest.mark.parametrize("subject", ["这条路", "那条路", "彩虹路", "foo street"])
def test_unbound_subject_never_means_entire_network(ask, subject):
    out = ask("2012-05-13 " + subject + "平均速度",
              _call("observed_speed", date="2012-05-13", road=subject),
              reply=lambda _: "请提供明确的道路名称。")
    _no_effects(out)
    assert out["trace"]["tool_calls"] == [{"name": "observed_speed", "status": "error"}]
    error, = out["trace"]["evidence"]
    assert error["artifact"] is None
    assert "road: Input should be" in error["content"]
    assert all(label in error["content"] for label in agent_web.hourly_speed.road_groups())
    assert not agent_web._RESULT_STORE


@pytest.fixture
def native_graph(agent, tmp_path, monkeypatch):
    import agent_web
    from langchain_deepseek import ChatDeepSeek

    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _observation_review)
    monkeypatch.setenv("SESSION_DB", str(tmp_path / "threads.sqlite"))
    monkeypatch.setattr(agent_web, "_RESULT_STORE", {})
    monkeypatch.setattr("socket.socket.connect", Mock(side_effect=AssertionError("offline")))
    generate = Mock()
    monkeypatch.setattr(ChatDeepSeek, "_generate", generate)
    legacy = Mock(side_effect=AssertionError("legacy routing"))
    monkeypatch.setattr(TrafficAgent, "answer", legacy, raising=False)
    monkeypatch.setattr(TrafficAgent, "route", legacy, raising=False)
    monkeypatch.setattr(TrafficAgent, "_signals", legacy, raising=False)
    llm = Mock(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid")
    current = TrafficAgent(agent.ds, llm=llm)
    connection = agent_web._web_graph(current).checkpointer.conn
    yield current, generate
    connection.close()
    agent_web._web_graph.cache_clear()
    legacy.assert_not_called()
    llm.chat_json.assert_not_called()
    llm.chat.assert_not_called()


def _native_reply(text, *calls):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    message = AIMessage(content=text, tool_calls=list(calls))
    return ChatResult(generations=[ChatGeneration(message=message)])


def test_native_graph_chat_through_web_handler(native_graph, monkeypatch):
    current, generate = native_graph
    monkeypatch.setattr(Handler, "agent", current)
    handler = Handler.__new__(Handler)
    handler._send = Mock()
    question = "能帮我写一首关于星空的诗吗？"
    generate.return_value = _native_reply("星光落在安静的湖面。")
    handler._serve_query(question, "chat", {}, "zh", "manual", False)
    status, out = handler._send.call_args.args
    assert status == 200, out
    assert out["answer"] == "星光落在安静的湖面。"
    assert out["tool"] == "general" and not out["result"]
    assert not out.get("result_id") and not out["actions"]
    assert out["trace"]["orchestrator"] == "langchain.create_agent"
    assert not out["trace"]["query_executed"] and not out["trace"]["tool_calls"]
    generate.assert_called_once()
    system, human = generate.call_args.args[0]
    assert (system.type, human.type, human.content) == ("system", "human", question)


@pytest.mark.parametrize("month,order,ranking,day,valid,coverage", [
    ("05", "desc", "五月第一周哪一天最畅通？", "2012-05-06", 59197, 0.993),
    ("06", "asc", "六月第一周哪一天最堵？", "2012-06-01", 33773, 0.5665),
])
def test_native_graph_rank_evidence_after_restart(
    native_graph, month, order, ranking, day, valid, coverage
):
    import agent_web

    current, generate = native_graph
    args = dict(date_from=f"2012-{month}-01", date_to=f"2012-{month}-07",
                order=order, select_n=1)
    call = dict(name="day_rank", id="rank-1", args=args)
    follow = "那天有缺测吗？有效观测有多少？"

    def explain(messages, **kwargs):
        system, user, proposal, evidence, answer, question = messages
        assert [m.type for m in messages] == ["system", "human", "ai", "tool", "ai", "human"]
        assert (user.content, answer.content, question.content) == (ranking, day, follow)
        assert proposal.tool_calls[0]["args"] == args
        assert evidence.tool_call_id == proposal.tool_calls[0]["id"] == "rank-1"
        assert evidence.name == "day_rank" and evidence.status == "success"
        row, = json.loads(evidence.content)["ranked_days"]
        assert (row["date"], row["n_valid"], row["n_expected"], row["coverage"]) == (
            day, valid, 59616, coverage
        )
        assert evidence.artifact["tool"] == "dashboard_stats"
        assert evidence.artifact["result"]["ranked_days"] == [row]
        return _native_reply("{date} 有效观测 {n_valid} 条，覆盖率 {coverage:.2%}。".format(**row))

    generate.side_effect = [_native_reply("", call), _native_reply(day), _native_reply("请指定日期。")]
    first = agent_web._ask_graph(current, ranking, "A", "zh", "manual")
    assert first["tool"] == "dashboard_stats" and first["result"]["ranking_days"] == 7
    assert first["trace"]["tool_calls"] == [{"name": "day_rank", "status": "success"}]
    assert first["trace"]["query_executed"]
    assert agent_web._get_result(first["result_id"])["session_id"] == "A"
    evidence = generate.call_args_list[1].args[0][-1]
    assert json.loads(evidence.content)["ranked_days"] == first["result"]["ranked_days"]
    assert evidence.artifact["result"] == first["result"]

    other = agent_web._ask_graph(current, follow, "B", "zh", "manual")
    assert not other.get("result_id") and not other["result"]
    system, human = generate.call_args.args[0]
    assert (system.type, human.type, human.content) == ("system", "human", follow)

    # Force a new connection and discard both in-memory sources of prior cards.
    agent_web._web_graph(current).checkpointer.conn.close()
    agent_web._web_graph.cache_clear()
    agent_web._RESULT_STORE.clear()
    restarted = TrafficAgent(current.ds, llm=current.llm)
    generate.side_effect = explain
    try:
        out = agent_web._ask_graph(restarted, follow, "A", "zh", "manual")
        assert out["answer"] == f"{day} 有效观测 {valid} 条，覆盖率 {coverage:.2%}。"
        assert not out["trace"]["tool_calls"] and not out["trace"]["query_executed"]
        assert not out.get("result_id") and not out["actions"]
        assert generate.call_count == 4
        saved = agent_web._web_graph(restarted).get_state({"configurable": {"thread_id": "A"}})
        assert [m.content for m in saved.values["messages"][-2:]] == [follow, out["answer"]]
    finally:
        agent_web._web_graph(restarted).checkpointer.conn.close()


def test_native_complete_windows_and_multiple_evidence(native_graph):
    import agent_web
    from engine.road_state import ROAD_TOOLS

    current, generate = native_graph
    for tool in ROAD_TOOLS:
        required = tool.tool_call_schema.model_json_schema()["required"]
        assert set(required) >= {"weekdays", "hours", "include_dates", "exclude_dates"}

    evening = dict(hours=[17, 19], weekdays=[0, 1, 2, 3, 4],
                   include_dates=[], exclude_dates=["2012-06-22"])
    full = dict(hours=[0, 24], weekdays=[], include_dates=[], exclude_dates=["2012-06-27"])
    generate.side_effect = [
        _native_reply("", dict(name="weekly_road_diagnosis", id="w", args=evening)),
        _native_reply("Evening"),
        _native_reply(json.dumps(dict(score=True, reasoning="", source="w", query=evening))),
        _native_reply("", dict(name="weekly_road_diagnosis", id="w2", args=full),
                      dict(name="road_evidence", id="audit", args=dict(full, road="Glendale Freeway", breakdown=["daily"]))),
        _native_reply("Full day"),
        _native_reply(json.dumps(dict(score=True, reasoning="", source="w2", query=full))),
    ]
    post = agent_web._ask_graph
    one = post(current, "Compare weekday evenings except June 22", "audit", "en", "manual")
    assert one["result"]["items"][0]["drop"] == pytest.approx(1.10019, abs=.00001)
    assert one["result"]["items"][0]["eligible_declining_hours"] == 2
    assert one["result"]["items"][0]["eligible_hours"] == 2
    two = post(current, "Start over and omit June 27 only", "audit", "en", "manual")
    evidence = {x["tool_call_id"]: x["artifact"] for x in two["trace"]["evidence"]}
    assert set(evidence) == {"w2", "audit"}
    for card in evidence.values():
        assert card["trace"]["effective_params"]["weekdays"] == []
        assert card["trace"]["effective_params"]["hours"] == [0, 24]
    assert evidence["audit"]["result"]["drop"] == pytest.approx(-.068754, abs=.000001)
    assert two["answer"] == "Full day"


def test_native_rejected_action_does_not_replace_answer(native_graph, monkeypatch):
    import agent_web

    current, generate = native_graph
    monkeypatch.setattr(agent_web._action_plan, "authorized", Mock(return_value=False))
    generate.side_effect = [
        _native_reply("", dict(name="open_page", id="no", args={"page": "map"})),
        _native_reply("No page was opened."),
    ]
    out = agent_web._ask_graph(current, "Don't open a map", "no", "en", "manual")
    assert not out["actions"] and not out["trace"]["action_authorized"]
    assert out["trace"]["tool_calls"] == [{"name": "open_page", "status": "error"}]
    assert out["answer"] == "No page was opened."


@pytest.mark.parametrize("count", [1, 2])
def test_native_requested_measures_only(count):
    from types import SimpleNamespace
    from engine.road_state import road_measures

    selections = {"Foothill Freeway": ["M04", "M02"][:count], "Glendale Freeway": ["shift", "M03"][:count]}
    facts, card = road_measures.func(
        SimpleNamespace(context={"lang": "zh"}), selections, (0, 24), (), (), ()
    )
    assert [(x["road"], x["id"]) for x in facts["matches"]] == [
        (road, key) for road, keys in selections.items() for key in keys
    ]
    assert len(card["trace"]["graph_paths"]) == 2 * count
    assert all(x["card"] in facts["sources"] and x["missing_data"] and not x["actionable"]
               for x in facts["matches"])


def test_native_hourly_units_and_stored_card_endpoints(native_graph, monkeypatch):
    import agent_web
    from io import BytesIO

    current, generate = native_graph
    monkeypatch.setattr(Handler, "agent", current)
    args = dict(date="2012-05-11", hours=[3, 4])
    generate.side_effect = [
        _native_reply("", dict(name="observed_speed", id="h", args=args)),
        _native_reply("58.74 mph"),
    ]
    out = agent_web._ask_graph(current, "Network mean at 03:00 on May 11", "units", "en", "manual")
    facts = json.loads(out["trace"]["evidence"][0]["content"])
    row, = facts["hourly"]
    assert row["sensors_in_scope_including_missing"] == 207
    assert row["sensors_with_valid_readings"] == 205 and facts["available"] is True
    assert out["trace"]["view"] == "none"
    assert row["n_valid"] == 2454 and row["mean_mph"] == pytest.approx(58.74, abs=.005)
    assert "sensors" not in row and "answer" not in facts
    assert out["filters"]["hours"] == [3, 4]
    handler = Handler.__new__(Handler)
    handler._send = Mock()

    def post(endpoint, **session):
        body = json.dumps(dict(result_id=out["result_id"], **session)).encode()
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = BytesIO(body)
        handler._send.reset_mock()
        endpoint()
        handler._send.assert_called_once()
        return handler._send.call_args.args

    with monkeypatch.context() as mp:
        chat = Mock(return_value="The mean speed was 58.74 mph.")
        mp.setattr(current, "llm", Mock(chat=chat))
        mp.setattr(current, "synthesize", Mock(side_effect=AssertionError("legacy composer")))
        generate.reset_mock()
        for endpoint in (handler._handle_map_result, handler._handle_explain):
            for session in ({}, {"session_id": "other"}):
                status, denied = post(endpoint, **session)
                assert status == 410, (endpoint.__name__, session, status)
                assert "result" not in denied and "filters" not in denied
                chat.assert_not_called()
                generate.assert_not_called()
            status, card = post(endpoint, session_id="units")
            assert status == 200 and card["filters"] == out["filters"]
        assert card["answer"] == chat.return_value and card["result"] == out["result"]
        chat.assert_called_once()


def test_native_projection_keeps_source_rows_and_precision():
    from engine.road_state import road_evidence

    expression = "{hours: hourly[?eligible && drop >= `0.3` && drop <= `0.7`].hour, max_loss: max(hourly[?eligible].drop)}"
    facts, card = road_evidence.func(None, "Foothill Freeway", ["hourly"], (10, 16), (), (), (), expression)
    assert [r["hour"] for r in facts["hourly"]] == list(range(10, 16))
    assert facts["projection_result"]["hours"] == [11, 13, 14, 15]
    assert facts["projection_result"]["max_loss"] == pytest.approx(.856853, abs=.000001)
    assert card["trace"]["effective_params"]["projection"] == expression
    summary, _ = road_evidence.func(None, "Foothill Freeway", [], (10, 16), (), (), (), expression)
    assert summary["projection_result"] == facts["projection_result"]
    assert "hourly" not in summary


def test_native_daily_sensor_coverage_is_not_sample_coverage():
    from engine.speed_metrics import day_rank
    facts, card = day_rank.func(date="2012-06-01")
    row, = facts["ranked_days"]
    assert json.loads(json.dumps(row)) == card["result"]["ranked_days"][0]
    assert row["sensors_with_valid_readings"] == row["sensors_with_missing_readings"] == row["sensors_in_scope"] == 207
    assert row["n_valid"] == 33773 and row["n_expected"] == 59616


def test_native_reference_separates_file_and_policy(native_graph):
    current, generate = native_graph
    generate.side_effect = [
        _native_reply("", dict(name="reference", id="quality", args={"query":"missing observations"})),
        _native_reply("Done"),
    ]
    out = agent_web._ask_graph(current, "Read the missing data policy", "file-audit", "en", "manual")
    facts = json.loads(out["trace"]["evidence"][0]["content"])
    assert facts["raw_file_counts"] == {"zero": 575302, "negative": 0, "nonfinite": 0}
    assert facts["missing_policy"] == current.ds.meta["missing"]["note"]


def test_speed_value_view_keeps_full_evidence_in_artifact(native_graph):
    current, generate = native_graph
    generate.side_effect = [
        _native_reply("", dict(name="observed_speed", id="v",
                               args=dict(date="2012-05-11", hours=[3, 4], view="value"))),
        _native_reply("58.74 mph"),
    ]
    out = agent_web._ask_graph(current, "Just the mean", "mean-only", "en", "manual")
    msg, = out["trace"]["evidence"]
    assert json.loads(msg["content"]) == dict(mean_mph=pytest.approx(58.7405548), available=True)
    assert msg["artifact"]["result"]["n_valid"] == 2454
    assert out["result"]["hours_filter"] == (3, 4) or out["result"]["hours_filter"] == [3, 4]
    assert out["trace"]["view"] == "value" and not out["actions"]


@pytest.fixture
def road_delivery(native_graph, monkeypatch):
    from engine import road_state

    current, generate = native_graph
    sid = uuid4().hex
    full = dict(hours=[0, 24], weekdays=[], include_dates=[], exclude_dates=[])
    evening = dict(full, hours=[17, 19], weekdays=[0, 1, 2, 3, 4], exclude_dates=["2012-06-22"])
    rankings = []
    for key, scope, question, leader in [
        ("week", full, "全天降幅第一是哪条路？", "Foothill Freeway"),
        ("evening", evening, "只看工作日17到19时，去掉6月22日，谁第一？", "Glendale Freeway"),
    ]:
        generate.side_effect = [
            _native_reply("", dict(name="weekly_road_diagnosis", id=key, args=scope)),
            _native_reply(leader),
            _native_reply(json.dumps(dict(score=True, reasoning="", source=key, query=scope))),
        ]
        rank = agent_web._ask_graph(current, question, sid, "zh", "manual")
        assert rank["result"]["items"][0]["name"] == leader and not rank["actions"]
        observation, = rank["trace"]["evidence"]
        assert (observation["tool_call_id"], observation["name"], observation["status"]) == (
            key, "weekly_road_diagnosis", "success"
        )
        assert {k: rank["filters"][k] for k in scope} == scope
        assert rank["trace"]["delivery"]["evidence_ids"] == [key]
        rankings.append(rank)
    assert rankings[0]["result_id"] != rankings[1]["result_id"]
    assert rankings[0]["trace"]["delivery"]["references"] == []
    assert rankings[1]["trace"]["delivery"]["references"] == ["week"]

    # Observe the real calculation, including any accidental replay during editing.
    calculate = Mock(wraps=road_state.weekly_diagnosis)
    monkeypatch.setattr(road_state, "weekly_diagnosis", calculate)
    generate.reset_mock()
    return sid, rankings, calculate


def _delivery_attempt(generate, edit, verdict):
    args = dict(road="Foothill Freeway", breakdown=["hourly"], hours=[10, 16],
                weekdays=[], include_dates=[], exclude_dates=[],
                projection="{hours: hourly[?eligible && drop >= `0.3` && drop <= `0.7`].hour}")
    draft = "共5个小时，10、11、13、14、15时。"
    generate.side_effect = [
        _native_reply("", dict(name="road_evidence", id="interval", args=args)),
        _native_reply(draft),
        _native_reply(json.dumps(dict(score=False, reasoning="10时未舍入降幅超过0.7。", source="interval",query=args))),
        _native_reply(edit),
        _native_reply(json.dumps(dict(json.loads(verdict),source="interval",query=args))),
    ]
    return "最初全天第一条路10至15时含两端，降幅在闭区间[0.3,0.7] mph的有几个？列出小时。", draft


def test_native_delivery_repairs_once_with_original_scopes_and_precision(native_graph, road_delivery):
    current, generate = native_graph
    sid, rankings, calculate = road_delivery
    corrected = "共4个小时，11、13、14、15时。"
    question, draft = _delivery_attempt(generate, corrected, '{"score":true,"reasoning":""}')
    out = agent_web._ask_graph(current, question, sid, "zh", "manual", rankings[-1]["result_id"])
    trace = out["trace"]
    assert out["answer"] == corrected and not out["actions"]
    assert trace["effect_count"] == 0 and not trace["action_authorized"]
    assert trace["tool_calls"] == [dict(name="road_evidence", status="success")]
    audit = trace["delivery"]
    assert audit["repaired"] and audit["evidence_ids"] == ["interval"]
    assert audit["references"] == ["week", "evening"]
    assert audit["checks"] == [dict(mixed=False, grounded=False), dict(mixed=False, grounded=True)]

    planner, draft_call, rejection, repair, approval = generate.call_args_list
    tool = draft_call.args[0][-1]
    evidence, = trace["evidence"]
    assert tool.tool_call_id == evidence["tool_call_id"] == "interval"
    assert tool.content == evidence["content"]
    facts = json.loads(tool.content)
    assert facts == evidence["artifact"]["result"] == out["result"]
    assert facts["hours"] == [10, 16] and facts["name"] == "Foothill Freeway"
    assert facts["weekdays"] == facts["include_dates"] == facts["exclude_dates"] == []
    assert [row["hour"] for row in facts["hourly"]] == list(range(10, 16))
    assert facts["projection_result"]["hours"] == [11, 13, 14, 15]
    ten = facts["hourly"][0]
    assert ten["hour"] == 10 and ten["drop"] == pytest.approx(.702603339947089, abs=1e-12)
    sources = dict(
        current={"interval": tool.content},
        previous_rankings={
            "week": rankings[0]["trace"]["evidence"][0]["content"],
            "evening": rankings[1]["trace"]["evidence"][0]["content"],
        },
        tool_errors=[], previous_requests=["全天降幅第一是哪条路？", "只看工作日17到19时，去掉6月22日，谁第一？"],
        question=question,
    )
    week = json.loads(sources["previous_rankings"]["week"])
    evening = json.loads(sources["previous_rankings"]["evening"])
    assert (week["start_hour"], week["end_hour"]) == (0, 24)
    assert week["current_dates"] == [f"2012-06-{day}" for day in range(21, 28)]
    assert week["items"][0]["name"] == facts["name"]
    assert week["items"][0]["drop"] == pytest.approx(.1943291368)
    assert (evening["start_hour"], evening["end_hour"]) == (17, 19)
    assert evening["current_dates"] == ["2012-06-21", "2012-06-25", "2012-06-26", "2012-06-27"]
    assert evening["items"][0]["name"] == "Glendale Freeway"
    assert evening["items"][0]["drop"] == pytest.approx(1.10019343)
    from engine.road_state import _LOSS_HOURS
    sources["answer_locale"] = "zh"
    sources["scopes"] = {item["tool_call_id"]: dict(tool=item["name"], params=item["artifact"]["trace"]["effective_params"])
                         for turn in [*rankings, out] for item in turn["trace"]["evidence"]}
    for key, original_question in zip(("week", "evening"), sources["previous_requests"], strict=True):
        sources["scopes"][key]["question"] = original_question
    sources["dataset_sensors"] = dict(archive_total=207, index_population=207)
    sources["tool_contracts"] = {t["function"]["name"]: t["function"] for t in planner.kwargs["tools"]}
    sources["ranked_losses"] = {"interval": _LOSS_HOURS.search(facts["hourly"])}
    assert [r["hour"] for r in sources["ranked_losses"]["interval"]][:2] == [12, 10]
    rows = [[h["hour"], h["drop"], h["days_down"], h["days_total"]] for h in facts["hourly"] if h["eligible"]]
    counts = [[h["hour"], h["pairs"], h["expected_pairs"], h["eligible"]] for h in facts["hourly"]]
    projected = dict(sources, current={"interval": dict(facts, hourly=rows, pair_counts=counts)})
    for judge, answer in [(rejection, draft), (approval, corrected)]:
        caller = judge.args[0][0].content
        assert '"enum": ["interval", "week", "evening", null]' in caller
        assert json.loads(caller.split("Available IDs and original arguments: ")[1]).keys() == {"interval", "week", "evening"}
        prompt = judge.args[0][-1].content
        assert json.loads(prompt.split("<context>")[1].split("</context>")[0]) == projected
        assert prompt.split("<outputs>")[1].split("</outputs>")[0].strip() == answer
        assert not judge.kwargs.get("tools")
    assert not repair.kwargs.get("tools")
    request = json.loads(repair.args[0][-1].content)
    assert request["question"] == question and request["draft"] == draft
    assert request["discrepancy"] == "10时未舍入降幅超过0.7。"
    assert request["evidence"] == sources

    card = agent_web._get_result(out["result_id"])
    assert card["answer"] == corrected and card["result"] == facts
    assert card["trace"]["evidence"] == [evidence] and card["trace"]["delivery"] == audit
    graph = agent_web._web_graph(current)
    committed = graph.get_state({"configurable": {"thread_id": sid}})
    assert committed.next == ()
    assert committed.values["messages"][-1].content == corrected
    generate.side_effect = [_native_reply("已核对。"), _native_reply(json.dumps(dict(score=True, reasoning="",source=None,query=None)))]
    follow = agent_web._ask_graph(current, "请确认已核对。", sid, "zh", "manual", out["result_id"])
    history = generate.call_args_list[-2].args[0]
    assert history[1:-1] == committed.values["messages"]
    saved_tool, saved_answer = history[-3:-1]
    assert saved_tool.tool_call_id == "interval" and saved_tool.content == tool.content
    assert saved_answer.content == corrected and saved_answer.response_metadata["delivery"] == audit
    assert draft not in [m.content for m in history]
    assert not follow["actions"] and not follow["trace"]["tool_calls"] and not follow.get("result_id")
    calculate.assert_called_once_with(start_hour=10, end_hour=16)


def test_native_delivery_second_rejection_keeps_unverified_answers_out_of_state(native_graph, road_delivery):
    from copy import deepcopy

    current, generate = native_graph
    sid, rankings, calculate = road_delivery
    before = deepcopy(agent_web._RESULT_STORE)
    graph = agent_web._web_graph(current)
    config = {"configurable": {"thread_id": sid}}
    prior = graph.get_state(config)
    assert prior.next == ()
    accepted = prior.values["messages"]
    assert [m.tool_call_id for m in accepted if m.type == "tool"] == ["week", "evening"]
    assert accepted[-1].content == rankings[-1]["answer"]
    invalid = "共3个小时，11、14、15时。"
    question, draft = _delivery_attempt(generate, invalid, '{"score":false,"reasoning":"漏了13时。"}')
    active = rankings[-1]["result_id"]
    with pytest.raises(ValueError, match="unverified_delivery"):
        agent_web._ask_graph(current, question, sid, "zh", "manual", active)
    assert generate.call_count == 5 and not generate.call_args_list[3].kwargs.get("tools")
    assert invalid in generate.call_args.args[0][-1].content
    assert agent_web._RESULT_STORE == before
    # Reject the whole turn, including its question, tool request and observation.
    restored = graph.get_state(config)
    assert restored.next == () and not restored.tasks
    assert restored.values["messages"] == accepted
    assert not {question, draft, invalid}.intersection(m.content for m in restored.values["messages"])

    generate.side_effect = [_native_reply("好的。"), _native_reply(json.dumps(dict(score=True, reasoning="",source=None,query=None)))]
    follow = agent_web._ask_graph(current, "先到这里。", sid, "zh", "manual", active)
    history = generate.call_args_list[-2].args[0]
    assert generate.call_count == 7
    assert history[1:-1] == accepted
    assert (history[-1].type, history[-1].content) == ("human", "先到这里。")
    assert not {draft, invalid}.intersection(m.content for m in history)
    assert not follow["actions"] and not follow.get("result_id") and not follow["trace"]["tool_calls"]
    assert not follow["trace"]["evidence"] and not follow["trace"]["query_executed"]
    assert follow["answer"] == "好的。"
    resumed = graph.get_state(config)
    assert resumed.next == () and not resumed.tasks
    assert resumed.values["messages"][:-2] == accepted
    assert [(m.type, m.content) for m in resumed.values["messages"][-2:]] == [
        ("human", "先到这里。"), ("ai", follow["answer"])
    ]
    assert agent_web._RESULT_STORE == before
    calculate.assert_called_once_with(start_hour=10, end_hour=16)


def test_native_recheck_missing_scope_and_keep_historical_source(native_graph, road_delivery):
    # Real a41f6c55a882 turn 9. The draft has no tool call, despite a changed end hour.
    current, generate = native_graph
    sid, rankings, calculate = road_delivery
    prior = {"hours":[17,20], "weekdays":[0,1,2,3,4], "include_dates":[], "exclude_dates":["2012-06-22"]}
    corrected = dict(prior, hours=[17,19])
    # Recreate the previous three-hour card in a separate thread, with no matching two-hour card.
    sid += "-changed"
    generate.side_effect = [
        _native_reply("", dict(name="weekly_road_diagnosis", id="three", args=prior)),
        _native_reply("Glendale Freeway，0.94 mph"),
        _native_reply(json.dumps(dict(score=True, reasoning="", source="three", query=prior))),
    ]
    old = agent_web._ask_graph(current, "从17时到20时，只看工作日，去掉6月22日。", sid, "zh", "manual")
    assert old["result"]["items"][0]["drop"] == pytest.approx(.935606, abs=.000001)
    generate.reset_mock()
    calculate.reset_mock()
    def output(messages, **kwargs):
        # Keep the graph's actual new tool_call_id, like the provider.
        if kwargs.get("tools"):
            if "missing_scope" in messages[0].text:
                return _native_reply("", dict(name="weekly_road_diagnosis",id="retry",args=corrected))
            return _native_reply("Glendale Freeway，0.92 mph")
        prompt = messages[-1].content
        if "<context>" in prompt:
            context = json.loads(prompt.split("<context>")[1].split("</context>")[0])
            source = next(iter(context["current"]), "three")
            return _native_reply(json.dumps(dict(score=True, reasoning="", source=source, query=corrected)))
        return _native_reply("Glendale Freeway，1.10 mph")
    generate.side_effect = output
    out = agent_web._ask_graph(current, "你前面把19时也算进去了，我指的是17:00开始到19:00就结束，只有两个小时。工作日排除6月22日的条件保留，榜首降了多少？请只给路名和降幅。", sid, "zh", "manual")
    calculate.assert_called_once_with(start_hour=17, end_hour=19, weekdays=(0,1,2,3,4), exclude_dates=("2012-06-22",))
    assert out["filters"]["hours"] == [17,19] and out["result"]["items"][0]["drop"] == pytest.approx(1.100193, abs=.000001)
    assert out["answer"] == "Glendale Freeway，1.10 mph" and not out["actions"]
    assert out["result_id"] != old["result_id"]
    assert agent_web._get_result(old["result_id"])["filters"]["hours"] == [17,20]
    assert all("0.92" not in m.text for m in agent_web._web_graph(current).get_state(
        {"configurable":{"thread_id":sid}}).values["messages"])


def test_native_signed_drop_witness_must_be_a_loss(native_graph):
    current, generate = native_graph
    args = dict(road="Glendale Freeway", breakdown=["hourly"], hours=[0,24], weekdays=[],
                include_dates=[], exclude_dates=[])
    def verdict(hour):
        return _native_reply(json.dumps(dict(score=True, reasoning="", source="raw", query=args,
            bounds=[["raw", hour, {"comparator":"gt","mph":0.2}]])))
    generate.side_effect = [
        _native_reply("",dict(name="road_evidence", id="raw", args=args)),
        _native_reply("反例取20时，降幅−0.4806 mph。"), verdict(20),
        _native_reply("反例是10时，降幅0.2014 mph。"), verdict(10),
    ]
    out = agent_web._ask_graph(current, "Glendale 不计8、9、18、19时，除去未达标小时，找个降幅超过0.2 mph的反例。", "signed", "zh", "manual")
    assert out["answer"] == "反例是10时，降幅0.2014 mph。"
    assert out["trace"]["delivery"]["repaired"]
    assert len(out["trace"]["tool_calls"]) == 1
    assert generate.call_count == 5


@pytest.mark.parametrize("failure", ["second_query", "unexpected_action", "failed_lookup"])
def test_native_supplemental_read_is_bounded_and_atomic(native_graph, road_delivery, failure):
    from copy import deepcopy
    current, generate = native_graph
    sid, rankings, calculate = road_delivery
    graph = agent_web._web_graph(current)
    config = {"configurable":{"thread_id":sid}}
    before = deepcopy(graph.get_state(config).values["messages"])
    original = deepcopy(agent_web._RESULT_STORE)
    scope = dict(hours=[7,9], weekdays=[0,1,2,3,4], include_dates=[], exclude_dates=["2012-06-22"])
    if failure == "failed_lookup":
        scope.update(road="Nonexistent road", breakdown=["hourly"])
    responses = [
        _native_reply("0.1 mph"),
        _native_reply(json.dumps(dict(score=True, source="evening", query=scope, reasoning=""))),
        _native_reply("", dict(name="road_evidence" if "road" in scope else "weekly_road_diagnosis",
                               id="retry", args=scope)),
    ]
    if failure == "unexpected_action":
        responses.append(_native_reply("",dict(name="export_chat",args={},id="bad")))
    elif failure == "second_query":
        responses.extend([_native_reply("0.2 mph"),
                          _native_reply(json.dumps(dict(score=False, source=None, query=scope, reasoning="")))])
    generate.side_effect = responses
    with pytest.raises(ValueError):
        agent_web._ask_graph(current,"时段改为7点到9点，其余条件不变。", sid,"zh","manual")
    assert calculate.call_count == 1 and generate.call_count == len(responses)
    assert not generate.call_args_list[1].kwargs.get("tools")
    reads = {t["function"]["name"] for t in generate.call_args_list[2].kwargs["tools"]}
    assert reads and not reads.intersection(agent_web._UI_TOOLS)
    assert not any(call.kwargs.get("tools") for call in generate.call_args_list[3:])
    state = graph.get_state(config)
    assert state.values["messages"] == before and not state.next and not state.tasks
    assert agent_web._RESULT_STORE == original


def test_native_signed_drop_rejects_witness_from_another_road(native_graph):
    current, generate = native_graph
    glendale = dict(road="Glendale Freeway", breakdown=["hourly"], hours=[0, 24],
                    weekdays=[], include_dates=[], exclude_dates=[])
    foothill = dict(glendale, road="Foothill Freeway")

    def verdict(witness, hour):
        # Both verdicts approve the draft. Only the second cites the requested road.
        return _native_reply(json.dumps(dict(
            score=True, reasoning="", source="gl", query=glendale,
            bounds=[[witness, hour, dict(comparator="gt", mph=0.2)]],
        )))

    corrected = "Glendale Freeway 10时降幅为0.2014 mph。"
    generate.side_effect = [
        _native_reply("", dict(name="road_evidence", id="ft", args=foothill),
                      dict(name="road_evidence", id="gl", args=glendale)),
        _native_reply("Glendale Freeway 20时降幅为0.8172 mph。"), verdict("ft", 20),
        _native_reply(corrected), verdict("gl", 10),
    ]
    out = agent_web._ask_graph(current, "Glendale Freeway 除8、9、18、19时外，找一个降幅超过0.2 mph的达标小时。",
                               uuid4().hex, "zh", "manual")
    trace = out["trace"]
    assert trace["tool_calls"] == [dict(name="road_evidence", status="success")] * 2
    rows = {e["tool_call_id"]: {h["hour"]: h["drop"] for h in json.loads(e["content"])["hourly"]
                                if h["eligible"]} for e in trace["evidence"]}
    assert rows["ft"][20] == pytest.approx(.8172152542)
    assert rows["gl"][20] == pytest.approx(-.4805927853)
    assert rows["gl"][10] == pytest.approx(.2013512701)
    assert out["answer"] == corrected and not out["actions"]
    assert trace["delivery"]["repaired"] and generate.call_count == 5
    assert [check["grounded"] for check in trace["delivery"]["checks"]] == [False, True]
    assert not generate.call_args_list[3].kwargs.get("tools")


def test_native_supplemental_ranking_caches_only_corrected_card(native_graph):
    current, generate = native_graph
    sid = uuid4().hex
    wrong = dict(hours=[17, 20], weekdays=[0, 1, 2, 3, 4], include_dates=[], exclude_dates=["2012-06-22"])
    requested = dict(wrong, hours=[17, 19])
    corrected = "Glendale Freeway，1.10 mph"

    def verdict(source):
        return _native_reply(json.dumps(dict(score=True, reasoning="", source=source, query=requested)))

    def approve_supplement(messages):
        context = json.loads(messages[-1].content.split("<context>")[1].split("</context>")[0])
        source, = context["current"]
        assert source != "three"
        return verdict(source)

    steps = iter([
        lambda _: _native_reply("", dict(name="weekly_road_diagnosis", id="three", args=wrong)),
        lambda _: _native_reply("Glendale Freeway，0.94 mph"),
        lambda _: verdict("three"),
        lambda _: _native_reply("",dict(name="weekly_road_diagnosis",id="again",args=requested)),
        lambda _: _native_reply(corrected),
        approve_supplement,
    ])
    generate.side_effect = lambda messages, **kwargs: next(steps)(messages)
    out = agent_web._ask_graph(current, "工作日排除6月22日，只看17点到19点两个小时，榜首降幅多少？",
                               sid, "zh", "manual")
    trace = out["trace"]
    assert generate.call_count == 6 and not generate.call_args_list[4].kwargs.get("tools")
    assert not generate.call_args_list[2].kwargs.get("tools")
    assert generate.call_args_list[3].kwargs.get("tools")
    assert trace["tool_calls"] == [dict(name="weekly_road_diagnosis", status="success")] * 2
    first, second = trace["evidence"]
    assert first["tool_call_id"] == "three"
    assert second["tool_call_id"] == trace["delivery"]["supplemental"]["id"]
    assert trace["delivery"]["evidence_ids"] == [second["tool_call_id"]]
    assert first["artifact"]["trace"]["effective_params"]["hours"] == [17, 20]
    assert first["artifact"]["result"]["items"][0]["drop"] == pytest.approx(.9356057914)
    assert second["artifact"]["result"]["items"][0]["drop"] == pytest.approx(1.10019343)
    assert out["answer"] == corrected and not out["actions"]
    assert set(agent_web._RESULT_STORE) == {out["result_id"]}
    card = agent_web._get_result(out["result_id"])
    assert card["session_id"] == sid and card["answer"] == corrected
    assert card["filters"] == out["filters"] == second["artifact"]["trace"]["effective_params"]
    assert {k: card["filters"][k] for k in requested} == requested
    assert card["result"] == out["result"] == second["artifact"]["result"]
    assert card["trace"]["evidence"] == [first, second]

    # The audit retains both calls, the next model sees the verified pair only.
    generate.side_effect = [_native_reply(corrected), verdict(second["tool_call_id"])]
    follow = agent_web._ask_graph(current, "重复一下。", sid, "zh", "manual", out["result_id"])
    history = generate.call_args_list[-2].args[0]
    assert [m.tool_call_id for m in history if m.type == "tool"] == [second["tool_call_id"]]
    assert [c["id"] for m in history if m.type == "ai" for c in m.tool_calls] == [second["tool_call_id"]]
    assert follow["trace"]["delivery"]["citation"]["query"] == card["filters"]

    # A provider may reuse an ID from an unapproved scope in another turn.
    generate.side_effect = [
        _native_reply("", dict(name="weekly_road_diagnosis", id="three", args=requested)),
        _native_reply(corrected), verdict("three"),
    ]
    reread = agent_web._ask_graph(current, "请照刚才的范围再查一次。", sid, "zh", "manual")
    generate.side_effect = [_native_reply(corrected), verdict("three")]
    agent_web._ask_graph(current, "请复述新查的结果。", sid, "zh", "manual", reread["result_id"])
    history = generate.call_args_list[-2].args[0]
    assert [m.tool_call_id for m in history if m.type == "tool"] == [second["tool_call_id"], "three"]
    assert [c["id"] for m in history if m.type == "ai" for c in m.tool_calls] == [second["tool_call_id"], "three"]
    assert all(m.artifact["trace"]["effective_params"]["hours"] == [17, 19]
               for m in history if m.type == "tool")


@pytest.mark.parametrize("source", [None, ""])
def test_native_uncited_number_cannot_bypass_scope_review(native_graph, road_delivery, source):
    current, generate = native_graph
    sid, rankings, calculate = road_delivery
    approval = _native_reply(json.dumps(dict(score=True, source=source, query=None, reasoning="")))
    generate.side_effect = [_native_reply("0.92 mph"), approval, _native_reply("0.92 mph"), approval]
    with pytest.raises(ValueError, match="unverified_delivery"):
        agent_web._ask_graph(current, "时段再延后一小时，降幅多少？", sid, "zh", "manual")
    assert generate.call_count == 4
    calculate.assert_not_called()
    assert agent_web._get_result(rankings[-1]["result_id"])["answer"] == rankings[-1]["answer"]


@pytest.mark.parametrize("end_hour", [pytest.param(20, id="changed-window"),
                                    pytest.param(19, id="exact-reuse")])
@pytest.mark.parametrize("include_query", [True, False])
def test_historical_road_scope_checks_current_question(native_graph, road_delivery, monkeypatch, end_hour, include_query):
    from copy import deepcopy

    current, generate = native_graph
    sid, rankings, calculate = road_delivery
    # Exercise both OpenEvals schemas. The fixture normally auto-approves ScopeVerdict.
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    graph = agent_web._web_graph(current)
    config = {"configurable": {"thread_id": sid}}
    before = deepcopy(graph.get_state(config).values)
    stored = deepcopy(agent_web._RESULT_STORE)
    card = rankings[-1]
    source, = card["trace"]["evidence"]
    params = source["artifact"]["trace"]["effective_params"]
    assert source["tool_call_id"] == "evening" and params["hours"] == [17, 19]
    assert card["result"]["items"][0]["drop"] == pytest.approx(1.10019343)
    question = f"仍只看工作日并排除6月22日，17点到{end_hour}点，榜首道路和降幅是多少？"
    answer = "Glendale Freeway，1.10 mph。"
    # The same genuine ID and matching original arguments pass the road check in both cases.
    road = _native_reply(json.dumps(dict(score=True, source="evening", query=params if include_query else None)))
    mismatch = "The cited ranking ends at 19:00, not the requested 20:00."
    if end_hour == 20:
        reject = _native_reply(json.dumps(dict(supported=False, unstated_assumptions=[mismatch])))
        generate.side_effect = [_native_reply(answer), road, reject] * 2
        with pytest.raises(ValueError, match="unverified_delivery"):
            agent_web._ask_graph(current, question, sid, "zh", "manual", card["result_id"])
        assert generate.call_count == 6
        edit = json.loads(generate.call_args_list[3].args[0][-1].content)
        assert edit["question"] == question and edit["draft"] == answer
        assert mismatch in edit["discrepancy"]
        restored = graph.get_state(config)
        assert restored.values == before and not restored.tasks and not restored.next
    else:
        approve = _native_reply('{"supported":true,"unstated_assumptions":[]}')
        generate.side_effect = [_native_reply(answer), road, approve]
        out = agent_web._ask_graph(current, question, sid, "zh", "manual", card["result_id"])
        assert generate.call_count == 3
        assert out["answer"] == answer and not out["actions"]
        assert out["result_id"] == card["result_id"] and out["result"] == card["result"]
        assert out["filters"] == params and out["trace"]["view"] == "none"
        trace = out["trace"]
        assert not trace["query_executed"] and not trace["tool_calls"] and not trace["evidence"]
        audit = trace["delivery"]
        assert audit["citation"]["source"] == "evening" and audit["citation"]["query"] == params
        assert not audit["repaired"] and not audit["evidence_ids"] and not audit["published_messages"]
        assert graph.get_state(config).values["active_result_id"] == card["result_id"]

    calculate.assert_not_called()
    assert agent_web._RESULT_STORE == stored
    assert all(not call.kwargs.get("tools") for call in generate.call_args_list[1:])
    for review in generate.call_args_list[2::3]:
        prompt = review.args[0][-1].content
        assert prompt.split("<input>")[1].split("</input>")[0].strip() == question
        assert prompt.split("<output>")[1].split("</output>")[0].strip() == answer
        refs = json.loads(prompt.split("<reference_outputs>")[1].split("</reference_outputs>")[0])
        assert refs["answer_locale"] == "zh" and refs["previous_requests"]
        assert agent_web._INLINE_PRESENTATION in review.args[0][0].content
        context = json.loads(prompt.split("<context>")[1].split("</context>")[0])
        assert context["requested_query"] == params
        assert not context["current"]
        assert context["scopes"]["evening"] == dict(tool=source["name"], params=params,
            question="只看工作日17到19时，去掉6月22日，谁第一？")
        assert context["previous_observations"]["evening"] == source["content"]


@pytest.mark.parametrize("missing", ["limit", "peak_count", "query_executed", "content", "result"])
def test_historical_scope_requires_complete_tool_receipt(road_delivery, missing):
    from copy import deepcopy
    from langchain_core.messages import ToolMessage
    from pydantic import ValidationError

    _, rankings, _ = road_delivery
    source, = deepcopy(rankings[-1]["trace"]["evidence"])
    trace = source["artifact"]["trace"]
    message = ToolMessage.model_validate(source)
    assert agent_web._HistoricalScope.validate_python(message, from_attributes=True).params.model_dump(
        mode="json") == trace["effective_params"]
    if missing in ("limit", "peak_count"):
        del trace["effective_params"][missing]
    elif missing == "query_executed":
        trace["query_executed"] = False
    elif missing == "result":
        source["artifact"]["result"] = {}
    else:
        source["content"] = ""
    with pytest.raises(ValidationError):
        agent_web._HistoricalScope.validate_python(ToolMessage.model_validate(source), from_attributes=True)


def test_evidence_receipt_ignores_provider_metadata_without_executing_it():
    from pydantic import ValidationError
    receipt = dict(type="json_object", query=dict(hours=[0,24],weekdays=[],exclude_dates=[],include_dates=[]),
                   source="call_00_AhQC77dsXIarOUtk42WO9976",bounds=[],reasoning="",score=True)
    checked = agent_web._RoadCheck.model_validate(dict(receipt, actions=[{"type":"open_map"}]))
    assert set(checked.model_dump()) == {"query","score","reasoning","source","bounds"}
    assert checked.query.hours == (0,24)
    for invalid in (dict(score="yes"),dict(query={"tool":"open_page"}),dict(bounds=[["id","20",{}]])):
        with pytest.raises(ValidationError):
            agent_web._RoadCheck.model_validate(dict(receipt, **invalid))


def test_weekly_receipt_null_bounds_keeps_the_complete_query():
    from pydantic import ValidationError

    params = dict(hours=[7, 9], weekdays=[], include_dates=[], exclude_dates=[], limit=207, peak_count=3)
    receipt = dict(score=True, source="week", query=params)
    validate = agent_web._RoadCheck.model_validate_json
    expected = validate(json.dumps(receipt))
    assert expected.bounds == [] and expected.query.model_dump(mode="json") == params
    for bounds in (None, []):
        assert validate(json.dumps(dict(receipt, bounds=bounds))) == expected
    for invalid in (False, 0, "", {}, [["week", 7]], [["week", 7, {"comparator": "gt", "mph": "1"}]]):
        with pytest.raises(ValidationError):
            validate(json.dumps(dict(receipt, bounds=invalid)))


@pytest.mark.parametrize("road", ["", "  ", "\t\n", "\u3000", None])
def test_review_blank_road_cannot_become_an_aggregate_or_a_weekly_query(road):
    from pydantic import ValidationError

    params = dict(hours=[7, 9], weekdays=[], include_dates=[], exclude_dates=[], road=road, breakdown=[])
    receipt = dict(score=True, source="week", query=params, bounds=None)
    with pytest.raises(ValidationError):
        agent_web._RoadCheck.model_validate(receipt)
    valid = agent_web._RoadCheck.model_validate(dict(receipt, query=dict(params, road=" Hollywood Freeway ")))
    assert valid.query.road == " Hollywood Freeway " and valid.query.breakdown == []


def test_native_supplement_preserves_same_window_hourly_evidence(native_graph):
    current, generate = native_graph
    scope = dict(hours=[0, 24], weekdays=[], include_dates=[], exclude_dates=[])
    detail = dict(scope, breakdown=["hourly"])
    def verdict(source):
        return _native_reply(json.dumps(dict(query=scope, source=source, score=True, reasoning="")))
    def audit(messages):
        ctx = json.loads(messages[-1].content.split("<context>")[1].split("</context>")[0])
        assert len(ctx["current"]) == 3
        assert set(ctx["ranked_losses"]) == {"a", "b"}
        assert ctx["ranked_losses"]["a"][0]["hour"] == 1
        assert ctx["ranked_losses"]["b"][0]["hour"] == 8
        new, = set(ctx["current"]) - {"a", "b"}
        assert json.loads(ctx["current"][new])["items"][0]["name"] == "Foothill Freeway"
        # Real multi-road response cited a detail row in the shared ranking window.
        return verdict("a")
    steps = iter([
        lambda _: _native_reply("",dict(name="road_evidence",id="a",args=dict(detail,road="Foothill Freeway")),
                                dict(name="road_evidence",id="b",args=dict(detail,road="Glendale Freeway"))),
        lambda _: _native_reply("还有哪些路？"),
        lambda _: verdict(None),
        lambda _: _native_reply("",dict(name="weekly_road_diagnosis",id="week",args=scope)),
        lambda _: _native_reply("Foothill 01 时，Glendale 08 时。"), audit,
    ])
    generate.side_effect = lambda messages, **kwargs: next(steps)(messages)
    out = agent_web._ask_graph(current, "周榜前两条路分别哪个小时降幅最大？", uuid4().hex, "zh", "manual")
    assert len(out["trace"]["delivery"]["evidence_ids"]) == 3
    citation = out["trace"]["delivery"]["citation"]
    assert citation["source"] == out["trace"]["delivery"]["ui_source"] == "a"
    assert citation["query"] == out["trace"]["evidence"][0]["artifact"]["trace"]["effective_params"]
    assert citation["query"]["road"] == out["result"]["name"] == "Foothill Freeway"
    assert out["answer"] == "Foothill 01 时，Glendale 08 时。" and not out["actions"]


def test_signed_threshold_uses_real_tool_schema_and_calendar(native_graph):
    from engine.turn_plan import Threshold
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Threshold(comparator="lt", mph=-0.2)
    assert agent_web._SignedDrop(comparator="lt", mph=-0.2).evaluate(-.48)
    current, generate = native_graph
    scope = dict(hours=[17,19],weekdays=[0,1,2,3,4],include_dates=[],exclude_dates=["2012-06-22"])
    generate.side_effect = [
        _native_reply("", dict(name="weekly_road_diagnosis", id="clock-source", args=scope)),
        _native_reply("Glendale Freeway，1.10 mph"),
        _native_reply(json.dumps(dict(score=True,source="clock-source",query=scope))),
    ]
    out = agent_web._ask_graph(current,"工作日不含6月22日，17点到19点榜首降幅？",uuid4().hex,"zh","manual")
    system = generate.call_args.args[0][0].content
    assert "Monday=0" in system and "clock-source" in system and "weekly_road_diagnosis" in system
    assert "road_evidence" in system and "hourly" in system and "comparator" in system
    assert out["trace"]["delivery"]["citation"]["query"]["weekdays"] == [0,1,2,3,4]
    assert out["result"]["items"][0]["drop"] == pytest.approx(1.100193, abs=.000001)


def test_review_binds_equivalent_date_pairs_and_weekday_sets_without_requery(native_graph):
    current, generate = native_graph
    actual = dict(hours=[17,19], weekdays=[4,3,2,1,0], include_dates=[], exclude_dates=["2012-06-15"])
    reviewed = dict(actual, weekdays=[0,1,2,3,4],exclude_dates=["2012-06-22"])
    generate.side_effect = [
        _native_reply("", dict(name="weekly_road_diagnosis", id="same", args=actual)),
        _native_reply("Glendale Freeway，1.10 mph"),
        _native_reply(json.dumps(dict(score=True, source="same", query=reviewed))),
    ]
    out = agent_web._ask_graph(current, "工作日17至19时剔除6月22日，第一名？", uuid4().hex,"zh","manual")
    assert generate.call_count == 3
    assert len(out["trace"]["tool_calls"]) == 1
    assert "supplemental" not in out["trace"]["delivery"]
    assert out["result"]["items"][0]["drop"] == pytest.approx(1.100193, abs=.000001)


def test_named_aggregate_can_cite_an_actual_ranking_row_without_repeating_query(native_graph):
    current, generate = native_graph
    scope = dict(hours=[17,19], weekdays=[0,1,2,3,4], include_dates=[], exclude_dates=["2012-06-22"])
    review = dict(scope, road="Glendale Freeway", breakdown=[])
    generate.side_effect = [
        _native_reply("", dict(name="weekly_road_diagnosis", id="ranking", args=scope)),
        _native_reply("Glendale Freeway，1.10 mph"),
        _native_reply(json.dumps(dict(score=True,source="ranking",query=review))),
    ]
    out = agent_web._ask_graph(current, "这个时段工作日不含6月22日，第一名和降幅？", uuid4().hex, "zh", "manual")
    assert generate.call_count == 3 and len(out["trace"]["tool_calls"]) == 1
    assert out["result"]["items"][0]["name"] == review["road"]
    assert out["answer"] == "Glendale Freeway，1.10 mph"
    assert "supplemental" not in out["trace"]["delivery"]


@pytest.mark.parametrize("tool,args,question,draft,reason,revision", [
    ("observed_speed", dict(date="2012-05-11", hours=[3, 4]),
     "Only give the average speed, one decimal.", "May 11, 03:00: 58.74055 mph",
     "Extra date and excess precision", "58.7 mph"),
    ("road_measures", dict(selections={"Fletcher Drive":["M03"]}, hours=[11, 14],
                            weekdays=[0,1,2,3,4], exclude_dates=["2012-06-25"], include_dates=[]),
     "How do the peak mean and the single bad day compare?",
     "The daily loss was 6.5327 mph.", "The mean was presented as a daily observation.",
     "The mean loss was 6.5327 mph. The only slower day lost 33.4311 mph.")
])
def test_observation_delivery_binds_evidence_before_commit(
        native_graph, monkeypatch, tool, args, question, draft, reason, revision):
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    current, generate = native_graph
    generate.side_effect = [
        _native_reply("", dict(name=tool, id="proof", args=args)), _native_reply(draft),
        _native_reply(json.dumps(dict(supported=False, unstated_assumptions=[reason]))),
        _native_reply(revision), _native_reply('{"supported":true,"unstated_assumptions":[]}')]
    out = agent_web._ask_graph(current, question, uuid4().hex, "en", "manual")
    assert out["answer"] == revision and not out["actions"]
    assert [x["grounded"] for x in out["trace"]["delivery"]["checks"]] == [False, True]
    assert len(out["trace"]["tool_calls"]) == 1
    evidence = json.loads(generate.call_args_list[3].args[0][-1].content)
    assert not generate.call_args_list[3].kwargs.get("tools")
    assert evidence["discrepancy"] == reason
    facts = json.loads(evidence["evidence"]["current"]["proof"])
    if tool == "road_measures":
        daily = facts["peak_by_date"]["Fletcher Drive"]
        assert len(daily) == 4
        assert {d["speed_direction"] for d in daily} == {"slower", "faster"}
        assert max(d["drop"] for d in daily) == pytest.approx(33.4311, abs=.0001)
        assert facts["matches"][0]["peak"]["drop"] == pytest.approx(6.5327, abs=.0001)


@pytest.mark.parametrize("tool,args,field,expected", [
    ("relative_week", dict(end_date="2012-05-13", limit=2), "summary", "134076"),
    ("historical_forecast", dict(horizon_min=60), "p85", "475566"),
])
def test_207_public_tool_graph(native_graph, monkeypatch, tool, args, field, expected):
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    current, generate = native_graph
    generate.side_effect = [
        _native_reply("", dict(name=tool, id="result207", args=args)),
        _native_reply(expected),
        _native_reply('{"supported":true,"unstated_assumptions":[]}')]
    payload = agent_web._ask_graph(current, "Return only the sample count", uuid4().hex, "en", "manual")
    assert payload["tool"] == tool and payload["answer"] == expected
    assert expected in json.dumps(payload["result"][field])
    assert payload["filters"]["metric_version"] == "TCA-207-P85-v1"
    assert payload["trace"]["delivery"]["ui_source"] == "result207"
    review_input = generate.call_args_list[-1].args[0][-1].content
    assert '"ui_delivery"' in review_input and '"source": "result207"' in review_input
    delivery = json.loads(review_input.split("<context>")[1].split("</context>")[0])["ui_delivery"]
    assert "below the current answer" in delivery["presentation"]
    assert agent_web._INLINE_PRESENTATION in generate.call_args_list[0].args[0][0].content
    assert agent_web._INLINE_PRESENTATION in generate.call_args_list[-1].args[0][0].content
    assert not payload["actions"] and payload["trace"]["delivery"]["checks"][0]["grounded"]


def test_window_pairs_include_hours_excluded_from_peak(native_graph):
    from types import SimpleNamespace
    from engine.road_state import weekly_road_diagnosis
    current, _ = native_graph
    facts, _ = weekly_road_diagnosis.func(
        SimpleNamespace(context={"agent":current}), hours=(11,14), weekdays=(),
        include_dates=(), exclude_dates=(), limit=3)
    assert facts["returned_road_count"] == len(facts["items"])
    for row in facts["items"]:
        assert sum(h["pairs"] for h in row["pairs_in_window_by_hour"]) == row["pairs"]
    stadium = next(r for r in facts["items"] if r["name"] == "Stadium Way")
    assert stadium["pairs_in_window_by_hour"][0] == dict(hour=11, eligible=False, pairs=15, expected_pairs=28)
    assert stadium["pairs"] == 55


@pytest.mark.parametrize("editor_mixes", [False, True])
def test_measures_translation_is_tool_free_and_rechecked(native_graph, monkeypatch, editor_mixes):
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    current, generate = native_graph
    args = dict(selections={"Fletcher Drive":["M03","M04"]}, hours=[11,14],
                weekdays=[0,1,2,3,4], exclude_dates=["2012-06-25"], include_dates=[])
    draft = "请先核实施工计划。"
    translated = "Trước tiên hãy kiểm tra kế hoạch thi công."
    ok = _native_reply('{"supported":true,"unstated_assumptions":[]}')
    generate.side_effect = [
        _native_reply("", dict(name="road_measures", id="options", args=args)),
        _native_reply(draft), ok,
        _native_reply("Kiểm tra 施工计划。" if editor_mixes else translated), ok]
    sid = uuid4().hex
    if editor_mixes:
        with pytest.raises(ValueError, match="unverified_delivery"):
            agent_web._ask_graph(current, "Nên kiểm tra gì trước?", sid, "vi", "manual")
        assert generate.call_count == 5
        assert all(not c.kwargs.get("tools") for c in generate.call_args_list[2:])
        state = agent_web._web_graph(current).get_state({"configurable": {"thread_id": sid}})
        assert not state.values.get("messages") and not state.values.get("active_result_id")
        assert not state.next and not agent_web._RESULT_STORE
        return
    out = agent_web._ask_graph(current, "Nên kiểm tra gì trước?", sid, "vi", "manual")
    trace = out["trace"]
    assert trace["delivery"]["repaired"] and out["answer"] == translated and not out["actions"]
    assert trace["delivery"]["checks"][-1] == dict(mixed=False, grounded=True)
    assert len(trace["tool_calls"]) == 1
    assert all(not call.kwargs.get("tools") for call in generate.call_args_list[2:])
    edit = json.loads(generate.call_args_list[3].args[0][-1].content)
    assert edit["draft"] == draft and edit["interface"] == "vi"
    assert translated in generate.call_args_list[-1].args[0][-1].content
    matches = json.loads(trace["evidence"][0]["content"])["matches"]
    assert "kế hoạch thi công" in matches[1]["missing_data"]
    from engine.road_delivery import _PROPOSALS
    assert [row["localized_proposal"] for row in matches] == [_PROPOSALS[k][2] for k in ("M03","M04")]


def test_review_retains_original_week_after_switching_tools(native_graph, road_delivery, monkeypatch):
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    current, generate = native_graph
    sid, rankings, calculate = road_delivery
    ok = _native_reply('{"supported":true,"unstated_assumptions":[]}')
    generate.side_effect = [
        _native_reply("", dict(name="observed_speed", id="point",
                               args=dict(date="2012-05-11", hours=[3,4]))),
        _native_reply("58.7 mph"), ok,
        _native_reply("Foothill Freeway"), ok]
    agent_web._ask_graph(current, "What was the speed on May 11 at 3 am?", sid, "en", "manual")
    out = agent_web._ask_graph(current, "Go back to the first ranking, what road was first?", sid, "en", "manual")
    assert out["trace"]["delivery"]["review_context_ids"] == ["week", "evening", "point"]
    assert "pairs_in_window_by_hour" in generate.call_args_list[-1].args[0][-1].content
    assert "route distances" in generate.call_args_list[-1].args[0][0].content
    assert not out["actions"]
    calculate.assert_not_called()


def test_forecast_horizon_comparison_requires_same_issue_and_site(native_graph):
    from types import SimpleNamespace
    current, _ = native_graph
    ctx = dict(agent=current, lang="vi", active="first", cards={})
    run = agent_web.historical_forecast.func
    rt = SimpleNamespace(context=ctx)
    issue = "2012-06-20T18:00"
    first, card = run(rt, 30, "717462", issue)
    ctx["cards"]["first"] = card
    later, _ = run(rt, 60, "717462", issue)
    assert first["predicted_mean_mph"] < later["predicted_mean_mph"]
    assert later["compared_to"] == "first"
    assert later["target_bucket_end"] in later["speed_comparison"]
    assert "nhanh hơn" in later["speed_comparison"] and "2.20 mph" in later["speed_comparison"]
    for horizon, site, time in [(30,"717462",issue),(60,"717462","2012-06-20T18:15"),
                                (60,"763995",issue),(60,None,None)]:
        other, _ = run(rt, horizon, site, time)
        assert "speed_comparison" not in other and "compared_to" not in other


@pytest.mark.parametrize("question,ui,mode,reply,locale", [
    ("Ngày nào chậm nhất?", "zh", "auto", "Tốc độ thấp nhất ngày 2012-06-01.", "vi"),
    ("按全网均速哪天最慢？请用越南语回答。", "en", "manual", "Ngày chậm nhất là 2012-06-01.", "vi"),
    ("Ngày nào chậm nhất?", "zh", "manual", "平均车速最低的是 2012-06-01。", "zh"),
    ("哪天均速最低？", "en", "manual", "The slowest day was 2012-06-01.", "en"),
])
def test_tool_and_delivery_share_turn_locale(native_graph, question, ui, mode, reply, locale):
    current, generate = native_graph
    from engine.speed_metrics import day_rank, _COUNT_UNIT
    from engine.turn_view import local
    assert "runtime" not in day_rank.tool_call_schema.model_json_schema()["properties"]
    generate.side_effect = [
        _native_reply("", dict(name="day_rank", id="daily", args={})), _native_reply(reply)]
    out = agent_web._ask_graph(current, question, uuid4().hex, ui, mode)
    trace = out["trace"]
    assert trace["ui_lang"] == ui
    assert trace["answer_lang"] == trace["delivery"]["answer_lang"] == locale
    assert trace["tool_calls"] == [dict(name="day_rank", status="success")]
    facts = json.loads(trace["evidence"][0]["content"])
    assert facts["count_unit"] == local(locale, *_COUNT_UNIT)
    row = facts["ranked_days"][0]
    assert (row["date"], row["mean"], row["n_valid"], row["n_expected"]) == ("2012-06-01", 54.1463, 33773, 59616)
    assert out["answer"] == reply and not out["actions"]


def test_standalone_switch_and_one_turn_translation(native_graph):
    current, generate = native_graph
    sid = uuid4().hex
    generate.side_effect = [_native_reply("Đã chuyển sang tiếng Việt."), _native_reply("Hello, how can I help you?")]
    switch = agent_web._ask_graph(current, "切换到越南语", sid, "zh", "manual")
    assert switch["trace"]["switch_lang"] == switch["trace"]["answer_lang"] == "vi"
    once = agent_web._ask_graph(current, "请用英文回答这条。", sid, "vi", "manual")
    assert "switch_lang" not in once["trace"]
    assert once["trace"]["answer_lang"] == "en" and once["trace"]["ui_lang"] == "vi"


@pytest.mark.parametrize("source,accepted", [("daily", True), ("week", False), ("absent", False), (None, False)])
def test_mixed_tool_citation_stays_bound_to_source_schema(native_graph, source, accepted):
    current, generate = native_graph
    calls = [
        dict(name="day_rank", id="daily", args={"select_n": 1}),
        dict(name="weekly_road_diagnosis", id="week", args=dict(
            hours=[0,24], weekdays=[], include_dates=[], exclude_dates=[])),
    ]
    draft = "Ngày có tốc độ trung bình thấp nhất là 2012-06-01."
    verdict = _native_reply(json.dumps(dict(score=True, source=source, query=None, bounds=[])))
    generate.side_effect = [_native_reply("", *calls), _native_reply(draft), verdict, _native_reply(draft), verdict]
    args = (current, "Ngày nào có tốc độ trung bình thấp nhất?", uuid4().hex, "vi", "manual")
    if not accepted:
        with pytest.raises(ValueError, match="unverified_delivery"):
            agent_web._ask_graph(*args)
        return
    out = agent_web._ask_graph(*args)
    trace = out["trace"]
    assert trace["delivery"]["ui_source"] == "daily"
    assert trace["delivery"]["evidence_ids"] == ["daily"]
    assert len(trace["evidence"]) == 2
    assert out["result"]["ranked_days"][0]["date"] == "2012-06-01"
    assert out["tool"] == "dashboard_stats" and out["answer"] == draft and not out["actions"]


def test_mixed_source_still_needs_independent_support(native_graph, monkeypatch):
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    current, generate = native_graph
    calls = [
        dict(name="day_rank", id="day", args=dict(select_n=1, order="desc")),
        dict(name="weekly_road_diagnosis", id="week", args=dict(
            hours=[0,24], weekdays=[], include_dates=[], exclude_dates=[])),
    ]
    draft = _native_reply("All sensors recorded 100 mph.")
    score = _native_reply('{"score":true,"source":"day","query":null,"bounds":[]}')
    rejected = _native_reply('{"supported":false,"unstated_assumptions":["not observed"]}')
    generate.side_effect = [_native_reply("", *calls), *([draft, score, rejected] * 2)]
    with pytest.raises(ValueError, match="unverified_delivery"):
        agent_web._ask_graph(current, "What was the fastest day?", uuid4().hex, "en", "manual")
    assert generate.call_count == 7


def test_mixed_repair_cannot_drop_observation_review(native_graph, monkeypatch):
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    current, generate = native_graph
    scope = dict(hours=[0,24], weekdays=[], include_dates=[], exclude_dates=[])
    calls = [dict(name="day_rank", id="day", args={}),
             dict(name="weekly_road_diagnosis", id="week", args=scope)]
    draft = _native_reply("Every day was 100 mph.")
    day = _native_reply('{"score":true,"source":"day","query":null}')
    week = _native_reply(json.dumps(dict(score=True, source="week", query=scope)))
    rejected = _native_reply('{"supported":false,"unstated_assumptions":["not observed"]}')
    generate.side_effect = [_native_reply("", *calls), draft, day, rejected, draft, week, rejected]
    with pytest.raises(ValueError, match="unverified_delivery"):
        agent_web._ask_graph(current, "Compare daily and weekly means", uuid4().hex, "en", "manual")
    assert generate.call_count == 7


def test_cited_observation_not_last_preview_is_published(native_graph, monkeypatch):
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    current, generate = native_graph
    scope = dict(hours=[0,24], weekdays=[], include_dates=[], exclude_dates=[])
    calls = [dict(name="day_rank", id="day", args={}),
             dict(name="weekly_road_diagnosis", id="week", args=scope),
             dict(name="historical_forecast", id="different", args=dict(horizon_min=30, view="card"))]
    generate.side_effect = [_native_reply("", *calls), _native_reply("June 1 was slowest."),
                            _native_reply('{"score":true,"source":"day","query":null}'),
                            _native_reply('{"supported":true,"unstated_assumptions":[]}')]
    out = agent_web._ask_graph(current,"Which day had the lowest speed?",uuid4().hex,"en","manual")
    assert [r["status"] for r in out["trace"]["evidence"]] == ["success"]*3
    assert '"ui_delivery"' not in generate.call_args_list[-1].args[0][-1].content
    assert out["trace"]["delivery"]["ui_source"] == "day"
    assert out["tool"] == "dashboard_stats"


def test_mixed_daily_display_retains_hourly_read_for_next_review(native_graph, monkeypatch):
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    current, generate = native_graph
    scope = dict(hours=[0,24], weekdays=[], include_dates=[], exclude_dates=[])
    calls = [dict(name="day_rank", id="day", args={}),
             dict(name="observed_speed", id="hour", args=dict(date="2012-06-01", view="hourly")),
             dict(name="weekly_road_diagnosis", id="week", args=scope)]
    ok = _native_reply('{"supported":true,"unstated_assumptions":[]}')
    generate.side_effect = [_native_reply("", *calls), _native_reply("June 1 was slowest."),
                            _native_reply('{"score":true,"source":"day","query":null}'), ok,
                            _native_reply("From 03:00 to 12:59."), ok]
    sid = uuid4().hex
    out = agent_web._ask_graph(current,"Which day was slowest?",sid,"en","manual")
    assert out["tool"] == "dashboard_stats"
    assert out["trace"]["delivery"]["ui_source"] == "day"
    follow = agent_web._ask_graph(current,"Which hours were missing?",sid,"en","manual",out["result_id"])
    assert set(follow["trace"]["delivery"]["review_context_ids"]) == {"day","hour"}
    assert "sensors_with_valid_readings" in generate.call_args_list[-1].args[0][-1].content
    assert "mean_mph" in generate.call_args_list[-1].args[0][-1].content


@pytest.mark.parametrize("name", ["observed_speed", "daily_slowest_sensor"])
def test_catalog_is_bound_before_speed_lookup(native_graph, name, monkeypatch):
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from engine.speed_metrics import SpeedPlan
    current, generate = native_graph
    tools = agent_web._web_graph(current).get_graph().nodes["tools"].data.tools_by_name
    params = convert_to_openai_tool(tools[name])["function"]["parameters"]
    road, nullable = params["properties"]["road"]["anyOf"]
    assert set(road["enum"]) == set(agent_web.hourly_speed.road_groups())
    assert nullable == {"type": "null"}
    assert "runtime" not in params["properties"]
    lookup = Mock(side_effect=AssertionError("unbound location must never execute"))
    monkeypatch.setattr(SpeedPlan, "run", lookup)
    generate.side_effect = [
        _native_reply("", dict(name=name, id="invalid", args=dict(date="2012-05-13", road="Pasadena"))),
        _native_reply("Which road are you referring to?")]
    out = agent_web._ask_graph(current, "What about Pasadena?", uuid4().hex, "en", "manual")
    lookup.assert_not_called()
    observation, = out["trace"]["evidence"]
    assert observation["status"] == "error" and observation["artifact"] is None
    assert "road: Input should be" in observation["content"]
    assert not out["actions"] and not out.get("result_id")


@pytest.mark.parametrize("locale,draft,revision", [
    ("zh", "均速为 50,5 mph。", "均速为 50.5 mph。"),
    ("vi", "Giờ đầu tiên không có dữ liệu (missing data).", "Giờ đầu tiên không có dữ liệu."),
    ("en", "The data are incomplete.", "Some hours have missing readings."),
])
def test_same_locale_and_bucket_metadata_across_review_and_repair(
        native_graph, monkeypatch, locale, draft, revision):
    # Scripted verdicts test only the connections, not the evaluator's judgement.
    from engine.speed_metrics import _HOURLY_INTERVAL
    current, generate = native_graph
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    call = dict(name="dashboard_stats", id="hours", args={"metric":"hourly","date":"2012-06-01"})
    generate.side_effect = [
        _native_reply("", call), _native_reply(draft),
        _native_reply('{"supported":false,"unstated_assumptions":["check presentation"]}'),
        _native_reply(revision), _native_reply('{"supported":true,"unstated_assumptions":[]}')]
    out = agent_web._ask_graph(current, "Hourly observations?", uuid4().hex, locale, "manual")
    assert out["answer"] == revision and not out["actions"]
    assert generate.call_count == 5
    for entry in generate.call_args_list:
        assert agent_web._OUTPUT_LANGUAGE[locale] in entry.args[0][0].content
    for entry in generate.call_args_list[2:]:
        assert not entry.kwargs.get("tools")
        assert _HOURLY_INTERVAL in entry.args[0][0].content
    facts = json.loads(out["trace"]["evidence"][0]["content"])
    assert facts["hourly_interval"] == _HOURLY_INTERVAL
    assert facts["missing_hour_labels"] == list(range(3,13))
    for i in (2,4):
        review = generate.call_args_list[i].args[0][-1].content
        assert review.split("<input>")[1].split("</input>")[0].strip() == "Hourly observations?"
        reference = json.loads(review.split("<context>")[1].split("</context>")[0])
        assert json.loads(reference["current"]["hours"]) == facts
        assert reference["answer_locale"] == locale
    assert [h["hour"] for h in facts["hourly"] if not h["n_valid"]] == list(range(3,13))


@pytest.mark.parametrize("name", ["observed_speed", "daily_slowest_sensor"])
def test_speed_unknown_argument_does_not_expand_scope(native_graph, name, monkeypatch):
    from engine.speed_metrics import SpeedPlan
    current, generate = native_graph
    lookup = Mock(side_effect=AssertionError("do not expand to a network query"))
    monkeypatch.setattr(SpeedPlan, "run", lookup)
    generate.side_effect = [
        _native_reply("", dict(name=name, id="badkey", args=dict(date="2012-05-13", sensor="717462"))),
        _native_reply("Please confirm the sensor.")]
    out = agent_web._ask_graph(current, "Check station 717462", uuid4().hex, "en", "manual")
    lookup.assert_not_called()
    obs, = out["trace"]["evidence"]
    assert obs["status"] == "error" and obs["artifact"] is None
    assert "sensor: Extra inputs are not permitted" in obs["content"]
    assert not out["actions"] and not out.get("result_id")


def test_tool_contracts_reject_unrecognized_scope_keys(native_graph):
    from pydantic import ValidationError
    current, _ = native_graph
    registered = agent_web._web_graph(current).get_graph().nodes["tools"].data.tools_by_name
    for name, tool in registered.items():
        assert tool.args_schema.model_config.get("extra") == "forbid", name
        assert "runtime" not in tool.tool_call_schema.model_fields
    # A malformed detail request must not silently parse as a weekly query.
    with pytest.raises(ValidationError):
        agent_web._RoadCheck.model_validate(dict(score=True, source="id", query=dict(
            road="Glendale Freeway", breakdow=["hourly"], hours=[0,24],
            weekdays=[], include_dates=[], exclude_dates=[])))


def test_reviewer_and_model_keep_complete_previous_turn(native_graph, monkeypatch):
    current, generate = native_graph
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    sid = uuid4().hex
    calls = [dict(name="observed_speed", id=f"h{h}", args=dict(
        date="2012-05-13", hours=[h,h+1], view="value")) for h in range(9)]
    ok = _native_reply('{"supported": true, "unstated_assumptions":[]}')
    generate.side_effect = [
        _native_reply("Unchecked draft.", *calls), _native_reply("Here are the observations."), ok,
        _native_reply("Đây là giờ đầu tiên."), ok,
    ]
    agent_web._ask_graph(current, "Show nine hourly means.", sid, "en", "manual")
    result = agent_web._ask_graph(current, "Giờ đầu tiên?", sid, "vi", "manual")
    msgs = generate.call_args_list[-2].args[0]
    assert "Unchecked draft." not in [m.content for m in msgs]
    ids = [c["id"] for c in calls]
    assert [m.tool_call_id for m in msgs if m.type == "tool"] == ids
    assert result["trace"]["delivery"]["review_context_ids"] == ids
    body = generate.call_args_list[-1].args[0][-1].content
    ref = json.loads(body.split("<context>")[1].split("</context>")[0])
    assert set(ref["scopes"]) == set(ids)
    for c in calls:
        assert ref["scopes"][c["id"]]["params"]["hours"] == c["args"]["hours"]


def test_redisplayed_card_grants_its_own_map_scope(native_graph, monkeypatch):
    current, generate = native_graph
    sid = uuid4().hex
    grant = Mock(return_value=True)
    monkeypatch.setattr(agent_web._action_plan, "authorized", grant)
    def ask(q, name, key, **args):
        generate.side_effect = [_native_reply("", dict(name=name, id=key, args=args)), _native_reply("Done.")]
        return agent_web._ask_graph(current, q, sid, "en", "manual")
    left, right = [ask(date, "observed_speed", date, date=date, hours=[16,17])
                   for date in ("2012-06-01", "2012-06-15")]
    ask("Compare the two.", "compare_results", "both", left=left["result_id"], right=right["result_id"])
    ask("Repeat the first one.", "reuse_result", "again")
    result = ask("Open the current observation on the map.", "map_result", "map")
    action, = result["actions"]
    fact, = grant.call_args.kwargs["observations"]
    assert action["result_id"] == left["result_id"]
    assert action["date"] == json.loads(fact)["date"] == "2012-06-01"
    assert action["hour"] == 16


def test_large_checkpoint_cannot_disable_review(native_graph, monkeypatch):
    current, generate = native_graph
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    sid = uuid4().hex
    ok = _native_reply('{"supported":true,"unstated_assumptions":[]}')
    generate.side_effect = [_native_reply("", dict(name="relative_week", id="large",
        args=dict(end_date="2012-05-13", limit=207))), _native_reply("Here is the ranking."), ok]
    ranked = agent_web._ask_graph(current, "Give me the full ranking.", sid, "en", "manual")
    correct = ranked["result"]["items"][0]["sensor"]
    assert correct != "000000"
    generate.side_effect = [_native_reply("000000"),
        _native_reply('{"supported":false,"unstated_assumptions":["not in ranking"]}'),
        _native_reply(correct), ok]
    out = agent_web._ask_graph(current, "First sensor ID?", sid, "en", "manual", ranked["result_id"])
    assert out["trace"]["delivery"]["review_context_ids"] == ["large"]
    assert out["answer"] == correct and out["trace"]["delivery"]["repaired"]
    assert not out["actions"] and not out["trace"]["query_executed"]


def test_review_budget_isolated_from_generation_and_repair(native_graph, monkeypatch):
    current, generate = native_graph
    params = []
    def capture(model, schema, **kwargs):
        params.append((model.max_tokens, model.extra_body))
        return _structured_output(model, schema, **kwargs)

    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", capture)
    generate.side_effect = [
        _native_reply("", dict(name="day_rank", args={"select_n": 1}, id="days")),
        _native_reply("Less than half."),
        _native_reply('{"supported":false,"unstated_assumptions":["reversed comparison"]}'),
        _native_reply("More than half."),
        _native_reply('{"supported":true,"unstated_assumptions":[]}')]
    result = agent_web._ask_graph(current, "How complete was that day?", uuid4().hex, "en", "manual")
    assert result["answer"] == "More than half." and not result["actions"]
    assert params == [(8192, {"thinking":{"type":"enabled"}, "reasoning_effort":"high"})] * 2
    assert generate.call_count == 5
    assert not generate.call_args_list[-2].kwargs.get("tools")


@pytest.mark.parametrize("failure", ["truncated", "invalid-json", "500"])
def test_truncated_review_reuses_the_same_evidence_without_replaying_tools(native_graph, monkeypatch, failure):
    import httpx
    from openai import InternalServerError, LengthFinishReasonError
    from types import SimpleNamespace

    response = httpx.Response(500, request=httpx.Request("POST", "https://test.invalid/"))
    failures = {
        "truncated": LengthFinishReasonError(completion=SimpleNamespace(usage=None)),
        "invalid-json": _native_reply("not-json"),
        "500": InternalServerError("Server error", response=response, body=None),
    }
    current, generate = native_graph
    params = []
    def capture(model, schema, **kwargs):
        params.append((model.max_tokens, model.extra_body["thinking"]["type"], schema))
        return _structured_output(model, schema, **kwargs)

    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", capture)
    generate.side_effect = [
        _native_reply("", dict(name="day_rank", args={"select_n": 1}, id="days")),
        _native_reply("More than half."),
        failures[failure],
        _native_reply('{"supported":true,"unstated_assumptions":[]}')]
    result = agent_web._ask_graph(current, "How complete was that day?", uuid4().hex, "en", "manual")
    assert result["answer"] == "More than half." and not result["actions"]
    assert [(n, mode) for n, mode, _ in params] == [(8192, "enabled"), (4096, "disabled")]
    assert params[0][2] == params[1][2]
    assert generate.call_count == 4
    assert generate.call_args_list[-1].args[0] == generate.call_args_list[-2].args[0]
    assert not generate.call_args_list[-1].kwargs.get("tools")


def test_native_budget_reserves_answer_and_resets(native_graph, monkeypatch):
    current, generate = native_graph
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    sid = uuid4().hex
    generate.side_effect = [
        *[_native_reply("", dict(name="observed_speed", id=str(i), args=dict(
            date=f"2012-05-{i+1:02d}", view="hourly" if i == 0 else "none")))
          for i in range(agent_web._MODEL_BUDGET - 1)],
        _native_reply("以上日期均已查询。"),
        _native_reply('{"supported":true,"unstated_assumptions":[]}'),
        _native_reply("不客气。"), _native_reply('{"supported":true,"unstated_assumptions":[]}')]
    out = agent_web._ask_graph(current, "分日查询均速。", sid, "zh", "manual")
    assert len(out["trace"]["tool_calls"]) == agent_web._MODEL_BUDGET - 1
    assert all(c["status"] == "success" for c in out["trace"]["tool_calls"])
    assert out["trace"]["delivery"]["model_rounds"] == agent_web._MODEL_BUDGET
    assert not generate.call_args_list[-2].kwargs.get("tools")
    assert "Final response" in generate.call_args_list[-2].args[0][0].text
    assert out["result"]["date"] == "2012-05-01"
    next_turn = agent_web._ask_graph(current, "谢谢", sid, "zh", "manual", out["result_id"])
    assert generate.call_args_list[-2].kwargs["tools"]
    assert next_turn["trace"]["delivery"]["model_rounds"] == 1


def test_budget_stop_never_authorizes_another_tool(native_graph, monkeypatch):
    current, generate = native_graph
    monkeypatch.setattr(agent_web, "_MODEL_BUDGET", 2)
    sid = uuid4().hex
    handler = Handler.__new__(Handler)
    handler.agent, handler._send = current, Mock()
    graph = agent_web._web_graph(current)
    config = {"configurable":{"thread_id":sid}}
    generate.side_effect = [_native_reply("你好。"),
        _native_reply("", dict(name="observed_speed", id="read", args=dict(date="2012-05-10"))),
        _native_reply("", dict(name="export_chat", id="unsafe", args={}))]
    agent_web._ask_graph(current, "你好", sid, "zh", "manual")
    before = graph.get_state(config).values
    handler._serve_query("查平均速度", sid, {}, "zh", "manual", False)
    status, out = handler._send.call_args.args
    assert status == 422 and out["error"] == "model_budget_exhausted"
    assert out["trace"]["model_rounds"] == 2 and not out["actions"] and not out.get("result_id")
    assert not generate.call_args.kwargs.get("tools")
    assert graph.get_state(config).values == before


def test_archive_split_primary_grounding_and_repair(native_graph, monkeypatch):
    current, generate = native_graph
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    generate.side_effect = [
        _native_reply("", dict(name="historical_forecast", id="fc", args=dict(
            horizon_min=15, sensor="717462", issued_at="2012-06-20T18:00"))),
        _native_reply("The model was fitted on the held-out set."),
        _native_reply('{"supported":true,"unstated_assumptions":["fit period contradicted"]}'),
        _native_reply("The holdout was used only for evaluation."),
        _native_reply('{"supported":true,"unstated_assumptions":[]}')]
    out = agent_web._ask_graph(current, "How was this forecast evaluated?", uuid4().hex, "en", "manual")
    assert out["answer"] == "The holdout was used only for evaluation."
    assert out["trace"]["delivery"]["repaired"] and len(out["trace"]["tool_calls"]) == 1
    for i in (2,4):
        prompt = generate.call_args_list[i].args[0][-1].text
        context = json.loads(prompt.split("<context>")[1].split("</context>")[0])
        source = json.loads(context["current"]["fc"])
        assert source["scope"]["training_dates"] != source["scope"]["holdout_dates"]
        assert "excluded" in source["split_roles"]["holdout_dates"]


def test_current_expiry_does_not_promote_other_compared_card(native_graph, monkeypatch):
    current, generate = native_graph
    sid = uuid4().hex
    clock = Mock(time=Mock(return_value=100))
    monkeypatch.setattr(agent_web, "_time", clock)

    def ask(q, name, key, **args):
        generate.side_effect = [_native_reply("", dict(name=name, id=key, args=args)), _native_reply("Done.")]
        return agent_web._ask_graph(current, q, sid, "en", "manual")["result_id"]

    left = ask("June 1", "observed_speed", "left", date="2012-06-01", hours=[16,17])
    clock.time.return_value = 200
    right = ask("June 15", "observed_speed", "right", date="2012-06-15", hours=[16,17])
    clock.time.return_value = 300
    assert ask("Compare them.", "compare_results", "both", left=left, right=right) == left
    clock.time.return_value = 101 + agent_web._RESULT_TTL_SEC
    generate.side_effect = [_native_reply("Hello."), _native_reply("You're welcome.")]
    for q in ("Hi", "Thanks"):
        agent_web._ask_graph(current, q, sid, "en", "manual")
        with pytest.raises(ReferenceError):
            agent_web._ask_graph(current, "Repeat.", sid, "en", "manual", reference_id=right)
    state = agent_web._web_graph(current).get_state({"configurable": {"thread_id": sid}}).values
    assert list(state["result_refs"]) == [right] and state["active_result_id"] is None


def test_rank_peak_dates_and_window_daily_rows_are_separate(native_graph):
    current, generate = native_graph
    sid = uuid4().hex
    scope = dict(hours=[7,10], weekdays=list(range(5)), include_dates=[], exclude_dates=[], limit=2)
    generate.side_effect = [
        _native_reply("", dict(name="weekly_road_diagnosis", id="board", args=scope)),
        _native_reply("第二条是 Hollywood Freeway。"),
        _native_reply(json.dumps(dict(score=True, source="board", query=scope)))]
    first = agent_web._ask_graph(current, "工作日早上七点到十点，哪两个道路组掉速最多？", sid, "zh", "manual")
    row = first["result"]["items"][1]
    assert row["name"] == "Hollywood Freeway" and row["peak"]["hour"] == 7
    peak = {d["current_date"]: d["drop"] for d in row["peak_by_date"] if d["speed_direction"] == "slower"}
    assert peak == pytest.approx({"2012-06-26":5.20430270, "2012-06-27":11.29467823})
    missing = dict(dates=["2012-06-18", "2012-06-25"], previous_readings=0, current_readings=552)
    assert row["unpaired_peak"] == [missing]
    assert row["unpaired_window"] == [dict(missing, current_readings=1656)]
    args = dict(scope, hours=[7,8], road=row["name"], breakdown=["daily"])
    del args["limit"]
    generate.side_effect = [
        _native_reply("", dict(name="road_evidence", id="days", args=args)),
        _native_reply("Ngày 26 và 27 tháng 6 chậm hơn."),
        _native_reply(json.dumps(dict(score=True, source="days", query=args)))]
    second = agent_web._ask_graph(current, "Vẫn đường thứ hai, giờ đó chậm vào ngày nào?", sid, "vi", "manual",
                                  first["result_id"])
    assert not second["actions"] and second["trace"]["delivery"]["citation"]["source"] == "days"
    body = generate.call_args.args[0][-1].content
    data = json.loads(body.split("<context>")[1].split("</context>")[0])
    assert data["previous_requests"] == ["工作日早上七点到十点，哪两个道路组掉速最多？"]
    assert "hourly" not in data["current"]["days"]
    assert "days" not in data["ranked_losses"]
    evidence = data["current"]["days"]
    assert evidence["unpaired_window"] == second["result"]["unpaired_window"] == [missing]
    assert "paired readings only" in evidence["pair_semantics"]
    actual = evidence["daily"]
    absent, = [d for d in actual if d["reason"] == "no_pair"]
    assert [absent["previous_date"], absent["current_date"]] == missing["dates"]
    assert absent["previous_samples"] == absent["current_samples"] == absent["pairs"] == 0
    assert evidence["daily_equal_weight"]["days"] == 4
    assert {d["current_date"]: d["drop"] for d in actual if d["speed_direction"] == "slower"} == peak


@pytest.mark.parametrize("road,hours,include,exclude,expected", [
    ("Hollywood Freeway", (7, 10), (), (),
     [dict(dates=["2012-06-18", "2012-06-25"], previous_readings=0, current_readings=1656)]),
    ("Hollywood Freeway", (0, 1), ("2012-06-18", "2012-06-19", "2012-06-20"), (),
     [dict(dates=["2012-06-18", "2012-06-25"], previous_readings=0, current_readings=138)]),
    ("Fletcher Drive", (13, 14), (), ("2012-06-18",),
     [dict(dates=["2012-06-14", "2012-06-21"], previous_readings=1, current_readings=12)]),
    ("Hollywood Freeway", (7, 8), (), ("2012-06-25",), []),
    ("Hollywood Freeway", (7, 8), ("2012-06-25",), (), None),
])
def test_road_unpaired_readings_follow_requested_window(road, hours, include, exclude, expected):
    from engine.road_state import road_evidence
    facts, artifact = road_evidence.func(None, road, [], hours, tuple(range(5)), include, exclude,
                                         projection="unpaired_window")
    assert "daily" not in facts
    assert facts["projection_result"] == artifact["result"]["unpaired_window"] == expected


@pytest.mark.parametrize("road,hours,weekdays,exclude", [
    ("Hollywood Freeway", [7,8], [0,1,2,3,4], ["2012-06-27", "2012-06-20"]),
    ("Glendale Freeway", [8,9], [], ["2012-06-27"]),
    ("Foothill Freeway", [13,18], [1,2,3,4], []),
])
def test_day_weighting_uses_only_comparable_pairs(road, hours, weekdays, exclude):
    from statistics import mean
    from engine.road_state import road_evidence
    result, _ = road_evidence.func(None, road, ["daily"], tuple(hours), tuple(weekdays), (), tuple(exclude))
    matched = [d for d in result["daily"] if d["pairs"]]
    daily = result["daily_equal_weight"]
    assert daily["days"] == len(matched) and daily["dates"] == [d["current_date"] for d in matched]
    assert not set(daily["dates"]).intersection(exclude)
    assert daily["excluded_current_dates"] == result["exclude_dates"]
    assert set(daily["excluded_current_dates"]) == set(exclude).intersection({"2012-06-27"})
    for k in ("previous", "current", "drop"):
        assert daily[k] == pytest.approx(mean(d[k] for d in matched), abs=1e-11)


def test_bad_aggregate_type_returns_schema_without_data_then_recovers(native_graph):
    current, generate = native_graph
    args = dict(road="Hollywood Freeway", hours=[7,8], weekdays=list(range(5)),
                exclude_dates=["2012-06-27"], include_dates=[], breakdown=["daily"])
    generate.side_effect = [
        _native_reply("", dict(name="road_evidence", id="invalid", args=dict(
            args, projection="daily[?drop != null].{mean_drop: avg(drop)}"))),
        _native_reply("", dict(name="road_evidence", id="correct", args=args)),
        _native_reply("平均慢了 0.875 mph。"),
        _native_reply(json.dumps(dict(score=True, source="correct", query=args)))]
    out = agent_web._ask_graph(current, "各天等权，还慢吗？", uuid4().hex, "zh", "manual")
    err, good = out["trace"]["evidence"]
    assert err["status"] == "error" and err["artifact"] is None
    assert "avg" in err["content"] and "array-number" in err["content"] and "received number" in err["content"]
    assert "0.03145" not in err["content"]
    assert good["status"] == "success" and out["trace"]["delivery"]["evidence_ids"] == ["correct"]
    assert out["result"]["daily_equal_weight"]["drop"] == pytest.approx(0.87478870)
    assert out["result"]["drop"] == pytest.approx(0.81111938)


@pytest.mark.parametrize("parallel", [True, False])
def test_native_same_turn_duplicate_call_ids_preserve_both_readings(native_graph, monkeypatch, parallel):
    current, generate = native_graph
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    calls = [dict(name="historical_forecast", id="same", args=dict(
        sensor="716339", horizon_min=60, issued_at="2012-06-12T" + when, view="none"))
        for when in ("17:15", "17:30")]
    steps = [_native_reply("", *calls)] if parallel else [_native_reply("", c) for c in calls]
    generate.side_effect = [*steps, _native_reply("Both forecasts were retrieved."),
                            _native_reply('{"supported":true,"unstated_assumptions":[]}')]
    result = agent_web._ask_graph(current, "Compare two issues.", uuid4().hex, "en", "manual")
    trace = result["trace"]
    ids = [m["tool_call_id"] for m in trace["evidence"]]
    assert len(set(ids)) == len(trace["delivery"]["published_messages"]) == 2
    body = generate.call_args_list[-1].args[0][-1].content
    context = json.loads(body.split("<context>")[1].split("</context>")[0])
    assert set(context["current"]) == set(ids)
    assert [json.loads(context["current"][key])["predicted_mean_mph"] for key in ids] == pytest.approx(
        [9.46097183227539, 6.099546909332275])
    messages = generate.call_args_list[-2].args[0]
    assert [c["id"] for m in messages if m.type == "ai" for c in m.tool_calls] == ids
    assert not result["actions"]


@pytest.mark.parametrize("change", [
    {"road": "Glendale Freeway"}, {"breakdown": ["daily"]}, {"hours": [8, 10]}, {},
])
def test_web_recovery_preserves_first_review_scope(native_graph, change):
    agent, generate = native_graph
    sid = uuid4().hex
    window = dict(hours=[7, 9], weekdays=[], include_dates=[], exclude_dates=[])
    expected = dict(window, road="Foothill Freeway", breakdown=["hourly"])
    proposed = dict(expected, **change)
    generate.side_effect = [
        _native_reply("", dict(name="weekly_road_diagnosis", id="base",
                               args=dict(window, hours=[0, 24]))),
        _native_reply("Draft"),
        _native_reply(json.dumps(dict(score=True, source="base", query=expected))),
        _native_reply("", dict(name="road_evidence", id="detail", args=proposed)),
        _native_reply(proposed["road"]),
        _native_reply(json.dumps(dict(score=True, source="detail", query=proposed))),
    ]
    question = "Hourly losses on Foothill Freeway between 7 and 9."
    if change:
        with pytest.raises(ValueError, match="unverified_scope"):
            agent_web._ask_graph(agent, question, sid, "en", "manual")
        assert generate.call_count == 4
        assert not agent_web._web_graph(agent).get_state(
            {"configurable":{"thread_id":sid}}).values.get("messages")
        assert not agent_web._RESULT_STORE
    else:
        result = agent_web._ask_graph(agent, question, sid, "en", "manual")
        assert result["result"]["name"] == expected["road"]
        assert [r["hour"] for r in result["result"]["hourly"]] == [7, 8]


def test_empty_observation_keeps_reference_across_clarification_and_reuse(native_graph):
    current, generate = native_graph
    sid = uuid4().hex

    def query(name, params, ref=None):
        generate.side_effect = [
            _native_reply("", dict(name=name, args=params, id=uuid4().hex)),
            _native_reply("No observation for this interval."),
        ]
        return agent_web._ask_graph(current, "Any observations?", sid, "en", "manual", ref)

    empty = query("observed_speed", dict(date="2012-06-17", sensor_id="773062", hours=[0, 1]))
    assert empty["trace"]["query_executed"] and empty["result"]["available"] is False
    original = empty["result_id"]
    for day in (None, "2012-08-01"):
        if day:
            invalid = query("observed_speed", dict(date=day, sensor_id="773062", hours=[0, 1]), original)
            assert not invalid.get("result_id") and not invalid["trace"]["query_executed"]
        repeated = query("reuse_result", {}, original)
        assert not repeated["trace"]["query_executed"] and not repeated["actions"]
        assert repeated["result_id"] == original
        assert repeated["result"] == empty["result"] and repeated["filters"] == empty["filters"]


@pytest.mark.parametrize("repeated_id", [False, True])
def test_followup_cites_verified_peak_without_replaying_the_ranking(native_graph, road_delivery, repeated_id):
    current, generate = native_graph
    sid, rankings, _ = road_delivery
    original = rankings[0]
    rid = original["result_id"]
    graph = agent_web._web_graph(current)
    config = {"configurable": {"thread_id": sid}}
    original_ref = graph.get_state(config).values["result_refs"][rid]
    agent_web._RESULT_STORE.clear()
    source = rid if repeated_id else "week"
    call = dict(name="road_evidence", id="week" if repeated_id else "detail",
                args=dict(road="Foothill Freeway", breakdown=[], hours=[0, 24], weekdays=[], include_dates=[], exclude_dates=[]))
    generate.side_effect = [
        _native_reply("", call),
        _native_reply("Foothill Freeway，01–02 时，降幅 1.15 mph。"),
        _native_reply(json.dumps(dict(score=True, source=source, query=original["filters"]))),
    ]
    out = agent_web._ask_graph(current, "回到第一个全天榜单，榜首几点降得最多？", sid, "zh", "manual")
    trace = out["trace"]
    audit = trace["delivery"]
    assert trace["tool_calls"] == [dict(name="road_evidence", status="success")]
    detail, = trace["evidence"]
    assert "peak" not in detail["artifact"]["result"]
    assert audit["evidence_ids"] == [call["id"]] and not out["actions"]
    assert audit["ui_source"] == audit["citation"]["source"] == source
    assert out["filters"] == original["filters"] and out["result"] == original["result"]
    assert out["result"]["items"][0]["peak"]["drop"] == pytest.approx(1.15155423)
    state = graph.get_state(config).values
    assert out["result_id"] == state["active_result_id"] == state["primary_message_id"] == rid
    assert state["result_refs"][rid] == original_ref and rid not in audit["published_messages"]
    generate.side_effect = [_native_reply("", dict(name="reuse_result", id="reuse", args={})), _native_reply("已复核。")]
    follow = agent_web._ask_graph(current, "再核对一下这份结果。", sid, "zh", "manual", rid)
    assert follow["result_id"] == rid and follow["result"] == original["result"]
    assert not follow["actions"] and not follow["trace"]["query_executed"]


@pytest.mark.parametrize("with_summary", [False, True])
def test_cited_hourly_threshold_uses_original_unrounded_rows(native_graph, with_summary):
    current, generate = native_graph
    sid = uuid4().hex
    params = dict(road="Foothill Freeway", hours=[0, 24], weekdays=[], include_dates=[],
                  exclude_dates=[], breakdown=["hourly"])
    grade = dict(score=True, source="series", query=params)
    generate.side_effect = [
        _native_reply("", dict(name="road_evidence", id="series", args=params)),
        _native_reply("已查询。"), _native_reply(json.dumps(grade)),
    ]
    first = agent_web._ask_graph(current, "查 Foothill Freeway 的逐时变化", sid, "zh", "manual")
    prefix = [_native_reply("", dict(name="road_evidence", id="summary", args=dict(params, breakdown=[])))]
    steps = prefix if with_summary else []
    witness = ["series", 1, dict(comparator="gt", mph=1.15)]
    generate.side_effect = steps + [
        _native_reply("01 时，约 1.15 mph。"), _native_reply(json.dumps(dict(grade, bounds=[witness]))),
    ]
    second = agent_web._ask_graph(current, "找一个降幅超过 1.15 mph 的达标小时", sid, "zh", "manual")
    assert first["result_id"] == second["result_id"]
    assert second["trace"]["delivery"]["citation"]["source"] == "series"
    assert second["trace"]["query_executed"] == with_summary
    wrong = ["series", 1, dict(comparator="gt", mph=1.16)]
    generate.side_effect = [_native_reply("01 时。"), _native_reply(json.dumps(dict(grade, bounds=[wrong])))] * 2
    with pytest.raises(ValueError, match="unverified_delivery"):
        agent_web._ask_graph(current, "超过 1.16 mph 呢？", sid, "zh", "manual")


def test_current_call_cannot_shadow_historical_message_alias(native_graph):
    current, generate = native_graph
    sid = uuid4().hex
    ids = []
    for road in ("Glendale Freeway", "Foothill Freeway"):
        params = dict(road=road, hours=[0, 24], breakdown=["hourly"], weekdays=[], include_dates=[], exclude_dates=[])
        generate.side_effect = [
            _native_reply("", dict(name="road_evidence", id="raw", args=params)),
            _native_reply("已查询。"),
            _native_reply(json.dumps(dict(score=True, source="raw", query=params))),
        ]
        ids.append(agent_web._ask_graph(current, "查 " + road, sid, "zh", "manual")["result_id"])
    def judge(messages):
        context = json.loads(messages[-1].content.split("<context>")[1].split("</context>")[0])
        source, = context["current"]
        assert set(context["previous_rankings"]) == set(ids)
        assert source not in ids
        return _native_reply(json.dumps(dict(score=True, source=source, query=params,
            bounds=[[source, 20, dict(comparator="gt", mph=0.2)]])))
    steps = iter([
        lambda _: _native_reply("", dict(name="road_evidence", id=ids[0], args=params)),
        lambda _: _native_reply("20 时。"), judge,
    ])
    generate.side_effect = lambda messages, **kwargs: next(steps)(messages)
    out = agent_web._ask_graph(current, "重查 Foothill Freeway，哪个小时降幅超过 0.2 mph？", sid, "zh", "manual")
    assert out["result_id"] not in ids
    assert out["filters"]["road"] == out["result"]["name"] == "Foothill Freeway"
    assert out["trace"]["delivery"]["citation"]["source"] == out["trace"]["evidence"][0]["tool_call_id"]


@pytest.mark.parametrize("change", [
    {}, {"limit": 1}, {"peak_count": 1}, {"exclude_dates": []}, {"hours": [17, 20]},
])
def test_review_existing_read_without_dispatch(native_graph, change):
    # QA51 B3. The original verdict was not logged. Force a missing citation.
    agent, generate = native_graph
    sid = uuid4().hex
    params = dict(hours=[17, 19], weekdays=[0, 1, 2, 3, 4], include_dates=[],
                  exclude_dates=["2012-06-22"], limit=3, peak_count=3)
    requested = dict(params, **change)
    generate.side_effect = [
        _native_reply("", dict(name="weekly_road_diagnosis", id="initial", args=params)),
        _native_reply("草稿"),
        _native_reply(json.dumps(dict(score=False, source=None, query=requested))),
        _native_reply("Glendale Freeway，1.10 mph"),
        _native_reply(json.dumps(dict(score=True, source="initial", query=params))),
    ]
    question = "改成只看工作日的17到19点，排除6月22日。列第一名和降幅。"
    if change:
        with pytest.raises(ValueError, match="supplemental_evidence_unavailable"):
            agent_web._ask_graph(agent, question, sid, "zh", "manual")
        assert generate.call_count == 4
        assert not agent_web._web_graph(agent).get_state(
            {"configurable": {"thread_id": sid}}).values.get("messages")
        return
    out = agent_web._ask_graph(agent, question, sid, "zh", "manual")
    trace = out["trace"]
    audit = trace["delivery"]
    assert generate.call_count == 5 and not out["actions"]
    assert trace["tool_calls"] == [dict(name="weekly_road_diagnosis", status="success")]
    assert "id" not in audit["supplemental"] and audit["supplemental"]["scope"] == params
    assert audit["citation"]["source"] == audit["ui_source"] == "initial"
    assert out["filters"] == params and out["result_id"] == audit["primary_message_id"]
    assert out["result"]["items"][0]["name"] == "Glendale Freeway"
    assert out["result"]["items"][0]["drop"] == pytest.approx(1.10019343)


@pytest.mark.parametrize("dispatch", [True, False])
def test_supplemental_review_cannot_substitute_another_receipt(native_graph, dispatch):
    agent, generate = native_graph
    sid = uuid4().hex
    params = dict(hours=[7, 9], weekdays=[], include_dates=[], exclude_dates=[],
                  road="Foothill Freeway", breakdown=["hourly"])
    first = dict(name="road_evidence", id="initial", args=params)
    stale = _native_reply(json.dumps(dict(score=True, source="initial", query=params)))
    generate.side_effect = [
        _native_reply("", first), _native_reply("Draft"),
        _native_reply(json.dumps(dict(score=False, source=None,
                                      query=params if dispatch else dict(params, breakdown=["daily"])))),
        *([_native_reply("", dict(first, id="new"))] if dispatch else []),
        _native_reply("Revised"), stale, _native_reply("Revised again"), stale,
    ]
    with pytest.raises(ValueError, match="unverified_scope" if dispatch else "supplemental_evidence_unavailable"):
        agent_web._ask_graph(agent, "Check Foothill Freeway again.", sid, "en", "manual")
    assert not agent_web._web_graph(agent).get_state(
        {"configurable": {"thread_id": sid}}).values.get("messages")


@pytest.mark.parametrize("dispatch", [False, True])
@pytest.mark.parametrize("misdirect", [False, True])
def test_supplemental_review_keeps_forecast_card_out_of_road_citation(native_graph, dispatch, misdirect):
    agent, generate = native_graph
    sid = uuid4().hex
    params = dict(hours=[7, 9], weekdays=[], include_dates=[], exclude_dates=[])
    lookup = dict(name="weekly_road_diagnosis", id="original", args=params)
    preview = dict(name="historical_forecast", id="preview", args=dict(horizon_min=30, view="card"))
    source = "retry" if dispatch else "original"
    verdict = dict(score=True, source="preview" if misdirect else source, query=None if misdirect else params)
    generate.side_effect = [
        _native_reply("", lookup, preview), _native_reply("Draft"),
        _native_reply(json.dumps(dict(score=False, source=None, query=params))),
        *([_native_reply("", dict(lookup, id="retry"))] if dispatch else []),
    ] + [_native_reply("Road ranking"), _native_reply(json.dumps(verdict))] * 2
    args = (agent, "Which road slowed most between 7 and 9?", sid, "en", "manual")
    if misdirect:
        with pytest.raises(ValueError, match="unverified_delivery"):
            agent_web._ask_graph(*args)
        assert not agent_web._web_graph(agent).get_state(
            {"configurable": {"thread_id": sid}}).values.get("messages")
        return
    out = agent_web._ask_graph(*args)
    audit = out["trace"]["delivery"]
    assert out["tool"] == "weekly_diagnosis" and not out["actions"]
    assert audit["citation"]["source"] == audit["ui_source"] == source


@pytest.mark.parametrize("views", [("none",), ("value", "none"), ("none", "value"),
                                   ("none", "none"), ("value", "hourly")])
def test_speed_projections_preserve_receipts_and_active_result(native_graph, views):
    current, generate = native_graph
    sid = uuid4().hex
    params = dict(date="2012-04-18", sensor_id="717462", hours=[8, 9])
    calls = [dict(name="observed_speed", id=uuid4().hex, args=dict(params, view=view)) for view in views]
    generate.side_effect = [
        *[_native_reply("", call) for call in calls],
        _native_reply("平均速度 16.41 mph，有效读数 12 个。"),
        _native_reply("", dict(name="reuse_result", args={}, id=uuid4().hex)),
        _native_reply("12 个。"),
    ]
    out = agent_web._ask_graph(current, "4月18日717462上午8点到9点的均速和读数？", sid, "zh", "manual")
    state = agent_web._web_graph(current).get_state({"configurable": {"thread_id": sid}}).values
    audit = out["trace"]["delivery"]
    assert [row["tool_call_id"] for row in out["trace"]["evidence"]] == [call["id"] for call in calls]
    assert len(audit["published_messages"]) == len(views)
    assert out["tool"] == "observed_speed" and out["filters"] == params and not out["actions"]
    assert out["result"]["mean_mph"] == pytest.approx(16.408564814814817)
    assert out["result"]["n_valid"] == 12
    assert out["result_id"] == state["active_result_id"] == audit["primary_message_id"]
    assert out["result_id"] in audit["published_messages"]
    if "hourly" in views:
        assert out["trace"]["view"] == "hourly"
    agent_web._RESULT_STORE.clear()
    follow = agent_web._ask_graph(current, "沿用刚才的结果，几条？", sid, "zh", "manual", out["result_id"])
    assert follow["result_id"] == out["result_id"] and follow["result"] == out["result"]
    assert not follow["trace"]["query_executed"] and not follow["actions"]


@pytest.mark.parametrize("change", [dict(hours=[9, 10]), dict(date="2012-04-19"), dict(sensor_id="718045")])
def test_different_reads_are_not_one_projection(native_graph, change):
    current, generate = native_graph
    params = dict(date="2012-04-18", sensor_id="717462", hours=[8, 9])
    generate.side_effect = [
        _native_reply("", dict(name="observed_speed", id="a", args=dict(params, view="value"))),
        _native_reply("", dict(name="observed_speed", id="b", args={**params, **change})),
        _native_reply("两组均有读数。"),
    ]
    out = agent_web._ask_graph(current, "两组都有读数吗？", uuid4().hex, "zh", "manual")
    assert [v["status"] for v in out["trace"]["evidence"]] == ["success", "success"]
    assert out["trace"]["delivery"]["primary_message_id"] is None
    assert not out.get("result_id") and not out["actions"]


@pytest.mark.parametrize("tool,first,second", [
    ("day_rank", dict(date_from="2012-07-01", date_to="2012-07-02"),
     dict(date_from="2012-07-01", date_to="2012-07-04")),
    ("dashboard_stats", dict(metric="daily", date_from="2012-04-18", date_to="2012-04-17"),
     dict(metric="hourly", date_from="2012-04-18", date_to="2012-04-17")),
])
def test_equal_errors_do_not_replace_active_observation(native_graph, tool, first, second):
    current, generate = native_graph
    sid = uuid4().hex
    generate.side_effect = [
        _native_reply("", dict(name="observed_speed", args=dict(date="2012-05-10"), id="prior")),
        _native_reply("查询成功。"),
        _native_reply("", dict(name=tool, args=first, id="a"), dict(name=tool, args=second, id="b")),
        _native_reply("这两个范围都无法查询。"),
    ]
    old = agent_web._ask_graph(current, "5月10日均速", sid, "zh", "manual")["result_id"]
    out = agent_web._ask_graph(current, "再比较这两组", sid, "zh", "manual", old)
    first_error, second_error = out["trace"]["evidence"]
    assert first_error["artifact"] == second_error["artifact"] and first_error["artifact"]["result"]["error"]
    assert not out.get("result_id") and out["trace"]["delivery"]["primary_message_id"] is None
    assert agent_web._web_graph(current).get_state({"configurable": {"thread_id": sid}}).values["active_result_id"] == old


def test_distinct_intervals_do_not_gain_primary(native_graph):
    cur,gen=native_graph
    sid=uuid4().hex
    old=dict(name='observed_speed',id='prior',args=dict(date='2012-04-17'))
    gen.side_effect=[_native_reply('',old),_native_reply('Readings found.')]
    prior=agent_web._ask_graph(cur,'Read April 17.',sid,'en','manual')['result_id']
    a=dict(name='observed_speed',id='a',args=dict(date='2012-04-18',sensor_id='717462',hours=[8,9],view='hourly'))
    b=dict(name=a['name'],id='b',args=dict(a['args'],hours=[9,10],view='none'))
    gen.side_effect=[_native_reply('',a,dict(a,id='a2'),b),_native_reply('Both intervals have valid readings.')]
    out=agent_web._ask_graph(cur,'Compare the two intervals.',sid,'en','manual',prior)
    state=agent_web._web_graph(cur).get_state({'configurable':{'thread_id':sid}}).values
    assert [m['tool_call_id'] for m in out['trace']['evidence']]==['a','a2','b']
    assert len(out['trace']['delivery']['published_messages'])==3
    assert (out.get('filters'),out.get('result_id') is None,state['active_result_id']==prior)==(None,True,True)

@pytest.mark.parametrize("key", ["week", ""])
def test_weekly_citation_selects_weekly_result(native_graph, key):
    cur,gen=native_graph
    p=dict(hours=[7,9],weekdays=[],include_dates=[],exclude_dates=[])
    week=dict(name='weekly_road_diagnosis',id=key,args=p)
    preview=dict(name='historical_forecast',id='preview',args=dict(horizon_min=30,view='card'))
    gen.side_effect=[_native_reply('',week,preview),_native_reply('Road ranking.'),_native_reply(json.dumps(dict(score=True,source=key,query=p)))]
    out=agent_web._ask_graph(cur,'Show road ranking.',uuid4().hex,'en','manual')
    d=out['trace']['delivery']
    assert (d['citation']['source'],d['ui_source'],out['tool'])==(key,key,'weekly_diagnosis')


def test_full_index_row_reuses_original_rank_scope_and_id(native_graph):
    from copy import deepcopy
    current, generate = native_graph
    sid = uuid4().hex
    generate.side_effect = [
        _native_reply("", dict(name="compare_periods", id="sample", args={})),
        _native_reply("Sensor change ranking."),
    ]
    board = agent_web._ask_graph(current, "Rank all sensors by weekly index change.", sid, "en", "manual")
    rid = board["result_id"]
    saved = deepcopy(agent_web._RESULT_STORE[rid])
    evidence = json.loads(board["trace"]["evidence"][0]["content"])
    assert (evidence["possible_pairs"], evidence["slot_minutes"], evidence["minimum_pair_coverage"]) == (672, 15, .8)
    omitted = evidence["below_pair_coverage"]
    assert sorted(r["valid_pairs"] for r in omitted) == [296, 296, 439, 443, 517]
    assert all(0 < r["coverage"] < evidence["minimum_pair_coverage"] for r in omitted)
    assert len(board["result"]["per_road"]) == 207
    assert len(board["result"]["ranking"]) == 202
    ninth = board["result"]["ranking"][8]
    assert (ninth["road_id"], ninth["n_valid_pairs"], ninth["mean_c_w1"]) == ("METR-717462", 671, 3.931)
    for position in (1, 2, 9, 202):
        item = board["result"]["ranking"][position - 1]
        generate.side_effect = [
            _native_reply("", dict(name="read_rank", id=f"row{position}", args={"position": position})),
            _native_reply(item["road_id"]),
        ]
        out = agent_web._ask_graph(current, f"Which sensor is number {position}?", sid, "en", "manual", rid)
        assert out["trace"]["tool_calls"] == [dict(name="read_rank", status="success")]
        assert out["result"]["items"] == [item]
        assert out["result_id"] == rid and not out["actions"] and not out["trace"]["query_executed"]
        assert agent_web._RESULT_STORE[rid] == saved

def test_archive_size_reaches_review_and_revision_without_a_tool_call(native_graph, monkeypatch):
    current, generate = native_graph
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", _structured_output)
    generate.side_effect = [
        _native_reply("Có 12 cảm biến."),
        _native_reply('{"supported":false,"unstated_assumptions":["archive size"]}'),
        _native_reply("Có 207 cảm biến."),
        _native_reply('{"supported":true,"unstated_assumptions":[]}')]
    out = agent_web._ask_graph(current, "Có bao nhiêu cảm biến?", uuid4().hex, "vi", "manual")
    assert not out["actions"] and not out["trace"]["tool_calls"]
    plan, judge, edit, recheck = generate.call_args_list
    expected = dict(archive_total=207, index_population=207)
    assert json.dumps(expected) in plan.args[0][0].content
    for call in (judge, recheck):
        text = call.args[0][-1].content
        assert json.loads(text.split("<context>")[1].split("</context>")[0])["dataset_sensors"] == expected
    assert json.loads(edit.args[0][-1].content)["evidence"]["dataset_sensors"] == expected
    assert out["answer"] == "Có 207 cảm biến."
