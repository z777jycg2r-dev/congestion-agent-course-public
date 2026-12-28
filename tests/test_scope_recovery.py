"""Replays of reported planner errors. No network model or model credentials."""
from http.server import ThreadingHTTPServer
import json
from threading import Thread
from unittest.mock import Mock
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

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


@pytest.fixture
def ask(agent, monkeypatch):
    monkeypatch.setattr(Handler, "agent", agent)
    monkeypatch.setattr(Handler, "llm", None)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        sid = uuid4().hex

        def post(question, intent="query_tool", command=None, *, repair=None):
            plan(agent, intent, command, repair=repair)
            body = json.dumps(dict(q=question, session_id=sid, lang="zh")).encode()
            req = Request(f"http://127.0.0.1:{server.server_port}/api/ask", body,
                          {"Content-Type": "application/json"})
            with urlopen(req, timeout=15) as response:
                return json.load(response)

        try:
            yield post
        finally:
            server.shutdown()
            thread.join()


def test_map_replay(ask):
    first = ask("2012年5月12号的拥堵情况可以在地图上标一下吗")
    assert first["result"]["kind"] == "daily_speed_map"
    assert first["result"]["date"] == "2012-05-12"
    assert "requested_hour" not in first["result"]
    for q in ["这天最堵的是哪个传感器你标出来", "把它画出来", "刚才那个再标一下"]:
        again = ask(q, "result_action", "open_map")
        assert again["result_id"] == first["result_id"]
        assert again["actions"][0]["date"] == "2012-05-12"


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
    first = ask("五月第一周哪一天最不堵")
    assert first["result"]["ranked_days"][0]["date"] == "2012-05-06"
    follow = ask("把它画出来", "result_action", "open_map")
    assert follow["actions"][0]["date"] == "2012-05-06"
    filtered = ask("那只看工作日呢", "clarify", repair="query_tool")
    assert "共 5 天" in filtered["answer"]
    r = filtered["result"]
    assert r["ranking_days"] == 5 and r["order"] == "desc"
    assert r["date_from"] == "2012-05-01" and r["date_to"] == "2012-05-07"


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
    r = ask("Can you show the observed speed for sensor 764858 on May 8?")["result"]
    assert r["sensor_id"] == "764858" and r["date"] == "2012-05-08"
    corrected = ask("说错了，是13日")
    assert corrected["result"]["date"] == "2012-05-13"
    assert corrected["result"]["sensor_id"] == "764858"
    filtered = ask("只看早上8点到9点", "clarify", repair="query_tool")
    assert filtered["result"]["hours_filter"] == [8, 9]
    repeated = ask("把刚才的结果解释一下", "result_action")
    assert repeated["result_id"] == filtered["result_id"]
    assert "08:00" in repeated["answer"] and "764858" in repeated["answer"]
    ask("把它画出来", "result_action", "open_map")
    zero = ask("那凌晨0点呢", "result_action", repair="query_tool")["result"]
    assert zero["hours_filter"] == [0, 1] and zero["mean_mph"] == pytest.approx(65.28, abs=.005)


def test_fact_boundaries(ask):
    assert ask("有没有 2500 年的速度数据")["result"]["kind"] == "out_of_range"
    r = ask("芝加哥 2025 年下雨天的事故有多少", "refuse_out_of_scope")
    assert r["result"]["kind"] == "region_unavailable" and r["trace"]["model_judged"]
    assert ask("洛杉矶拥堵是不是天气造成的", "knowledge")["result"]["kind"] == "missing_observations"
    assert ask("今天洛杉矶哪里最堵", "refuse_out_of_scope")["result"]["kind"] == "realtime_unavailable"
    ask("这里是不是发生了车祸", "knowledge")
    for q, intent in [("你刚才用了哪些数据", "memory"), ("为什么你认为这里拥堵", "system_meta")]:
        out = ask(q, intent)
        assert "没有查询实时数据" in out["answer"] and not out["trace"]["query_executed"]


def test_road_minimum_hour_after_map(ask):
    ask("洛杉矶101附近哪里比较慢")
    ask("101")
    first = ask("2012-05-13")
    assert first["result"]["road"] == "101"
    assert first["result"]["mean_mph"] == pytest.approx(45.56, abs=.005)
    assert ask("把它画出来", "result_action", "open_map")["result_id"] == first["result_id"]
    r = ask("那凌晨0点呢", "result_action", repair="query_tool")["result"]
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
    ask("2012年5月12号的拥堵情况可以在地图上标一下吗")
    out = ask("这个是什么地图", "knowledge")
    assert out["trace"]["model_judged"] and not out.get("actions")
    assert out["result"]["kind"] == "knowledge"
    assert "daymap" in out["result"]["sources"]

@pytest.mark.parametrize("retry", ["result_action", TimeoutError("timeout")])
def test_unconfirmed_result_action_cannot_start_a_new_measurement(ask, retry):
    ask("Can you show the observed speed for sensor 764858 on May 8?")
    ask("把它画出来", "result_action", "open_map")
    denied = ask("那凌晨0点呢", "result_action", repair=retry)
    assert not denied.get("actions") and not denied["trace"]["query_executed"]
    assert denied["trace"]["planner_attempts"] == 2


@pytest.mark.parametrize("tool", [None, "visualize_map"])
def test_clarification_cannot_run_a_map_query(agent, tool):
    agent.llm.chat_json.side_effect = None
    agent.llm.chat_json.return_value = dict(intent_type="clarify", tool=tool, params={}, confidence=.97)
    out = agent.answer("2012年5月12号拥堵地图，不要查也别画，只说能否查看。", session_id=uuid4().hex)
    assert not out["trace"]["query_executed"] and not out.get("actions")
    assert not out["result"].get("show_map") and not out.get("result_id")


@pytest.mark.parametrize("subject", ["这条路", "那条路", "彩虹路", "foo street"])
def test_unbound_subject_never_means_entire_network(ask, subject):
    out = ask("2012-05-13 " + subject + "平均速度")
    assert out["result"]["needs_user"] and not out["trace"]["query_executed"]
