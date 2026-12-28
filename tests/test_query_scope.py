"""Developer regression cases, not an independent language holdout."""
from unittest.mock import Mock
import pytest
from engine.agent import TrafficAgent
from engine.adapters import from_metr_la

@pytest.fixture(scope="module")
def agent():
    return TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=Mock())


def ask(agent, q, sid=None, fault=False, **params):
    def plan(*args, **kwargs):
        if fault:
            raise TimeoutError("injected timeout")
        return dict(intent_type="query_tool", tool="dashboard_stats", confidence=.99, params=dict(params))
    agent.llm.chat_json.side_effect = plan
    return agent.answer(q, session_id=sid or q)


RANK = dict(metric="day_rank", output="map", select_n=1, order="desc",
            date_from="2012-03-01", date_to="2012-06-27")
DAILY = dict(metric="daily", date="2012-05-12")


@pytest.mark.parametrize("q,count,expected", [
    ("最畅通的一天，画地图", 119, "2012-05-28"),
    ("五月份最畅通的一天，画地图", 31, "2012-05-28"),
    ("只看周末，最畅通的一天画地图", 34, "weekend"),
    ("Show the least congested day in April on the map", 30, "2012-04"),
    ("2012-05-01到2012-05-07最畅通的一天，画地图", 7, "2012-05-06")])
def test_rank_scope(agent, q, count, expected):
    from datetime import date
    out = ask(agent, q, **RANK)
    r = out["result"]
    assert r["kind"] == "daily_speed_map"
    assert r["ranking_days"] == count
    assert r["date"] == r["ranked_days"][0]["date"]
    if expected == "weekend":
        assert date.fromisoformat(r["date"]).weekday() >= 5
    else:
        assert r["date"].startswith(expected)


@pytest.mark.parametrize("q,mean", [
    ("2012-05-13全网平均速度", 62.6899),
    ("5月12日早上8点到9点的平均速度", 63.559),
    ("5月12日传感器764858的平均速度", 54.2331)])
def test_stale_model_params(agent, q, mean):
    r = ask(agent, q, **DAILY)["result"]
    assert r["mean_mph"] == pytest.approx(mean, abs=.0001)


def test_correction(agent):
    ask(agent, "看5月12日全网平均速度", "correction", **DAILY)
    r = ask(agent, "不对，我说的是5月13日全网平均速度", "correction", **DAILY)["result"]
    assert r["date"] == "2012-05-13"


def test_road_choice(agent):
    r = ask(agent, "5月12日101高速的平均速度", "road-scope", **DAILY)["result"]
    assert "101" in r["road_search"]["choices"]
    r = ask(agent, "101", "road-scope", **DAILY)["result"]
    assert r["road"] == "101" and r["mean_mph"] == pytest.approx(60.5012, abs=.0001)


@pytest.mark.parametrize("q", ["上周最畅通的一天，画地图", "2012-05-32最畅通的一天画地图",
                               "5月12日早上8:30到9:30的平均速度"])
def test_unresolved(agent, q):
    out = ask(agent, q, **(DAILY if "平均" in q else RANK))
    assert not out["trace"].get("query_executed")
    assert out["result"].get("needs_user")


@pytest.mark.parametrize("fault", [True, False])
def test_no_unbounded_fallback(agent, fault):
    out = ask(agent, "5月1日到5月7日最畅通的一天画地图", fault=fault,
              **dict(RANK, order="asc"))
    assert not out["trace"].get("query_executed")
    assert not out["result"].get("ranked_days")


def test_unavailable_planner_cannot_broaden_hour(agent):
    r = ask(agent, "5月12日早上8点到9点全网平均速度", fault=True)
    assert r["trace"]["model_judged"] is False
    assert not r["trace"]["query_executed"]


def test_fixed_window_respects_calendar():
    from engine import dashboard_data
    r = dashboard_data.query(metric="window", pick="lowest", window_days=3,
                             date_from="2012-04-01", date_to="2012-04-07")
    assert "2012-04-01" <= r["date_from"] <= r["date_to"] <= "2012-04-07"


def test_prompt_respects_catalog():
    from engine.intent_planner import build_plan
    client = Mock()
    client.chat_json.return_value = {"intent_type":"clarify"}
    build_plan(client, "hi", {"dashboard_stats":"daily"})
    prompt = client.chat_json.call_args.args[0][0]["content"]
    assert "只提供洛杉矶" in prompt and "可查的 query_tool（chicago_query）" not in prompt


def test_required_model_offline_uses_same_failure_contract(monkeypatch, agent):
    monkeypatch.setenv("REQUIRE_MODEL", "1")
    a = TrafficAgent(agent.ds)
    unavailable = a.answer("2012年5月12号拥堵地图", session_id="isolated")
    assert not unavailable["trace"]["query_executed"] and not unavailable.get("actions")
    assert unavailable["trace"]["fault_type"] == "not_configured"
    r = a.answer("你没有上下文吗", session_id="isolated")
    assert r["result"]["kind"] == "memory_facts" and "2012-05-12" not in r["answer"]
    assert not r["trace"]["model_judged"] and r["trace"]["fault_type"] == "not_configured"
    r = a.answer("上周最畅通的一天，画地图", session_id="isolated")
    assert not r["trace"]["query_executed"]
