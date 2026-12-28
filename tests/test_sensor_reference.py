"""Implicit single-site scopes must never be satisfied by network statistics."""
from unittest.mock import Mock

import pytest

from engine import query_scope
from engine.adapters import from_metr_la
from engine.agent import TrafficAgent


@pytest.fixture(scope="module")
def dataset():
    return from_metr_la("data/METR-LA.h5")


@pytest.fixture
def agent(dataset, monkeypatch):
    monkeypatch.delenv("SESSION_DB", raising=False)
    monkeypatch.delenv("REQUIRE_MODEL", raising=False)
    monkeypatch.setenv("UNIFIED_GRAPH", "1")
    return TrafficAgent(dataset, llm=Mock())


DAILY = {"intent_type": "query_tool", "tool": "query_traffic", "params": {}, "confidence": 0.99}
QUESTION = "2012-04-10 14:00–16:00 的均速和有效观测数？"


def road(agent, text):
    agent._remember_turn("selection", {
        "tool": "weekly_diagnosis", "result_id": "roads", "answer": text,
        "result": {"kind": "road_week", "road_context": {"selected": ["A"]},
                   "items": [{"name": "A", "site_ids": ["717462", "764858"]}]},
    })


@pytest.mark.parametrize("proposal", [
    DAILY,
    {"turn": {"op": "query", "change": {"metric": "speed", "group": "network", "day": "2012-04-10"}}},
    {"turn": {"op": "query", "change": {"metric": "speed", "sensor": "717462", "day": "2012-04-10"}}},
    None,
])
def test_unselected_members_do_not_authorize_a_measurement(agent, proposal):
    road(agent, "A")
    if proposal is None:
        agent.llm = None
    else:
        agent.llm.chat_json.return_value = proposal
    callback = Mock()
    out = agent.answer(QUESTION, on_exec=callback)
    assert out["result"]["needs_user"]
    assert out["trace"]["constraint_error"] == "subject"
    assert not out["trace"]["query_executed"] and not out.get("actions")
    assert out["result"]["speed_draft"]["date"] == "2012-04-10"
    assert list(out["result"]["speed_draft"]["hours_filter"]) == [14, 16]
    assert agent._last_get()["result_id"] == "roads"
    callback.assert_not_called()


@pytest.mark.parametrize("text", ["A 717462 764858", "A 888888", "A"])
def test_ambiguous_or_unverified_member(agent, text):
    road(agent, text)
    scope = query_scope.extract(QUESTION)
    assert scope.bind_population(QUESTION, agent._last_get(), history=agent._history()).issue == "subject"


def test_bound_reference_remains_local_and_explicit_queries_override(agent):
    agent.llm.chat_json.return_value = DAILY
    road(agent, "A 717462")
    scope = query_scope.extract(QUESTION)
    assert scope.bind_population(QUESTION, agent._last_get(), {"invalid_reference": True},
                                 agent._history()).issue == "subject"
    out = agent.answer(QUESTION)
    assert out["result"]["sensor_id"] == "717462"
    assert 0 < out["result"]["n_valid"] <= 24
    assert agent.answer(QUESTION, session_id="other")["result"]["sensor_id"] is None
    road(agent, "A")
    assert agent.answer("2012-04-10 全网均速")["result"]["sensor_id"] is None
    road(agent, "A")
    assert agent.answer("2012-04-10 测点764858的均速")["result"]["sensor_id"] == "764858"


@pytest.mark.parametrize("text", ["A", "A 717462"])
def test_population_binding_does_not_preempt_road_analysis(agent, text):
    from engine import unified_graph
    road(agent, text)
    q = "工作日从16点到18点重新按均速下降排一下"
    scope = query_scope.extract(q).bind_population(q, agent._last_get(), history=agent._history())
    assert scope.mean and not scope.issue and not scope.sensor_reference and not scope.sensor
    # Even when a date is present the road tool owns its own calendar.
    plan = {"intent_type":"road_week", "road":{"mode":"follow","operation":"inspect"}}
    state = dict(agent=agent, last=agent._last_get(), question=q, lang="zh", signals={},
                 scope=scope.model_copy(update={"sensor_reference":True, "issue":"subject"}),
                 plan=plan, attempts=1)
    assert unified_graph.validate(state)["decision"].route == "road_decision"


@pytest.mark.parametrize("example, source, revision, reread, expected", [
    ("717462", "a", "rev", True, "717462"),
    ("717462 764858", "a", "rev", True, None),
    ("769999", "a", "rev", True, None),
    ("717462", "older", "rev", True, None),
    ("717462", "a", "new", True, None),
    ("717462", "a", "rev", False, None),
])
def test_example_provenance_across_explanatory_read(agent, example, source, revision, reread, expected):
    for key, text in [("a", "A " + example), ("b", "One point cannot represent A.")]:
        agent._remember_turn("discussion", {
            "tool": "weekly_diagnosis", "result_id": key, "answer": text,
            "trace": {"source_result_id": source, "query_executed": key == "a" or not reread},
            "result": {"kind": "road_week", "road_revision": "rev" if key == "a" else revision,
                       "road_context": {"selected": ["A"], "sections": ["explain"]},
                       "items": [{"name": "A", "site_ids": ["717462", "764858"]}]},
        })
    bound = query_scope.extract(QUESTION).bind_population(QUESTION, agent._last_get(), history=agent._history())
    assert bound.sensor == expected
    assert bound.issue == (None if expected else "subject")


def test_generated_sensor_cannot_select_hidden_member(agent):
    from types import SimpleNamespace
    from engine.turns import check_bindings
    road(agent, "A")
    raw = query_scope.extract(QUESTION)
    with pytest.raises(ValueError, match="sensor"):
        check_bindings({"scope": raw, "last": agent._last_get(), "signals": {}},
                       SimpleNamespace(metric="speed", day=raw.start, hours=tuple(raw.hours),
                                       sensor="717462", sensors=()))
