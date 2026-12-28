"""Read-only map questions and dated view goals share a planner, not permissions."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from engine import query_scope, turns, view_goal
from engine.adapters import from_metr_la
from engine.agent import TrafficAgent


def goal(mode="ask", source="explicit", product="hourly_map"):
    return {"task": "view", "product": product, "mode": mode, "source": source}


@pytest.fixture(scope="module")
def weekly():
    model = Mock()
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=model)
    sid = uuid4().hex
    model.chat_json.return_value = {
        "request": {
            "task": "road_week",
            "road": {"mode": "latest", "sections": ["ranking"]},
        }
    }
    out = agent.answer("给出最近两周的道路降速排名", session_id=sid)
    assert len(out["result"]["ranking"]) >= 2
    return agent, sid, agent.session_snapshot(sid)["last"]


def test_planned_question_keeps_ranking_but_never_authorizes_navigation(weekly):
    agent, sid, parent = weekly
    first, second = parent["result"]["ranking"][:2]
    model = agent.llm
    model.chat_json.reset_mock()
    model.chat_json.side_effect = [
        {"request": goal()},
        {"request": goal("execute", "consultation")},
        {"request": goal()},
    ]
    execute = Mock()
    out = agent.answer(
        "周榜第2名可以直接标在图上吗？请说明图层能力。", session_id=sid, on_exec=execute
    )
    assert out["result"]["field"] == "weekly_map_scope"
    assert second["name"] in out["answer"] and first["name"] not in out["answer"]
    assert str(second["sites"]) in out["answer"] and "不能" in out["answer"]
    assert out["trace"]["source_result_id"] == parent["result_id"]
    assert out["trace"]["road_ranks"] == [2]
    assert out["trace"]["decision"]["accepted_intent"] == "view_goal"
    assert not out["actions"] and not out["trace"]["query_executed"]
    last = agent.session_snapshot(sid)["last"]
    assert last["result_id"] == parent["result_id"]
    assert last["result"]["ranking"] == parent["result"]["ranking"]
    assert "consultation" not in last
    denied = agent.answer("按那次咨询打开", session_id=sid, on_exec=execute)
    assert (
        not denied["actions"] and denied["trace"]["constraint_error"] == "unbound_view"
    )
    dated = agent.answer(
        "能看2012年5月4日15:00的实测地图吗？", session_id=sid, on_exec=execute
    )
    assert dated["result"]["field"] == "hourly_map" and not dated["actions"]
    assert "2012-05-04 15:00" in dated["answer"]
    assert agent.session_snapshot(sid)["last"]["consultation"]["hour"] == 15
    execute.assert_not_called()
    assert model.chat_json.call_count == 3


def bind(weekly, question, *, request=None, context=None, changes=None):
    agent, _, parent = weekly
    last = deepcopy(parent)
    last.update(changes or {})
    local = SimpleNamespace(action_context=context)
    state = {
        "question": question,
        "agent": SimpleNamespace(ds=agent.ds, _local=local),
        "signals": {},
        "lang": "en",
        "scope": query_scope.extract(question),
        "last": last,
    }
    proposal = {"intent_type": "view_goal", "goal": request or goal()}
    result = view_goal.bind(state, proposal, [])
    assert not result.get("confirmed_action")
    if "turn" in result:
        assert result["turn"].ui.mode == "ask"
        return turns.process(state, result["turn"])
    return result["output"]


def test_named_and_multiple_groups(weekly):
    first, second = weekly[2]["result"]["ranking"][:2]
    named = bind(weekly, f"Can I plot {first['name']} on the map?")
    assert named["trace"]["road_ranks"] == [1]
    assert second["name"] not in named["answer"]
    both = bind(weekly, "能同时把第2名和第1名投到图上吗？")
    assert both["trace"]["road_ranks"] == [2, 1]
    assert not both["actions"] and not named["actions"]


@pytest.mark.parametrize(
    "question,kw",
    [
        ("第1条能看吗？", {"request": goal("execute")}),
        ("第1条能看吗？", {"request": goal(product="daily_dashboard")}),
        ("第1条能看吗？", {"request": goal(source="consultation")}),
        ("第1条能看吗？", {"context": {"invalid_reference": True}}),
        ("第1条能看吗？", {"context": {"result_id": "wrong"}}),
        ("第1条能看吗？", {"changes": {"road_unresolved": True}}),
        ("第1条能看吗？", {"changes": {"displayed_result_id": "preview"}}),
        ("第99条能看吗？", {}),
        ("第1条在5月4日15:00能看吗？", {}),
        ("测点700001能上地图吗？", {}),
    ],
)
def test_never_substitute_a_weekly_answer_or_action(weekly, question, kw):
    out = bind(weekly, question, **kw)
    assert not out["actions"] and not out["trace"]["query_executed"]
    assert out["result"]["needs_user"]
    assert all(x["name"] not in out["answer"] for x in weekly[2]["result"]["ranking"])
