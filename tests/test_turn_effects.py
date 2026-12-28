from unittest.mock import Mock
from types import SimpleNamespace
import pytest

from engine import control, query_scope, view_goal
from engine.turn_effects import finalize
from engine.intent_decision import decide
from engine.agent import TrafficAgent
from engine.adapters import from_metr_la


@pytest.mark.parametrize("question,candidate,action", [
    ("打开 2012 年 4 月 10 日 01:00 测点 717462 的单日地图。",
     dict(intent_type="view_goal", goal=dict(task="view", mode="execute", product="hourly_map")),
     dict(type="open_map", date="2012-04-10", hour=1, sensor_id="717462")),
    ("打开 2012 年 4 月 10 日 01:00 的全网地图。",
     dict(intent_type="structured_turn", turn=dict(op="query",
          change=dict(metric="speed", day="2012-04-10", hours=[1, 2], group="network"),
          ui=dict(mode="execute", target="map"))),
     dict(type="open_map", date="2012-04-10", hour=1)),
    ("打开 2012 年 4 月 10 日的全网看板。",
     dict(intent_type="view_goal", goal=dict(task="view", mode="execute", product="daily_dashboard")),
     dict(type="open_dashboard", date="2012-04-10")),
])
def test_committed_selection_only_releases_its_own_target(question, candidate, action):
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA", version="test"), llm=Mock())
    agent.llm.chat_json.return_value = dict(grant=action["type"])
    state = dict(agent=agent, question=question, lang="zh", scope=query_scope.extract(question),
                 signals={}, last={}, revision=1)
    bound = view_goal.bind(state, candidate, [])
    assert isinstance(bound["confirmed_action"], view_goal.Selection)
    bound["decision"] = decide(candidate, bound, 1, [])
    frame = control.TurnFrame.commit(state, bound)
    state["confirmed_action"] = action["type"]
    for change in ({}, dict(date="2012-04-11"), dict(date=None), dict(hour=2),
                   dict(hour=True), dict(hour=1.0), dict(sensor_id="717463"),
                   dict(type="open_dashboard" if action["type"] == "open_map" else "open_map"),
                   *[dict.fromkeys([key]) for key in ("hour", "sensor_id") if key in action]):
        command = dict(action, **change)
        out = dict(actions=[command], answer="ok", _data_answer="facts")
        finalize(frame.inputs(state, "publish"), out)
        assert out["trace"]["action_authorized"] is (not change)
        assert out["actions"] == ([] if change else [command])
        assert out["answer"] == ("facts" if change else "ok")
    assert agent.llm.chat_json.call_count == 1


@pytest.mark.parametrize(
    "intent",
    [
        "memory",
        "knowledge",
        "chat",
        "revise_reply",
        "road_week",
        "clarify",
        "refuse_out_of_scope",
    ],
)
def test_read_cannot_emit_an_action_even_with_a_stale_grant(intent):
    decision = decide({}, {"validated": {"intent_type": intent}}, 1, [])
    state = dict(decision=decision, confirmed_action="open_map", lang="en")
    out = dict(actions=[dict(type="open_map")], _data_answer="facts")
    finalize(state, out)
    assert (
        out["trace"]["effect_count"] == 0
        and not out["actions"]
        and out["answer"] == "facts"
    )


def test_outage_cannot_issue_map_grant_even_when_a_date_is_available():
    decision = decide({}, {"error": {"code": "planner_unavailable"}}, 1, [])
    state = dict(decision=decision, lang="en")
    out = dict(
        answer="facts",
        via="day-map",
        result=dict(
            kind="daily_speed_map", date="2012-05-01", available=True, show_map=True
        ),
    )
    finalize(state, out)
    assert not out["actions"] and not out["trace"]["action_authorized"]


def test_road_projection_can_refer_to_memory_without_reclassifying_the_domain():
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=Mock())
    agent.llm.chat_json.return_value = {
        "request": {
            "task": "road_week",
            "road": {"mode": "latest", "sections": ["ranking"]},
        }
    }
    result = agent.answer(
        "Compare declines in the last two weeks", session_id="projection"
    )["result"]
    agent.llm.chat_json.return_value = {
        "request": {
            "task": "road_week",
            "road": {
                "mode": "follow",
                "scope_intent": "inspect",
                "sections": ["ranking"],
                "delivery": {"form": "table"},
            },
        }
    }
    out = agent.answer("刚才那句用表格呈现", session_id="projection")
    assert out["result"]["kind"] == "road_week"
    assert not out["trace"]["query_executed"]
    assert out["result"]["items"] == result["items"]


def test_read_tool_cannot_change_page():
    accepted = {"intent_type": "query_tool", "tool": "analyze_result"}
    decision = decide(accepted, {"validated": accepted, "messages": [object()]}, 1, [])
    out = dict(actions=[dict(type="open_map")])
    finalize(dict(decision=decision, lang="vi", confirmed_action="open_map"), out)
    assert not out["actions"] and out["trace"]["decision"]["route"] == "read_result"
