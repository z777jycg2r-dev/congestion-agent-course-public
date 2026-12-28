from unittest.mock import Mock
from types import SimpleNamespace
import pytest

from engine.turn_effects import finalize
from engine.intent_decision import decide
from engine.agent import TrafficAgent
from engine.adapters import from_metr_la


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
