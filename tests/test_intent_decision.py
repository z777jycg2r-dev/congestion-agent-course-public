"""Replay proposal/validation boundaries independently of model wording."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import turn_effects, unified_graph as graph
from engine.intent_decision import IntentDecision
from engine.query_scope import Scope


def state_for(plan, **changes):
    agent = SimpleNamespace(
        ds=SimpleNamespace(source="METR-LA"), llm=Mock(),
        tool_catalog={"dashboard_stats": {}, "daily_profile": {}, "visualize_map": {},
                      "retrieve_measures": {}},
        _local=SimpleNamespace(action_context=None), _map_date_params=Mock(return_value=None),
    )
    state = dict(agent=agent, scope=Scope(), signals={}, last={}, views={}, question="request",
                 plan=plan, attempts=1, lang="en")
    state.update(changes)
    return state


def test_route_is_committed_once_and_proposal_survives_parameter_normalization():
    proposal = dict(intent_type="query_tool", tool="visualize_map", params={"hour": "6"})
    state = state_for(proposal, messages=["stale"], jobs=["stale"])
    result = graph.validate(state)
    decision = result["decision"]
    assert isinstance(decision, IntentDecision)
    assert decision.proposal == proposal and proposal["params"]["hour"] == "6"
    assert decision.validated and decision.validated["params"]["hour"] == 6, decision.error
    result["validated"]["params"]["hour"] = 12
    assert decision.validated and decision.validated["params"]["hour"] == 6, decision.error
    assert graph.route_after_validate(dict(state, **result, output={"old": True})) == "execute"
    with pytest.raises(FrozenInstanceError):
        decision.route = "conversation"


@pytest.mark.parametrize("attempts, route", [(1, "repair_plan"), (2, "execute")])
def test_rejected_attempt_is_terminal_for_its_payload(attempts, route):
    proposal = dict(intent_type="query_tool", tool="private", response="private")
    result = graph.validate(state_for(proposal, attempts=attempts, validated={"intent_type": "chat"}))
    decision = result["decision"]
    assert decision.route == route and decision.error and decision.validated is None
    assert decision.reasons and "private" not in str(decision.trace())


@pytest.mark.parametrize("output", [None, "map"])
def test_rank_weekdays_survive_execution_binding_and_ignore_ordinal(output):
    params = dict(metric="day_rank", order="asc", select_n=1)
    if output:
        params["output"] = output
    scope = Scope(start="2012-04-01", end="2012-04-30", weekdays=(1, 4))
    state = state_for(dict(intent_type="query_tool", tool="dashboard_stats", params=params),
                      scope=scope, ordinal_date="2012-05-06")
    decision = graph.validate(state)["decision"]
    assert decision.route == "execute" and decision.error is None, decision.error
    assert "weekday_filter" in decision.reasons
    assert decision.validated["params"] == dict(params, date_from=scope.bounds[0],
        date_to=scope.bounds[1], weekdays=(1, 4), **({"question": "request"} if output else {}))
    assert "weekdays" not in decision.proposal["params"]


def test_ordinal_hourly_binding_is_final_before_execution():
    state = state_for(dict(intent_type="query_tool", tool="daily_profile", params={}),
                      question="逐时", ordinal_date="2012-05-06")
    decision = graph.validate(state)["decision"]
    assert decision.tool == "dashboard_stats" and "ordinal_hourly" in decision.reasons
    assert decision.validated["params"] == dict(metric="hourly", date="2012-05-06", date_from_ordinal=True)


def test_bound_read_ignores_memory_hint_but_preserves_boundary_and_operand_checks():
    state = state_for(dict(intent_type="query_tool", tool="analyze_result",
                           params={"view": "hours", "op": "max"}),
                      views={"hours": [{"value": 3}]}, signals={"memory_ask": True})
    assert graph.validate(state)["decision"].route == "read_result"
    for key in ("hard_refusal", "year_out", "unsupported_metric", "region_out", "realtime"):
        guarded = dict(state, signals=dict(state["signals"], **{key: True}))
        assert graph.validate(guarded)["decision"].error["code"] == "new_query_or_action_required"
    assert graph.validate(dict(state, views={}))["decision"].error["code"] == "view_unavailable"


def test_projection_requires_a_real_anchor_and_uses_lowered_format():
    state = state_for(dict(intent_type="structured_turn",
                           turn={"op": "reformat", "layout": {"style": "lines"}}),
                      previous_reply={"kind": "conversation", "answer": "prior"},
                      signals={"memory_ask": True})
    result = graph.validate(state)
    decision = result["decision"]
    assert (decision.intent, decision.route) == ("revise_reply", "conversation"), decision.error
    assert decision.proposal["intent_type"] == "structured_turn"
    assert decision.validated["format"] == "numbered"
    assert "reply_reformat" in decision.reasons
    state["plan"] = {"intent_type": "revise_reply"}
    assert graph.validate(dict(state, previous_reply={}))["decision"].error["code"] == "revision_conflict"
    state["plan"] = {"intent_type": "system_meta"}
    assert graph.validate(state)["decision"].error["code"] == "memory_facts_required"


def test_bound_card_read_is_distinct_from_stale_or_unbound_memory():
    command = dict(action="answer_from_context", arguments={})
    state = state_for(dict(intent_type="result_action", command=command),
                      signals={"memory_ask": True}, last={"result_id": "current"})
    state["agent"]._local.action_context = {"result_id": "current"}
    decision = graph.validate(state)["decision"]
    assert decision.intent == "result_action", decision.error
    assert decision.validated["command"]["arguments"] == {"result_id": "current"}
    state["agent"]._local.action_context = {"result_id": "other"}
    assert graph.validate(state)["decision"].error["code"] == "memory_facts_required"


def test_weekly_projection_wins_over_weak_memory_hint_and_cannot_emit_actions():
    state = state_for(dict(intent_type="knowledge"), signals={"memory_ask": True},
                      last={"tool": "weekly_diagnosis", "result": {"kind": "road_week"}})
    state["agent"].llm.chat_json.return_value = {"use": "analysis"}
    state.update(graph.validate(state))
    decision = state["decision"]
    assert decision.route == "road_decision" and decision.intent == "road_week"
    assert decision.reasons == ("weekly_evidence",)
    out = {"actions": [{"type": "open_map"}]}
    turn_effects.finalize(state, out)
    assert not out["actions"] and out["trace"]["decision"] == decision.trace()


def test_ranked_map_effect_uses_decided_query_even_if_plan_changes(monkeypatch):
    from engine.agent import TrafficAgent

    scope = Scope(start="2012-05-01", end="2012-05-07", weekdays=(5, 6))
    state = state_for(dict(intent_type="query_tool", tool="dashboard_stats",
                           params=dict(metric="day_rank", order="asc", select_n=1, output="map")),
                      scope=scope)
    state.update(graph.validate(state))
    agent = state["agent"]
    agent._unified_dispatch = TrafficAgent._unified_dispatch.__get__(agent)
    agent._unified_execute_query = TrafficAgent._unified_execute_query.__get__(agent)
    agent._unified_trace = TrafficAgent._unified_trace.__get__(agent)
    agent._ranked_day_map = Mock(return_value=dict(
        answer="data", via="day-map", trace={"query_executed": True},
        result=dict(kind="daily_speed_map", date="2012-05-05", available=True, show_map=True)))
    state.update(plan={"intent_type": "chat"}, validated=None)
    output = graph.execute(state)["output"]
    assert agent._ranked_day_map.call_args.args[1]["weekdays"] == (5, 6)
    grant = Mock(return_value=True)
    monkeypatch.setattr(turn_effects.action_plan, "authorized", grant)
    turn_effects.finalize(state, output)
    assert output["trace"]["decision"]["accepted_tool"] == "dashboard_stats"
    assert [a["type"] for a in output["actions"]] == ["open_map"]
    grant.assert_called_once()


def test_missing_turn_repairs_once_then_fails_closed():
    state = state_for({"intent_type": "structured_turn"})
    first = graph.validate(state)["decision"]
    assert first.route == "repair_plan" and first.error["code"] == "invalid_turn"
    final = graph.validate(dict(state, attempts=2))
    assert final["decision"].route == "present" and not final["decision"].validated
    assert final["output"]["trace"]["constraint_error"] == "invalid_turn"


def test_repair_timeout_clears_rejected_proposal(monkeypatch):
    state = state_for(dict(intent_type="query_tool", tool="private"))
    state.update(graph.validate(state))
    assert state["decision"].route == "repair_plan"
    monkeypatch.setattr(graph.intent_planner, "build_plan", Mock(side_effect=TimeoutError()))
    state.update(graph.repair_plan(state))
    state.update(graph.validate(state))
    decision = state["decision"]
    assert not state["plan"] and not decision.proposal and not decision.validated
    assert decision.error["fault_type"] == "timeout"
    assert not any(k.startswith("proposed") for k in decision.trace())


@pytest.mark.parametrize("action, arguments", [
    ("export_result", {"format": "csv"}), ("switch_view", {"target": "data"}),
])
def test_approved_snapshot_command_survives_decision(monkeypatch, action, arguments):
    state = state_for(dict(intent_type="result_action", command=dict(action=action, arguments=arguments)),
                      last=dict(tool="verified_query", result_id="r", snapshots=[{}], result={}))
    state["agent"]._local.action_context = {"result_id": "r"}
    monkeypatch.setattr(graph.action_plan, "authorized", Mock(return_value=True))
    state.update(graph.validate(state))
    command = state["decision"].validated["command"]
    assert state["confirmed_action"] == command["action"] == action
    assert arguments.items() <= command["arguments"].items()
    assert state["decision"].route == "execute"


def test_old_map_does_not_force_output_on_new_ranking():
    params = dict(metric="day_rank", order="desc", select_n=1)
    q = "四月平均车速最高的是哪一天？"
    state = state_for(dict(intent_type="query_tool", tool="dashboard_stats", params=params),
                      scope=Scope(start="2012-04-01", end="2012-04-30", rank_order="desc"),
                      signals={"question": q}, question=q, last={"result":{"kind":"daily_speed_map"}})
    state["agent"].describe_data = Mock(return_value="full dataset")
    assert "output=map" not in graph._checkpoint_profile(state)
    decision = graph.validate(state)["decision"]
    assert decision.tool == "dashboard_stats", decision.error
    assert "output" not in decision.validated["params"]


def test_unknown_compound_intent_gets_the_regular_schema_repair():
    decision = graph.validate(state_for({"intent_type":"composite"}))["decision"]
    assert decision.route == "repair_plan"
    assert decision.error["code"] == "unknown_intent"
    assert not decision.error.get("silent_fallback")
