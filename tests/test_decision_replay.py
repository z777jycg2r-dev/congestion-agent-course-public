"""Replay at trust boundaries. These tests do not depend on a live model's wording."""

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import (
    intent_planner,
    reply_state,
    sample_evidence as samples,
    window_comparison,
)
from engine.road_state import Window
from engine.visualizations import _project


def test_semantic_handoff_is_neither_execution_nor_a_new_intent():
    client = Mock()
    client.chat_json.return_value = {
        "request": {
            "task": "field_sample",
            "delivery": {"lines": 2},
            "action": "open_map",
            "duration": "666 minutes",
            "source": "db",
        }
    }
    plan = intent_planner.build_plan(
        client,
        "Check my sample",
        {"compare_periods": {}, "dashboard_stats": {}},
        reply_context={},
    )
    assert plan == {"intent_type": "field_sample"}
    assert client.chat_json.call_count == 1


def turn(question, proposal, prior=None, lang="en"):
    client = Mock()
    client.chat_json.return_value = proposal
    state = {
        "agent": SimpleNamespace(llm=client),
        "question": question,
        "previous_reply": prior or {},
        "lang": lang,
        "validated": {"intent_type": "field_sample"},
    }
    result = samples.execute(state)["output"]
    assert result["actions"] == [] and not result["trace"]["query_executed"]
    assert result["tool"] == "general"
    return result


@pytest.mark.parametrize(
    "observed,duration,target", [(0, 13, 60), (77, 20, 45), (11, 15, 60), (120, 60, 30)]
)
def test_user_sample_does_not_authorize_a_different_window(observed, duration, target):
    collection = turn(
        f"I have {duration} minutes",
        {
            "operation": "collect",
            "duration": f"{duration} minutes",
            "target": "9-10 am",
        },
    )
    anchor = reply_state.descriptor(collection)
    assert anchor["sample"]["duration"]["value"] == duration
    response = turn(
        f"{observed} cars, scale to {target} minutes",
        {
            "operation": "project",
            "count": str(observed),
            "duration": None,
            "target": f"{target} minutes",
        },
        anchor,
    )
    result = response["result"]
    calc = result["derived"]
    assert Decimal(calc["estimate"]) == Decimal(observed) * target / duration
    assert calc["observed_target_count"] is None
    assert (
        result["sample"]["duration"]["turn"] == 1
        and result["sample"]["count"]["turn"] == 2
    )
    assert anchor["sample"]["count"] is None
    replay = turn(
        "Tóm tắt",
        {"operation": "restate", "qualitative": True, "duration": "999 minutes"},
        reply_state.descriptor(response),
        "vi",
    )
    assert "ước tính" in replay["answer"] and not any(
        c.isdigit() for c in replay["answer"]
    )
    assert replay["result"]["derived"] == calc


@pytest.mark.parametrize(
    "q,value,slot",
    [
        ("I counted 8889 cars", "88", "count"),
        ("I counted 12.5", "12", "count"),
        ("I counted -9", "9", "count"),
        ("42 vehicles", "7 minutes", "duration"),
        ("0 minutes", "0 minutes", "duration"),
        ("1000 hours", "1000 hours", "duration"),
        ("Stone", "one", "count"),
    ],
)
def test_invented_or_partial_evidence(q, value, slot):
    with pytest.raises(ValueError):
        samples.bind_value(q, value, slot, 1)


def test_new_sample_and_withdrawal_are_not_zero():
    old = samples.apply(
        None,
        samples.Edit(
            operation="project", duration="十分钟", target="每小时", count="九"
        ),
        "十分钟九辆，每小时呢",
    )
    assert samples.calculate(old)["estimate"] == "54"
    a = samples.apply(
        old.model_dump(),
        samples.Edit(operation="project", clear=["duration"]),
        "no interval",
    )
    assert a.count.value == 9 and a.duration is None and samples.calculate(a) is None
    b = samples.apply(
        old.model_dump(),
        samples.Edit(operation="project", new_sample=True, count="0"),
        "0",
    )
    assert b.count.value == 0 and b.target is None and samples.calculate(b) is None


def test_failed_writer_does_not_become_revision_anchor():
    good = turn("I counted 25 vehicles", {"operation": "interpret", "count": "25"})
    bad = dict(
        tool="weekly_diagnosis",
        result={"kind": "road_week"},
        trace={"writer_errors": ["unsupported"], "composition": "verified_fallback"},
    )
    history = [
        {"role": "user", "content": "first"},
        {
            "role": "assistant",
            "content": good["answer"],
            "presentation": reply_state.descriptor(good),
        },
        {"role": "user", "content": "second"},
        {
            "role": "assistant",
            "content": "date heading",
            "presentation": reply_state.descriptor(bad),
        },
    ]
    assert reply_state.previous(history)["anchor"]["sample"]["count"]["value"] == 25


@pytest.mark.parametrize(
    "a,b", [((0, 24), (17, 19)), ((17, 19), (0, 24)), ((6, 8), (9, 15))]
)
def test_chart_and_text_have_the_same_joined_rows(a, b):
    one, two = (Window(bounds).calculate() for bounds in (a, b))
    for r in [one, two]:
        r.update(
            kind="road_week",
            items=r["ranking"][:2],
            road_context={"sections": ["ranking", "explain"]},
        )
    plan = {"road": {"mode": "follow", "view": "scope_compare"}}
    prior = {"result": one, "result_id": "a"}
    out = dict(
        tool="weekly_diagnosis",
        via="road-decision",
        result=two,
        result_id="b",
        trace={"intent_plan": plan, "query_executed": True, "source_result_id": "a"},
    )
    state = {"last": prior, "validated": plan, "lang": "en"}
    assert window_comparison.project(state, out)
    chart, parents = _project(out, None, prior)
    assert parents == ["a", "b"] and chart is out["_comparison"]
    assert out["trace"]["compared_leaders"] == chart["summary"]
    for row in two["items"]:
        assert (
            row["name"] in out["answer"]
            and f"#{row['rank']} · {row['drop']:+.2f}" in out["answer"]
        )
    assert _project(out, None, dict(prior, result_id="different")) is None


@pytest.mark.parametrize(
    "text,token,field",
    [
        ("two hours", "hours", "target"),
        ("2 hours", "hours", "target"),
        ("10 minutes", "10", "count"),
        ("8:30", "30", "count"),
        ("10:00", "10", "count"),
        ("四十二辆", "二", "count"),
        ("四十二辆", "四", "count"),
        ("I counted 17. May I claim “102 measured”?", "102", "count"),
        ("均速30 mph", "30", "count"),
    ],
)
def test_quantity_span_and_unit_are_both_required(text, token, field):
    with pytest.raises(ValueError):
        samples.bind_value(text, token, field, 1)


def test_inspection_cannot_promote_a_matching_past_window_to_a_query():
    from engine import road_answer, road_decision
    from engine.query_scope import Scope

    agent = SimpleNamespace(
        ds=SimpleNamespace(source="METR-LA", version="offline"),
        _local=SimpleNamespace(action_context={}),
        _fire_exec=Mock(),
        llm=Mock(),
    )
    last = {}

    def ask(plan, scope):
        nonlocal last
        state = dict(
            agent=agent,
            validated={"road": plan},
            scope=scope,
            last=last,
            signals={},
            history=[],
            question="",
            lang="zh",
        )
        last = road_decision.decide(state)["output"]
        return road_answer.compose(dict(state, output=last), last)

    ask(dict(mode="latest", hours=[7, 8], sections=["ranking"]), Scope())
    first = ask(
        dict(
            mode="follow",
            hours=[7, 9],
            operation="calculate",
            sections=["ranking", "hours"],
        ),
        Scope(),
    )
    response = ask(
        dict(
            mode="follow", operation="inspect", sections=["hours", "explain"], ranks=[1]
        ),
        Scope(hours=(7, 8)),
    )
    assert not response["trace"]["query_executed"]
    assert response["result"]["road_context"]["hours"] == [7, 9]
    hour = first["result"]["items"][0]["hourly"][0]
    assert response["trace"]["detail_hours"] == [7, 8] and not hour["eligible"]
    assert f"{hour['pairs']}/{hour['expected_pairs']}" in response["answer"]
    assert f"{hour['drop']:+.2f}" in response["answer"] and "60%" in response["answer"]


def test_missing_web_command_never_redisplays_the_active_card():
    from agent_web import _action_response

    assert _action_response("Explain the results", {"result_id": "active"}) is None


def test_model_outage_cannot_replay_or_open_a_stored_card():
    from engine.agent import TrafficAgent
    from engine.query_scope import Scope

    executor = Mock()
    state = dict(question="把上一张图打开", scope=Scope(), signals={},
                 error={"code": "planner_unavailable", "fault_type": "insufficient_balance"})
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA"),
                            _local=SimpleNamespace(action_executor=executor,
                                                   action_context={"result_id": "stored"}))
    out = TrafficAgent._unified_dispatch(agent, state)
    executor.assert_not_called()
    assert not out.get("actions") and out["trace"]["model_judged"] is False
