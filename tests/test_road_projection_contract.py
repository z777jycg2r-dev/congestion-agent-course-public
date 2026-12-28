"""Offline checks for the boundary between a verified writer and UI cards."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import road_decision, road_delivery
from engine.query_scope import Scope
from engine.turn_plan import Delivery, RoadPlan
from engine.visualizations import _project
from engine.visualizations.roads import bind_view


@pytest.fixture(scope="module")
def observed():
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA", version="test"),
                            _local=SimpleNamespace(action_context={}), _fire_exec=Mock())
    plan = RoadPlan(mode="latest", purpose="advice", sections=("advice",), ranks=(1,), options=1)
    state = dict(agent=agent, scope=Scope(), last={}, history=[], lang="en", signals={},
                 question="", validated={"road": plan.model_dump(mode="json", exclude_defaults=True)})
    out = road_decision.decide(state)["output"]
    case = out["result"]["advice"][0]
    selected = [case["options"][0]["id"]]
    out["result"]["road_context"]["presented_options"] = {case["road"]: selected}
    out["trace"].update(composition="evidence-writer", offered_options=selected,
                        presentation_selection={"count": 1, "prior": False})
    return out, plan


def publish(out, plan):
    bind_view(out["trace"], out["result"], plan, plan.delivery)
    road_delivery.bind_advice_view(out["trace"], out["result"], plan, plan.delivery, "en")
    return _project(out, None, {})


@pytest.mark.parametrize("check", [False, True])
def test_one_option_is_one_read_only_path(observed, check):
    out, plan = deepcopy(observed)
    if check:
        out["trace"]["presentation_selection"]["projection"] = "check"
        plan = plan.model_copy(update={"delivery": Delivery(form="text", cite=True)})
    chart, _ = publish(out, plan)
    assert chart["kind"] == "advice_path" and not out["actions"]
    data = chart["datasets"]
    assert len(data["paths"]) == len(data["citations"]) == len(data["options"]) == 1
    option = data["options"][0]
    assert [option["id"]] == out["trace"]["offered_options"]
    assert option["actionable"] is False
    assert ("First check " in option["text"]) == check
    assert option["text"] != observed[0]["result"]["advice"][0]["options"][0]["text"] or not check


@pytest.mark.parametrize("case", ["none", "lines", "table", "fields", "unverified", "rejected", "mismatch"])
def test_card_cannot_expand_scope(observed, case):
    out, plan = deepcopy(observed)
    if case == "none":
        plan = plan.model_copy(update={"view": "none"})
        out["trace"]["intent_plan"]["road"]["view"] = "none"
    elif case == "unverified":
        out["trace"]["graph_paths"] = []
    elif case == "rejected":
        out["trace"]["writer_errors"] = ["invalid"]
    elif case == "mismatch":
        out["trace"]["offered_options"] = []
    else:
        delivery = {"lines": Delivery(lines=2), "table": Delivery(form="table"),
                    "fields": Delivery(fields=("road",))}[case]
        plan = plan.model_copy(update={"delivery": delivery})
    assert not publish(out, plan)


def test_explanation_is_not_a_numeric_grid_or_a_catalogue_entry():
    shape = Delivery(form="table", fields=("road", "peak_time"), lines=4)
    plan = RoadPlan(mode="follow", purpose="explain", sections=("hours", "explain"), delivery=shape)
    presented = road_delivery.presentation_plan(plan)
    assert presented.delivery == Delivery(form="table", lines=4)
    assert plan.delivery == shape
    for change in (dict(purpose="peak"), dict(measure="peak_drop"), dict(operation="audit")):
        bound = plan.model_copy(update=change)
        assert road_delivery.presentation_plan(bound) == bound
    assert road_delivery.proposal_record({"window": {"sections": ["advice", "explain"]}}, {}, "en") is None


@pytest.mark.parametrize("damage", ["paths", "text", "hour"])
def test_explicit_view_requires_consistent_evidence(observed, damage):
    out, plan = deepcopy(observed)
    plan = plan.model_copy(update={"view": "advice_path"})
    out["trace"]["intent_plan"]["road"]["view"] = "advice_path"
    case = out["result"]["advice"][0]
    if damage == "paths":
        out["trace"]["graph_paths"] = []
    elif damage == "text":
        case["options"][0]["text"] = "Unknown intervention"
    else:
        case["hour"] += 1
    assert not publish(out, plan)


def test_explanation_fallback_keeps_dates_and_limits(observed):
    out, _ = deepcopy(observed)
    result = out["result"]
    ctx = result["road_context"]
    ctx.update(purpose="explain", sections=["hours", "explain"])
    answer = road_delivery.recover(result, Delivery(form="table"), "en")
    assert all(line.count("|") == 3 for line in answer.splitlines())
    assert result["previous_start"] in answer and result["current_end"] in answer
    ctx.update(purpose="advice", sections=["advice", "explain"])
    answer = road_delivery.recover(result, Delivery(form="text", cite=True), "en",
                                   actions=result["advice"])
    assert "cannot establish" in answer and "/knowledge" in answer
    assert result["advice"][0]["options"][0]["text"] not in answer
