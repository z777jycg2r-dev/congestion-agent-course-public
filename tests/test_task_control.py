import pytest

from engine.intent_decision import IntentDecision
from engine.task_control import BoundTask, context_for_planner, execute_road
from engine.turn_plan import Request


def bind(**spec):
    raw = dict(mode="follow", **spec)
    candidate = Request.model_validate(dict(task="road_week", road=raw)).complete("")
    return BoundTask.bind(IntentDecision("road_decision", (), {}, candidate, None), 5)


@pytest.mark.parametrize("purpose,changes,operation", [
    ("sensitivity", {"exclude_dates": ["2012-06-16"]}, "preview"),
    ("peak", {}, "inspect"),
    ("rank", {"weekdays": []}, "calculate"),
    ("relation", {}, "inspect"),
    ("subset", {"hours": [3, 5]}, "audit"),
])
def test_semantic_outcome_controls_operation(purpose, changes, operation):
    b = bind(purpose=purpose, operation="audit", **changes)
    assert b.road.operation == b.trace()["operation"] == operation
    with pytest.raises(RuntimeError, match="stale"):
        execute_road(dict(bound_task=b, revision=6))


@pytest.mark.parametrize("args", [
    dict(purpose="subset", exclude_dates=["2012-06-17"]),
    dict(purpose="relation", hours=[3, 6]),
    dict(purpose="rewrite", weekdays=[]),
    dict(purpose="subset", delivery={"fields": ["peak_time"]}),
])
def test_no_silent_scope_loss(args):
    with pytest.raises(ValueError):
        bind(**args)


def test_projection_does_not_change_evidence_owner():
    task = bind(purpose="rewrite", delivery={"form": "table"})
    assert task.source == "visible_reply" and task.road.delivery.form == "table"
    task = bind(purpose="rank", delivery={"fields": ["road", "peak_time"]})
    assert task.projection == ("road", "peak_time")
    assert "hours" in task.road.sections
    assert bind(operation="inspect").operation == "inspect"


def test_prior_authority_and_layout_are_not_context():
    state = {"hours":[0, 24], "view":"auto", "operation":"calculate",
             "delivery":{"form":"text"}, "audit":{"hours":[8,9], "view":"auto"}}
    assert context_for_planner(state) == {"hours":[0,24], "subset":{"hours":[8,9]}}


def test_open_obligations_are_not_projected_away():
    task = bind(purpose="compare", requirements=["compare the sample populations"],
                delivery={"form":"table", "fields":["window_drop"]})
    assert task.road.requirements and "explain" in task.road.sections
    assert task.road.delivery.form == "table"
    assert not task.projection
    assert task.trace()["requirements"] == 1


def test_counted_lines_are_not_single_values():
    for form in ("line", "value"):
        task = bind(purpose="peak", delivery={"form":form, "lines":3})
        assert task.road.delivery.form == "text"
        assert task.road.delivery.lines == 3


def test_visual_preference_has_one_canonical_owner():
    b = bind(purpose="rank", delivery={"view":"none"})
    assert b.road.view == "none"
    with pytest.raises(ValueError):
        bind(purpose="rank", view="road_coverage", delivery={"view":"none"})


def test_parent_average_cannot_supply_an_individual_date_pair():
    with pytest.raises(ValueError):
        bind(purpose="peak", delivery={"fields":["date_pair","previous"]})


@pytest.mark.parametrize(("scope","params","tool"), (
    ("inspect", {"sections":["hours","explain"]}, "inspect"),
    ("calculate", {"hours":[12,16], "sections":["ranking"]}, "calculate"),
    ("audit", {"hours":[13,14], "include_dates":["2012-06-15"]}, "audit"),
    ("preview", {"exclude_dates":["2012-06-26"]}, "preview"),
    ("relation", {"sections":["explain"]}, "inspect"),
))
def test_population_intent_is_compiled_only_once(scope,params,tool):
    b = bind(scope_intent=scope, **params)
    assert b.operation == tool
    assert not hasattr(b.road, "scope_intent")
    assert set(params.get("sections", [])) <= set(b.road.sections)


@pytest.mark.parametrize("params", [dict(hours=[2,5]),dict(operation="audit"),dict(purpose="rank")])
def test_observation_scope_conflict_cannot_activate_tool(params):
    with pytest.raises(ValueError):
        bind(scope_intent="inspect", **params)
