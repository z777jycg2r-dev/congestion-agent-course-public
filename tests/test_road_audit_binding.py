"""Exercise typed road plans against local evidence without a model or server."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import road_answer, road_decision
from engine.query_scope import Scope
from engine.road_state import Window
from engine.turn_plan import Request, RoadPlan
from engine.weekly_diagnosis import audit_pairs


def execute(road, *, last=None, question="", delivery=None, context=None):
    agent = SimpleNamespace(
        ds=SimpleNamespace(source="METR-LA", version="v"),
        _local=SimpleNamespace(action_context=context),
        llm=Mock(), _fire_exec=Mock(),
    )
    request = Request.model_validate(dict(task="road_week", road=road, delivery=delivery or {}))
    state = dict(agent=agent, last=last or {}, question=question, lang="en", signals={},
                 scope=Scope(), validated=request.complete(question))
    output = road_decision.decide(state)["output"]
    if output["result"]["kind"] == "road_week":
        output = road_answer.compose(state, output)
    assert not output["actions"]
    assert not agent.llm.mock_calls
    return output


@pytest.fixture
def prior():
    out = execute(dict(mode="latest", hours=[7, 11], sections=["ranking"],
                       exclude_dates=["2012-06-21"], limit=2), delivery={"form": "table"})
    return {key: out[key] for key in ("tool", "result", "result_id")}


def test_audit_uses_each_station_hour_once_and_keeps_calendar(prior):
    row = next(r for r in prior["result"]["ranking"] if len(r["site_ids"]) >= 2)
    a, b = row["site_ids"][:2]
    samples = [dict(sensor=a, day="2012-06-15", hour=8),
               dict(sensor=a, day="2012-06-22", hour=8),
               dict(sensor=b, day="2012-06-21", hour=9)]
    road = dict(mode="follow", operation="audit", names=[row["name"]],
                samples=samples, sections=["explain"])
    out = execute(road, last=prior, question=f"{a} {b}", delivery={"form": "text"})
    result = out["result"]
    assert result["kind"] == "sample_audit" and result["preview"]
    assert result["items"] == audit_pairs(samples[::2], start_hour=7, end_hour=11,
                                          exclude_dates=["2012-06-21"])
    assert not result["items"][1]["eligible"]
    assert "equal weight" in out["answer"]
    assert out["trace"]["source_result_id"] == prior["result_id"]


def test_sample_audit_rejects_mismatched_road_or_card(prior):
    first, other = prior["result"]["items"]
    sensor = first["site_ids"][0]
    road = dict(mode="follow", operation="audit", samples=[
        dict(sensor=sensor, day="2012-06-22", hour=8)])
    for name, context, reason in [
        (other["name"], None, "name"),
        (first["name"], {"result_id": "stale"}, "missing_parent"),
        (first["name"], {"invalid_reference": True}, "missing_parent"),
    ]:
        out = execute(dict(road, names=[name]), last=prior, question=sensor, context=context)
        assert out["result"]["reason"] == reason and not out["trace"]["query_executed"]


@pytest.mark.parametrize("extra", [dict(hours=[1, 4]), dict(exclude_dates=[]), dict(ranks=[1])])
def test_samples_cannot_change_scope_or_select_ranks(extra):
    with pytest.raises(ValueError):
        RoadPlan(mode="follow", operation="audit", samples=[
            dict(sensor="123456", day="2012-06-21", hour=8)], **extra)


def test_calendar_reset_ranks_by_window_loss_without_writer(prior):
    road = dict(mode="follow", operation="calculate", weekdays=[0, 1, 2, 3, 4],
                exclude_dates=[], focus="all", sections=["ranking"], measure="window_drop")
    out = execute(road, last=prior, delivery={"form": "table"})
    expected = Window(hours=(7, 11), weekdays=tuple(range(5))).calculate()
    result = out["result"]
    assert result["items"] == expected["ranking"][:2]
    assert "2012-06-21" in result["current_dates"] and len(result["current_dates"]) == 5
    assert out["trace"]["composition"] == "verified_table"
    for row in result["items"]:
        assert row["name"] in out["answer"] and f"{row['drop']:.2f}" in out["answer"]


def test_scalar_and_comparison_measures_are_preserved():
    for measure, form in [("window_drop", "value"), ("peak_gap", "table"), ("window_gap", "table")]:
        plan = RoadPlan(mode="follow", sections=["ranking"], measure=measure, delivery={"form": form})
        assert plan.measure == measure
