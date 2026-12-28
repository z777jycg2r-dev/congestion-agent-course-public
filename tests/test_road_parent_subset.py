"""Independent child audits, parent reads, and strict offline projections."""
from copy import deepcopy
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from engine import evidence_scope, road_decision, road_delivery
from engine.query_scope import Scope
from engine.session_state import SessionState
from engine.turn_plan import Request, Delivery


def execute(session, purpose, *, question="", **params):
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA", version="local"),
                            _local=SimpleNamespace(), _fire_exec=Mock(), llm=Mock())
    request = Request(task="road_week", road=dict(mode="follow" if session.last else "latest",
                                                 purpose=purpose, **params))
    state = dict(agent=agent, last=session.last, lang="en", scope=Scope(), signals={},
                 question=question, validated=request.complete(question))
    out = road_decision.decide(state)["output"]
    assert not out["actions"] and not agent.llm.mock_calls
    session.remember(question, out, out["trace"].get("effective_params", {}), False)
    return out


@pytest.fixture
def parent():
    session = SessionState()
    result = execute(session, "rank", hours=[19, 21])["result"]
    road = result["ranking"][0]
    peak = road["peak"]
    day = next(d for d in peak["daily"] if d["drop"] < 0)
    return session, road, day, [peak["hour"], peak["hour"]+1]


def test_peak_day_strict_fields_then_relation_then_parent(parent):
    session, road, day, hours = parent
    saved = deepcopy(session.last["result"]["ranking"])
    fields = ["date_pair", "interval", "previous", "current"]
    with patch.object(evidence_scope, "_paired_hours", side_effect=AssertionError):
        out = execute(session, "subset", ranks=[1], hours=hours, snapshot_only=True,
                      include_dates=[day["previous_date"]], delivery=dict(form="text", fields=fields))
    assert out["result"]["origin"] == "snapshot" and not out["trace"]["query_executed"]
    assert out["answer"] == (
        f"{day['previous_date']} → {day['current_date']} · {hours[0]:02}:00–{hours[1]:02}:00 · "
        f"{day['previous']:.2f} mph · {day['current']:.2f} mph")
    assert out["trace"]["delivery_fields"] == fields
    assert session.last["result"]["ranking"] == saved
    relation = execute(session, "relation")
    ctx = relation["result"]["road_context"]
    assert not relation["trace"]["query_executed"] and ctx["purpose"] == "relation"
    assert ctx["audit"]["observations"][road["name"]]["days_down"] == 0
    assert ctx["relation"]["child_pairs"] == [[day["previous_date"], day["current_date"]]]
    stats = ctx["relation"]["parents"][road["name"]]
    assert stats["basis"] == "peak" and stats["days_down"] == road["peak"]["days_down"]
    assert stats["days_up"] == 1 and stats["days_total"] == 7
    peak = execute(session, "peak", ranks=[1])["result"]
    assert "audit" not in peak["road_context"]
    assert peak["items"][0]["peak"] == road["peak"]


@pytest.mark.parametrize("form", ["table", "line", "text"])
def test_changed_hour_uses_own_sites_and_respects_shape(parent, form):
    session, road, day, hours = parent
    plan = dict(ranks=[1], hours=hours, include_dates=[day["current_date"]],
                delivery=dict(form=form, fields=["current","previous"]))
    out = execute(deepcopy(session), "subset", **plan)
    with patch.object(evidence_scope, "_project_days", return_value=None):
        measured = execute(session, "subset", **plan)
    assert measured["result"]["origin"] == "measurement"
    assert out["result"]["items"][0]["sensors"] == measured["result"]["items"][0]["sensors"]
    assert out["answer"] == measured["answer"]
    assert out["answer"].index(f"{day['current']:.2f}") < out["answer"].index(f"{day['previous']:.2f}")
    assert road["name"] not in out["answer"]


def test_child_calendar_replaced_without_losing_parent_constraints(parent):
    session, _, day, hours = parent
    execute(session, "subset", hours=hours, ranks=[1], include_dates=[day["current_date"]])
    another = (date.fromisoformat(day["current_date"]).weekday()+1)%7
    out = execute(session, "subset", weekdays=[another])
    ctx = out["result"]["scope"]
    assert ctx["hours"] == hours and ctx["weekdays"] == [another] and ctx["include_dates"] == []
    rebound = execute(session, "subset", include_dates=[day["current_date"]])
    assert rebound["result"]["scope"]["weekdays"] == []
    assert rebound["result"]["scope"]["include_dates"] == [day["current_date"]]


def test_stale_cross_road_and_absent_evidence_are_not_relations(parent):
    session, road, day, hours = parent
    assert execute(deepcopy(session), "relation")["result"]["needs_user"]
    execute(session, "subset", ranks=[1], hours=hours, include_dates=[day["current_date"]])
    other = session.last["result"]["other_roads"][0]["name"]
    assert execute(deepcopy(session), "relation", names=[other])["result"]["needs_user"]
    session.last["result"]["road_context"]["audit"]["revision"] = "different"
    assert execute(session, "relation")["result"]["needs_user"]


def test_preview_omissions_have_both_sides_and_rerank_can_commit():
    session = SessionState()
    before = execute(session, "rank")["result"]
    pair = [before["previous_dates"][-1], before["current_dates"][-1]]
    trial = execute(session, "sensitivity", ranks=[1,2], exclude_dates=pair)["result"]
    assert trial["preview"] and trial["road_context"]["excluded_pairs"] == [pair]
    assert len(trial["items"]) == 2
    assert session.last["result"]["current_dates"] == before["current_dates"]
    assert pair[1] not in trial["current_dates"]
    changed = execute(session, "rank", exclude_dates=pair, preview=False, sections=["explain"])["result"]
    assert not changed["preview"]
    assert session.last["result"]["current_dates"] == trial["current_dates"]


def test_lines_cannot_expand_subjects_and_peak_uses_weekdays():
    session = SessionState()
    initial = execute(session, "rank", hours=[17,21], weekdays=list(range(5)))["result"]
    execute(session, "peak", ranks=[1])
    one = execute(session, "explain", delivery=dict(form="text", lines=2))
    assert len(one["result"]["items"]) == 1
    delivery = Delivery(form="text", fields=["road","peak_time","recurrence"], lines=2)
    out = execute(session, "peak", ranks=[1,2], delivery=delivery.model_dump())
    assert not out["trace"]["query_executed"]
    assert out["result"]["current_dates"] == initial["current_dates"]
    text = road_delivery.project_fields(out["result"], delivery, "en")
    assert len(text.splitlines()) == 2 and text.count("4/5") == 2


def test_unavailable_previous_is_not_current(parent):
    session, *_ = parent
    out = execute(session, "peak", ranks=[1], reference="previous")
    assert out["result"].get("reason") == "missing_parent"


def test_typed_rank_is_not_replaced_by_a_quoted_number(parent):
    session, road, *_ = parent
    out = execute(session, "peak", ranks=[1], question='Show peak for rank "1", excluding label "2"')
    assert [r["name"] for r in out["result"]["items"]] == [road["name"]]


def test_historical_inspection_preserves_active_ranking(parent):
    session, road, *_ = parent
    active = execute(session, "rank", hours=[7, 9])["result"]
    read = execute(session, "peak", reference="previous", ranks=[1])["result"]
    assert read["items"][0]["name"] == road["name"]
    assert session.last["result"]["road_context"]["hours"] == [7, 9]
    assert execute(session, "peak", ranks=[1])["result"]["items"][0] == active["ranking"][0]
