"""Offline tests for auxiliary evidence at the weekly writer boundary."""
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import evidence_scope, road_answer, road_decision, road_delivery, turns
from engine.query_scope import Scope, extract
from engine.session_state import SessionState
from engine.turn_plan import Delivery, Request, Turn


def state_for(session, **plan):
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA", version="local"),
                            _local=SimpleNamespace(action_context=None), _fire_exec=Mock(), llm=Mock())
    state = dict(agent=agent, last=session.last, question="Explain.", lang="en",
                 scope=Scope(), signals={}, history=[])
    request = Request(task="road_week", road=dict(mode="follow" if session.last else "latest", **plan))
    state["validated"] = request.complete(state["question"])
    out = road_decision.decide(state)["output"]
    assert not out["actions"]
    state["output"] = out
    return state


def save(session, state):
    out = state["output"]
    session.remember("", out, out["trace"].get("effective_params", {}), False)
    return out["result"]


def write(state, *drafts):
    llm = state["agent"].llm
    llm.chat.side_effect = [*drafts, '{"accept":true}']
    out = road_answer.compose(state, state["output"])
    assert not out["trace"]["query_executed"] and not out["actions"]
    prompt = llm.chat.call_args_list[0].args[0][-1]["content"]
    book = json.JSONDecoder().raw_decode(prompt)[0]["evidence"]
    return out, book


@pytest.fixture(scope="module")
def ranked():
    session = SessionState()
    save(session, state_for(session, purpose="rank"))
    return session


@pytest.fixture
def point(ranked):
    session = deepcopy(ranked)
    row = session.last["result"]["items"][0]
    hour = row["peak"]["hour"]
    state = state_for(session, purpose="explain")
    state["question"] = "Mean speed at sensor 717462 on 2012-04-10?"
    state["scope"] = extract(state["question"])
    out = turns.process(state, Turn(op="query", change=dict(
        metric="speed", day="2012-04-10", sensor="717462", hours=[hour, hour + 1])))
    session.remember("", out, {}, False)
    return state_for(session, purpose="explain", ranks=[1])


def test_point_and_weekly_claims_are_independent(point):
    snap = point["last"]["snapshots"][-1]
    row = point["output"]["result"]["items"][0]
    peak = row["peak"]
    level = snap["rows"][0]["speed"]
    sensor = snap["scope"]["sensor"]
    line = f"{sensor} on {snap['scope']['day']} read {level:.2f} mph."
    loss = f"{row['name']} lost {peak['drop']:.2f} mph over {peak['days_total']} comparable days."
    bad = loss.replace(str(peak["days_total"]) + " comparable", str(len(row["daily"])) + " comparable")
    assert bad != loss
    out, book = write(point, line + " " + bad, line + " " + loss)
    assert out["answer"] == line + " " + loss
    assert out["trace"]["writer_attempts"] == 2
    assert book["point_reference"]["level_mph"] == level
    for claim in [f"{row['name']} lost {level:.2f} mph", f"{sensor} {peak['drop']:.2f} mph",
                  f"{sensor} 23:01 {level:.2f} mph", f"{sensor} {level:.2f} kph",
                  f"{sensor} 2019-02-04 {level:.2f} mph", f"{sensor} mph"]:
        assert road_answer._check(claim, Delivery(), book, ()), claim


@pytest.mark.parametrize("issue", ["revision", "dataset", "anchor", "pending", "stale"])
def test_unbound_point_cannot_supply_facts(point, issue):
    out = point["output"]
    if issue == "revision":
        out["result"]["road_revision"] = "different"
    elif issue == "dataset":
        point["last"]["snapshots"][-1]["version"] = "expired"
    elif issue == "anchor":
        out["trace"]["source_result_id"] = "another"
    elif issue == "pending":
        point["last"]["pending_scope"] = {"hours": [2, 3]}
    else:
        point["agent"]._local.action_context = {"invalid_reference": True}
    assert not evidence_scope.point_context(point, out["result"], out["trace"])


def test_child_can_cite_verified_parent_frequency_only(ranked):
    session = deepcopy(ranked)
    row = session.last["result"]["items"][0]
    peak = row["peak"]
    day = next(d for d in peak["daily"] if d["drop"] < 0)
    save(session, state_for(session, purpose="subset", ranks=[1],
         hours=[peak["hour"], peak["hour"] + 1], include_dates=[day["current_date"]]))
    state = state_for(session, purpose="explain")
    child = f"{day['previous']:.2f} → {day['current']:.2f} mph."
    counts = f"{peak['days_down']}/{peak['days_total']}"
    reply = f"{child} The exception is consistent with {counts} slower days."
    out, book = write(state, reply)
    assert out["answer"] == reply
    assert book["selected"][0]["days_down"] == 0
    assert book["parent_recurrence"]["parents"][row["name"]]["days_down"] == peak["days_down"]
    for claim in [f"{peak['days_down']} days", f"{child} {peak['days_down']}/1", f"{row['current']:.2f} mph",
                  f"{peak['days_down']} mph", "2077-01-01"]:
        assert road_answer._check(claim, Delivery(), book, ())
    result = out["result"]
    audit = result["road_context"]["audit"]
    for key, value in (("revision", "expired"), ("hours", [0, 24])):
        assert evidence_scope.inspection_parent(result, dict(audit, **{key:value})) is None
    inconsistent = deepcopy(audit)
    inconsistent["observations"][row["name"]]["previous"] += 1
    assert not evidence_scope.inspection_parent(result, inconsistent)


def test_explanation_table_subjects_and_advice_hook(ranked, monkeypatch):
    state = state_for(deepcopy(ranked), purpose="explain", ranks=[1], sections=["hours","explain"],
                      delivery=dict(form="table", fields=["road", "peak_drop", "interval"]))
    road = state["output"]["result"]["items"][0]["name"]
    hook = Mock(wraps=road_delivery.bind_advice_view)
    monkeypatch.setattr(road_delivery, "bind_advice_view", hook)
    header = "| Evidence | Limit |\n| --- | --- |\n"
    missing = header + "| A speed change was observed. | Cause unknown. |"
    valid = header + f"| The {road} group slowed. | Cause unknown. |"
    out, _ = write(state, road + "\n" + missing, valid)
    assert out["answer"] == valid and out["trace"]["writer_attempts"] == 2
    hook.assert_called_once()
    assert not hook.call_args.args[2].delivery.fields
    assert hook.call_args.args[-1] == "en"
