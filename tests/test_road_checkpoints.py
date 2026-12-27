"""Exercise typed weekly edits and persisted cards without a planner or server."""

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from engine import road_decision, road_state
from engine.agent import TrafficAgent
from engine.query_scope import Scope
from engine.turn_plan import RoadPlan


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.delenv("SESSION_DB", raising=False)
    return TrafficAgent(SimpleNamespace(source="METR-LA", version="test", records=[]))


def resolve(agent, last=None, **change):
    plan = RoadPlan(mode="follow" if last else "latest", **change)
    return road_state.resolve(dict(agent=agent, last=last or {}, question=""), plan)


def card(result):
    return dict(tool="weekly_diagnosis", result_id=uuid4().hex, result=result)


def names(result):
    return [r["name"] for r in result["items"]]


def test_rank_source_and_historical_windows(agent):
    original, _ = resolve(agent)
    last = card(original)
    edited, _ = resolve(agent, last, hours=(17, 19), ranks=[2])
    reranked, _ = resolve(agent, last, hours=(17, 19), ranks=[2], rank_source="new")
    assert names(edited) == [original["ranking"][1]["name"]]
    assert names(reranked) == [edited["ranking"][1]["name"]]
    assert names(edited) != names(reranked)

    third, _ = resolve(agent, card(edited), hours=(7, 9), focus="all")
    for reference, source in (("original", original), ("previous", edited)):
        restored, _ = resolve(agent, card(third), reference=reference, ranks=[2])
        assert restored["road_context"]["hours"] == source["road_context"]["hours"]
        assert names(restored) == [source["ranking"][1]["name"]]


def test_explicit_new_rank_survives_repeated_ordinal(agent):
    selected, _ = resolve(agent, ranks=[2])
    changed, _ = resolve(agent, card(selected), ranks=[2], hours=(17, 19),
                         rank_source="new", sections=["ranking"])
    assert names(changed) == [changed["ranking"][1]["name"]]


@pytest.fixture
def legacy(agent):
    result, _ = resolve(agent, ranks=[2], sections=["hours"])
    row, = result["items"]
    # v2 cards could contain just the focused row, still carrying its real rank.
    old = dict(road_context=dict(schema=2, hours=[0, 24], names=[row["name"]],
                                 ranks=[row["rank"]], sections=["hours"], limit=3),
               ranking=[row], items=[row], version=agent.ds.version, kind="road_week")
    return json.loads(json.dumps(card(old)))


def test_v2_rebuild_does_not_widen_selection_or_renumber_rows(agent, legacy):
    baseline, _ = resolve(agent)
    before = deepcopy(legacy)
    restored, fresh = resolve(agent, legacy)
    assert fresh and names(restored) == names(legacy["result"])
    ctx = restored["road_context"]
    assert ctx["selected"] == names(restored)
    assert ctx["sections"] == ["hours"]
    assert ctx["names"] == baseline["road_context"]["names"]
    assert ctx["schema"] == road_state.VERSION
    first, _ = resolve(agent, legacy, ranks=[1])
    assert names(first) == [baseline["ranking"][0]["name"]]
    again, fresh = resolve(agent, card(restored), sections=["advice"])
    assert not fresh and names(again) == names(restored)
    assert legacy == before


def test_v2_window_change_keeps_original_ordinal_and_history(agent, legacy):
    changed, _ = resolve(agent, legacy, focus="selected", ranks=[2], hours=(17, 19))
    assert names(changed) == names(legacy["result"])
    restored, _ = resolve(agent, card(changed), reference="original", ranks=[1])
    assert names(restored) == [restored["ranking"][0]["name"]]


def test_conflicting_legacy_identity_is_not_reassigned(agent, legacy):
    legacy["result"]["items"][0]["rank"] = 1
    with pytest.raises(road_state.Unavailable, match="missing_parent"):
        resolve(agent, legacy)


def remember(agent, result, preview=False):
    out = card(dict(result, preview=preview))
    out["trace"] = dict(effective_params=result["road_context"])
    agent._remember_turn("", out)
    return out["result_id"]


def test_previews_keep_baseline_provenance_across_reload_and_backfill(agent):
    source, _ = resolve(agent)
    active = remember(agent, source)
    baseline = agent._last_get()
    displays = []
    for day in source["current_dates"][-2:]:
        trial, _ = resolve(agent, agent._last_get(), operation="preview", exclude_dates=[day])
        displayed = remember(agent, trial, preview=True)
        displays.append(displayed)
        saved = json.loads(json.dumps(agent._last_get()))
        assert saved["active_result_id"] == saved["result_id"] == active
        assert saved["displayed_result_id"] == displayed != active
        assert saved["effective_params"] == baseline["effective_params"]
        assert saved["displayed_effective_params"]["exclude_dates"] == [day]
        assert saved["result"]["current_dates"] == source["current_dates"]
        agent._last_set(saved)
        agent.remember_result_id(displayed)
        agent._local.action_context = {"result_id": displayed}
        assert agent._last_get()["active_result_id"] == active
        read, fresh = resolve(agent, agent._last_get(), sections=["hours"])
        assert not fresh and read["current_dates"] == source["current_dates"]

    for context in (dict(result_id=displays[0]), dict(result_id=uuid4().hex),
                    dict(result_id=displays[-1], invalid_reference=True)):
        agent._local.action_context = context
        with pytest.raises(road_state.Unavailable, match="missing_parent"):
            resolve(agent, agent._last_get())
    new = remember(agent, read)
    assert agent._last_get()["active_result_id"] == new
    assert "displayed_result_id" not in agent._last_get()
    agent._local.action_context = dict(result_id=displays[-1])
    with pytest.raises(road_state.Unavailable, match="missing_parent"):
        resolve(agent, agent._last_get())


@pytest.mark.parametrize("failure", [OSError, KeyError, ValueError])
def test_storage_failure_preserves_active_result(agent, monkeypatch, failure):
    source, _ = resolve(agent)
    active = remember(agent, source)
    monkeypatch.setattr(road_state, "weekly_diagnosis", Mock(side_effect=failure))
    agent._fire_exec = Mock()
    state = dict(agent=agent, last=agent._last_get(), question="", lang="zh", signals={},
                 scope=Scope(),
                 validated=dict(road=dict(mode="follow", hours=[7, 9])))
    out = road_decision.decide(state)["output"]
    assert out["result"]["reason"] == "storage"
    assert not out["actions"] and not out["trace"]["query_executed"]
    agent._fire_exec.assert_not_called()
    agent._remember_turn("", out)
    assert agent._last_get()["result_id"] == active
    assert agent._last_get()["result"] is state["last"]["result"]


def test_invalid_calendar_remains_a_filter_error(agent):
    source, _ = resolve(agent)
    with pytest.raises(road_state.Unavailable, match="calendar"):
        resolve(agent, card(source), exclude_dates=source["current_dates"])
