"""Audit edits use ranking bounds. Only explicit calendar edits replace the slice."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from engine import evidence_scope, road_state
from engine.turn_plan import Delivery, Request


def plan(scope, **fields):
    return Request(task="road_week", road=dict(
        mode="follow", scope_intent=scope, sections=["explain"], **fields
    )).road


def audit(parent, **fields):
    result, _ = evidence_scope.audit(parent, plan("audit", **fields), "en")
    parent["road_context"]["audit"] = result["scope"]
    return result


@pytest.fixture
def ranking():
    agent = SimpleNamespace(ds=SimpleNamespace(version="local"), _local=SimpleNamespace())
    state = dict(agent=agent, last={}, question="")
    request = Request(task="road_week", road=dict(
        mode="latest", scope_intent="calculate", hours=[7, 12], sections=["ranking"]
    ))
    parent, _ = road_state.resolve(state, request.road)
    state["last"] = dict(tool="weekly_diagnosis", result=parent, result_id="active")
    row = parent["ranking"][0]
    peak = row["peak"]
    day = peak["daily"][-1]
    pair = [day["previous_date"], day["current_date"]]
    hours = [peak["hour"], peak["hour"] + 1]
    return state, parent, row, pair, hours


@pytest.mark.parametrize("dates", ["inherit", "repeat", "clear"])
def test_day_then_hour_then_read_days(ranking, dates):
    state, parent, row, pair, hours = ranking
    original = parent["current_dates"][:]
    audit(parent, ranks=[1], include_dates=pair, snapshot_only=True)
    edit = {"inherit": {}, "repeat": {"include_dates": pair}, "clear": {"include_dates": []}}[dates]
    detail = audit(parent, names=[row["name"]], hours=hours, **edit)
    if dates == "clear":
        expected = row["peak"]
        total, down = expected["days_total"], expected["days_down"]
        assert total > 1
        assert detail["calendar"]["current_dates"] == original
    else:
        expected = row["peak"]["daily"][-1]
        total, down = 1, int(expected["drop"] > 0)
        assert detail["calendar"]["current_dates"] == pair[1:]
    for key in ("previous", "current", "pairs", "expected_pairs"):
        assert detail["items"][0][key] == pytest.approx(expected[key])
    view, fresh = road_state.resolve(state, plan("inspect", names=[row["name"]]))
    assert not fresh and view["current_dates"] == original
    scope = view["road_context"]["audit"]
    # A comparison may expose the parent series separately, but a projection
    # of the active inspection must count only its own dates.
    relation = evidence_scope.inspection_parent(view, scope)
    parent_stats = relation["parents"][row["name"]]
    assert parent_stats["hours"] == hours
    assert parent_stats["days_total"] == row["peak"]["days_total"]
    assert parent_stats["days_down"] == row["peak"]["days_down"]
    fields = Delivery(form="line", fields=["road", "comparable_days", "slower_days"])
    assert evidence_scope.inspection_fields(view, scope, fields, "en") == (
        f"{row['name']} · {total} · {down}"
    )


@pytest.mark.parametrize("clear", [False, True])
def test_sibling_hour_checked_against_ranking_not_previous_hour(ranking, clear):
    _, parent, row, pair, hours = ranking
    other = next(h for h in row["hourly"] if h["hour"] != hours[0])
    start = other["hour"]
    audit(parent, ranks=[1], hours=[start, start + 1], include_dates=pair)
    detail = audit(parent, hours=hours, **({"include_dates": []} if clear else {}))
    assert detail["scope"]["hours"] == hours
    expected = row["peak"] if clear else row["peak"]["daily"][-1]
    assert detail["items"][0]["pairs"] == expected["pairs"]
    assert detail["items"][0]["drop"] == pytest.approx(expected["drop"])
    assert parent["road_context"]["hours"] == [7, 12]
    assert parent["road_context"]["include_dates"] == []


def test_rebinding_rejects_outside_hours_and_stale_child(ranking):
    _, parent, _, pair, hours = ranking
    child = audit(parent, ranks=[1], include_dates=pair)["scope"]
    with patch.object(evidence_scope, "_paired_hours", side_effect=AssertionError):
        with pytest.raises(road_state.Unavailable, match="time"):
            audit(parent, hours=[6, 8], include_dates=[])
        child["hours"] = [0, 24]
        with pytest.raises(road_state.Unavailable, match="time"):
            audit(parent, hours=hours)


def test_hour_edit_keeps_parent_exclusions_and_child_dates():
    seed = road_state.Window().calculate()
    skipped = seed["current_dates"][-1]
    w = road_state.Window(hours=(7, 12), weekdays=tuple(range(5)), exclude_dates=(skipped,))
    parent = w.calculate()
    parent["items"] = parent["ranking"][:1]
    parent["road_context"] = dict(w.fields(), names=[r["name"] for r in parent["ranking"]])
    one = parent["current_dates"][:1]
    audit(parent, ranks=[1], hours=[7, 8], include_dates=one)
    assert audit(parent, hours=[9, 10])["calendar"]["current_dates"] == one
    restored = audit(parent, include_dates=[], hours=[8, 10])
    assert restored["calendar"]["current_dates"] == parent["current_dates"]
    with pytest.raises(road_state.Unavailable, match="calendar"):
        audit(parent, hours=[8, 9], include_dates=[skipped])
