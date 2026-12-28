"""End-to-end tests of the compiled graph with intentionally faulty planner/tool output."""

from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from engine import dashboard_data as db
from engine.unified_graph import run_unified

Q = "在dashboard上同时展示最拥堵和最不拥堵的一天"
BOTH = [{"op": "low"}, {"op": "high"}]


def plan(tasks, mode="new"):
    return {
        "intent_type": "query_tool",
        "tool": "dashboard_stats",
        "tasks": tasks,
        "mode": mode,
    }


def agent(*plans, last=None):
    a = SimpleNamespace(
        llm=Mock(),
        _history=list,
        _last_get=lambda: last or {},
        _signals=lambda q: {},
        _fire_exec=Mock(),
        _unified_dispatch=Mock(),
        ds=SimpleNamespace(source="METR-LA"),
        describe_data=lambda: "METR-LA",
        tool_catalog={"dashboard_stats": "stats"},
        _local=SimpleNamespace(action_context=None),
    )
    a.llm.chat_json.side_effect = plans
    return a


@pytest.mark.parametrize(
    "op",
    [
        {"intent_type": "clarify", "tool": "dashboard_stats"},
        {
            "intent_type": "query_tool",
            "tool": "dashboard_stats",
            "params": {"metric": "day_rank", "order": "asc", "select_n": 1},
        },
        plan(BOTH),
    ],
)
def test_missing_subgoals_are_completed(op):
    a = agent(op, plan(BOTH))
    out = run_unified(a, Q)
    if op["intent_type"] == "clarify":
        assert out["trace"]["planner_attempts"] == 2
    t, r = out["trace"], out["result"]
    assert t["completed"] == t["requested"] == 2
    assert t["graph_nodes"].count("verify_task") == 2
    assert parse_qs(urlsplit(r["links"]["dashboard"]).query)["highlight"] == [
        "2012-06-01,2012-05-28"
    ]
    assert r["gap"] == 10.1698
    a._fire_exec.assert_called_once()
    a._unified_dispatch.assert_not_called()


def test_scopes_edits_and_context_ids():
    first = run_unified(agent(plan(BOTH)), "五月工作日最慢和最快各两天")
    last = {"result": first["result"], "result_id": "test"}
    a = agent(plan(BOTH, "edit"), last=last)
    edited = run_unified(a, "改成四月的周末，各取前三")
    assert [g["task"]["n"] for g in edited["result"]["groups"]] == [3, 3]
    assert all(
        g["task"]["weekdays"] == [5, 6] and g["date_from"] == "2012-04-01"
        for g in edited["result"]["groups"]
    )
    assert all(len(g["rows"]) == 2 for g in last["result"]["groups"])
    b = agent(plan([{"op": "high"}], "append"), last=last)
    b._local.action_context = {"result_id": "stale"}
    assert (
        run_unified(b, "在这个基础上再加上最畅通的一天")["trace"]["task_status"]
        == "checkpoint"
    )
    b._fire_exec.assert_not_called()


def test_dependency_and_atomic_publication():
    a = agent(
        plan(
            [
                *BOTH,
                {"op": "sites", "source": 1, "n": 2},
                {"op": "sites", "source": 2, "n": 2},
            ]
        )
    )
    r = run_unified(a, "最堵和最畅通的那一天，各自最慢的两个测点")["result"]
    assert len(r["groups"]) == 4
    for g, row in zip(r["groups"][2:], r["ranked_days"], strict=True):
        assert g["date_from"] == g["date_to"] == row["date"]
        assert len(g["rows"]) == 2
    a._fire_exec.assert_called_once()


@pytest.mark.parametrize(
    "bad",
    [
        [{"op": "low", "mean": 999}, {"op": "high"}],
        [{"op": "sites", "source": 2}, {"op": "high"}],
        [{"op": "high", "n": True}, {"op": "low"}],
        [{"op": "low"}] * 5,
        [{"op": "unknown"}],
    ],
)
def test_untrusted_arguments_fail_closed(bad):
    a = agent(plan(bad), plan(bad))
    out = run_unified(a, Q)
    assert out["result"]["needs_user"]
    assert out["trace"]["graph_nodes"].count("repair_plan") == 1
    a._fire_exec.assert_not_called()


def test_replan_after_tool_scope_failure(monkeypatch):
    original = db.query
    calls = []

    def faulty(**kw):
        calls.append(kw)
        r = original(**kw)
        if len(calls) == 2:
            r["date_to"] = "2012-04-01"
        return r

    monkeypatch.setattr(db, "query", faulty)
    a = agent(plan(BOTH), plan(BOTH))
    out = run_unified(a, Q)
    assert len(calls) == 4 and out["trace"]["completed"] == 2
    a._fire_exec.assert_called_once()


def test_insufficient_data_keeps_last_card():
    a = agent(plan(BOTH))
    out = run_unified(a, "2012-05-01到2012-05-03最慢一天和最快五天")
    assert out["trace"]["task_status"] == "insufficient"
    assert out["trace"]["completed"] == 1
    assert "ranked_days" not in out["result"]
    a._fire_exec.assert_not_called()

def test_unbound_clarification_cannot_authorize_subtasks():
    a = agent({"intent_type": "clarify"})
    a._unified_dispatch.return_value = dict(answer="请确认条件", tool="general",
                                            result={"needs_user": True}, trace={"query_executed": False})
    out = run_unified(a, Q)
    assert not out.get("actions") and not out["trace"]["query_executed"]
    assert "execute_task" not in out["trace"]["graph_nodes"]
    a._fire_exec.assert_not_called()
