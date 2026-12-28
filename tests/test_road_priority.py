"""Offline comparisons with opposed orderings, missing evidence and repeated turns."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from engine import road_decision, road_state
from engine.query_scope import Scope
from engine.road_priority import PrioritySpec, compare, render
from engine.turn_plan import RoadPlan, domain_prompt


def spec(metric="recurrence", direction="max", scope="displayed"):
    return PrioritySpec(metric=metric, direction=direction, scope=scope)


@pytest.fixture(scope="module")
def report():
    return road_state.Window().calculate()


@pytest.fixture
def agent():
    return SimpleNamespace(
        ds=SimpleNamespace(source="METR-LA", version="test"),
        _local=SimpleNamespace(action_context={}),
        _fire_exec=Mock(),
        llm=Mock(),
    )


def ask(agent, last=None, question="", lang="zh", observed=None, **fields):
    plan = RoadPlan(mode="follow" if last else "latest", **fields)
    return road_decision.decide(
        {
            "validated": {
                "intent_type": "road_week",
                "road": plan.model_dump(mode="json", exclude_defaults=True),
            },
            "last": last or {},
            "question": question,
            "lang": lang,
            "signals": {},
            "scope": observed or Scope(),
            "agent": agent,
        }
    )["output"]


@pytest.mark.parametrize(
    "weekly,metric", [(None, None), (None, "speed"), ({"hours": [7, 10]}, None)]
)
def test_both_entry_points_expose_the_contract(weekly, metric):
    prompt = domain_prompt(weekly, metric)
    assert all(
        word in prompt
        for word in (
            "road.priority",
            "recurrence",
            "window_recurrence",
            "peak_drop",
            "direction",
            "displayed",
        )
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"priority": {"metric": "recurrence", "scope": "displayed"}},
        {
            "priority": {
                "metric": "recurrence",
                "scope": "displayed",
                "direction": "max",
                "leaders": ["A"],
            }
        },
        {"priority": spec(scope="selected")},
        {"priority": spec(), "ranks": [1]},
        {"priority": spec(), "measure": "peak_drop"},
        {"priority": spec(), "operation": "audit"},
        {"priority": spec(), "limit": 1},
    ],
)
def test_no_ambiguous_or_model_selected_winner(changes):
    with pytest.raises(ValidationError):
        RoadPlan(mode="follow", **changes)


def test_opposed_axes_and_ordinal_identity(agent):
    parent = ask(agent, sections=["ranking"], limit=2)
    before = deepcopy(parent["result"])
    fast = ask(agent, parent, priority=spec("peak_drop"), sections=["explain"])
    often = ask(agent, fast, priority=spec(), sections=["hours", "explain"])
    a, b = before["ranking"]
    assert a["peak"]["drop"] < b["peak"]["drop"]
    assert fast["result"]["priority"]["leaders"] == [b["name"]]
    assert fast["result"]["items"][0]["name"] == b["name"]
    assert often["result"]["priority"]["leaders"] == [a["name"]]
    assert [
        (r["hour"], r["days_down"], r["days_total"])
        for r in often["result"]["priority"]["rows"]
    ] == [(1, 4, 5), (8, 2, 5)]
    assert not often["trace"]["query_executed"] and not often["actions"]
    assert often["result"]["ranking"] == before["ranking"]
    assert parent["result"] == before
    follow = ask(agent, fast, ranks=[1], sections=["hours"])
    assert follow["result"]["items"] == [a]
    assert "priority" not in follow["result"]
    assert "priority" not in follow["result"]["road_context"]
    agent.llm.chat_json.assert_not_called()


def test_denominators_ties_and_direction(report):
    data = deepcopy(report)
    a, b = data["ranking"]
    # Same fraction with different day counts, then a greater share with fewer slower days.
    for road, n, days in [(a, 2, 4), (b, 3, 6)]:
        p = road["peak"]
        p.update(pairs=days * 10, expected_pairs=70, days_total=days, days_down=n)
        p["daily"] = [
            {
                "previous_date": x,
                "current_date": y,
                "pairs": 10,
                "drop": 2 if i < n else -1,
            }
            for i, (x, y) in enumerate(
                zip(data["previous_dates"][:days], data["current_dates"])
            )
        ]
    a["peak"]["expected_pairs"] = 60
    tied = compare(data, spec(scope="declining"))
    assert tied["status"] == "tie"
    assert {r["rank"] for r in tied["rows"]} == {1}
    assert set(tied["leaders"]) == {a["name"], b["name"]}
    assert "并列" in render(tied, "zh")
    a["peak"]["daily"].pop()
    a["peak"].update(days_total=3, pairs=30, expected_pairs=50)
    assert compare(data, spec(scope="declining"))["leaders"] == [a["name"]]
    assert compare(data, spec(direction="min", scope="declining"))["leaders"] == [
        b["name"]
    ]


def test_unrounded_drop_and_coverage(report):
    data = deepcopy(report)
    a, b = data["ranking"]
    a["drop"], b["drop"] = 0.251, 0.252
    assert compare(data, spec("window_drop", scope="declining"))["leaders"] == [
        b["name"]
    ]
    assert compare(data, spec("coverage", scope="declining"))["leaders"] == [a["name"]]
    result = compare(data, spec("window_recurrence", scope="declining"))
    assert [(r["days_down"], r["days_total"], r["hour"]) for r in result["rows"]] == [
        (6, 7, None),
        (4, 7, None),
    ]


def test_scopes_never_fill_from_hidden_rows(agent):
    first = ask(agent, hours=[18, 21], limit=2, sections=["ranking"])
    result = ask(agent, first, priority=spec())["result"]
    p = result["priority"]
    assert p["status"] == "insufficient" and not p["leaders"]
    assert p["excluded"] == {"Stadium Way": "no_eligible_declining_hour"}
    assert [r["name"] for r in p["rows"]] == [first["result"]["items"][1]["name"]]
    whole = ask(agent, first, priority=spec(scope="declining"))["result"]["priority"]
    assert len(whole["rows"]) == 2
    every = ask(agent, first, priority=spec("coverage", scope="eligible"))["result"][
        "priority"
    ]
    assert len(every["rows"]) == first["result"]["eligible"] == 17
    subset = ask(agent, first, priority=spec(scope="selected"), ranks=[2, 3])["result"][
        "priority"
    ]
    assert subset["rows"] == whole["rows"]


def test_changed_window_rechecks_coverage_and_calendar(agent):
    first = ask(agent, hours=[18, 21], limit=2, sections=["ranking"])
    changed = ask(
        agent,
        first,
        priority=spec("window_drop"),
        hours=[17, 21],
        operation="calculate",
    )
    p = changed["result"]["priority"]
    assert changed["trace"]["query_executed"]
    assert p["excluded"] == {"Stadium Way": "road_coverage"}
    assert p["status"] == "insufficient" and p["leaders"] == []
    reduced = ask(
        agent,
        first,
        priority=spec("window_drop"),
        hours=[17, 21],
        operation="calculate",
        exclude_dates=["2012-06-27"],
    )
    p = reduced["result"]["priority"]
    assert p["hours"] == [17, 21] and len(p["current_dates"]) == 6
    assert "2012-06-20" not in p["previous_dates"]
    assert p["leaders"] == ["Stadium Way"]


@pytest.mark.parametrize(
    "change",
    [
        {"sections": ["ranking", "explain"]},
        {"sections": ["hours", "explain"], "focus": "all"},
        {"sections": ["explain"], "measure": "recurrence"},
        {"sections": ["explain"], "measure": "peak_gap"},
        {"sections": ["explain"], "delivery": {"form": "rewrite"}},
    ],
)
def test_only_the_validated_planner_can_request_a_priority(agent, change):
    parent = ask(agent, sections=["ranking"])
    out = ask(agent, parent, "Read the previous results", operation="inspect", **change)
    assert "priority" not in out["result"]
    assert "road_priority" not in out["trace"]["tools"]
    agent.llm.chat_json.assert_not_called()


def test_unbound_criterion_requires_clarification(agent):
    out = road_decision.decide(
        {
            "validated": {"road": {"mode": "unsupported", "reason": "criterion"}},
            "last": {},
            "question": "",
            "lang": "en",
            "signals": {},
            "scope": Scope(),
            "agent": agent,
        }
    )["output"]
    assert out["result"]["reason"] == "criterion"
    assert not out["trace"]["query_executed"]
    agent.llm.chat_json.assert_not_called()


def test_graph_cannot_reverse_the_computed_result():
    from engine.adapters import from_metr_la
    from engine.agent import TrafficAgent

    client = Mock()
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=client)
    sid = uuid4().hex

    def send(question, **fields):
        client.chat_json.return_value = {
            "request": {"task": "road_week", "road": fields}
        }
        return agent.answer(question, lang="en", lang_mode="manual", session_id=sid)

    first = send("Show the weekly road ranking", mode="latest", sections=["ranking"])
    a, b = first["result"]["items"]
    client.chat.return_value = f"{b['name']} has the highest recurrence."
    out = send(
        "Which has the higher share of slower days at its peak?",
        mode="follow",
        scope_intent="inspect",
        sections=["explain"],
        priority=spec().model_dump(),
    )
    assert out["result"]["priority"]["leaders"] == [a["name"]]
    assert out["answer"].index(a["name"]) < out["answer"].index(b["name"])
    assert client.chat.return_value not in out["answer"]
    assert not out["actions"]


def test_change_metric_restores_all_visible_subjects(agent):
    first = ask(agent, hours=[18, 21], limit=2, sections=["ranking"])
    narrowed = ask(agent, first, priority=spec())
    assert narrowed["result"]["priority"]["status"] == "insufficient"
    assert len(narrowed["result"]["items"]) == 1
    assert {x["name"] for x in narrowed["result"]["road_context"]["displayed"]} == {
        x["name"] for x in first["result"]["items"]
    }
    out = ask(agent, narrowed, priority=spec("coverage"))
    p = out["result"]["priority"]
    assert not out["trace"]["query_executed"]
    assert p["status"] == "decided"
    assert p["leaders"] == ["Foothill Freeway"]
    assert [(x["pairs"], x["expected_pairs"]) for x in p["rows"]] == [
        (144, 168),
        (53, 84),
    ]


def test_projection_limits_keep_ties_and_insufficient_status(agent):
    from engine.turn_plan import Delivery

    only = Delivery(form="line", lines=1, fields=["road"])
    result = ask(agent, priority=spec("coverage", scope="eligible"), delivery=only)
    p = result["result"]["priority"]
    assert len(p["candidates"]) == 16
    assert result["answer"] == " / ".join(p["leaders"])
    assert len(result["answer"].splitlines()) == 1
    assert render({**p, "leaders": ["A", "B"], "status": "tie"}, "en", only) == "A / B"
    assert "不足" in render({**p, "leaders": [], "status": "insufficient"}, "zh", only)
    for rules in (Delivery(form="line"), Delivery(lines=1)):
        assert len(render(p, "zh", rules).splitlines()) == 1


def test_subwindow_comparison_requires_corresponding_calculation(agent):
    from engine.query_scope import extract

    q = "请把比较范围限在8点到9点，哪条路平均降幅更大？"
    parsed = extract(q)
    assert parsed.hours == (8, 9)
    original = ask(agent, sections=["ranking"], limit=2)
    before = deepcopy(original["result"])
    agent._fire_exec.reset_mock()
    fields = {"priority": spec("window_drop"), "sections": ["explain"]}
    for change in (
        {"operation": "inspect"},
        {"operation": "calculate", "hours": [7, 9]},
    ):
        out = ask(agent, original, q, observed=parsed, **fields, **change)
        assert out["result"]["reason"] == "priority_window"
        assert not out["trace"]["query_executed"]
        assert "detail_hours" not in out["trace"]
    short = "只比较 08:00 谁的降幅更大？"
    out = ask(
        agent, original, short, observed=extract(short), operation="inspect", **fields
    )
    assert out["result"]["reason"] == "priority_window"
    assert not out["trace"]["query_executed"]
    agent._fire_exec.assert_not_called()
    assert before == original["result"]
    calculated = ask(
        agent,
        original,
        q,
        observed=parsed,
        operation="calculate",
        hours=[8, 9],
        **fields,
    )
    p = calculated["result"]["priority"]
    assert p["hours"] == [8, 9] and p["leaders"] == ["Glendale Freeway"]
    assert calculated["trace"]["query_executed"]
