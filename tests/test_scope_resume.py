"""Small weekly checkpoint tests with synthetic rows and no model or data files."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from engine import road_state
from engine.query_scope import Scope
from engine.turn_plan import Delivery, Request, RoadPlan, domain_prompt


@pytest.fixture
def follow(monkeypatch):
    rows = [
        dict(name=f"road {n}", rank=n, drop=1 / n, peak=dict(drop=1, hour=6))
        for n in range(1, 7)
    ]
    calculate = Mock(return_value={"roads": rows})
    monkeypatch.setattr(road_state, "weekly_diagnosis", calculate)
    context = dict(
        schema=road_state.VERSION,
        hours=[6, 8],
        names=[r["name"] for r in rows[:4]],
        selected=[rows[3]["name"]],
        ranks=[4],
        limit=4,
        show_all=True,
    )
    parent = dict(
        road_context=context,
        ranking=rows[:4],
        other_roads=[],
        items=[rows[3]],
        version="v",
    )
    last = dict(tool="weekly_diagnosis", result_id="active", result=parent)
    agent = SimpleNamespace(_local=SimpleNamespace(), ds=SimpleNamespace(version="v"))

    def run(question, scope=None, **params):
        result, fresh = road_state.resolve(
            dict(last=last, agent=agent, question=question, scope=scope or Scope()),
            RoadPlan(mode="follow", **params),
        )
        assert fresh == calculate.called
        return result

    return run


@pytest.mark.parametrize(
    "quote,limit",
    [
        ("重新排一下", 4),
        ("重新排一下", 1),
        ("第四名", 4),
        ("4点", 4),
        ("四行", 4),
        ("前两条", 4),
        (None, 4),
    ],
)
def test_full_cohort_ignores_unbound_limits(follow, quote, limit):
    result = follow(
        f"变更日期范围，{quote or ''}",
        operation="calculate",
        sections=["ranking"],
        weekdays=[1, 3],
        limit=limit,
        limit_quote=quote,
        focus="all",
    )
    assert len(result["items"]) == 6
    assert result["road_context"]["show_all"]


@pytest.mark.parametrize("quote", ["前四名", "4条路", "top four", "bốn tuyến đường"])
def test_explicit_count_overrides_full_cohort(follow, quote):
    result = follow(quote, hours=[9, 11], limit=4, limit_quote=quote)
    assert result["items"] == result["ranking"][:4]
    assert not result["road_context"]["show_all"]


@pytest.mark.parametrize("question", ["第四名", "十四名", "前四名"])
def test_quote_cannot_slice_an_ordinal_or_larger_number(question):
    plan = RoadPlan(mode="follow", limit=4, limit_quote="四名")
    assert plan.has_limit_evidence(question) == (question == "前四名")


@pytest.mark.parametrize(
    "question",
    [
        "重新看本周全天，解释统计日期",
        "恢复全天并说明口径",
        "Switch back to the full day",
    ],
)
def test_semantic_reset_recomputes_even_for_explanation(follow, question):
    result = follow(
        question, operation="inspect", reset_hours=True, sections=["explain"]
    )
    ctx = result["road_context"]
    assert ctx["hours"] == [0, 24] and ctx["selected"] == []
    assert ctx["sections"] == ["explain"] and len(result["ranking"]) == 6
    assert result["road_history"][-1]["hours"] == [6, 8]


def test_calculate_uses_parsed_full_day_slot(follow):
    result = follow(
        "00:00–24:00",
        scope=Scope(hours=(0, 24)),
        operation="calculate",
        sections=["method"],
    )
    assert result["road_context"]["hours"] == [0, 24]


def test_semantic_keep_and_conflicting_slot_preserve_hours(follow):
    result = follow("全天", operation="calculate", reset_hours=False)
    assert result["road_context"]["hours"] == [6, 8]
    result = follow("全天", scope=Scope(hours=(6, 8)), reset_hours=True)
    assert result["road_context"]["hours"] == [6, 8]


def test_current_hours_prompt_offers_reset_only_for_restricted_hours():
    prompt = domain_prompt({"hours": [6, 8]}, None)
    assert "hours=[6, 8]" in prompt and "reset_hours=true" in prompt
    assert "reset_hours=true" not in domain_prompt({"hours": [0, 24]}, None)


@pytest.mark.parametrize(
    "question", ["不要切回全天", "之前的全天结果是怎样定义的？", "说明口径"]
)
def test_inspect_preserves_scope(follow, question):
    result = follow(question, operation="inspect", sections=["method"])
    assert result["road_context"]["hours"] == [6, 8]
    assert result["road_context"]["selected"] == ["road 4"]
    assert len(result["ranking"]) == 4


def test_line_budget_is_independent():
    req = Request(
        task="road_week", road=dict(mode="follow", delivery=dict(form="text", lines=3))
    )
    road = req.complete("每个数一行")["road"]
    assert road["delivery"] == {"form": "text", "lines": 3}
    assert "limit" not in road
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValidationError):
            Delivery(lines=value)
