"""Offline checks at the decision → presentation boundary. No live planner."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import road_answer, road_decision
from engine.query_scope import Scope
from engine.turn_plan import Delivery


def render(*, last=None, lang="zh", draft=None, **changes):
    llm = Mock()
    llm.chat_json.return_value = {}
    if draft is None:
        llm.chat.side_effect = TimeoutError()
    else:
        llm.chat.return_value = draft
    agent = SimpleNamespace(
        llm=llm,
        ds=SimpleNamespace(source="METR-LA", version="test"),
        _local=SimpleNamespace(action_context={}),
        _fire_exec=Mock(),
    )
    plan = {"mode": "follow" if last else "latest", **changes}
    history = [{"role": "assistant", "content": last["answer"]}] if last else []
    state = {
        "agent": agent,
        "validated": {"road": plan},
        "scope": Scope(),
        "last": last or {},
        "signals": {},
        "question": "",
        "lang": lang,
        "history": history,
    }
    out = road_decision.decide(state)["output"]
    state["output"] = out
    if out["result"]["kind"] == "road_week":
        out = road_answer.compose(state, out)
    assert not out["actions"]
    return out, llm


def assert_table(text, count):
    lines = text.splitlines()
    assert len(lines) == count + 2
    assert all(line.startswith("|") and line.endswith("|") for line in lines)
    assert len({line.count("|") for line in lines}) == 1
    assert "---" in lines[1]


@pytest.mark.parametrize("lang", ["zh", "en", "vi"])
def test_table_only_uses_verified_active_window(lang):
    initial, _ = render(weekdays=list(range(5)), sections=["ranking", "hours"])
    out, llm = render(
        last=initial,
        lang=lang,
        operation="inspect",
        sections=["ranking", "hours"],
        delivery={"form": "table"},
    )
    assert not out["trace"]["query_executed"]
    assert out["trace"]["composition"] == "verified_table"
    assert out["trace"]["delivery_form"] == "table"
    assert initial["result"]["road_context"]["delivery"] == {}
    assert out["result"]["items"] == initial["result"]["items"]
    assert_table(out["answer"], 2)
    for line, row in zip(
        out["answer"].splitlines()[2:], initial["result"]["items"], strict=True
    ):
        p = row["peak"]
        for field in (
            row["name"],
            f"{row['pairs']}/{row['expected_pairs']}",
            f"{row['drop']:.2f}",
            f"{p['hour']:02d}:00",
            f"{p['days_down']}/{p['days_total']}",
        ):
            assert field in line
    llm.chat.assert_not_called()
    llm.chat_json.assert_not_called()


def test_failed_table_cannot_replay_narrative_or_expand_fields():
    out, _ = render(
        sections=["ranking", "explain"],
        draft="This is only a preface.",
        delivery={"form": "table", "fields": ["current", "road"], "lines": 2},
    )
    assert out["trace"]["writer_errors"]
    assert_table(out["answer"], 2)
    assert out["answer"].splitlines()[0] == "| 本周均速 | 道路 |"
    assert all(line.count("|") == 3 for line in out["answer"].splitlines())


def test_no_previous_report_or_date_heading_after_explanation_failure():
    first, _ = render(sections=["ranking", "hours"])
    for draft in (None, first["answer"], first["answer"].splitlines()[0]):
        out, _ = render(
            last=first,
            sections=["explain"],
            operation="inspect",
            delivery={"form": "text", "sentences": 1},
            draft=draft,
        )
        assert out["answer"] and "2012-" not in out["answer"]
        assert len(out["answer"]) < 80
        assert out["trace"]["composition"] == "verified_fallback"


def test_coverage_is_projected_without_a_draft():
    out, llm = render(
        view="road_coverage", sections=["explain"], ranks=[1], delivery={"form": "text"}
    )
    assert "994/1344" in out["answer"] and "74.0%" in out["answer"]
    llm.chat.assert_not_called()


def test_fields_independent_of_peak_eligibility():
    out, _ = render(
        hours=[1, 5],
        limit=1,
        sections=["ranking", "hours"],
        delivery={"form": "table", "fields": ["road", "window_drop", "peak_time"]},
    )
    assert_table(out["answer"], 1)
    assert out["answer"].endswith("mph | — |")


def test_failures_do_not_discard_table_only():
    for request in (
        {"hours": [2, 8], "sections": ["ranking"]},
        {"mode": "unsupported", "reason": "time"},
        {"sections": ["explain"], "draft": "unverified"},
    ):
        out, _ = render(delivery={"form": "table"}, **request)
        assert_table(out["answer"], 1)


def test_hours_and_ordinals_do_not_grant_arbitrary_counts():
    book = {
        "selected": [],
        "window": {"hours": [8, 11], "delivery": {"lines": 3}},
        "calendar": [["2012-06-20", "2012-06-27"]],
    }
    for text in ("1. Inspect\n2. Record", "08:00–11:00", "10:00–11:00", "2012-06-27"):
        assert not road_answer._check(text, Delivery(), book, [])
    for text in (
        "3 vehicles",
        "1. Check 2 vehicles",
        "08:00–11:00, 8 samples",
        "07:00–08:00",
        "11:00–12:00",
        "10:30",
        "2012-06-21",
        "27 samples",
        "1. Inspect\n12. Record",
    ):
        assert road_answer._check(text, Delivery(), book, []), text


def test_table_row_count_is_a_real_constraint():
    draft = "| Road |\n|---|\n| Hill |"
    assert road_answer._check(draft, Delivery(form="table", lines=2), {}, [])
    assert not road_answer._check(draft, Delivery(form="table", lines=1), {}, [])
