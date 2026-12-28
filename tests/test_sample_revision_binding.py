"""Offline checks at the quoted edit / independent role review boundary."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import sample_evidence as samples


def run(question, prior, *responses):
    chat = Mock(side_effect=responses)
    result = samples.execute(
        {
            "lang": "en",
            "validated": {},
            "question": question,
            "agent": SimpleNamespace(llm=SimpleNamespace(chat_json=chat)),
            "previous_reply": {"anchor": {"sample": prior}},
        }
    )["output"]
    assert not result["actions"] and not result["trace"]["query_executed"]
    assert chat.call_count == len(responses)
    return result, [
        json.loads(call.args[0][1]["content"]) for call in chat.call_args_list
    ]


@pytest.fixture
def original():
    return samples.checked_update(
        None,
        samples.Edit(
            operation="project", count="48", duration="6 minutes", target="31 minutes"
        ),
        "Counted 48 cars in 6 minutes. Estimate for 31 minutes.",
    ).model_dump(mode="json")


@pytest.mark.parametrize("echo", [None, "31"])
def test_revision_and_later_table_retain_provenance(original, echo):
    edit = {"operation": "project", "duration": "8 minutes", "target": echo}
    out, (extract, audit) = run(
        "Actually I observed for 8 minutes.", original, edit, {"valid": True}
    )
    assert extract["stored_roles"] == {
        "count": "vehicles",
        "duration": "minutes",
        "target": "minutes",
    }
    assert "stored" not in extract
    assert audit["retained_references"] == (["target"] if echo else [])
    assert audit["before"] == {"count": 48, "duration": 6, "target": 31}
    assert audit["after"]["target"] == {
        "value": 31,
        "unit": "minutes",
        "provenance": "retained",
        "quote": None,
    }
    assert audit["after"]["duration"]["quote"] == "8 minutes"
    sample = out["result"]["sample"]
    assert sample["target"] == original["target"]
    assert sample["count"] == original["count"]
    assert sample["duration"]["turn"] == 2
    assert out["result"]["derived"]["estimate"] == "186"
    table, _ = run("Tabulate it.", sample, {"operation": "restate", "table": True})
    assert table["result"]["derived"]["estimate"] == "186"
    assert "48 vehicles in 8 minutes" in table["answer"]
    assert "31-minute" in table["answer"] and "estimate" in table["answer"]


@pytest.mark.parametrize(
    "review", [{"valid": False}, {"valid": 1}, {"valid": True, "extra": 0}]
)
def test_even_count_only_echo_needs_explicit_approval(original, review):
    edit = {"operation": "project", "count": "56", "duration": "6"}
    out, _ = run("Correction, 56 cars.", original, edit, review, edit, review)
    assert out["trace"]["binding_errors"] == ["unverified roles"] * 2
    assert "sample" not in out["result"] and original["count"]["value"] == 48


@pytest.mark.parametrize(
    "fields",
    [
        {"duration": "8 minutes", "target": "6"},
        {"duration": "8 minutes", "target": "31 minutes"},
        {"duration": "8 minutes", "target": "31", "new_sample": True},
        {"duration": "8 minutes", "target": "31", "clear": ["target"]},
        {"duration": "8 minutes", "clear": ["duration"]},
        {"target": "31"},
    ],
)
def test_cannot_forge_or_reassign_unquoted_facts(original, fields):
    edit = dict(operation="project", **fields)
    out, _ = run("Observed for 8 minutes.", original, edit, edit)
    assert out["result"]["needs_user"] and "sample" not in out["result"]


@pytest.mark.parametrize("separator", [" ", "-", "‐", "‑"])
def test_compound_observed_and_reporting_interval(original, separator):
    duration, target = f"eight{separator}minute", f"37{separator}minute"
    question = (
        f"The {duration} observation was 56 vehicles. Estimate the {target} total."
    )
    edit = {
        "operation": "project",
        "count": "56",
        "duration": duration,
        "target": target,
    }
    out, (_, review) = run(question, original, edit, {"valid": True})
    assert review["after"]["duration"]["quote"] == duration
    assert review["after"]["target"]["quote"] == target
    assert out["result"]["derived"]["estimate"] == "259"
    with pytest.raises(ValueError):
        samples.bind_value(question, "eight", "count", 1)
    with pytest.raises(ValueError):
        samples.bind_value(question, "37", "count", 1)


@pytest.mark.parametrize(
    "text", ["-7-minute", "2–7-minute", "4.7-minute", "09:07-minute", "7-minutely"]
)
def test_compound_requires_whole_unsigned_quantity(text):
    with pytest.raises(ValueError):
        samples.bind_value(text, "7-minute", "target", 1)


def test_occurrence_accounting_keeps_distinct_equal_quantities():
    edit = samples.Edit(operation="project", duration="5 minutes", count="5")
    sample = samples.checked_update(None, edit, "5 vehicles in 5 minutes")
    assert sample.count.value == sample.duration.value
    with pytest.raises(ValueError, match="unresolved numeric evidence"):
        samples.checked_update(None, edit, "5 vehicles in 5 minutes, then 5 more")
    for span in ("5 minutes", "five-minute"):
        repeated = samples.Edit(operation="project", duration=span, target=span)
        with pytest.raises(ValueError, match="reused quantity"):
            samples.checked_update(None, repeated, f"A {span} sample")


def test_overlap_retry_does_not_drop_target(original):
    edit = {"operation": "project", "target": "41-minute"}
    out, _ = run(
        "Use a 41-minute target.",
        original,
        dict(edit, excluded={"41": "layout"}),
        edit,
        {"valid": True},
    )
    assert out["trace"]["binding_errors"] == ["used and excluded overlap"]
    assert out["result"]["derived"]["estimate"] == "328"


def test_nested_quotes_do_not_create_two_distinct_time_spans():
    both = samples.Edit(operation="project", duration="an hour", target="hour")
    with pytest.raises(ValueError, match="reused quantity"):
        samples.checked_update(None, both, "I observed for an hour")
    frame = samples.checked_update(None, both, "For the hour, I observed for an hour")
    assert frame.target.value == frame.duration.value == 60


def test_explicit_withdrawal_and_independent_sample_cannot_leak_previous_total(
    original,
):
    withdrawn = samples.checked_update(
        original,
        samples.Edit(operation="project", clear=["count"]),
        "Disregard the vehicle count.",
    )
    assert withdrawn.count is None and samples.calculate(withdrawn) is None
    independent = samples.checked_update(
        original,
        samples.Edit(operation="project", new_sample=True, count="13"),
        "A separate tally was 13.",
    )
    assert independent.duration is independent.target is None
    assert independent.count.value == 13 and samples.calculate(independent) is None


def test_simultaneous_revision_repaired_after_swapped_roles():
    first, _ = run(
        "Saw 36 cars in six minutes. Project a 22-minute tally.",
        None,
        {
            "operation": "project",
            "count": "36",
            "duration": "six minutes",
            "target": "22-minute",
        },
        {"valid": True},
    )
    prior = first["result"]["sample"]
    assert first["result"]["derived"]["estimate"] == "132"
    wrong = {
        "operation": "project",
        "count": "42",
        "duration": "18-minute",
        "target": "six-minute",
    }
    corrected = dict(wrong, duration=wrong["target"], target=wrong["duration"])
    second, (_, rejected, _, accepted) = run(
        "It was 42 cars in the six-minute count. Use an 18-minute horizon.",
        prior,
        wrong,
        {"valid": False},
        corrected,
        {"valid": True},
    )
    assert (
        rejected["before"]
        == accepted["before"]
        == {"duration": 6, "count": 36, "target": 22}
    )
    assert second["trace"]["binding_errors"] == ["unverified roles"]
    table, _ = run(
        "Make a table",
        second["result"]["sample"],
        {"operation": "restate", "table": True},
    )
    assert "42 vehicles in 6 minutes" in table["answer"]
    assert "18-minute" in table["answer"] and "126 vehicles" in table["answer"]
