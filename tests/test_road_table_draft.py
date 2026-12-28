"""Offline table structure tests, independent of any recorded conversation."""

import json

import pytest

from engine import road_draft
from engine.road_answer import _check
from engine.turn_plan import Delivery

TABLE = """| Group | Before | After |
| :--- | ---: | ---: |
| **North Road** | 42.70 mph | 41.60 mph |
| 8（参照组） | 37.50 mph | 37.80 mph |"""
NAMES = ("North Road", "8")


@pytest.mark.parametrize("before,after", [("", "Note."), ("Intro.", ""), ("A.", "B.")])
def test_closed_and_mixed_use_the_same_complete_table(before, after):
    raw = "\r\n".join((before, TABLE.replace("\n", "\r\n"), after))
    draft = road_draft.read(
        json.dumps({"body": raw, "citation_ids": ["local"]}), {"local": "Title"}
    )
    closed = road_draft.split_table(draft.body, required_subjects=NAMES)
    mixed = road_draft.split_table(
        draft.body, required_subjects=NAMES, allow_explanation=True
    )
    assert closed.table == mixed.table == closed.body == TABLE
    assert not closed.has_explanation and mixed.has_explanation
    assert mixed.body == "\n\n".join(filter(None, (before, TABLE, after)))
    assert road_draft.split_table(mixed.body, allow_explanation=True) == mixed
    assert draft.citation_ids == ("local",)


def test_pure_table_needs_no_supplemental_review():
    table = TABLE.replace("**North Road**", "1. North Road (westbound)")
    parts = road_draft.split_table(
        table, required_subjects=NAMES, allow_explanation=True
    )
    assert not parts.has_explanation and parts.body == table


@pytest.mark.parametrize(
    "body",
    [
        "",
        "No rows",
        "| Key |\n| --- |",
        TABLE.replace("---:", "--:", 1),
        TABLE.replace("| Before |", "|"),
        TABLE.replace("| 41.60 mph |", "|"),
        TABLE.replace("| **North Road**", "North Road"),
        TABLE.rstrip("|"),
        TABLE + "\n\n" + TABLE,
        TABLE + "\n" + TABLE,
        TABLE + "\n\n| X | A | B |",
        TABLE + "\n|  |  |  |",
        TABLE.replace("\n", "\u2028"),
        "```markdown\n" + TABLE + "\n```",
        "<script>unsafe</script>\n" + TABLE,
        TABLE + "\n[link](/unsafe)",
    ],
)
def test_ambiguous_broken_or_unsafe_table_is_not_salvaged(body):
    with pytest.raises(ValueError):
        road_draft.split_table(body)


@pytest.mark.parametrize(
    "other",
    ["18", "8.00", "8%", "8 mph", "8/10", "8:00", "West Road", "North Road"],
)
def test_prose_and_unrelated_numbers_cannot_replace_a_required_row(other):
    body = "See 8.\n" + TABLE.replace("8（参照组）", other).replace("37.50 mph", "8")
    with pytest.raises(ValueError, match="subjects"):
        road_draft.split_table(body, required_subjects=NAMES, allow_explanation=True)


def test_label_column_need_not_be_first():
    text = "| Rank | Route |\n| --- | --- |\n| 1 | 8 |\n| 2 | North Road |"
    assert road_draft.split_table(text, required_subjects=NAMES).table == text
    with pytest.raises(ValueError, match="subjects"):
        road_draft.split_table(text, required_subjects=("North Road", "2"))


def test_known_road_column_disambiguates_numeric_labels_from_rank():
    text = "| Rank | Group |\n| --- | --- |\n| 1 | 32 |\n| 2 | 17 |"
    parts = road_draft.split_table(
        text, required_subjects=("32", "17"), subject_column=1
    )
    assert parts.table == text
    for index in (1, -1, 2):
        with pytest.raises(ValueError):
            road_draft.split_table(
                text, required_subjects=("1", "2"), subject_column=index
            )
    with pytest.raises(ValueError):
        road_draft.split_table(text, allow_explanation="false")


def test_explanation_still_needs_full_evidence_and_budget_checks():
    book = {
        "selected": [{"road": "North Road", "before": 42.7, "after": 41.6}],
        "slowest": {"road": "8", "before": 37.5, "after": 37.8},
        "required_subjects": NAMES,
    }
    rules = Delivery(form="table", lines=2)
    full = rules.model_copy(update={"form": "normal", "lines": None})
    text = TABLE + "\n\nThe first group recorded 987.65 mph."
    mixed = road_draft.split_table(
        text, required_subjects=NAMES, allow_explanation=True
    )
    assert _check(mixed.table, rules, book, ()) is None
    assert _check(mixed.body, full, book, ())
    assert _check(mixed.table, Delivery(form="table", lines=1), book, ())
    assert _check(mixed.table, Delivery(form="table", fields=("road",)), book, ())
    valid = road_draft.split_table(
        text.replace("987.65", "42.70"), allow_explanation=True
    )
    assert _check(valid.body, full, book, ()) is None
    assert _check(valid.body, Delivery(chars=len(TABLE)), book, ())
    invalid = road_draft.split_table(TABLE.replace("42.70", "987.65"))
    assert _check(invalid.table, rules, book, ())
