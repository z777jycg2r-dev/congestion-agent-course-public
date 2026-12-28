"""Offline composition tests with real paired observations and mocked prose."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import road_answer, road_decision, road_draft
from engine.query_scope import Scope
from engine.visualizations import _project, roads


def render(draft, *, choice=None, lang="en", **kwargs):
    llm = Mock()
    llm.chat_json.return_value = choice or {}
    llm.chat.side_effect = draft if isinstance(draft, (list, Exception)) else None
    llm.chat.return_value = draft
    agent = SimpleNamespace(
        ds=SimpleNamespace(source="METR-LA", version="fixture"),
        llm=llm,
        _local=SimpleNamespace(action_context={}),
        _fire_exec=Mock(),
    )
    plan = {"mode": "latest", "sections": ["advice"], "ranks": [1]}
    plan.update(kwargs)
    state = {
        "agent": agent,
        "validated": {"road": plan},
        "last": {},
        "scope": Scope(),
        "question": "Review",
        "history": [],
        "lang": lang,
        "signals": {},
    }
    original = json.dumps(plan)
    out = road_decision.decide(state)["output"]
    state["output"] = out
    result = road_answer.compose(state, out)
    assert json.dumps(state["validated"]["road"]) == original
    assert result["actions"] == []
    return result, llm


@pytest.mark.parametrize(
    "destination", ["recurring", "/wrong", "https://invalid.example"]
)
def test_bad_destination_cannot_erase_good_body(destination):
    body = "Foothill Freeway · 01:00–02:00 · Check demand"
    out, llm = render(
        f"{body}（[recurring]({destination})）。",
        delivery={"sentences": 1, "cite": True, "form": "text"},
    )
    assert out["answer"] == body + "。"
    assert out["trace"]["composition"] == "evidence-writer"
    assert llm.chat.call_count == 1
    assert _project(out, None, {}) is None


def test_prose_validated_even_if_citation_metadata_is_bad():
    invalid = json.dumps(
        {"body": "Foothill Freeway lost 912.23 mph.", "citation_ids": ["recurring"]}
    )
    valid = json.dumps(
        {
            "body": "Foothill Freeway · Check demand.",
            "citation_ids": ["invalid", 42, "recurring", "recurring"],
        }
    )
    out, _ = render([invalid, valid], delivery={"cite": True})
    assert out["trace"]["writer_attempts"] == 2
    assert out["trace"]["citation_ids"] == ["recurring"]
    assert out["answer"].count("](/knowledge?lang=en#recurring)") == 1
    assert "invalid" not in out["answer"] and "912" not in out["answer"]


def test_untrusted_source_never_supplies_link_or_title():
    sources = road_draft.catalog(
        {
            "citations": [
                {"id": "incident", "title": "untrusted", "href": "/wrong"},
                {"id": "../bad", "title": "bad", "href": "/other"},
            ]
        },
        "vi",
    )
    assert list(sources) == ["incident"]
    assert road_draft.links(sources, "vi").endswith("](/knowledge?lang=vi#incident)")
    draft = road_draft.read('{"body":"Useful prose", "citation_ids":{}}', sources)
    assert draft.body == "Useful prose" and draft.citation_ids == ()
    with pytest.raises(ValueError):
        road_draft.read("<script>unsafe</script>", sources)
    assert (
        road_draft.read("[unsupported 998 mph](/bad)", sources).body
        == "unsupported 998 mph"
    )


def test_editor_cannot_remove_a_subject_or_attach_its_own_url():
    body = "Foothill Freeway and Glendale Freeway both require a check of available spare capacity and traffic restrictions."
    edit = json.dumps({"accept": False, "answer": "Glendale Freeway [only](/invalid)"})
    out, _ = render([body, edit], ranks=[], limit=2)
    assert out["trace"]["editor"] == "kept" and out["answer"] == body


def test_partial_subject_list_repaired_before_delivery():
    full = "Foothill Freeway and Glendale Freeway · Check capacity."
    out, _ = render(["Foothill Freeway · Check capacity.", full], ranks=[], limit=2)
    assert out["answer"] == full and out["trace"]["writer_attempts"] == 2


@pytest.mark.parametrize("lang", ["zh", "en", "vi"])
def test_short_fallback_comes_from_the_selected_graph_check(lang):
    out, _ = render(
        TimeoutError(), lang=lang, ranks=[2], delivery={"sentences": 1, "cite": True}
    )
    row = out["result"]["items"][0]
    assert row["name"] in out["answer"]
    assert f"{row['peak']['hour']:02}:00" in out["answer"]
    assert out["trace"]["composition"] == "verified_fallback"
    assert _project(out, None, {}) is None


@pytest.mark.parametrize(
    "delivery", [{"form": "text"}, {}, {"fields": ["road", "advice"]}]
)
def test_bounded_advice_does_not_silently_expand_in_a_card(delivery):
    out, _ = render("Foothill Freeway · Check demand.", options=1, delivery=delivery)
    assert _project(out, None, {}) is None
    assert len(out["result"]["advice"][0]["options"]) > 1


def test_semantic_prerequisite_projection_cannot_trigger_field_work():
    out, llm = render(
        "", ranks=[2], choice={"ids": [], "count": 1, "projection": "check"}
    )
    assert out["trace"]["composition"] == "verified_check"
    assert (
        "incident reports" in out["answer"]
        and "coordinate clearance" not in out["answer"]
    )
    llm.chat.assert_not_called()
    assert _project(out, None, {}) is None


def test_explicit_card_only_uses_the_displayed_road_and_option():
    out, _ = render("Foothill Freeway · Check demand.", view="advice_path", options=1)
    view, _ = _project(out, None, {})
    result = out["result"]
    road = result["items"][0]["name"]
    assert view["scope"]["entity_id"] == road
    assert [o["id"] for o in view["datasets"]["options"]] == result["road_context"][
        "presented_options"
    ][road]
    with pytest.raises(ValueError):
        roads.road_hour_grid(result, result["ranking"][1]["name"])


def test_membership_projection_uses_all_contributing_sensors_without_a_writer():
    out, llm = render("", sections=["explain"], choice={"fields": [], "members": True})
    row = out["result"]["items"][0]
    assert len(row["site_ids"]) > 1 and row["name"] in out["answer"]
    assert all(sensor in out["answer"] for sensor in row["site_ids"])
    llm.chat.assert_not_called()
    assert _project(out, None, {}) is None


def test_filtered_table_labels_the_population_inside_header():
    out, _ = render(
        "", sections=["ranking"], hours=[8, 9], ranks=[], delivery={"form": "table"}
    )
    header = out["answer"].splitlines()[0]
    r = out["result"]
    assert "08:00–09:00" in header
    assert f"{r['declining']} of {r['eligible']}" in header


@pytest.mark.parametrize("lang,qualifier", [
    ("zh", "覆盖率达标"), ("en", "coverage threshold"), ("vi", "đủ độ phủ"),
])
def test_combined_hour_and_check_names_coverage_population(lang, qualifier):
    out, _ = render("", lang=lang, sections=["hours", "advice"],
                    choice={"ids": [], "count": 1, "projection": "check"})
    assert out["trace"]["composition"] == "verified_check"
    assert qualifier in out["answer"]
    assert "01:00" in out["answer"]
