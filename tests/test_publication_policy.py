"""Offline coverage of the complete visible reply, including read-only cards."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import road_answer, road_decision, road_delivery
from engine.query_scope import Scope
from engine.turn_plan import Delivery, RoadPlan
from engine.visualizations import _project, roads


def request(rank=1, *, lang="en", **changes):
    spec = dict(mode="latest", purpose="advice", sections=["advice"], ranks=[rank], options=1)
    plan = RoadPlan(**{**spec, **changes})
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA", version="offline"),
                            _local=SimpleNamespace(action_context={}), llm=Mock(), _fire_exec=Mock())
    state = dict(agent=agent, scope=Scope(), last={}, history=[], lang=lang, question="",
                 signals={}, validated={"road": plan.model_dump(mode="json", exclude_defaults=True)})
    state["output"] = road_decision.decide(state)["output"]
    agent.llm.chat_json.assert_not_called()
    agent.llm.chat.assert_not_called()
    return state, plan


def deliver(state, **choice):
    original = deepcopy(state["validated"])
    output = state["output"]
    evidence = deepcopy(output["result"]["advice"])
    model = state["agent"].llm
    model.chat_json.return_value = {"ids": [], "count": 1, **choice}
    model.chat.return_value = output["result"]["items"][0]["name"] + " · Check first."
    out = road_answer.compose(state, output)
    assert state["validated"] == original
    assert out["result"]["advice"] == evidence
    assert out["actions"] == []
    return out


@pytest.mark.parametrize("rank,count,cite", [(1, 2, False), (2, 1, True), (2, 1, False), (1, 1, False)])
def test_text_with_only_a_count_cannot_add_an_operational_card(rank, count, cite):
    state, _ = request(rank, delivery=Delivery(form="text", cite=cite))
    out = deliver(state, count=count)
    assert out["trace"]["composition"] == "evidence-writer"
    assert ("(/knowledge?" in out["answer"]) == cite
    assert _project(out, None, {}) is None


@pytest.mark.parametrize("lang", ["en", "vi", "zh"])
@pytest.mark.parametrize("rank", [1, 2])
def test_card_projects_only_the_same_check_without_mutating_evidence(rank, lang):
    state, plan = request(rank, lang=lang, delivery=Delivery(form="text"))
    out = deliver(state, projection="check")
    result = out["result"]
    chart, ids = _project(out, None, {})
    option, = chart["datasets"]["options"]
    assert ids == [out["result_id"]]
    assert option["actionable"] is False
    assert option["text"] == out["answer"].rstrip("。.")
    assert option["text"] != result["advice"][0]["options"][0]["text"]
    assert {r["id"] for r in chart["datasets"]["requirements"]} == {option["id"]}
    road_delivery.bind_advice_view(out["trace"], result, plan, plan.delivery, lang)
    assert _project(out, None, {}) == (chart, ids)


def test_open_proposal_is_still_one_verified_path():
    state, _ = request()
    out = deliver(state)
    chart, _ = _project(out, None, {})
    data = chart["datasets"]
    case, = out["result"]["advice"]
    assert len(data["options"]) == len(data["paths"]) == len(data["citations"]) == 1
    assert data["options"][0]["text"] == case["options"][0]["text"]
    assert data["options"][0]["id"] == "shift"
    assert chart["scope"]["entity_id"] == case["road"]
    assert chart["scope"]["hour"] == case["hour"]


@pytest.mark.parametrize("change", [
    {"reuse": True}, {"prior": True}, {"count": 2}, {"projection": "compact"},
    {"projection": "single_metric"}, {"projection": "unrecognized"},
])
def test_no_later_choice_can_reopen_a_bounded_reply(change):
    state, plan = request(view="advice_path")
    out = deliver(state)
    out["trace"]["presentation_selection"].update(change)
    road_delivery.bind_advice_view(out["trace"], out["result"], plan, plan.delivery, "en")
    assert _project(out, None, {}) is None
    with pytest.raises(ValueError):
        roads.advice_path(out["result"])


def test_selection_and_source_are_checked_again_at_render():
    state, _ = request(2)
    out = deliver(state, projection="check")
    result = out["result"]
    assert _project(out, None, {})
    case, = result["advice"]
    case["citations"][0]["source"] = "Additional unverified steps"
    with pytest.raises(ValueError):
        roads.advice_path(result)


def test_committed_scope_and_layout_survive_unrelated_tool_hints():
    state, plan = request(purpose="rank", sections=["ranking"], options=None,
                          delivery=Delivery(fields=("road", "coverage")))
    state["bound_task"] = SimpleNamespace(road=plan)
    state["validated"] = {"road": {"mode": "latest", "ranks": [2]}}
    state["scope"] = Scope(hours=(6, 7), weekdays=(0,))
    out = road_decision.decide(state)["output"]
    assert out["result"]["road_context"]["hours"] == [0, 24]
    assert out["result"]["road_context"]["weekdays"] == []
    assert out["result"]["items"] == out["result"]["ranking"][:1]
    assert out["trace"]["intent_plan"]["road"]["delivery"]["fields"] == ["road", "coverage"]
    assert road_decision._presentation_scope(state, plan, {}) is plan
    assert not state["agent"].llm.mock_calls


def test_failed_writer_keeps_one_prerequisite_and_its_actual_source():
    state, _ = request(2, delivery=Delivery(form="text", cite=True))
    state["agent"].llm.chat.side_effect = TimeoutError()
    out = deliver(state, projection="check")
    assert out["trace"]["composition"] == "verified_fallback"
    case, = out["result"]["advice"]
    option, other = case["options"]
    assert "First check " in out["answer"]
    assert option["text"] not in out["answer"]
    assert f"#{option['card']})" in out["answer"]
    assert f"#{other['card']})" not in out["answer"]
    assert not _project(out, None, {})


@pytest.mark.parametrize("view", ["auto", "advice_path"])
def test_explicit_table_projects_checks_before_field_rendering(view):
    state, _ = request(2, view=view, delivery=Delivery(form="table", fields=("road", "advice")))
    out = deliver(state, projection="check")
    assert out["trace"]["composition"] == "verified_fields"
    case, = out["result"]["advice"]
    assert "First check " in out["answer"]
    assert all(o["text"] not in out["answer"] for o in case["options"])
    assert not _project(out, None, {})


def test_change_of_subject_keeps_a_reused_compact_layout_closed():
    initial, _ = request(delivery=Delivery(form="text"))
    prior = deliver(initial, projection="compact")
    assert not _project(prior, None, {})
    current, _ = request(2)
    current["last"] = prior
    current["validated"]["road"].update(mode="follow", operation="inspect")
    current["output"] = road_decision.decide(current)["output"]
    reply = deliver(current, reuse=True)
    ctx = reply["result"]["road_context"]
    assert ctx["advice_scope"] == "compact"
    assert not reply["trace"]["query_executed"]
    assert ctx["selected"] != prior["result"]["road_context"]["selected"]
    assert not _project(reply, None, {})


def test_an_explicit_analytical_view_cannot_expand_closed_columns():
    state, plan = request(purpose="rank", sections=["ranking"], view="road_coverage",
                          delivery=Delivery(fields=("road", "coverage")), options=None)
    out = state["output"]
    roads.bind_view(out["trace"], out["result"], plan, plan.delivery)
    assert not _project(out, None, {})
    assert state["validated"]["road"]["view"] == "road_coverage"


def test_full_deterministic_report_keeps_its_bound_paths():
    state, _ = request(purpose="advice", ranks=[], sections=["ranking", "hours", "advice"],
                       options=None)
    out = deliver(state, count=2)
    chart, _ = _project(out, None, {})
    assert out["trace"]["composition"] == "verified_table"
    assert len(chart["datasets"]["paths"]) == 2
    assert all(o["text"] in out["answer"] for o in chart["datasets"]["options"])


def test_request_for_a_card_does_not_grant_a_field_response():
    state, _ = request(2, view="advice_path", delivery=Delivery(form="text"))
    out = deliver(state)
    chart, _ = _project(out, None, {})
    option, = chart["datasets"]["options"]
    assert "First check " in option["text"]
    assert "coordinate clearance" not in option["text"]


def test_unbound_graph_options_are_not_a_card():
    state, _ = request()
    out = state["output"]
    with pytest.raises(ValueError):
        roads.advice_path(out["result"])


def bound_reply(state, plan, choice, draft="Send patrols immediately."):
    state["bound_task"] = SimpleNamespace(road=plan)
    model = state["agent"].llm
    model.chat_json.return_value = {"ids": [], "count": 1, **choice}
    model.chat.return_value = draft
    return road_answer.compose(state, state["output"])


@pytest.mark.parametrize("view", ["auto", "road_hour_grid", "road_coverage", "none"])
def test_citation_never_grants_field_response_or_analytical_view(view):
    state, plan = request(2, view=view, delivery=Delivery(form="text", cite=True))
    out = bound_reply(state, plan, {"projection": "check"})
    state["agent"].llm.chat.assert_not_called()
    assert "First check" in out["answer"] and "#incident)" in out["answer"]
    assert "#measures)" not in out["answer"] and "patrol" not in out["answer"]
    chart = _project(out, None, {})
    if view == "auto":
        option, = chart[0]["datasets"]["options"]
        assert option["text"] in out["answer"] and option["id"] == "M03"
    else:
        assert not chart


@pytest.mark.parametrize("options,selected", [(None, "shift"), (1, "M02"), (2, "M02")])
def test_report_binds_ids_before_rendering_any_proposal(options, selected):
    state, plan = request(options=options, sections=["ranking", "hours", "advice"])
    state["question"] = "Evaluate diversion" if selected == "M02" else "One proposal"
    choice = {"ids": ["M02"], "mention": "diversion"} if selected == "M02" else {}
    out = bound_reply(state, plan, choice)
    case, = out["result"]["advice"]
    for option in case["options"]:
        visible = option["id"] == selected
        assert (option["text"] in out["answer"]) == visible
        assert (f"#{option['card']})" in out["answer"]) == visible
    assert out["result"]["road_context"]["presented_options"][case["road"]] == [selected]


@pytest.mark.parametrize("shape", [Delivery(), Delivery(form="table", fields=("road", "advice"))])
def test_single_metric_is_the_same_verified_outcome_across_shapes(shape):
    state, plan = request(delivery=shape)
    out = bound_reply(state, plan, {"projection": "single_metric"},
                      "Foothill Freeway · Check delay, speed and queue length.")
    assert "staggered departures" in out["answer"] and "delay" in out["answer"]
    assert "speed" not in out["answer"] and "queue" not in out["answer"]
    assert not _project(out, None, {})


def test_unknown_projection_from_real_selection_stays_closed():
    state, plan = request(view="advice_path")
    out = bound_reply(state, plan, {"projection": "future_phase"})
    assert "First check" in out["answer"] and "patrol" not in out["answer"]
    assert not _project(out, None, {})


def test_full_initial_cohort_survives_failed_explanation():
    state, plan = request(ranks=[], options=None, delivery=Delivery(form="text"),
                          sections=["ranking", "hours", "advice", "explain"])
    state["agent"].llm.chat.side_effect = TimeoutError()
    out = bound_reply(state, plan, {"count": 2})
    assert all(part in out["answer"] for part in (
        "Foothill", "Glendale", "01:00", "08:00", "0.19", "0.13", "1.15", "1.94",
        "hourly traffic counts", "incident reports", "cannot establish cause"))
    assert not _project(out, None, {})


@pytest.mark.parametrize("lang", ["zh", "en", "vi"])
def test_one_road_can_receive_verified_catalogue_without_free_text(lang):
    state, _ = request(lang=lang, options=None)
    out = deliver(state, count=2, mention="", projection="full", catalog_only=True)
    state["agent"].llm.chat.assert_not_called()
    assert out["trace"]["composition"] == "verified_interventions"
    case, = out["result"]["advice"]
    selected = out["result"]["road_context"]["presented_options"][case["road"]]
    assert len(selected) == 2
    assert case["road"] in out["answer"] and "01:00" in out["answer"]
    for option in case["options"]:
        assert (option["text"] in out["answer"]) == (option["id"] in selected)
    chart, _ = _project(out, None, {})
    assert chart["kind"] == "advice_path"


def test_bounded_single_road_selection_can_never_publish_full_catalogue():
    state, _ = request(options=None)
    out = deliver(state, projection="check", count=2, catalog_only=True)
    assert out["trace"]["composition"] == "verified_check"
    assert "First check " in out["answer"]
    assert not any(o["text"] in out["answer"] for o in out["result"]["advice"][0]["options"])
