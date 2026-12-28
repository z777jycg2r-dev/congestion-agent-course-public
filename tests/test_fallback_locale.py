"""Offline language and evidence checks for failed, already-bound turns."""

import sqlite3
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import auxiliary, conversation, knowledge, retrieval, unified_graph
from engine.agent import TrafficAgent, _language_trace
from engine.i18n_answer import localize_boundary

LANGS = ("zh", "en", "vi")
QUESTION = (
    "Please leave all figures out. Would a short roadside count be a measurement "
    "of the full hour, or an estimate? State only the distinction."
)


def assert_local(out, lang):
    # Include the final localization pass used by TrafficAgent.answer.
    text = localize_boundary(out, lang, "", list, dict) or out["answer"]
    assert text == out["answer"]
    assert _language_trace(text, "zh", "manual", lang, "explicit")["lang_match"] is True
    assert not out.get("actions") and not out.get("result_id")


def dispatch(q, lang, model):
    agent = TrafficAgent.__new__(TrafficAgent)
    agent.ds = SimpleNamespace(source="METR-LA")
    agent.llm = model
    agent.tool_catalog = {}
    agent._last_get = lambda: {}
    return agent._unified_dispatch(
        {
            "question": q,
            "lang": lang,
            "ui_lang": "zh",
            "validated": {"intent_type": "knowledge"},
        }
    )


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("failure", ["offline", "timeout", "empty", "invalid"])
def test_confirmed_knowledge_owns_its_empty_result(lang, failure):
    model = Mock()
    if failure == "timeout":
        model.chat_json.side_effect = TimeoutError("private details")
    else:
        model.chat_json.return_value = {
            "sources": [] if failure == "empty" else ["invented"]
        }
    out = dispatch(QUESTION, lang, None if failure == "offline" else model)
    assert_local(out, lang)
    assert out["result"]["sources"] == out["result"]["citations"] == []
    assert out["trace"]["composition"] == "no_hit"
    assert not out["trace"]["query_executed"]
    assert "private details" not in str(out)
    assert f"/knowledge?lang={lang}" in out["answer"]
    assert not any(c.isdigit() for c in out["answer"])


@pytest.mark.parametrize("lang", LANGS)
def test_unavailable_index_distinct_from_no_hit(monkeypatch, lang):
    monkeypatch.setattr(
        retrieval, "rank", Mock(side_effect=sqlite3.OperationalError("private details"))
    )
    model = Mock()
    out = dispatch("What is signal timing?", lang, model)
    assert_local(out, lang)
    assert out["trace"]["retrieval"] == "unavailable"
    assert out["result"]["sources"] == [] and "private details" not in str(out)
    assert not knowledge.search("What is signal timing?")
    model.chat_json.assert_not_called()


def test_lookup_probe_does_not_claim_a_data_turn():
    assert knowledge.answer("2012-05-13 08:00 sensor 764949", "en") is None
    assert knowledge.answer(QUESTION, "en") is None


@pytest.mark.parametrize("lang", LANGS)
def test_wrong_language_draft_does_not_displace_local_evidence(lang):
    bad = (
        "This is an answer in the wrong language."
        if lang == "zh"
        else "这是不符合所选语言的回答。"
    )
    model = Mock()
    model.chat_json.side_effect = [
        {"sources": ["timing"], "answer": bad, "compact": True},
        {"supported": True},
    ]
    out = dispatch("What is signal timing?", lang, model)
    assert_local(out, lang)
    assert bad not in out["answer"]
    assert out["result"]["sources"] == ["timing"]
    assert knowledge.NOTES["timing"]["i18n"][lang][1] in out["answer"]


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("style", ["auto", "bullets"])
def test_failed_repair_does_not_replay_mistagged_text(lang, style):
    old = (
        "The knowledge base has no source for this answer."
        if lang == "zh"
        else "未找到可核实的来源。"
    )
    state = {
        "lang": lang,
        "ui_lang": "zh",
        "question": "Please revise.",
        "agent": SimpleNamespace(llm=None),
        "previous_reply": {"lang": lang, "kind": "knowledge", "answer": old},
    }
    out = conversation.respond(state, {"intent_type": "revise_reply", "format": style})
    assert_local(out, lang)
    assert old not in out["answer"]
    assert out["trace"]["composition"] == "fallback"


def test_failed_revision_keeps_exact_data_and_links():
    original = "The measured speed was 60.10 mph. [Data](/dashboard)"
    model = Mock()
    model.chat_json.return_value = {
        "answer": "The measured speed was 60.11 mph. [Data](/dashboard)"
    }
    out = conversation.respond(
        {
            "lang": "en",
            "agent": SimpleNamespace(llm=model),
            "question": "Please rephrase.",
            "previous_reply": {
                "lang": "en",
                "kind": "observed_speed",
                "answer": original,
            },
        },
        {
            "intent_type": "revise_reply",
            "response": original.replace("/dashboard", "/map"),
        },
    )
    assert out["answer"] == original
    assert (
        out["trace"]["review_issue"] == out["trace"]["final_issue"] == "altered_facts"
    )


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({"road_id": "654321"}, "sensor"),
        ({"road_id": "000000"}, "unknown_sensor"),
        ({"road_id": "123456", "horizon_min": 15.0}, "unsupported"),
        ({"road_id": "123456", "view": "invalid"}, "parameters"),
        ({"road_id": "123456", "extra": True}, "parameters"),
        ({"road_id": "123456", "horizon_min": 30}, "no_observations"),
    ],
)
def test_forecast_failure_has_no_chart_handle(monkeypatch, lang, params, reason):
    evaluate = Mock(return_value={"error": "not enough records"})
    monkeypatch.setattr(auxiliary.tools, "evaluate_forecast", evaluate)
    agent = SimpleNamespace(
        ds=SimpleNamespace(
            source="METR-LA",
            cutoff=datetime(2012, 5, 14),
            version="v1",
            records=[SimpleNamespace(road_id="METR-123456")],
        ),
        _fire_exec=Mock(),
    )
    state = {
        "lang": lang,
        "agent": agent,
        "question": "Backtest",
        "last": {},
        "scope": SimpleNamespace(
            sensor="000000" if reason == "unknown_sensor" else "123456",
            start=None,
            hours=None,
        ),
        "plan": {
            "intent_type": "query_tool",
            "tool": "predict_traffic",
            "params": params,
        },
    }
    reply = unified_graph.validate(state)
    assert not reply["error"]
    out = reply["output"]
    assert_local(out, lang)
    assert out["trace"]["constraint_error"] == reason
    assert (
        out["trace"]["query_executed"]
        == evaluate.called
        == (reason == "no_observations")
    )
    assert out["result"]["needs_user"]
    agent._fire_exec.assert_not_called()
