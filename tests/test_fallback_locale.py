"""Offline language and evidence checks for failed, already-bound turns."""

import sqlite3
from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import auxiliary, conversation, knowledge, retrieval, unified_graph
from engine.adapters import from_metr_la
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
        tool_catalog={"predict_traffic": "Historical backtest"},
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
    assert "output" not in reply and reply["decision"].route == "forecast"
    evaluate.assert_not_called()
    agent._fire_exec.assert_not_called()
    validated = reply["validated"]
    assert validated["tool"] == "predict_traffic" and validated["params"] == params
    out = auxiliary.forecast(dict(state, **reply), validated["params"])
    assert_local(out, lang)
    assert out["trace"]["constraint_error"] == reason
    assert (
        out["trace"]["query_executed"]
        == evaluate.called
        == (reason == "no_observations")
    )
    assert out["result"]["needs_user"]
    agent._fire_exec.assert_not_called()


@pytest.fixture(scope="module")
def fallback_dataset():
    return from_metr_la("data/METR-LA.h5")


@pytest.fixture
def fallback_agent(fallback_dataset, monkeypatch):
    monkeypatch.setenv("SESSION_DB", "")
    monkeypatch.setenv("PROD_LA_ONLY", "1")
    monkeypatch.setenv("REQUIRE_MODEL", "1")
    return TrafficAgent(fallback_dataset, llm=Mock(spec=["chat_json"]))


@pytest.mark.parametrize("fault", ["timeout", "invalid_schema", "not_configured"])
def test_failed_plan_preserves_active_ranking(fallback_agent, fault):
    agent = fallback_agent
    model = agent.llm
    model.chat_json.return_value = {"turn": {"op": "query", "change": {
        "metric": "speed", "day": "2012-04-17", "hours": [17, 19],
        "group": "sensors", "order": "asc", "limit": 4,
    }}}
    first = agent.answer("“4月17日17点到19点最慢的四个测点是哪些？”", session_id="stable")
    second = first["result"]["items"][1]
    assert second["sensor"] == "718045" and round(second["speed"], 2) == 10.28
    before = deepcopy(agent._last["stable"])
    if fault == "timeout":
        model.chat_json.side_effect = TimeoutError("timeout")
    elif fault == "invalid_schema":
        model.chat_json.return_value = {"intent_type": "broken"}
    else:
        agent.llm = None
    capture, execute = Mock(), Mock()
    failed = agent.answer(
        "能查看4月10日8点的实测地图吗？只问能否，不要打开。",
        session_id="stable", on_exec=capture, action_executor=execute,
        action_context={"result_id": first["result_id"], "tool": first["tool"]},
    )
    assert failed["planner_status"] == "failed"
    assert failed["trace"]["fault_type"] == fault
    assert failed["trace"]["query_executed"] is False
    assert not failed.get("actions") and not failed.get("result_id")
    capture.assert_not_called()
    execute.assert_not_called()
    assert agent._last["stable"] == before

    agent.llm = model
    model.chat_json.side_effect = None
    model.chat_json.return_value = {"turn": {
        "op": "read", "source": "active", "positions": [2],
        "selection_quote": "原来排第二的那个",
    }}
    follow = agent.answer("原来排第二的那个呢？", session_id="stable")
    assert follow["result"]["items"] == [second]
    assert "718045" in follow["answer"] and "10.28" in follow["answer"]


def test_invalid_plan_cannot_replay_result_action(fallback_agent):
    execute = Mock()
    fallback_agent.llm.chat_json.return_value = {"intent_type": "broken"}
    out = fallback_agent.answer(
        "把它画出来", action_executor=execute,
        action_context={"result_id": "r1", "tool": "daily_slowest_sensor"},
    )
    assert out["trace"]["fault_type"] == "invalid_schema"
    assert not out.get("actions") and not out.get("result_id")
    execute.assert_not_called()


def test_missing_model_limits_offline_reader_to_optional_cli(fallback_agent, monkeypatch):
    agent = fallback_agent
    agent.llm = None
    question = "“2012年4月10日的实测地图”"
    capture, execute = Mock(), Mock()
    required = agent.answer(question, on_exec=capture)
    monkeypatch.setenv("REQUIRE_MODEL", "0")
    web = agent.answer(question, on_exec=capture, action_executor=execute)
    for out in (required, web):
        assert out["trace"]["fault_type"] == "not_configured"
        assert out["trace"]["query_executed"] is False
        assert not out.get("actions") and not out.get("result_id")
    capture.assert_not_called()
    execute.assert_not_called()
    cli = agent.answer(question)
    assert cli["trace"]["query_executed"] is True
    assert cli["result"]["kind"] == "daily_speed_map"
    assert cli["result"]["date"] == "2012-04-10"


def test_failure_does_not_infer_a_knowledge_request(fallback_agent):
    model = fallback_agent.llm
    model.chat_json.side_effect = TimeoutError("timeout")
    out = fallback_agent.answer("红圈是什么意思")
    assert out["trace"]["fault_type"] == "timeout"
    assert out["trace"]["query_executed"] is False
    assert out["via"] == "model_unavailable"
    assert not out.get("actions") and not out.get("result_id")
    model.chat_json.assert_called_once()
    model.chat_json.side_effect = None
    model.chat_json.return_value = {"intent_type": "knowledge"}
    article = fallback_agent.answer("红圈是什么意思")
    assert article["result"]["sources"] == ["daymap"]


@pytest.mark.parametrize("question", ["“导出本次对话”", "「导出本次对话」", '"导出本次对话"'])
def test_authorization_receives_original_quotes(fallback_agent, question):
    model = fallback_agent.llm
    model.chat_json.side_effect = [{"request": {"task": "export_chat"}}, {"grant": "none"}]
    out = fallback_agent.answer(question)
    plan, authorization = model.chat_json.call_args_list
    assert question in plan.args[0][-1]["content"]
    assert authorization.args[0][-1]["content"] == question
    assert not out.get("actions") and not out.get("result_id")


def test_coverage_dispatch_does_not_stage_a_map(fallback_agent):
    text = "可以按日期查看单日地图。"
    out = fallback_agent._unified_dispatch({
        "agent": fallback_agent, "question": "能看单日地图吗？只问功能，不要打开。",
        "lang": "zh", "validated": {"intent_type": "scope_answer",
                                   "topic": "coverage", "response": text},
    })
    assert out["answer"] == text and out["via"] == "conversation"
    assert out["result"]["kind"] == "dataset_scope"
    assert not out["result"].get("pending_map") and not out.get("actions")
    fallback_agent.llm.chat_json.assert_not_called()


@pytest.mark.parametrize("fault", ["timeout", "invalid", "absent"])
@pytest.mark.parametrize("question", ["你有预测的功能吗", "可以做回测吗？", "能复核预测误差吗？"])
def test_unbound_capability_cannot_become_a_research_paper(fallback_agent, fault, question):
    if fault == "timeout":
        fallback_agent.llm.chat_json.side_effect = TimeoutError("timeout")
    elif fault == "invalid":
        fallback_agent.llm.chat_json.return_value = {"intent_type":"invalid"}
    else:
        fallback_agent.llm = None
    out = fallback_agent.answer(question)
    assert out["via"] == "model_unavailable"
    assert not out["trace"]["query_executed"] and not out.get("actions")
    assert not out["result"].get("sources")
