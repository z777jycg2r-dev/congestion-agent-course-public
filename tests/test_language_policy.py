"""Reply-language preferences must survive transport and apply only to this request."""

import io
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_web import Handler
from engine import unified_graph
from engine.agent import TrafficAgent, _language_trace, _resolve_answer_lang


@pytest.mark.parametrize(
    ("question", "ui", "expected"),
    [
        ("请用越南语回答我", "zh", "vi"),
        ("帮我查一下，改用英文回答。", "vi", "en"),
        ("Please reply in Chinese.", "en", "zh"),
        ("Vui lòng trả lời bằng tiếng Anh", "vi", "en"),
    ],
)
def test_explicit_reply_language(question, ui, expected):
    assert _resolve_answer_lang(question, ui, "manual") == (expected, "explicit")
    assert _resolve_answer_lang(question, ui) == (expected, "explicit")


@pytest.mark.parametrize(
    "question",
    [
        "现在是什么语言",
        "为什么我选择了越南语你还在说中文",
        "你到底听懂我的意思没有",
        "你怎么完全没听懂呀",
    ],
)
def test_manual_language_beats_inference_without_reclassifying_a_complaint(question):
    assert _resolve_answer_lang(question, "vi", "manual") == ("vi", "ui")
    assert _resolve_answer_lang(question, "vi") == ("zh", "question")


@pytest.mark.parametrize(
    ("text", "lang", "detected", "matches"),
    [
        ("这是一段中文回答。", "vi", "zh", False),
        ("The sensors recorded valid traffic data.", "zh", "en", False),
        ("Tôi đang trả lời bằng tiếng Việt.", "vi", "vi", True),
        ("The sensors recorded valid traffic data.", "vi", "en", False),
        ("54.15 mph", "zh", None, None),
    ],
)
def test_language_trace_checks_the_final_text(text, lang, detected, matches):
    trace = _language_trace(text, lang, "manual", lang, "ui")
    assert trace["detected_lang"] == detected
    assert trace["lang_match"] is matches


def test_manual_language_reaches_graph_and_response(monkeypatch):
    """Exercise HTTP dispatch and prevent the old dataset template replacing an edited reply."""
    monkeypatch.setenv("UNIFIED_GRAPH", "1")
    agent = TrafficAgent.__new__(TrafficAgent)
    agent._local = threading.local()
    agent._set_session = Mock()
    agent.ds = SimpleNamespace(source="METR-LA", version="test")
    agent._llm_enabled = lambda: True
    agent._remember_turn = Mock()
    monkeypatch.setattr(Handler, "agent", agent)
    generated = "1. Xem tốc độ.\n2. So sánh các ngày."

    def fake_graph(agent, q, lang, road):
        assert agent._local.ui_lang == lang == agent._local.answer_lang == "vi"
        assert agent._local.lang_mode == "manual"
        return {
            "answer": generated,
            "via": "conversation",
            "tool": "general",
            "trace": {"conversation": True},
            "result": {"kind": "dataset_scope", "datasets": [{"id": "metr_la"}]},
        }

    monkeypatch.setattr(unified_graph, "run_unified", fake_graph)
    req = {"q": "逐条列出来", "lang": "vi", "lang_mode": "manual"}
    body = json.dumps(req).encode()
    handler = Handler.__new__(Handler)
    handler.path = "/api/ask"
    handler.rfile = io.BytesIO(body)
    handler.headers = {"Content-Length": str(len(body))}
    handler._send = Mock()
    handler.do_POST()
    status, response = handler._send.call_args.args
    assert status == 200
    assert response["answer"] == generated
    assert not any(response["answer_i18n"].values())
    trace = response["trace"]
    assert trace["lang_source"] == "ui"
    assert trace["lang"] == trace["ui_lang"] == trace["detected_lang"] == "vi"
    assert not hasattr(agent._local, "answer_lang")


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What can you do?", "en"),
        ("do you understand me?", "en"),
        ("Bạn làm được gì?", "vi"),
        ("Xin chao", "vi"),
    ],
)
def test_auto_latin_prompt_after_manual_switch(question, expected):
    assert _resolve_answer_lang(question, "zh", "auto") == (expected, "question")
    assert _resolve_answer_lang(question, "zh", "manual") == ("zh", "ui")


@pytest.mark.parametrize("question,expected", [
    ("切换到越南语", "vi"),
    ("以后都用英文回答", "en"),
    ("Please switch to Chinese.", "zh"),
    ("Chuyển sang tiếng Anh", "en"),
    ("请用英文回答这条", None),
    ("为什么切换到越南语你还在讲中文", None),
    ("不要切换到英语", None),
    ("How can I switch to Chinese?", None),
])
def test_saved_preference_requires_a_standalone_command(question, expected):
    from engine.agent import language_switch
    assert language_switch(question) == expected
    if expected:
        assert _resolve_answer_lang(question, "zh", "manual") == (expected, "explicit")


def test_language_change_does_not_repeat_prior_capabilities():
    from engine.conversation import respond
    state = {"question": "切换到越南语", "lang": "vi",
             "previous_reply": {"kind": "dataset_scope", "answer": "1. 查询速度"}}
    out = respond(state, {"intent_type": "revise_reply"})
    assert out["answer"] == "Đã chuyển sang tiếng Việt."
    assert not out["trace"]["query_executed"]


@pytest.mark.parametrize("lang,word", [("en", "coverage"), ("vi", "độ phủ")])
def test_rank_facts_and_links_stay_together(lang, word):
    from engine.result_tools import ranked_answer
    card = dict(metric="day_rank", date_from="2012-05-01", date_to="2012-05-31",
                weekdays=[3], links={"dashboard": "/dashboard?date=2012-05-24"},
                ranked_days=[dict(date="2012-05-24", mean=55.1519, coverage=.993, n_valid=59200)])
    answer = ranked_answer(card, lang, "evidence")
    assert "2012-05-24 · 55.15 mph" in answer
    assert word + " 99.3%" in answer
    assert "59,200" in answer and card["links"]["dashboard"] in answer
    assert not any("一" <= c <= "鿿" for c in answer)


def test_memory_recall_reads_the_last_turn_not_a_greeting_or_stale_card():
    from engine.i18n_answer import localize_boundary
    out = {"result": {"kind": "memory_facts"}}
    history = [{"role": "user", "content": "Which dates?"},
               {"role": "assistant", "presentation": {"kind": "result_analysis"}}]
    last = {"last_read": {"op": "gap", "positions": [1, 3]}}
    def recall():
        return localize_boundary(out, "vi", "我刚刚问的什么", lambda: history, lambda: last)
    assert "hạng 1 và hạng 3" in recall()
    history[-1]["presentation"]["kind"] = "conversation"
    assert "Which dates?" in recall()


def test_unsupported_year_reports_actual_coverage_in_english():
    from engine.i18n_answer import localize_boundary
    out = {"answer": "超出数据范围", "result": dict(kind="out_of_range", year_out=True,
           requested_year=2025, coverage_from="2012-03-01", coverage_to="2012-06-27")}
    answer = localize_boundary(out, "en", "", list, dict)
    assert "2025" in answer and "2012-03-01 to 2012-06-27" in answer
