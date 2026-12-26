"""Dialogue quality contracts independent of a provider or a hand-written script."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine.conversation import respond


def state(q, lang="zh", **old):
    agent = SimpleNamespace(
        llm=Mock(),
        tool_catalog=dict.fromkeys(
            (
                "dashboard_stats",
                "visualize_map",
                "predict_traffic",
                "simulate_options",
                "query_traffic",
                "general",
                "compare_periods",
                "composite",
            )
        ),
        _capability_overview_answer=lambda *_: (
            "INTERNAL",
            {"datasets": [{"roads": 12}]},
        ),
    )
    return {
        "agent": agent,
        "question": q,
        "lang": lang,
        "ui_lang": lang,
        "previous_reply": old,
    }


@pytest.mark.parametrize(
    ("lang", "word"), [("zh", "地图"), ("en", "map"), ("vi", "bản đồ")]
)
def test_capability_projection(lang, word):
    s = state("what can I ask?", lang)
    out = respond(
        s, {"intent_type": "scope_answer", "format": "numbered", "item_limit": 4}
    )
    assert out["via"] == "conversation" and not out["trace"]["query_executed"]
    assert (
        word in out["answer"]
        and "INTERNAL" not in out["answer"]
        and "simulate" not in out["answer"]
    )
    assert len(out["answer"].splitlines()) == 4
    for i, line in enumerate(out["answer"].splitlines(), 1):
        assert line.startswith(f"{i}. ")
    s["agent"].llm.chat_json.assert_not_called()


def test_draft_reuse():
    s = state("hello", "en")
    out = respond(s, {"intent_type": "chat", "response": "Hello, how can I help you?"})
    assert out["result"]["llm"]["single_pass_planner_response"]
    assert out["trace"]["composition"] == "planner"
    s["agent"].llm.chat_json.assert_not_called()


def test_feedback_revises_substantive_reply_across_chat():
    s = state(
        "请重新分行",
        kind="conversation",
        answer="抱歉。",
        anchor={
            "kind": "dataset_scope",
            "lang": "zh",
            "format": "paragraph",
            "answer": "原来的一大段介绍。",
        },
    )
    out = respond(
        s,
        {
            "intent_type": "revise_reply",
            "format": "numbered",
            "response": "好的，我可以逐条列出。",
        },
    )
    assert out["answer"].startswith("1. ") and "\n2. " in out["answer"]
    assert "可以逐条" not in out["answer"]
    assert out["result"]["kind"] == "dataset_scope"
    s["agent"].llm.chat_json.assert_not_called()


def test_runtime_reply_discards_irrelevant_architecture():
    s = state("这个答案没有回答我的问题")
    s["agent"].llm.chat_json.return_value = {"answer": "抱歉，我漏掉了你的问题。"}
    out = respond(
        s, {"intent_type": "system_meta", "response": "系统架构是 LangGraph。"}
    )
    assert out["trace"]["review_issue"] == "irrelevant_architecture"
    assert out["answer"] == "抱歉，我漏掉了你的问题。"
    s["agent"].llm.chat_json.assert_called_once()


def test_repair_cannot_act_or_supply_observations():
    s = state(
        "再说一次",
        kind="observed_speed",
        lang="en",
        answer="May 4 had a mean of 60.00 mph.",
    )
    s["agent"].llm.chat_json.return_value = {
        "answer": "May 4 had a mean of 67.00 mph.",
        "tool": "dashboard_stats",
    }
    out = respond(
        s, {"intent_type": "revise_reply", "response": "May 4 had a mean of 69.00 mph."}
    )
    assert out["trace"]["review_issue"] == "altered_facts"
    assert "60.00 mph" in out["answer"]
    assert not out["trace"]["query_executed"]
    s["agent"].llm.chat_json.assert_called_once()


def test_same_language_reformat_preserves_provenance_and_values():
    original = "2012-05-01 · 60.10 mph\n\n2012-05-02 · 61.20 mph\n[看板](/dashboard?date_from=2012-05-01)"
    s = state("按项目符号排", kind="dashboard_stats", answer=original)
    out = respond(s, {"intent_type": "revise_reply", "format": "bullets"})
    assert out["answer"] == "\n".join(
        "- " + line for line in original.splitlines() if line
    )
    s["agent"].llm.chat_json.assert_not_called()


def test_ui_language_separate_from_answer_language():
    s = state("当前是什么语言", "vi")
    s["ui_lang"] = "en"
    out = respond(s, {"intent_type": "system_meta", "topic": "language"})
    assert "tiếng Anh" in out["answer"] and "tiếng Việt" in out["answer"]


def test_repair_recovers_requested_language():
    s = state("把这句话改成英语", "en", kind="conversation", answer="您好。")
    s["agent"].llm.chat_json.return_value = {"answer": "Hello, how can I help you?"}
    out = respond(s, {"intent_type": "revise_reply", "response": "您好，欢迎提问。"})
    assert out["answer"] == "Hello, how can I help you?"
    assert out["trace"]["review_issue"] == "wrong_language"
    s["agent"].llm.chat_json.assert_called_once()


def test_preserve_card_header_and_footer_without_numbering_them():
    s = state(
        "按序号分行",
        kind="dashboard_stats",
        answer="5月日榜\n1. 2012-05-01 · 54.00 mph\n2. 2012-05-02 · 55.00 mph\n[看板](/dashboard)",
    )
    out = respond(s, {"intent_type": "revise_reply", "format": "numbered"})
    assert out["answer"].splitlines()[0] == "5月日榜"
    assert out["answer"].splitlines()[-1] == "[看板](/dashboard)"
    assert "1. 2012-05-01" in out["answer"]
    assert "2. 2012-05-02" in out["answer"]


def test_followup_keeps_limit_without_repeating_it():
    s = state("只要三项")
    first = respond(s, {"intent_type": "scope_answer", "item_limit": 3})
    s.update(
        question="改成短横线",
        previous_reply={"kind": "dataset_scope", "answer": first["answer"]},
    )
    next_reply = respond(s, {"intent_type": "revise_reply", "format": "bullets"})
    assert len(next_reply["answer"].splitlines()) == 3
    assert all(line.startswith("- ") for line in next_reply["answer"].splitlines())


def test_menu_focus_only_real_active_tools_and_cross_language_revision():
    s = state("我只看地图")
    first = respond(
        s,
        {
            "intent_type": "scope_answer",
            "focus_tools": [
                "visualize_map",
                "simulate_options",
                "invented",
                "visualize_map",
            ],
        },
    )
    assert first["result"]["listed_tools"] == ["visualize_map"]
    assert len(first["answer"].splitlines()) == 1
    s.update(
        lang="vi",
        question="改用越南语",
        previous_reply={
            "kind": "dataset_scope",
            "listed_tools": first["result"]["listed_tools"],
            "answer": first["answer"],
            "lang": "zh",
        },
    )
    out = respond(s, {"intent_type": "revise_reply"})
    assert "bản đồ" in out["answer"]
    assert len(out["answer"].splitlines()) == 1


def test_scope_coverage_is_not_a_menu():
    s = state("有哪些日期")
    out = respond(s, {"intent_type": "scope_answer", "topic": "coverage"})
    assert "2012-03-01" in out["answer"] and "2012-06-27" in out["answer"]
    assert "地图" not in out["answer"]


def test_topic_alone_does_not_replace_draft_with_tools():
    s = state("你理解我吗")
    out = respond(
        s,
        {
            "intent_type": "system_meta",
            "topic": "capabilities",
            "response": "你要我保留原始数据，只改排版。",
        },
    )
    assert out["answer"] == "你要我保留原始数据，只改排版。"


def test_architecture_grounded_even_when_model_cannot_repair():
    s = state("你的架构是什么")
    s["agent"].llm.chat_json.side_effect = RuntimeError("rate limit")
    out = respond(
        s,
        {
            "intent_type": "system_meta",
            "topic": "architecture",
            "response": "我无法透露内部细节。",
        },
    )
    assert "LangGraph" in out["answer"] and "工具" in out["answer"]
    assert "无法透露" not in str(out)


def test_diagnostics_do_not_copy_rejected_prose():
    s = state("hello", "en")
    s["agent"].llm.chat_json.return_value = {"answer": "Hello!"}
    out = respond(s, {"intent_type": "chat", "response": "Go to /workspace/wrong."})
    assert "/workspace" not in str(out)
