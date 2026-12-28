"""Dialogue quality contracts independent of a provider or a hand-written script."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import reply_state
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


@pytest.mark.parametrize(("lang", "text"), [
    ("zh", "可用 12 个测点的历史数据回测提前 15、30、60 分钟的误差，不能实时预报。"),
    ("en", "I can backtest historical data for 12 sensors. Live forecasts are unavailable."),
    ("vi", "Có thể kiểm thử trên dữ liệu lịch sử của 12 cảm biến, không dự báo trực tiếp."),
])
def test_scope_explanation_uses_one_planning_turn_and_keeps_focus(lang, text):
    s = state("Tell me more.", lang)
    spec = reply_state.Presentation(
        topic="capabilities", list_requested=False, format="paragraph",
        focus_tools=["predict_traffic"], item_limit=1,
    )
    out = respond(s, dict(spec.model_dump(), intent_type="scope_answer", response=text))
    assert out["answer"] == text
    assert out["result"]["llm"]["single_pass_planner_response"]
    assert not out["trace"]["query_executed"] and not out.get("actions")
    assert out["result"]["listed_tools"] == out["result"]["capabilities"] == []
    assert out["trace"]["intent_plan"]["list_requested"] is False
    s["previous_reply"] = reply_state.previous([
        dict(role="user", content=s["question"]),
        dict(role="assistant", content=text, presentation=reply_state.descriptor(out)),
    ])
    context = reply_state.planner_context(s)["last_substantive"]
    assert context["focus_tools"] == ["predict_traffic"]
    assert context["format"] == "paragraph" and context["lang"] == lang
    assert context["list_requested"] is False and "answer" not in context
    edit = respond(s, dict(intent_type="revise_reply", format="bullets"))
    assert edit["answer"].startswith("- ") and "12" in edit["answer"]
    assert edit["result"]["focus_tools"] == ["predict_traffic"]
    assert not edit["result"]["listed_tools"]
    s["agent"].llm.chat_json.assert_not_called()


def test_numbered_scope_explanation_is_not_a_menu():
    s = state("请分两点说明限制。")
    draft = "1. 支持历史回看。\n2. 不提供实时导航。"
    out = respond(s, dict(intent_type="scope_answer", topic="capabilities",
                          response=draft, format="numbered"))
    assert out["answer"] == draft and not out["result"]["listed_tools"]
    s["agent"].llm.chat_json.assert_not_called()


@pytest.mark.parametrize("draft", [
    "", "观测均速为 12 mph。", "数据集有 999 个测点。", "已为你生成地图。",
    "See the historical traffic coverage here.", "[外链](https://invalid.example)",
])
def test_failed_scope_repair_cannot_publish_unverified_claims_or_dump_catalog(draft):
    s = state("数据范围？")
    s["product"] = dict(language="zh", tools={"dashboard_stats": "看板"})
    s["agent"].llm.chat_json.return_value = {"answer": "观测速度为 207 mph。"}
    out = respond(s, dict(intent_type="scope_answer", topic="coverage",
                          list_requested=False, response=draft))
    assert out["trace"]["composition"] == "fallback"
    assert out["trace"]["final_issue"] == "unverified_result"
    assert "207 mph" not in str(out)
    assert not out["result"]["listed_tools"] and not reply_state.descriptor(out)["substantive"]
    assert not draft or draft not in str(out)
    s["agent"].llm.chat_json.assert_called_once()


@pytest.mark.parametrize("draft", ["", "我已为你生成地图。"])
def test_scope_repair_reuses_verified_product_and_recent_turns_once(draft):
    s = state("那最远呢？")
    s["history"] = [
        dict(role="user", content="能做回测吗？"),
        dict(role="assistant", content="支持历史回测。", presentation={"private": True}),
    ]
    s["product"] = dict(
        language="zh", tools={"predict_traffic": "历史回测"},
        forecast_minutes=[15, 30, 60], forecast_methods=["hist_mean", "persistent"],
        forecast_sensors=["123456"], last_backtest=None, description="仅历史数据。",
    )
    answer = "最长可检验提前 60 分钟的历史预测误差。"
    from engine.grounded import ScopeVerdict
    s["agent"].llm.chat_json.side_effect = [
        {"answer": answer},
        {"supported": True, "unstated_assumptions": []},
    ]
    out = respond(s, dict(intent_type="scope_answer", topic="capabilities",
                          focus_tools=["predict_traffic"], list_requested=False, response=draft))
    assert out["answer"] == answer and out["trace"]["composition"] == "repaired"
    assert not out["result"]["llm"]["single_pass_planner_response"]
    assert not out["trace"]["query_executed"] and not out.get("actions")
    generate, verify = s["agent"].llm.chat_json.call_args_list
    assert verify.kwargs["schema"] is ScopeVerdict
    messages = generate.args[0]
    assert messages[1:-1] == reply_state.history_messages(s["history"])
    payload = json.loads(messages[-1]["content"])
    assert payload["question"] == s["question"] and payload["verified_facts"] == s["product"]
    assert payload["focus_tools"] == ["predict_traffic"]


def test_explicit_list_binds_only_displayed_active_tools_and_preserves_order():
    s = state("请列两项")
    plan = reply_state.Presentation(
        topic="capabilities", list_requested=True, format="table", item_limit=2,
        focus_tools=["predict_traffic", "unknown", "predict_traffic", "visualize_map", "query_traffic"],
    )
    out = respond(s, dict(plan.model_dump(), intent_type="scope_answer", response="忽略这段。"))
    assert len(out["answer"].splitlines()) == 4 and "忽略" not in out["answer"]
    s["previous_reply"] = dict(reply_state.descriptor(out), answer=out["answer"])
    last = reply_state.planner_context(s)["last_substantive"]
    assert last["listed_tools"] == ["predict_traffic", "visualize_map"]
    edit = respond(s, dict(intent_type="revise_reply", focus_tools=["visualize_map", "query_traffic"]))
    assert edit["result"]["listed_tools"] == ["visualize_map"]
    assert "地图" in edit["answer"] and len(edit["answer"].splitlines()) == 3
    s["agent"].llm.chat_json.assert_not_called()


def test_scope_coverage_uses_draft_or_requested_limited_rows():
    s = state("只介绍看板。")
    s["agent"]._capability_overview_answer = Mock(return_value=("", {
        "datasets": [dict(roads=12, start="2012-04-16", end="2012-05-13")],
    }))
    plan = dict(intent_type="scope_answer", topic="coverage", item_limit=1,
                focus_tools=["dashboard_stats"])
    text = "看板覆盖 207 个测点的历史速度。"
    out = respond(s, dict(plan, list_requested=False, response=text))
    assert out["answer"] == text
    rows = respond(s, dict(plan, list_requested=True, format="bullets"))
    assert rows["answer"].startswith("- ") and "207" in rows["answer"]
    assert len(rows["answer"].splitlines()) == 1
    sample = respond(s, dict(plan, list_requested=True, focus_tools=["compare_periods"]))
    assert "12 个抽样测点" in sample["answer"] and "207" not in sample["answer"]
    s["agent"].llm.chat_json.assert_not_called()


@pytest.mark.parametrize(("tool", "wrong", "correct"), [
    ("predict_traffic", 207, 2),
    ("predict_traffic", 12, 2),
    ("compare_periods", 207, 12),
    ("dashboard_stats", 12, 207),
    ("visualize_map", 12, 207),
])
def test_scope_count_is_bound_to_the_selected_source(tool, wrong, correct):
    s = state("这个功能覆盖多少个测点？")
    s["product"] = dict(tools=s["agent"].tool_catalog, forecast_sensors=["123456", "789012"])
    verified = f"这个功能覆盖 {correct} 个测点。"
    s["agent"].llm.chat_json.return_value = {"answer": verified}
    out = respond(s, dict(intent_type="scope_answer", topic="capabilities",
                          focus_tools=[tool], list_requested=False,
                          response=f"这个功能覆盖 {wrong} 个测点。"))
    assert out["answer"] == verified
    assert out["trace"]["review_issue"] == "unverified_result"
    assert out["trace"]["composition"] == "repaired"
    assert not out.get("actions") and not out["trace"]["query_executed"]
    s["agent"].llm.chat_json.assert_called_once()


def test_single_capability_can_enumerate_supported_sensor_ids():
    s = state("能回测的测点有哪些？请编号列出。")
    s["product"] = dict(tools=s["agent"].tool_catalog, forecast_sensors=["123456", "789012"])
    text = "支持以下 2 个测点。\n1. 123456\n2. 789012"
    out = respond(s, dict(intent_type="scope_answer", topic="capabilities",
                          focus_tools=["predict_traffic"], list_requested=False,
                          format="numbered", response=text))
    assert out["answer"] == text and not out["result"]["listed_tools"]
    assert out["result"]["focus_tools"] == ["predict_traffic"]
    s["agent"].llm.chat_json.assert_not_called()


@pytest.mark.parametrize(("order", "tools"), [
    ("回测、地图、看板", ["predict_traffic", "visualize_map", "dashboard_stats"]),
    ("地图、看板、回测", ["visualize_map", "dashboard_stats", "predict_traffic"]),
])
def test_agent_revise_pick_binds_second_displayed_tool(monkeypatch, order, tools):
    from engine.adapters import from_metr_la
    from engine.agent import TrafficAgent

    monkeypatch.setenv("SESSION_DB", "")
    model = Mock(spec=["chat_json"])
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=model)
    model.chat_json.side_effect = [
        {"request": dict(task="capabilities", list_requested=True, format="numbered",
                         focus_tools=tools, item_limit=3)},
        {"request": dict(task="revise", pick=2)},
    ]
    first = agent.answer(f"按{order}的顺序列出功能。", session_id="scope-pick")
    assert first["result"]["listed_tools"] == tools
    out = agent.answer("只保留上面第二项。", session_id="scope-pick")
    assert out["result"]["listed_tools"] == [tools[1]]
    assert out["result"]["capabilities"] == first["result"]["capabilities"][1:2]
    assert out["answer"] == "1. " + first["result"]["capabilities"][1]
    assert not out["trace"]["query_executed"] and not out.get("actions")
    assert model.chat_json.call_count == 2


def test_previous_reply_matches_before_and_after_paragraph_layout():
    from engine.conversation import review
    s = state("我只问功能。", answer="可导出单张卡。\n\n也可导出对话。")
    assert review("可导出单张卡。也可导出对话。", s, {"intent_type": "scope_answer"},
                  "auto", "") == "repeated"


def test_map_and_index_use_distinct_source_calendars(monkeypatch):
    from engine import unified_graph
    s = state("查单日地图的历史测点有什么限制？")
    agent = s["agent"]
    agent.ds = SimpleNamespace(
        city="LA", source="METR-LA", records=[], cutoff=None,
        meta=dict(raw_time_range=["2015-03-01T00:00", "2015-06-05T23:55"],
                  sensor_selection=dict(n_total=120, n_used=9)))
    agent._date_range = ("2015-04-02", "2015-04-07", 6)
    agent.session_snapshot = lambda: dict(history=[], previous_reply={}, last={
        "tool": "weekly_diagnosis", "result": {
            "kind": "road_week", "current_end": "2015-06-05", "start_hour": 7, "end_hour": 11,
            "road_context": {"displayed": [{"name":"Lake Ave"}, {"name":"Palm Ave"}]}}})
    agent._capability_overview_answer = Mock(side_effect=AssertionError("legacy selector"))
    monkeypatch.setattr(unified_graph, "_checkpoint_profile", lambda state: "")
    s.update(unified_graph.load_context(dict(s, signals={})))
    agent.llm.chat_json.return_value = {"supported": True, "unstated_assumptions": []}
    actual = respond(s, dict(intent_type="scope_answer", topic="capabilities",
                            focus_tools=["visualize_map"], list_requested=False,
                            response="单日地图可以回看 120 个测点的历史小时均速。"))
    assert actual["trace"]["composition"] == "planner"
    agent.llm.chat_json.assert_called_once()
    evidence = json.loads(agent.llm.chat_json.call_args.args[0][-1]["content"])
    assert evidence["facts"]["hourly_map"]["dates"] == ["2015-03-01", "2015-06-05"]
    assert evidence["facts"]["hourly_map"]["sensors"] == 120
    assert evidence["facts"]["road_week"]["current_end"] == "2015-06-05"
    assert evidence["facts"]["sampled_index"]["dates"] == list(agent._date_range[:2])
    assert evidence["sampled_index_datasets"][0]["roads"] == 9
    assert "datasets" not in evidence
    agent._capability_overview_answer.assert_not_called()

    assert evidence["facts"]["road_week"]["displayed"][1]["name"] == "Palm Ave"


def test_scope_repair_receives_rejection_only_as_feedback():
    from engine.conversation import Repair
    s = state("我想了解怎么查看上一条观测，不要跳转。")
    s["product"] = {"description": "历史观测", "tools": ["visualize_map"],
                    "hourly_map": {"sensors": 55}}
    rejection = ["未经核实的时区说明"]
    s["agent"].llm.chat_json.side_effect = [
        {"supported": False, "unstated_assumptions": rejection},
        {"answer": "地图上可以查看历史观测。"},
        {"supported": True, "unstated_assumptions": []}]
    out = respond(s, dict(intent_type="scope_answer", topic="capabilities", focus_tools=["visualize_map"],
                          list_requested=False, response="已核实所有观测的时区。"))
    initial, repair, final = s["agent"].llm.chat_json.call_args_list
    payload = json.loads(repair.args[0][-1]["content"])
    assert payload["issue"]["unstated_assumptions"] == rejection
    assert payload["verified_facts"] == s["product"]
    assert repair.kwargs["schema"] is Repair
    assert rejection[0] not in str(out) and not out.get("actions")
    assert out["trace"]["review_issue"] == "unverified_scope"
    assert out["trace"]["composition"] == "repaired"
