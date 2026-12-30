"""Reply-language preferences must survive transport and apply only to this request."""

import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_deepseek import ChatDeepSeek

import agent_web
from agent_web import Handler
from engine.adapters import from_metr_la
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


def test_manual_language_reaches_graph_and_response(monkeypatch, request):
    """Exercise HTTP dispatch and prevent the old dataset template replacing an edited reply."""
    model = SimpleNamespace(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid")
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=model)
    monkeypatch.setattr(Handler, "agent", agent)
    _reviews(monkeypatch, True, True)
    previous = "这份数据可以查询车速、比较不同日期。"
    generated = "1. Xem tốc độ.\n2. So sánh các ngày."
    generate = Mock(side_effect=[
        ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
        for text in (previous, generated)
    ])
    monkeypatch.setattr(ChatDeepSeek, "_generate", generate)
    request.addfinalizer(agent_web._web_graph.cache_clear)
    request.addfinalizer(agent_web._web_graph(agent).checkpointer.conn.close)
    handler = Handler.__new__(Handler)
    handler.path = "/api/ask"
    handler._send = Mock()

    def ask(question, lang):
        body = json.dumps(dict(q=question, lang=lang, lang_mode="manual", session_id="edit")).encode()
        handler.rfile = io.BytesIO(body)
        handler.headers = {"Content-Length": str(len(body))}
        handler._send.reset_mock()
        handler.do_POST()
        handler._send.assert_called_once()
        status, response = handler._send.call_args.args
        assert status == 200, response
        return response

    assert ask("这份数据可以做什么？", "zh")["answer"] == previous
    response = ask("逐条列出来", "vi")
    assert generate.call_count == 2
    system, first, reply, edit = generate.call_args.args[0]
    assert (first.content, reply.content, edit.content) == ("这份数据可以做什么？", previous, "逐条列出来")
    assert '"interface": "Tiếng Việt"' in system.content and '"mode": "manual"' in system.content
    assert "Hãy trả lời hoàn toàn bằng tiếng Việt" in system.content
    assert response["answer"] == generated
    assert not any(response["answer_i18n"].values())
    trace = response["trace"]
    assert trace["lang_mode"] == "manual" and trace["lang_match"] is True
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


# Historical ui1-5 replies from bd46287706dc and fd44c39556c6.
_MIXED_VI_REPLIES = (
    "Ngày 2012-06-01 có mười giờ trọn vẹn (03:00–12:59) không có bất kỳ读数 hợp lệ nào, "
    "mỗi giờ 0/207 cảm biến, còn các giờ còn lại đều có dữ liệu.",
    "Ngày 2012-06-01, các giờ 3 đến 12 (03:00–12:59) không có bất kỳ读数 hợp lệ nào: "
    "0 mẫu hợp lệ và 0/207 cảm biến có读数 hợp lệ.",
)


@pytest.mark.parametrize("text,locale,expected", [
    (_MIXED_VI_REPLIES[0], "vi", True),
    (_MIXED_VI_REPLIES[1], "vi", True),
    ("There were no valid 读数 during these ten hours.", "en", True),
    ("The lowest speed was on Hollywood Freeway.", "en", False),
    ("Tốc độ thấp nhất được ghi nhận trên Hollywood Freeway.", "vi", False),
    ("Foothill Freeway：0、8、18 时\nGlendale Freeway：12、15、16、20、21、22 时", "zh", False),
    ("Foothill Freeway", "vi", False),
    ("Foothill Freeway · 1.20 mph", "zh", False),
    ("Glendale Freeway · 0.83 mph", "vi", False),
    ("前两名都变了。", "en", True),
    ("Có tính vào. Stadium Way 的数据计入均速。", "zh", True),
    ("The average speed increased.", "vi", True),
    ("Tốc độ trung bình tăng.", "en", True),
    ("The average speed increased.", None, False),
    ("58.74 mph", "vi", False),
    ("717468", "en", False),
    ("03:00–12:59", "vi", False),
])
def test_mixed_reply(text, locale, expected):
    assert agent_web._mixed_reply(text, locale) is expected


def _reviews(monkeypatch, *decisions):
    judge = Mock(side_effect=[
        agent_web.ScopeVerdict(supported=ok, unstated_assumptions=[] if ok else ["answer_locale"])
        for ok in decisions
    ])
    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", Mock(return_value=Mock(invoke=judge)))
    return judge


@pytest.mark.parametrize("question,locale,draft,corrected", [
    ("Chỉ tóm tắt câu trả lời vừa rồi trong một câu.", "vi", _MIXED_VI_REPLIES[1],
     "Ngày 2012-06-01, cả 207 cảm biến đều không có số liệu hợp lệ từ 03:00 đến 12:59."),
    ("去掉周末以后，排名有变化吗？", "en", "周末剔除后，排名前两位的道路发生了变化。",
     "The rankings changed after weekends were excluded."),
    ("How much faster was the following hour?", "vi", "Mean speed increased by 2.3 mph.",
     "Tốc độ trung bình tăng 2,3 mph."),
])
def test_native_mixed_reply_repaired_before_checkpoint(monkeypatch, request, question, locale, draft, corrected):
    model = SimpleNamespace(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid")
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=model)
    generate = Mock(side_effect=[
        ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
        for text in (draft, corrected)
    ])
    monkeypatch.setattr(ChatDeepSeek, "_generate", generate)
    monkeypatch.setattr(agent_web, "_RESULT_STORE", {})
    graph = agent_web._web_graph(agent)
    request.addfinalizer(agent_web._web_graph.cache_clear)
    request.addfinalizer(graph.checkpointer.conn.close)

    judge = _reviews(monkeypatch, False, True)
    out = agent_web._ask_graph(agent, question, "vi-repair", locale, "manual")
    assert generate.call_count == 2
    assert judge.call_count == 2
    original, rewrite = generate.call_args_list
    assert original.kwargs["tools"] and not rewrite.kwargs.get("tools")
    assert json.loads(rewrite.args[0][-1].content)["draft"] == draft
    assert json.loads(rewrite.args[0][-1].content)["interface"] == locale
    assert out["answer"] == corrected and not out["actions"] and not out.get("result_id")
    trace = out["trace"]
    assert trace["delivery"]["repaired"] is True
    assert [check["mixed"] for check in trace["delivery"]["checks"]] == [True, False]
    assert trace["detected_lang"] == locale and trace["lang_match"] is True
    assert not trace["tool_calls"] and not trace["evidence"] and not trace["query_executed"]
    assert trace["effect_count"] == 0 and not trace["action_authorized"]

    state = graph.get_state({"configurable": {"thread_id": "vi-repair"}})
    user, final = state.values["messages"]
    assert (user.type, user.content) == ("human", question)
    assert (final.type, final.content) == ("ai", corrected)
    assert not final.tool_calls


@pytest.mark.parametrize("ui,mode,follow_up", [
    ("vi", "manual", "Can you repeat that?"),
    ("zh", "auto", "Bạn có thể nhắc lại không?"),
])
def test_native_language_override_is_per_turn_and_repair_is_bounded(monkeypatch, request, ui, mode, follow_up):
    model = SimpleNamespace(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid")
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=model)
    graph = agent_web._web_graph(agent)
    request.addfinalizer(agent_web._web_graph.cache_clear)
    request.addfinalizer(graph.checkpointer.conn.close)
    english = "The sensors recorded valid traffic data."
    vietnamese = "Các cảm biến đều có số liệu hợp lệ."
    unknown = "58.74 mph"
    generate = Mock(side_effect=[
        ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
        for text in (english, english, vietnamese, english, unknown, english, english)
    ])
    monkeypatch.setattr(ChatDeepSeek, "_generate", generate)
    judge = _reviews(monkeypatch, True, False, True, False, True, False, False)
    sid = "language-override"

    def ask(question):
        return agent_web._ask_graph(agent, question, sid, ui, mode)

    explicit = ask("请用英文回答。")
    assert explicit["answer"] == english
    trace = explicit["trace"]
    assert trace["delivery"]["repaired"] is False
    assert trace["ui_lang"] == ui and trace["lang_mode"] == mode
    assert trace["lang_source"] == trace["delivery"]["lang_source"] == "explicit"
    assert trace["lang"] == trace["answer_lang"] == trace["delivery"]["answer_lang"] == "en"
    assert trace["detected_lang"] == "en" and trace["lang_match"] is True
    assert generate.call_count == 1
    restored = ask(follow_up)
    assert restored["answer"] == vietnamese
    assert restored["trace"]["delivery"]["repaired"] is True
    assert restored["trace"]["ui_lang"] == ui
    assert restored["trace"]["lang_source"] == {"manual": "ui", "auto": "question"}[mode]
    assert restored["trace"]["answer_lang"] == "vi" and restored["trace"]["lang_match"] is True
    assert generate.call_count == 3
    numeric = ask("Chỉ nêu tốc độ trung bình.")
    assert numeric["answer"] == unknown
    assert numeric["trace"]["detected_lang"] is None and numeric["trace"]["lang_match"] is None
    assert generate.call_count == 5
    with pytest.raises(ValueError, match="unverified_delivery"):
        ask(follow_up)
    assert generate.call_count == judge.call_count == 7
    assert not generate.call_args.kwargs.get("tools")
    saved = graph.get_state({"configurable": {"thread_id": sid}}).values["messages"]
    assert [m.content for m in saved if m.type == "ai"] == [english, vietnamese, unknown]
    assert saved[1].response_metadata["delivery"] == trace["delivery"]


@pytest.mark.parametrize("mode,ui,instruction,source,target,calls", [
    ("auto", "zh", "", "model", "zh", 1),
    ("manual", "en", "", "ui", "en", 2),
    ("auto", "zh", "请用英文回答。", "explicit", "en", 2),
])
def test_mixed_question_does_not_override_language_choice(
    monkeypatch, request, mode, ui, instruction, source, target, calls
):
    model = SimpleNamespace(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid")
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=model)
    graph = agent_web._web_graph(agent)
    request.addfinalizer(agent_web._web_graph.cache_clear)
    request.addfinalizer(graph.checkpointer.conn.close)
    replies = {"zh": "请确认您指的是哪条道路。", "en": "Please confirm which road you mean."}
    generate = Mock(side_effect=[
        ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
        for text in replies.values()
    ])
    monkeypatch.setattr(ChatDeepSeek, "_generate", generate)
    _reviews(monkeypatch, *([False] * (calls - 1)), True)
    question = instruction + "2012-06-03 River Road平均速度"
    out = agent_web._ask_graph(agent, question, "mixed-question", ui, mode)
    assert generate.call_count == calls
    assert out["answer"] == replies[target]
    trace = out["trace"]
    assert trace["lang_source"] == source and trace["ui_lang"] == ui
    assert trace["answer_lang"] == trace["detected_lang"] == target
    assert trace["lang_match"] is True
    assert trace["delivery"]["repaired"] is (calls == 2)
    assert not trace["tool_calls"] and not out["actions"]
