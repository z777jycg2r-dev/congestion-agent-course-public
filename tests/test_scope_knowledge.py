"""Offline contract for knowledge intent after planning, with no tool execution."""
import json
from unittest.mock import Mock

import pytest

from engine import knowledge, retrieval


def ask(question, draft, lang="zh", supported=True, **kwargs):
    llm = Mock()
    llm.chat_json.side_effect = [draft, {"supported": supported}]
    out = knowledge.answer(question, lang, llm=llm, contextual=True, **kwargs)
    assert not out.get("actions") and not out["trace"]["query_executed"]
    return out, llm


@pytest.mark.parametrize("lang,question,explanation", [
    ("zh", "这个位置的读数适合直接代替沿线水平吗？", "不能直接替代，沿线均值需汇总所选范围内的有效读数。"),
    ("en", "Does this reading describe the corridor?", "No, the corridor mean pools valid readings across the selected area."),
    ("vi", "Một điểm có đại diện cho cả tuyến không?", "Không thể suy rộng vì cần tổng hợp các mẫu hợp lệ trên tuyến."),
])
def test_semantics_beyond_rank_and_language(monkeypatch, lang, question, explanation):
    monkeypatch.setattr(retrieval, "rank", lambda *_: [])
    out, model = ask(question, {"sources": ["pooled", "roads"], "answer": explanation}, lang,
                     last={"knowledge_sources": ["speed", "unknown"], "result": {"private": 123}})
    assert out["answer"].startswith(explanation)
    payload, check = [json.loads(c.args[0][1]["content"]) for c in model.chat_json.call_args_list]
    assert set(payload["cards"]) == set(knowledge.NOTES)
    assert payload["prior"] == ["speed"] and "private" not in str(payload)
    assert list(check["evidence"]) == out["result"]["sources"] == ["pooled", "roads"]
    for key in out["result"]["sources"]:
        original = knowledge.NOTES[key]["i18n"][lang][1]
        assert original in out["answer"] and original == out["result"]["passages"][key]
        assert {"id": key, "href": knowledge.NOTES[key]["href"]} in out["result"]["citations"]
        assert f"/knowledge?lang={lang}#{key}" in out["answer"]


def test_short_answer_keeps_original_evidence():
    explanation = "不能直接外推，单站观测与路段汇总的范围不同。"
    out, _ = ask("简短回答，能外推吗？", {"sources": ["pooled"], "answer": explanation, "compact": True})
    assert out["answer"].startswith(explanation) and "\n" not in out["answer"]
    assert "#pooled" in out["answer"]
    assert out["result"]["passages"]["pooled"] == knowledge.NOTES["pooled"]["i18n"]["zh"][1]


def test_template_is_evidence_for_conditions_not_local_success():
    explanation = ("现有资料不能证实当地实施效果。若高峰反复低速，先排查事故和施工，"
                   "补齐转向流量、相位方案和行人需求，再评估试行前后的高峰延误和队列长度。")
    out, model = ask("路口有实施记录吗，怎么评估试点？",
                     {"sources": ["measures"], "answer": explanation, "measure": "M01"})
    assert explanation in out["answer"] and "/knowledge/source?id=measures" in out["answer"]
    check = json.loads(model.chat_json.call_args.args[0][1]["content"])
    assert check["evidence"]["template"]["evaluation_metric"] == "高峰延误、排队长度下降"


@pytest.mark.parametrize("draft", [
    {"sources": ["fake"], "answer": "不可信"},
    {"sources": ["ramp"], "answer": "不可信"},
    {"sources": ["timing"], "answer": "不可信，延长 15 秒"},
    {"sources": ["timing"], "answer": "不可信", "quotes": {"timing": "伪造"}},
    {"sources": ["timing"], "answer": "不可信", "measure": "M01"},
    {"sources": ["timing"], "answer": "不可信 [来源](https://fake)"},
    {"sources": ["timing"], "answer": "不可信", "actions": ["redirect"]},
    TimeoutError(),
])
def test_invalid_draft_never_overrides_exact_topic(draft):
    out, model = ask("信号配时是什么？", draft)
    assert model.chat_json.call_count == 1
    assert out["result"]["sources"] == ["timing"] and "不可信" not in out["answer"]


def test_claim_must_pass_separate_evidence_check():
    out, model = ask("什么是交通事故？", {"sources": ["incident"], "answer": "追尾已经得到证实。"},
                     supported=False)
    assert model.chat_json.call_count == 2
    assert "追尾已经得到证实" not in out["answer"]
    assert "不能确认" in out["answer"]


def test_comparison_default_and_index_untouched():
    assert retrieval.digest(knowledge.NOTES) == retrieval.load()[-1]
    model = Mock()
    out = knowledge.answer("比较匝道控制与信号配时", llm=model, contextual=True)
    assert set(out["result"]["sources"]) == {"ramp", "timing"}
    assert knowledge.answer("能外推吗？", llm=model) is None
    out, _ = ask("如何校准月球探测器？", {"sources": []})
    assert out["result"]["sources"] == []


@pytest.mark.parametrize("lang,question", [
    ("zh", "地图上的灰点是什么意思？"),
    ("en", "What do gray dots on this map mean?"),
    ("vi", "Các điểm màu xám trên bản đồ là gì?"),
])
@pytest.mark.parametrize("draft", [{"intent_type": "knowledge"}, {"sources": []}, TimeoutError()])
def test_local_reference_survives_missing_synthesis(lang, question, draft):
    last = {"tool": "daily_slowest_sensor", "result": {
        "kind": "daily_speed_map", "available": True, "date": "2012-05-12",
        "mean_mph": 23.45, "evidence": {"sensor_id": "764858", "hour": 8},
    }}
    out, _ = ask(question, draft, lang, last=last)
    card = knowledge.NOTES["daymap"]
    assert out["result"]["sources"] == out["trace"]["matched"] == ["daymap"]
    assert out["result"]["citations"] == [{"id": "daymap", "href": card["href"]}]
    assert card["i18n"][lang][1] in out["answer"]
    assert f"/knowledge?lang={lang}#daymap" in out["answer"]
    assert "764858" not in out["answer"] and "23.45" not in out["answer"]


@pytest.mark.parametrize("lang,questions,explanation", [
    ("zh", ("图里选中那处的读数能代替沿线水平吗？", "也就是说能以点代面吗？一句话。"),
     "不能直接外推，单站读数只反映局部，沿线均值需要汇总相应范围内的有效读数。"),
    ("en", ("Can the selected site stand for the whole corridor?", "Can we generalize from that point? One sentence."),
     "No, a single site is local and the corridor mean requires valid readings across the selected area."),
    ("vi", ("Điểm đã chọn có đại diện cho cả tuyến không?", "Có thể suy rộng từ điểm đó không? Trả lời một câu."),
     "Không thể suy rộng từ một điểm vì cần tổng hợp các mẫu hợp lệ trên tuyến."),
])
def test_observation_scope_followups(lang, questions, explanation):
    last = {"tool": "verified_query", "result": {"kind": "verified_view",
            "scope": {"group": "sensors", "sensor": "764858", "hours": [9, 10]}}}
    for question in questions:
        model = Mock()
        model.chat_json.side_effect = [
            {"sources": ["pooled", "roads"], "answer": explanation, "compact": True},
            {"supported": True, "unstated_assumptions": []},
        ]
        out = knowledge.answer(question, lang, last, model, contextual=True)
        assert out["answer"].startswith(explanation) and "\n" not in out["answer"]
        assert out["result"]["sources"] == ["pooled", "roads"]
        assert not out.get("actions") and not out["trace"]["query_executed"]
        assert model.chat_json.call_count == 2
        for call in model.chat_json.call_args_list:
            obs = json.loads(call.args[0][1]["content"])["observation"]
            assert obs["scope"] == "single_sensor" and obs["single_hour"]
            assert obs["selection"] == "no extremum established"
        last["knowledge_sources"] = out["result"]["sources"]


def test_rejected_observation_cannot_replay_or_invent_a_source(monkeypatch):
    monkeypatch.setattr(retrieval, "rank", lambda *_: [])
    last = {"tool": "verified_query", "result": {"scope": {"group": "network"}}}
    out, _ = ask("Does that establish the cause?", {"sources": ["cause"],
                 "answer": "A collision was confirmed."}, "en", supported=False, last=last)
    assert out["trace"]["observation"]["scope"] == "network_aggregate"
    assert out["result"]["sources"] == [] and "collision" not in out["answer"]


def test_single_sensor_scope_survives_a_rejected_draft(monkeypatch):
    monkeypatch.setattr(retrieval, "rank", lambda *_: [])
    last = {"tool": "verified_query", "result": {"scope": {"sensor": "700123"}}}
    out, _ = ask("Can I extrapolate from this record?",
                 {"sources": ["coverage"], "answer": "Every highway was slow."},
                 "en", supported=False, last=last)
    assert out["trace"]["observation"]["scope"] == "single_sensor"
    assert "one sensor" in out["answer"] and "entire road" in out["answer"]
    assert out["result"]["sources"] == [] and "700123" not in out["answer"]
