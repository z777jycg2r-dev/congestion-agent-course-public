"""Offline checks for topic selection, source integrity and observation scope."""

from unittest.mock import Mock

import pytest

from engine import knowledge, retrieval


def assert_sources(out, lang, keys):
    result = out["result"]
    assert out["via"] == "knowledge-search" and result["kind"] == "knowledge"
    assert not out.get("actions") and out["trace"]["query_executed"] is False
    assert result["sources"] == out["trace"]["matched"] == keys
    assert result["citations"] == [
        {"id": key, "href": knowledge.NOTES[key]["href"]} for key in keys
    ]
    for key in keys:
        title, body, label = knowledge.NOTES[key]["i18n"][lang]
        assert f"[{title}](/knowledge?lang={lang}#{key})" in out["answer"]
        assert body in out["answer"] and label in out["answer"]


@pytest.mark.parametrize(
    "lang, question, key",
    [
        ("zh", "知识库里匝道控制是怎么缓解拥堵的？请给来源。", "ramp"),
        ("zh", "通勤高峰用匝道限流缓解拥堵，有什么依据？", "ramp"),
        ("zh", "匝道汇入怎样缓解高峰拥堵，能给个来源吗？", "ramp"),
        ("zh", "信号灯配时怎么缓解早高峰的反复拥堵？", "timing"),
        ("zh", "早高峰反复拥堵，如何缓解？", "recurring"),
        ("zh", "SAITS 如何插补缺失数据？", "saits"),
        ("zh", "从这个速度能断定这里发生事故了吗？请说明还缺什么证据。", "incident"),
        ("en", "How can ramp control help relieve recurring peak hour traffic congestion?", "ramp"),
        ("en", "What is a traffic bottleneck? Please cite your knowledge base.", "bottleneck"),
        ("en", "Explain traffic light timing and cite a source.", "timing"),
        ("vi", "Điều khiển đường dẫn giúp giảm ùn tắc giao thông như thế nào? Nêu nguồn.", "ramp"),
        ("vi", "Giải thích thời gian đèn tín hiệu và trích dẫn nguồn.", "timing"),
    ],
)
def test_expansion_preserves_subject(lang, question, key):
    assert knowledge.search(question)[0] == key
    assert_sources(knowledge.answer(question, lang), lang, [key])


@pytest.mark.parametrize(
    "lang, first, followup",
    [
        ("zh", "匝道控制如何缓解拥堵？", "对比一下它和信号配时的适用条件，别给地图。"),
        ("en", "Explain ramp metering.", "Compare it with signal timing. No map, please."),
        ("vi", "Điều khiển đường dẫn là gì?", "So sánh nó với thời gian đèn xanh, không cần bản đồ."),
    ],
)
def test_compare_previous_topic(lang, first, followup):
    prior = knowledge.answer(first, lang)["result"]["sources"]
    assert prior == ["ramp"]
    last = {"knowledge_sources": prior}
    out = knowledge.answer(followup, lang, last=last)
    assert_sources(out, lang, ["ramp", "timing"])
    assert out["trace"]["context_sources"] == prior
    assert out["trace"]["ranking"][0]["key"] == "timing"
    assert knowledge.compare(followup, prior, lang) == out
    assert knowledge.answer(followup, lang, previous_sources=prior) == out
    assert_sources(knowledge.answer(followup, lang), lang, [])
    assert last == {"knowledge_sources": ["ramp"]}


@pytest.mark.parametrize(
    "lang, question, keys",
    [
        ("zh", "请对比匝道控制和信号配时的适用条件，附上来源。", {"ramp", "timing"}),
        ("zh", "匝道控制和红绿灯配时有什么不同？不要给我地图。", {"ramp", "timing"}),
        ("en", "Compare SAITS and Graph WaveNet.", {"graphwave", "saits"}),
        ("vi", "So sánh điều khiển đường dẫn và thời gian đèn tín hiệu.", {"ramp", "timing"}),
    ],
)
def test_two_named_topics_replace_prior_context(lang, question, keys):
    out = knowledge.answer(question, lang, last={"knowledge_sources": ["speed"]})
    assert set(out["result"]["sources"]) == keys
    assert_sources(out, lang, out["result"]["sources"])
    assert not out["trace"]["context_sources"]


@pytest.mark.parametrize("prior", [None, [], ["timing"], ["unknown"], ["speed", "ramp"], [{}]])
def test_no_invented_comparison_partner(prior):
    out = knowledge.compare("对比它和信号配时的条件", prior)
    assert_sources(out, "zh", [])
    assert out["synth_via"] == "no_hit"


@pytest.mark.parametrize(
    "response",
    [
        {"sources": ["ramp"]},
        {"sources": ["ramp", "recurring"]},
        {"sources": ["ramp", "timing"], "quotes": {"timing": "伪造的配时结论。"}},
    ],
)
def test_model_cannot_replace_or_drop_comparison_sources(response):
    model = Mock()
    model.chat_json.return_value = response
    out = knowledge.compare("与信号配时相比呢？", "ramp", llm=model)
    assert_sources(out, "zh", ["ramp", "timing"])
    assert out["synth_via"] == "local-fallback"
    assert "伪造" not in out["answer"]


@pytest.fixture
def previous_speed():
    return {
        "tool": "verified_query",
        "result": {
            "date": "2012-05-11", "hours_filter": [8, 9], "sensor_id": "764949",
            "n_valid": 12, "mean_mph": 59.77777777777778,
        },
    }


@pytest.mark.parametrize(
    "lang, question, count",
    [
        ("zh", "这个均速是怎么算出来的？请引用知识库的依据。", "有效读数 12"),
        ("en", "How did you calculate that average speed? Cite the method.", "Valid readings 12"),
        ("vi", "Tốc độ trung bình này được tính như thế nào?", "Số mẫu hợp lệ 12"),
    ],
)
def test_previous_mean_calculation(lang, question, count, previous_speed):
    out = knowledge.answer(question, lang, last=previous_speed)
    assert_sources(out, lang, ["speed"])
    for text in ("764949", "2012-05-11", "08:00–09:00", "59.78 mph", count):
        assert text in out["answer"]
    assert "engine/verified_query.py" in knowledge.source("speed")


@pytest.mark.parametrize(
    "lang, question",
    [
        ("zh", "小时均速一般是怎么算出来的？"),
        ("zh", "这个均速算不算拥堵？"),
        ("en", "How is average speed calculated?"),
        ("vi", "Tốc độ trung bình là gì?"),
    ],
)
def test_definition_does_not_replay_observation(lang, question, previous_speed):
    out = knowledge.answer(question, lang, last=previous_speed)
    assert "764949" not in out["answer"] and "59.78" not in out["answer"]


def test_no_fabricated_observation_or_data_query(previous_speed):
    question = "刚才的平均车速怎么算？"
    previous_speed["tool"] = "general"
    assert "764949" not in knowledge.answer(question, last=previous_speed)["answer"]
    previous_speed["tool"] = "verified_query"
    previous_speed["result"]["n_valid"] = 0
    assert "764949" not in knowledge.answer(question, last=previous_speed)["answer"]
    assert knowledge.answer("2012年5月11日测点764949的均速是多少？", last=previous_speed) is None
    assert knowledge.answer("最近一周哪些道路的拥堵情况恶化最明显？主要发生在什么时段？") is None
    assert not retrieval.named_topics("a trampoline or a signalman")
