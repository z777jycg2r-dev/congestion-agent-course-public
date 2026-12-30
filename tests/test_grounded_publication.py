"""Offline publication contracts. No client, credentials or remote inference."""
import json
from unittest.mock import Mock

import pytest
from openai import pydantic_function_tool

from engine import grounded, knowledge

CARDS = {"a": ("A", "A point is local."), "b": ("B", "A mean pools readings.")}
DRAFT = dict(sources=["a", "b"], quotes=[row[1] for row in CARDS.values()],
             answer="A local observation need not reflect the wider average.")


def strict_model(*responses):
    model = Mock(supports_strict=True)
    queue = iter(responses)

    def structured(messages, schema, *, name, timeout, max_tokens):
        assert name.startswith("knowledge_") and timeout and max_tokens
        return schema.model_validate(next(queue), strict=True)

    model.structured.side_effect = structured
    return model


def review(model, **kw):
    result = grounded.contextual_answer('Edit "A point covers the network."', CARDS, "en", model, "a", [], {},
                                        quotation=True, **kw)
    model.chat_json.assert_not_called()
    return result


@pytest.mark.parametrize("schema", [grounded.Correction, grounded.Summary,
                                    grounded.Verdict, grounded.ScopeVerdict, grounded.QuoteVerdict])
def test_beta_function_schema_subset(schema):
    fn = pydantic_function_tool(schema)["function"]
    assert fn["strict"] is True

    def check(node):
        kind = node["type"]
        assert set(node) <= {"title", "type", "additionalProperties", "properties", "required", "items"}
        if kind == "object":
            assert node["additionalProperties"] is False
            assert set(node["properties"]) == set(node["required"])
            for child in node["properties"].values():
                check(child)
        elif kind == "array":
            check(node["items"])
        else:
            assert kind in {"boolean", "string"}

    check(fn["parameters"])


def test_strict_quotation_binds_full_evidence_and_only_audits_once():
    m = strict_model(DRAFT, {"supported": True, "standalone": True})
    assert review(m) == (["a", "b"], DRAFT["answer"], True, None)
    draft, audit = m.structured.call_args_list
    assert draft.args[1] is grounded.Correction and audit.args[1] is grounded.QuoteVerdict
    payload = json.loads(audit.args[0][1]["content"])
    assert payload["citations"] == {k: v[1] for k, v in CARDS.items()}
    assert payload["answer"] == DRAFT["answer"]


@pytest.mark.parametrize("changes", [
    dict(sources=["b", "a"], quotes=DRAFT["quotes"][::-1]),
    dict(sources=["a", "a"]), dict(sources=["a", "other"]),
    dict(quotes=DRAFT["quotes"][::-1]), dict(quotes=["A point is local."]),
    dict(quotes=["local.", "A mean pools readings."]), dict(quotes=[]),
    dict(answer="It is local. Open the map."), dict(answer="There are 207 sites."),
    dict(actions=["navigate"]), dict(sources=[True, "b"]),
])
def test_reject_invalid_evidence_before_audit(changes):
    m = strict_model(dict(DRAFT, **changes), {"supported": True})
    assert review(m) is None
    assert m.structured.call_count == 1


@pytest.mark.parametrize("verdict", [{"supported": False, "standalone": True},
                                    {"supported": "true", "standalone": True},
                                    {"supported": True, "standalone": True, "actions": []},
                                    {"supported": True}])
def test_strict_review_cannot_be_bypassed(verdict):
    m = strict_model(DRAFT, verdict)
    assert review(m) is None and m.structured.call_count == 2


def test_summary_requires_scoped_verdict():
    draft = dict(DRAFT, compact=True, measure="")
    for assumptions in ([], ["rank"]):
        m = strict_model(draft, dict(supported=True, unstated_assumptions=assumptions))
        result = grounded.contextual_answer("Can I extrapolate?", CARDS, "en", m, None, [], {},
                                            observation={"scope": "single_sensor"})
        assert bool(result) == (not assumptions)
        assert m.structured.call_args.args[1] is grounded.ScopeVerdict


def test_rejected_repair_keeps_only_independent_local_evidence(monkeypatch):
    rank = Mock(return_value=[dict(key="speed", score=.81, matched=["speed"], topic=None)])
    monkeypatch.setattr(knowledge, "_rank", rank)
    m = Mock()
    m.chat_json.side_effect = [
        dict(sources=["speed", "coverage"], answer="The claim needs a correction.",
             quotes=[grounded._sentences(knowledge.NOTES[k]["i18n"]["en"][1])[0]
                     for k in ("speed", "coverage")]),
        dict(supported=True, standalone=False),
        dict(answer="The sensor measured 93 mph."),
    ]
    out = knowledge.answer('Please correct "Speed is a count of cars."', "en", llm=m,
                           contextual=True, quotation=True)
    rank.assert_called_once()
    assert out["trace"]["publication"] == "invalid_rewrite"
    assert out["synth_via"] == "verified-card-fallback"
    assert out["result"]["sources"] == ["speed"]
    assert out["result"]["passages"]["speed"] == knowledge.NOTES["speed"]["i18n"]["en"][1]
    assert "#speed" in out["answer"] and "93" not in out["answer"]
    assert m.chat_json.call_count == 3 and not out.get("actions")
    m.structured.assert_not_called()


def test_review_quote_repairs_supported_commentary_and_rechecks_fixed_evidence():
    from engine.turn_plan import Request

    submission = "打开洛杉矶单日地图，找红圈，就知道哪儿比上周降得最多。"
    question = f"我给同事写了句看图提示：“{submission}”这句说得对吗？帮我改成一句靠谱的。"
    proposal = Request(task="review_quote").complete(question)
    assert proposal == {"intent_type": "knowledge", "content_source": "quotation"}
    keys = ["daymap", "coverage"]
    quotes = ["红圈表示查询范围内的最低小时均速点，仅在命中时段出现。",
              "末周道路对比按最近路名将 207 个测点分组，比较数据最后两周同测点、同星期、同小时的配对均速。"]
    comment = "这句不准确，因为红圈只标出查询范围内的最低小时均速点，而周对比是按近邻路名分组比较相邻两周配对时段的均速，不能据此判断哪儿比上周降得最多。"
    replacement = "洛杉矶单日地图的红圈仅标出查询范围内小时均速最低的测点，无法据此判断哪条道路比上周降速最多。"
    model = Mock(supports_strict=False)
    model.chat_json.side_effect = [
        dict(sources=keys, quotes=quotes, answer=comment),
        dict(supported=True, standalone=False), dict(answer=replacement),
        dict(supported=True, standalone=True),
    ]
    out = knowledge.answer(question, llm=model, contextual=True, quotation=True,
                           last={"tool": "verified_query", "result": {"sensor_id": "123456"}})
    calls = model.chat_json.call_args_list
    assert [c.kwargs["schema"] for c in calls] == [
        grounded.Correction, grounded.QuoteVerdict, grounded.Rewrite, grounded.QuoteVerdict]
    draft, initial, edit, final = [json.loads(c.args[0][1]["content"]) for c in calls]
    assert draft["submission"] == [submission] and draft["observation"] is None
    assert "prior" not in draft
    for payload in (draft, initial, edit, final):
        assert payload["question"] == question and payload["submission"] == [submission]
    assert initial["answer"] == comment and final["answer"] == replacement
    for payload in (initial, edit, final):
        assert payload["citations"] == dict(zip(keys, quotes))
        assert payload["evidence"] == initial["evidence"]
    assert out["answer"] == replacement + " [1](/knowledge?lang=zh#daymap) [2](/knowledge?lang=zh#coverage)"
    assert out["result"]["sources"] == keys and out["trace"]["publication"] == "verified"
    assert not out.get("actions") and not out["trace"]["query_executed"]


@pytest.mark.parametrize("lang,question,quote,replacement", [
    ("en", 'Rewrite "Gray dots on the map show stopped vehicles." for a briefing.',
     "Gray indicates missing data.", "Gray points on the daily map indicate missing readings."),
    ("vi", "Sửa câu “Màu xám trên bản đồ là xe đứng yên.” để gửi cho đồng nghiệp.",
     "Màu xám là thiếu dữ liệu.", "Màu xám trên bản đồ ngày cho biết thiếu dữ liệu."),
])
def test_publish_direct_replacement_without_extra_calls(lang, question, quote, replacement):
    model = strict_model(dict(sources=["daymap"], quotes=[quote], answer=replacement),
                         dict(supported=True, standalone=True))
    out = knowledge.answer(question, lang, llm=model, contextual=True, quotation=True)
    assert out["answer"] == replacement + f" [1](/knowledge?lang={lang}#daymap)"
    assert not out.get("actions") and not out["trace"]["query_executed"]
    assert model.structured.call_count == 2


@pytest.mark.parametrize("verdict", [
    {"supported": True}, {"supported": False, "standalone": True},
    {"supported": True, "standalone": False}, {"supported": True, "standalone": "true"},
])
def test_rewrite_never_publishes_without_both_checks(verdict):
    model = strict_model(DRAFT, dict(supported=True, standalone=False),
                         dict(answer="Unverified edit."), verdict)
    assert review(model, submission=["A point covers the network."]) is None
    assert model.structured.call_count == 4


@pytest.mark.parametrize("verdict", [{"supported": True}, {"supported": False, "standalone": False}])
def test_quote_rejects_old_or_unsupported_verdict_without_rewriting(verdict):
    model = Mock(supports_strict=False)
    model.chat_json.side_effect = [
        dict(sources=["daymap"], quotes=["Gray indicates missing data."],
             answer="Your claim is wrong because gray indicates missing data."), verdict]
    out = knowledge.answer('Correct "Gray dots on the map show stopped vehicles."',
                           "en", llm=model, contextual=True, quotation=True)
    assert model.chat_json.call_count == 2
    assert "Your claim" not in out["answer"] and out["trace"]["publication"] != "verified"
    assert out["result"]["sources"] == ["daymap"] and not out.get("actions")


@pytest.mark.parametrize("question,passages", [
    ("请改“灰点表示车都停了。”不要提 MAE。", ["灰点表示车都停了。"]),
    ("“灰点表示车都停了。”和“MAE 就是速度。”只改第一句。",
     ["灰点表示车都停了。", "MAE 就是速度。"]),
    ("“MAE 就是速度。”和“灰点表示车都停了。”只改第二句。",
     ["MAE 就是速度。", "灰点表示车都停了。"]),
    ("背景" * 596 + "请改写“灰点表示车都停了。”不要提 MAE。", ["灰点表示车都停了。"]),
])
def test_quote_retrieval_has_only_passages_but_all_stages_see_scope(monkeypatch, question, passages):
    rank = Mock(wraps=knowledge._rank)
    monkeypatch.setattr(knowledge, "_rank", rank)
    sentence = "单日地图上的灰点表示该小时没有有效读数。"
    model = strict_model(dict(sources=["daymap"], quotes=["灰点表示该小时没有有效读数。"],
                              answer=sentence), dict(supported=True, standalone=True))
    out = knowledge.answer(question, llm=model, contextual=True, quotation=True)
    rank.assert_called_once_with("\n".join(passages))
    draft, audit = model.structured.call_args_list
    assert draft.args[1] is grounded.Correction and audit.args[1] is grounded.QuoteVerdict
    for call in (draft, audit):
        payload = json.loads(call.args[0][1]["content"])
        assert payload["question"] == question and payload["submission"] == passages
        assert payload.get("required") != "forecast_metrics"
    assert out["answer"] == sentence + " [1](/knowledge?lang=zh#daymap)"
    assert out["result"]["sources"] == ["daymap"] and not out.get("actions")


def test_rejected_multi_quote_cannot_fall_back_to_an_unselected_topic():
    question = "“灰点表示车都停了。”和“MAE 就是速度。”只改第一句。"
    other = knowledge.NOTES["forecast_metrics"]["i18n"]["zh"][1]
    model = strict_model(dict(sources=["forecast_metrics"], quotes=[grounded._sentences(other)[0]],
                              answer="论文的预测误差不能代表本站预测精度。"),
                         dict(supported=False, standalone=True))
    out = knowledge.answer(question, llm=model, contextual=True, quotation=True)
    assert out["trace"]["publication"] == "audit_rejected"
    assert not out["result"]["sources"] and "论文" not in out["answer"]
    assert not out.get("actions") and not out["trace"]["query_executed"]


@pytest.mark.parametrize("question", ["请改正。", "请改写“没有闭合。", "请改写“   ”。"])
def test_missing_quote_has_no_legacy_publication_path(question):
    model = Mock()
    out = knowledge.answer(question, llm=model, contextual=True, quotation=True)
    assert out["trace"]["publication"] == "missing_quotation"
    assert not out["result"]["sources"] and not out.get("actions")
    assert grounded.contextual_answer(question, CARDS, "zh", model, None, [], {},
                                      quotation=True, submission=[]) is None
    assert not model.mock_calls


def test_long_quote_cannot_publish_with_legacy_verdict():
    passage = "灰点表示停车。" * 201
    question = f"给同事改写“{passage}”只谈缺测。"
    model = Mock(supports_strict=False)
    model.chat_json.side_effect = [
        dict(sources=["daymap"], quotes=["灰点表示该小时没有有效读数。"],
             answer="灰点说明这里停车了。"), dict(supported=True)]
    out = knowledge.answer(question, llm=model, contextual=True, quotation=True)
    assert [c.kwargs["schema"] for c in model.chat_json.call_args_list] == [
        grounded.Correction, grounded.QuoteVerdict]
    assert "停车" not in out["answer"] and out["trace"]["publication"] != "verified"

