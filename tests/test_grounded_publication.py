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
    result = grounded.contextual_answer("Edit this claim.", CARDS, "en", model, "a", [], {},
                                        quotation=True, **kw)
    model.chat_json.assert_not_called()
    return result


@pytest.mark.parametrize("schema", [grounded.Correction, grounded.Summary,
                                    grounded.Verdict, grounded.ScopeVerdict])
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
    m = strict_model(DRAFT, {"supported": True})
    assert review(m) == (["a", "b"], DRAFT["answer"], True, None)
    draft, audit = m.structured.call_args_list
    assert draft.args[1] is grounded.Correction and audit.args[1] is grounded.Verdict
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


@pytest.mark.parametrize("verdict", [{"supported": False}, {"supported": "true"},
                                    {"supported": True, "actions": []}])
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


def test_rejected_legacy_repair_keeps_only_independent_local_evidence(monkeypatch):
    rank = Mock(return_value=[dict(key="speed", score=.81, matched=["speed"], topic=None)])
    monkeypatch.setattr(knowledge, "_rank", rank)
    m = Mock()
    m.chat_json.side_effect = [
        dict(sources=["speed", "coverage"], compact=True, answer='Use "take action".'),
        dict(answer="The sensor measured 93 mph."),
    ]
    out = knowledge.answer("Please correct the wording.", "en", llm=m,
                           contextual=True, quotation=True)
    rank.assert_called_once()
    assert out["trace"]["publication"] == "invalid_text"
    assert out["synth_via"] == "verified-card-fallback"
    assert out["result"]["sources"] == ["speed"]
    assert out["result"]["passages"]["speed"] == knowledge.NOTES["speed"]["i18n"]["en"][1]
    assert "#speed" in out["answer"] and "93" not in out["answer"]
    assert m.chat_json.call_count == 2 and not out.get("actions")
    m.structured.assert_not_called()

