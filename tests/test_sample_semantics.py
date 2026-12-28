"""End-to-end boundaries for local samples, qualitative follow-ups and comparisons."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import query_scope, reply_state, turn_state, turns
from engine import sample_evidence as se
from engine.turn_plan import Turn


def answer(q, *proposals, prior=None, lang="zh"):
    llm = Mock()
    llm.chat_json.side_effect = list(proposals)
    state = {
        "question": q,
        "agent": SimpleNamespace(llm=llm),
        "lang": lang,
        "previous_reply": prior or {},
        "validated": {"intent_type": "field_sample"},
    }
    out = se.execute(state)["output"]
    assert out["actions"] == [] and not out["trace"]["query_executed"]
    return out, llm


def audit(text, source="sampling"):
    return [
        {"sources": [source], "answer": text, "compact": True},
        {"supported": True, "unstated_assumptions": []},
    ]


@pytest.fixture
def sample():
    out, _ = answer(
        "观察 8 分钟，经过 32 辆，推算 40 分钟的数量。",
        {
            "operation": "project",
            "count": "32",
            "duration": "8 分钟",
            "target": "40 分钟",
        },
        {"valid": True},
    )
    assert out["result"]["derived"]["estimate"] == "160"
    return reply_state.descriptor(out)


def test_edited_measurement_and_table(sample):
    out, _ = answer(
        "计时器慢了，观测共 10 分钟",
        {"operation": "project", "duration": "10 分钟"},
        {"valid": True},
        prior=sample,
    )
    assert out["result"]["derived"]["estimate"] == "128"
    assert out["trace"]["evidence_roles"] == {
        "count": "retained",
        "target": "retained",
        "duration": "current",
    }
    table, _ = answer(
        "Separate the report into columns",
        {"operation": "restate", "table": True},
        lang="en",
        prior=reply_state.descriptor(out),
    )
    assert "| Observation | Inference |" in table["answer"]
    assert all(s in table["answer"] for s in ("32", "10 minutes", "40-minute", "128"))
    assert sample["sample"]["duration"]["value"] == 8


def test_swapped_role_repaired():
    q = "观测 15 分钟共 30 辆，推算 45 分钟"
    wrong = {
        "operation": "project",
        "duration": "45 分钟",
        "target": "15 分钟",
        "count": "30",
    }
    fixed = dict(wrong, duration=wrong["target"], target=wrong["duration"])
    out, _ = answer(q, wrong, {"valid": False}, fixed, {"valid": True})
    assert out["result"]["derived"]["estimate"] == "90"
    assert out["trace"]["binding_attempts"] == 2


def test_exclusions_cannot_silently_discard_corrections(sample):
    bad = {"operation": "project", "excluded": {"44": "hypothesis"}}
    out, _ = answer(
        "总数应改为 44 辆", bad, {"valid": False}, bad, {"valid": 1}, prior=sample
    )
    assert out["result"]["needs_user"] and "sample" not in out["result"]


def test_variable_rate_is_hypothetical_not_new_measurement(sample):
    text = "不能保证，因为通行中断时样本速率无法代表后续时段。"
    out, llm = answer(
        "要是后续出现通行中断，这个数还可靠吗？",
        {"operation": "interpret", "rate": "variable"},
        *audit(text),
        prior=sample,
    )
    assert out["answer"] == text
    assert out["result"]["derived"] is None
    assert out["result"]["sample"]["count"] == sample["sample"]["count"]
    assert "160" not in str(llm.chat_json.call_args_list[1:])
    restored, _ = answer(
        "按原始速率重新换算",
        {"operation": "project"},
        prior=reply_state.descriptor(out),
    )
    assert restored["result"]["derived"]["estimate"] == "160"


@pytest.mark.parametrize(
    "draft", ["结果是 320 辆。", "[计算](https://bad)", "结论一定成立。"]
)
def test_rejected_writer_keeps_user_sample(sample, draft):
    out, _ = answer(
        "余下车流变化还准确吗？",
        {"operation": "interpret", "rate": "variable"},
        {"answer": draft, "sources": ["sampling"]},
        {"supported": False, "unstated_assumptions": []},
        prior=sample,
    )
    assert draft not in out["answer"] and "不能保证" in out["answer"]
    assert out["result"]["sample"]["target"]["value"] == 40


@pytest.mark.parametrize(
    "lang,text",
    [
        ("en", "No, an extrapolated total is not a measured count."),
        ("vi", "Không thể khẳng định vì lưu lượng có thể thay đổi."),
    ],
)
def test_checked_explanation_uses_request_language(sample, lang, text):
    out, _ = answer(
        "Is the estimate certain?",
        {"operation": "interpret"},
        *audit(text),
        lang=lang,
        prior=sample,
    )
    assert out["answer"] == text and out["trace"]["composition"] == "model-grounded"


def record():
    agent = SimpleNamespace(
        ds=SimpleNamespace(source="METR-LA", version="v"), llm=None, _fire_exec=Mock()
    )
    state = {
        "agent": agent,
        "question": "measured speed",
        "scope": query_scope.Scope(),
        "signals": {},
        "lang": "en",
        "last": {},
    }
    out = turns.process(
        state,
        Turn(
            op="query",
            change={
                "metric": "speed",
                "sensor": "717462",
                "day": "2012-04-10",
                "hours": [9, 10],
            },
        ),
    )
    state["last"] = {
        "tool": out["tool"],
        "result": out["result"],
        "result_id": out["result_id"],
        "snapshots": out["_snapshots"],
    }
    return state


@pytest.mark.parametrize("hour", [8, 10])
def test_comparison_retains_identity_even_in_value_layout(hour):
    s = record()
    out = turns.process(
        s,
        Turn(
            op="edit",
            change={"hours": [hour, hour + 1]},
            layout={"style": "value", "with_gap": True},
        ),
    )
    a, b = out["result"]["items"]
    assert a["hours"] in out["answer"] and b["hours"] in out["answer"]
    assert ("faster than" if a["speed"] > b["speed"] else "slower than") in out[
        "answer"
    ]
    assert f"{abs(a['speed'] - b['speed']):.2f} mph" in out["answer"]
    assert not out["actions"]


def test_edit_comparison_followed_by_explanation_and_vietnamese_restatement():
    s = record()
    edited = turns.process(
        s, Turn(op="edit", change={"hours": [8, 9]}, layout={"summary": "higher"})
    )
    s["last"].update(
        result=edited["result"],
        result_id=edited["result_id"],
        snapshots=edited["_snapshots"],
    )
    original = "Local observations alone cannot establish a corridor-wide policy."
    llm = s["agent"].llm = Mock()
    llm.chat_json.side_effect = audit(original, "comparability")
    s["question"] = "Are these observations enough to make a policy?"
    out = turns.process(s, Turn(op="info", info="interpretation"))
    obs = out["trace"]["observation"]
    assert obs["same_sensor"] and not obs["same_hours"]
    s["previous_reply"] = {**reply_state.descriptor(out), "answer": out["answer"]}
    s.update(lang="vi", question="Xin tóm tắt nhận xét trên.")
    assert turn_state.interpretation_revision(s)["turn"]["info"] == "interpretation"
    vi = "Các quan sát tại một điểm không đủ để quyết định chính sách cho cả tuyến."
    llm.chat_json.side_effect = audit(vi, "comparability")
    old = deepcopy(s["last"])
    restated = turns.process(s, Turn(op="reformat", layout={"style": "sentence"}))
    assert restated["answer"] == vi and not restated["actions"] and s["last"] == old
    data = json.loads(llm.chat_json.call_args.args[0][1]["content"])
    assert data["observation"]["previous_explanation"] == original
    assert "717462" not in str(data)


def test_change_reporting_window_requires_role_check(sample):
    out, _ = answer(
        "改为推算 25 分钟",
        {"operation": "project", "target": "25 分钟"},
        {"valid": True},
        prior=sample,
    )
    assert out["result"]["derived"]["estimate"] == "100"
    assert out["result"]["sample"]["duration"]["value"] == 8


def test_variable_table_does_not_repeat_projection(sample):
    out, _ = answer(
        "流量变化后还能这么估算吗？列成表格",
        {"operation": "interpret", "rate": "variable", "table": True},
        prior=sample,
    )
    assert "160" not in out["answer"] and "不能保证" in out["answer"]
    assert "| 观测 | 推算 |" in out["answer"]


def test_assessment_carries_observations_without_derived_total(sample):
    out, _ = answer(
        "可以把推断写成实测吗？",
        {"operation": "interpret"},
        *audit("不可以，换算只给出估计，实测只涵盖实际计数的时段。"),
        prior=sample,
    )
    assert out["result"]["derived"] is None
    assert out["trace"]["source_classes"] == ["user"]
    table, _ = answer(
        "请把两种数值放入表格",
        {"operation": "restate", "table": True},
        prior=reply_state.descriptor(out),
    )
    assert table["result"]["derived"]["estimate"] == "160"
    assert "160" in table["answer"]


def test_premise_change_is_not_a_restatement(sample):
    q = "如果流量不再稳定，是否仍然可靠？"
    with pytest.raises(ValueError, match="changed premise"):
        se.checked_update(
            sample["sample"], se.Edit(operation="restate", rate="variable"), q
        )


def test_restating_with_an_explicit_filter_cannot_reuse_explanation():
    state = {
        "scope": query_scope.Scope(sensor="717462"),
        "previous_reply": {
            "kind": "information",
            "topic": "interpretation",
            "answer": "Local evidence only.",
            "substantive": True,
        },
    }
    assert turn_state.interpretation_revision(state) is None


@pytest.fixture
def mixed_observations():
    from engine import road_decision
    from engine.session_state import SessionState
    from engine.turn_plan import Request

    state = record()
    agent = state["agent"]
    agent._local = SimpleNamespace(action_context=None)
    agent.llm = Mock()
    state["validated"] = Request(
        task="road_week", road={"mode": "latest", "purpose": "rank", "hours": [9, 10]}
    ).complete("Rank historical declines")
    out = road_decision.decide(dict(state, last={}))["output"]
    session = SessionState(last=deepcopy(state["last"]))
    session.remember("rank", out, out["trace"].get("effective_params", {}), False)
    assert session.last["tool"] == "weekly_diagnosis"
    point = state["last"]
    road = session.last
    point["suspended_road"] = {k: v for k, v in road.items() if k != "snapshots"}
    state.update(
        question="Do these measures support a claim of improvement?", lang="en"
    )
    return state, road


@pytest.mark.parametrize("road_first", [False, True])
def test_two_grains_in_either_order(mixed_observations, road_first):
    state, road = mixed_observations
    if road_first:
        state["last"] = road
    before = deepcopy(state["last"])
    text = "A point speed and a weekly change across nearby sensors have different populations and periods, so their difference cannot show improvement."
    llm = state["agent"].llm
    llm.chat_json.side_effect = audit(text, "comparability")
    out = turns.process(state, Turn(op="info", info="interpretation"))
    assert not out["actions"] and not out["trace"]["query_executed"]
    assert out["answer"] == text and before == state["last"]
    draft, review = [
        json.loads(call.args[0][1]["content"])["observation"]
        for call in llm.chat_json.call_args_list
    ]
    assert draft == review
    assert [item["scope"] for item in draft["operands"]] == (
        ["road_group", "single_sensor"]
        if road_first
        else ["single_sensor", "road_group"]
    )
    assert not draft["point_day_in_road_calendar"]
    assert "717462" not in str(draft)
    llm.chat_json.side_effect = [{"sources": []}]
    fallback = turns.process(state, Turn(op="info", info="interpretation"))
    assert "weekly change" in fallback["answer"] and "point speed" in fallback["answer"]


@pytest.mark.parametrize("fault", ["version", "point", "road", "pending", "context"])
def test_mixed_record_rejects_bad_anchor(mixed_observations, fault):
    state, road = mixed_observations
    state["agent"].llm = None
    if fault == "version":
        road["result"]["version"] = "expired"
    elif fault == "point":
        state["last"]["snapshots"][-1]["version"] = "expired"
    elif fault == "road":
        state["scope"] = query_scope.Scope(roads=("unbound",))
    elif fault == "pending":
        state["last"]["pending_day"] = True
    else:
        state["agent"]._local.action_context = {"invalid_reference": True}
    out = turns.process(state, Turn(op="info", info="interpretation"))
    assert not (out["trace"]["observation"] or {}).get("operands")


def test_closed_observation_is_explanation_only(mixed_observations):
    state, road = mixed_observations
    state["last"] = road
    assert not road["snapshots"]
    with pytest.raises(ValueError):
        turns.lookup(state, "active")
    road["observation_anchor"]["version"] = "expired"
    assert turn_state.interpretation_pair(state, Turn(op="info", info="interpretation")) is None


@pytest.mark.parametrize("key", ["duration", "target"])
def test_role_check_sees_completed_sample_with_origins(sample, key):
    q = "New reporting duration 17 minutes" if key == "target" else "Observed for 17 minutes"
    result, llm = answer(q, {"operation":"project", key:"17 minutes"}, {"valid":True}, prior=sample)
    review = json.loads(llm.chat_json.call_args_list[1].args[0][1]["content"])
    assert review["before"] == {"count":32,"duration":8,"target":40}
    assert review["after"][key] == dict(value=17, unit="minutes", provenance="updated", quote="17 minutes")
    for role in review["after"].keys() - {key}:
        assert review["after"][role]["provenance"] == "retained"
        assert review["after"][role]["quote"] is None
        assert review["after"][role]["value"] == review["before"][role]
    assert result["trace"]["composition"] == "sample_projection"


def test_retry_receives_operation_and_exact_conflict(sample):
    correction = {"operation":"project","target":"27 minutes"}
    attempt = dict(correction, excluded={"27":"layout"})
    out, llm = answer("Report per 27 minutes",attempt,correction,{"valid":True},prior=sample)
    retry = llm.chat_json.call_args_list[1].args[0]
    assert json.loads(retry[-2]["content"]) == attempt and retry[-2]["role"] == "assistant"
    assert "used and excluded overlap" in retry[-1]["content"]
    assert out["trace"]["binding_errors"] == ["used and excluded overlap"]
    assert out["result"]["derived"]["estimate"] == "108"
