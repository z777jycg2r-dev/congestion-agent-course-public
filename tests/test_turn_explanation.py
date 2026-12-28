"""Read-only, evidence-scoped explanations. All language responses are local fakes."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from engine import turns
from engine.query_scope import Scope
from engine.turn_plan import Query, Request, Turn


def snapshot(key="card", sensor="123456", metric="speed"):
    day = "2012-03-04" if metric == "speed" else None
    scope = Query(
        metric=metric,
        sensor=sensor,
        day=day,
        hours=(13, 14),
        group="sensors" if sensor else "network",
    ).model_dump(mode="json")
    row = dict(sensor=sensor, day=day, hours="13:00–14:00", count=11, **{metric: 47.23})
    return {
        "id": key,
        "version": "v",
        "dataset": "METR-LA",
        "scope": scope,
        "rows": [row],
        "selected": [1],
        "cohort": 1,
    }


@pytest.fixture
def state():
    agent = SimpleNamespace(
        llm=Mock(),
        ds=SimpleNamespace(version="v", source="METR-LA"),
        _local=SimpleNamespace(action_context=None),
    )
    snap = snapshot()
    last = {
        "tool": "verified_query",
        "result_id": snap["id"],
        "snapshots": [snap],
        "result": {
            "scope": snap["scope"],
            "items": snap["rows"],
            "parents": [snap["id"]],
        },
    }
    return {
        "agent": agent,
        "lang": "zh",
        "last": last,
        "scope": Scope(),
        "signals": {},
        "history": [{"role": "assistant", "content": "private history"}],
        "question": "这个观测值能概括沿途情况吗？",
    }


def interpret(state, topic="interpretation", **extra):
    return turns.process(state, Turn(op="info", info=topic, **extra))


def audit(answer, source="roads"):
    return [
        {"answer": answer, "sources": [source], "compact": True},
        {"supported": True, "unstated_assumptions": []},
    ]


@pytest.mark.parametrize(
    "topic", ["metric_compatibility", "incident", "interpretation"]
)
def test_question_not_label_drives_checked_answer(state, topic):
    plan = Request(task=topic, answer="one_sentence").complete(state["question"])[
        "turn"
    ]
    assert Turn(**plan).layout.style == "sentence"
    model = state["agent"].llm
    answer = "不能直接推广，沿线其他位置还需要各自的观测。"
    model.chat_json.side_effect = audit(answer)
    before = deepcopy(state["last"])
    out = turns.process(state, Turn(**plan))
    assert out["answer"] == answer
    assert out["synth_via"] == "model-grounded" and not out["actions"]
    assert out["tool"] == "general" and out["result"]["kind"] == "information"
    assert not out["trace"]["query_executed"] and "_snapshots" not in out
    assert state["last"] == before
    draft, review = [
        json.loads(c.args[0][1]["content"]) for c in model.chat_json.call_args_list
    ]
    assert draft["question"] == state["question"]
    assert draft["observation"] == review["observation"]
    assert draft["observation"]["scope"] == "single_sensor"
    assert draft["observation"]["single_hour"]
    assert list(review["evidence"]) == ["roads"]
    assert all(
        s not in str(draft)
        for s in ("private history", "123456", "47.23", "metric_compatibility")
    )


@pytest.mark.parametrize(
    "question,answer,source",
    [
        (
            "局部均值能推出跨周趋势吗？",
            "不能，判断周变化需要在对应时段匹配两周的观测。",
            "comparability",
        ),
        (
            "能把变化幅度和速度水平当成同一种量吗？",
            "不能，两者即便单位相同，度量含义仍不同。",
            "comparability",
        ),
        (
            "这里能判定发生碰撞吗？",
            "仅凭速度无法确认，需要同一时空的事件记录。",
            "incident",
        ),
    ],
)
def test_same_plan_different_questions(state, question, answer, source):
    state["question"] = question
    state["agent"].llm.chat_json.side_effect = audit(answer, source)
    assert interpret(state, "metric_compatibility")["answer"] == answer


@pytest.mark.parametrize(
    "draft",
    [
        TimeoutError(),
        {"sources": ["invented"], "answer": "unsupported"},
        {"sources": ["roads"], "answer": "unsupported", "actions": ["open_map"]},
        {"sources": ["roads"], "answer": "测得 37 mph"},
        {"sources": ["roads"], "answer": "速度提高了９％"},
        {"sources": ["roads"], "answer": "[操作](https://invalid)"},
        {"sources": ["roads"], "answer": "已经证明路段变慢。"},
    ],
)
def test_unsafe_or_unsupported_text_never_escapes(state, draft):
    state["agent"].llm.chat_json.side_effect = [
        draft,
        {"supported": True, "unstated_assumptions": ["extent"]},
    ]
    out = interpret(state, "metric_compatibility")
    assert out["synth_via"] == "scope-abstain"
    assert "测点" in out["answer"] and "整条道路" in out["answer"]
    assert not out["actions"] and "减" not in out["answer"]
    if isinstance(draft, dict):
        assert draft["answer"] not in out["answer"]


@pytest.mark.parametrize(
    "bad", ["pending", "mismatch", "stale", "day", "subject", "time"]
)
def test_reference_boundary(state, bad):
    agent = state["agent"]
    agent.llm = None
    if bad == "pending":
        state["last"]["pending_scope"] = {"day": "2012-03-06"}
    if bad == "mismatch":
        agent._local.action_context = {"result_id": "foreign"}
    if bad == "stale":
        agent.ds.version = "new"
    if bad == "day":
        state["scope"] = Scope(start="2012-03-07", end="2012-03-07")
    if bad == "subject":
        state["scope"] = Scope(sensor="654321")
    if bad == "time":
        state["scope"] = Scope(hours=(15, 16))
    out = interpret(state)
    assert out["trace"]["observation"] is None and "该测点" not in out["answer"]


def test_displayed_population_not_active_or_selected_row(state):
    state["agent"].llm = None
    earlier = snapshot("earlier", sensor=None)
    state["last"]["snapshots"].insert(0, earlier)
    state["last"]["displayed_result_id"] = earlier["id"]
    assert interpret(state)["trace"]["observation"]["scope"] == "network_aggregate"
    assert (
        interpret(state, source="active")["trace"]["observation"]["scope"]
        == "single_sensor"
    )
    state["last"]["projection"] = {"parents": ["earlier", "card"]}
    assert interpret(state)["trace"]["observation"]["scope"] == "comparison"
    earlier["version"] = "stale"
    assert interpret(state)["trace"]["observation"] is None


@pytest.mark.parametrize("lang", ["zh", "en", "vi"])
def test_missing_data_cannot_delegate_conclusion_to_legacy_labels(state, lang):
    state.update(lang=lang, last={})
    state["agent"].llm = None
    answers = {
        interpret(state, label)["answer"]
        for label in ("incident", "metric_compatibility", "interpretation")
    }
    assert len(answers) == 1 and answers.pop()


def test_deterministic_arithmetic_and_incompatible_operands(state):
    older = snapshot("older")
    older["rows"][0]["speed"] = 49.5
    state["last"]["snapshots"].insert(0, older)
    plan = Turn(op="subtract", other="previous", layout={"style": "value", "digits": 2})
    assert turns.process(state, plan)["answer"] == "-2.27"
    state["last"]["snapshots"][0] = snapshot("older", metric="delta")
    assert (
        turns.process(state, plan)["trace"]["constraint_error"] == "different metrics"
    )
    state["agent"].llm.chat_json.assert_not_called()


def test_info_cannot_grant_ui_or_query(state):
    with pytest.raises(ValidationError):
        Turn(op="info", info="interpretation", ui={"mode": "execute", "target": "map"})
    with pytest.raises(ValidationError):
        Turn(op="info", info="interpretation", change={"hours": (15, 16)})
    state["agent"].runtime = {"llm": False}
    interpret(state)
    assert interpret(state, "sample_size")["answer"] == "1"
    assert "47.23 mph" in turns.process(state, Turn(op="explain"))["answer"]
    state["agent"].llm.chat_json.assert_not_called()


def test_interpretation_preserves_session_result():
    from uuid import uuid4

    from engine.adapters import from_metr_la
    from engine.agent import TrafficAgent

    model = Mock()
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=model)
    options = {"session_id": uuid4().hex, "lang": "zh", "lang_mode": "manual"}
    model.chat_json.return_value = {
        "turn": {
            "op": "query",
            "change": {
                "metric": "speed",
                "day": "2012-04-17",
                "sensor": "718045",
                "hours": [17, 19],
            },
        }
    }
    first = agent.answer("查一下四月十七日17点到19点测点718045的平均车速", **options)
    assert first["tool"] == "verified_query"
    answer = "该点只能反映局部情况，判断沿线还需其他位置的观测。"
    model.chat_json.side_effect = [
        {"request": {"task": "metric_compatibility"}},
        *audit(answer),
    ]
    info = agent.answer("可以据此概括沿线表现吗？", **options)
    assert info["answer"] == answer
    assert not info["actions"]
    model.chat_json.side_effect = None
    model.chat_json.return_value = {"turn": {"op": "read", "source": "active"}}
    again = agent.answer("重述先前查询的结果", **options)
    assert again["result"]["items"] == first["result"]["items"]
    assert again["result"]["parents"] == first["result"]["parents"]
