"""Exercise bounded replies against local observations and the real advice graph."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import road_answer, road_decision, road_delivery
from engine.query_scope import Scope
from engine.turn_plan import Delivery, RoadPlan
from engine.visualizations import _project


def reply(stage="compact", *, lang="zh", ranks=(1,), mixed=False, shape=None,
          hours=None, last=None, selected=None):
    plan = RoadPlan(mode="follow" if last else "latest", purpose="advice",
                    sections=("hours", "advice") if mixed else ("advice",),
                    ranks=ranks, hours=hours, options=1, delivery=shape or Delivery())
    agent = SimpleNamespace(llm=Mock(), ds=SimpleNamespace(source="METR-LA", version="test"),
                            _local=SimpleNamespace(action_context={}), _fire_exec=Mock())
    agent.llm.chat_json.return_value = dict(ids=[selected] if selected else [], count=1,
                                            mention=selected or "", projection=stage,
                                            reuse=bool(last))
    state = dict(agent=agent, last=last or {}, question=selected or "", scope=Scope(),
                 history=[], signals={}, lang=lang, bound_task=SimpleNamespace(road=plan),
                 validated={"road": plan.model_dump(mode="json", exclude_defaults=True)})
    state["output"] = road_decision.decide(state)["output"]
    before = deepcopy(state["output"]["result"]["advice"])
    out = road_answer.compose(state, state["output"])
    agent.llm.chat.assert_not_called()
    assert not out["actions"] and before == out["result"]["advice"]
    return out


@pytest.mark.parametrize("stage", ["compact", "check"])
def test_hour_and_next_step_once(stage):
    out = reply(stage, hours=(17, 19), mixed=True, shape=Delivery(form="text", sentences=2))
    text = out["answer"]
    assert text.count("Glendale Freeway") == text.count("18:00–19:00") == 1
    assert road_delivery.sentence_count(text) == 2
    assert all(part in text for part in ("1.12", "4/6", "分时流量", "出行需求"))
    assert ("错峰" in text) == (stage == "compact")
    assert not _project(out, None, {})


def test_reuse_layout_binds_the_new_road_and_option():
    first = reply(shape=Delivery(form="text", sentences=1))
    second = reply("full", last=first, ranks=(2,))
    assert "错峰" in first["answer"] and "若" in first["answer"]
    assert "Glendale" in second["answer"] and "若确认事件" in second["answer"]
    assert "错峰" not in second["answer"] and not second["trace"]["query_executed"]
    assert all(road_delivery.sentence_count(o["answer"]) == 1 for o in (first, second))


def test_one_sentence_per_road():
    out = reply(ranks=(), shape=Delivery(form="text", sentences=2))
    a, b = out["answer"].splitlines()
    assert "01:00" in a and "试行错峰" in a
    assert "08:00" in b and "事件记录" in b and "若确认事件" in b
    assert a.endswith("。") and b.endswith("。")


@pytest.mark.parametrize("lang,action", [("en", "staggered"), ("vi", "lệch giờ")])
def test_one_line_preserves_action(lang, action):
    text = reply(lang=lang, mixed=True, shape=Delivery(form="line"))["answer"]
    assert "\n" not in text and action in text
    assert text.count("Foothill Freeway") == text.count("01:00–02:00") == 1


def test_table_and_selected_alternative():
    shape = Delivery(form="table", fields=("road", "peak_time", "advice"))
    out = reply(shape=shape, selected="M02")
    text = out["answer"]
    assert text.count("Foothill Freeway") == text.count("01:00–02:00") == 1
    assert "分流" in text and "错峰" not in text and not _project(out, None, {})


@pytest.mark.parametrize("damage", ["hour", "basis", "missing", "actionable", "card", "text", "paths"])
def test_bad_evidence_cannot_enable_action(damage):
    result = reply()["result"]
    case = result["advice"][0]
    if damage == "paths":
        case["paths"][0][1] = "measure:M03"
    elif damage in ("hour", "basis"):
        case[damage] = None
    else:
        case["options"][0][damage] = [] if damage == "missing" else "invalid"
    assert not road_delivery.bounded_advice(result, [case], Delivery(), "zh")


def test_metric_stays_separate_from_compact_and_check():
    for stage in ("single_metric", "compact", "check"):
        text = reply(stage, shape=Delivery(sentences=1))["answer"]
        assert ("延误" in text) == (stage == "single_metric")
        assert ("错峰" in text) == (stage != "check")


def test_projection_cannot_terminate_a_multi_part_bound_request():
    plan = RoadPlan(mode="latest", purpose="advice", sections=("advice", "explain"),
                    ranks=(1,), requirements=("现场核查", "如何衡量成效"))
    llm = Mock()
    llm.chat_json.return_value = dict(ids=[], count=1, projection="check")
    llm.chat.return_value = "Foothill Freeway 先核查现场条件，再用可比时段的速度评估变化。"
    agent = SimpleNamespace(llm=llm, ds=SimpleNamespace(source="METR-LA", version="test"),
                            _local=SimpleNamespace(action_context={}), _fire_exec=Mock())
    state = dict(agent=agent, last={}, question="先查什么，怎么衡量成效？", scope=Scope(),
                 history=[], signals={}, lang="zh", bound_task=SimpleNamespace(road=plan),
                 validated={"road": plan.model_dump(mode="json", exclude_defaults=True)})
    state["output"] = road_decision.decide(state)["output"]
    out = road_answer.compose(state, state["output"])
    assert llm.chat.called and not out["actions"]
    assert out["trace"]["composition"] == "evidence-writer"
    assert out["answer"] == llm.chat.return_value
