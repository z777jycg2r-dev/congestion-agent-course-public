"""Course dialogue through the actual graph. The fake planner supplies no answers."""

from unittest.mock import Mock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from engine import knowledge_graph
from engine.adapters import from_metr_la
from engine.agent import TrafficAgent
from engine.diagnostic_advice import diagnostic_advice
from engine.turn_plan import Request


@pytest.fixture(scope="module")
def agent():
    return TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=Mock())


@pytest.fixture
def ask(agent):
    sid = uuid4().hex

    def send(
        q,
        mode="latest",
        *,
        lang="zh",
        session=sid,
        context=None,
        payload=None,
        **kwargs,
    ):
        plan = payload or {"task": "road_week", "road": {"mode": mode, **kwargs}}
        agent.llm.chat_json.side_effect = lambda *args, **kw: {"request": plan}
        response = agent.answer(
            q, lang=lang, session_id=session, lang_mode="manual", action_context=context
        )
        assert not response.get("actions")
        assert response["trace"]["model_judged"]
        return response

    return send


def test_same_request_shapes_and_conflicts():
    req = Request.model_validate(
        {
            "task": "road_week",
            "road": {"mode": "latest"},
            "sections": ["ranking", "hours", "advice"],
        }
    )
    assert req.complete("")["road"]["sections"] == ["ranking", "hours", "advice"]
    with pytest.raises(ValidationError):
        Request.model_validate(
            {
                "task": "road_week",
                "road": {"mode": "latest", "hours": [0, 24]},
                "hours": [17, 19],
            }
        )
    with pytest.raises(ValidationError):
        Request.model_validate(
            {"task": "road_week", "road": {"mode": "latest", "speed": 20}}
        )


@pytest.mark.parametrize("lang", ["zh", "en", "vi"])
def test_compound_verified_sources(ask, lang):
    out = ask(
        "最近一周哪些道路的拥堵情况恶化最明显？主要发生在什么时段？有哪些可行的疏导措施？",
        sections=["ranking", "hours", "advice"],
        lang=lang,
    )
    assert out["trace"]["tools"] == ["weekly_diagnosis", "knowledge_graph"]
    assert out["trace"]["query_executed"]
    assert len(out["trace"]["graph_paths"]) == 4
    r = out["result"]
    assert len(r["items"]) == r["declining"] == 2
    assert [x["pattern"] for x in r["advice"]] == ["repeated", "unresolved"]
    assert all(x["basis"] == "matched_days" for x in r["advice"])
    assert all(f"/knowledge?lang={lang}#{key}" in out["answer"] for key in r["sources"])
    for text in (
        "2012-06-14",
        "2012-06-27",
        "01:00–02:00",
        "08:00–09:00",
        "Foothill Freeway",
        "Glendale Freeway",
        "0.19",
        "0.13",
        "1.15",
        "1.94",
        "4/5",
        "2/5",
    ):
        assert text in out["answer"]


def test_selection_recalculation_and_session_boundaries(ask):
    first = ask("最近一周有哪些道路变堵了？", sections=["ranking"], limit=3)
    assert "knowledge_graph" not in first["trace"]["tools"]
    second = ask("主要发生在什么时段？", "follow", sections=["hours"])
    assert second["trace"]["source_result_id"] == first["result_id"]
    assert not second["trace"]["query_executed"]
    assert not second["result"]["advice"]
    third = ask("第二条怎么疏导，先别开图。", "follow", ranks=[2], sections=["advice"])
    assert "Glendale" in third["answer"] and "Foothill" not in third["answer"]
    assert third["trace"]["tools"] == ["read_road_ranking", "knowledge_graph"]
    for ctx in [
        {"session": uuid4().hex},
        {"context": {"result_id": first["result_id"]}},
    ]:
        assert (
            ask("第一名呢？", "follow", ranks=[1], **ctx)["result"]["reason"]
            == "missing_parent"
        )
    invalid = ask("第三名呢？", "follow", ranks=[3])
    assert invalid["result"]["reason"] == "rank"
    new = ask("改成17点至19点重排", "follow", hours=[17, 19], sections=["ranking"])
    assert new["trace"]["query_executed"]
    assert [x["name"] for x in new["result"]["items"]] == [
        "Glendale Freeway",
        "Foothill Freeway",
    ]
    follow = ask("第一名什么时段？", "follow", ranks=[1], sections=["hours"])
    assert "18:00–19:00" in follow["answer"] and "Glendale" in follow["answer"]
    assert "Foothill" not in follow["answer"]


def test_road_identity_when_filtered(ask):
    ask("最近一周道路周降速榜", sections=["ranking"])
    result = ask(
        "只看原来排第二的那条路，改为17至19点",
        "follow",
        ranks=[2],
        hours=[17, 19],
        sections=["ranking"],
    )
    assert [it["name"] for it in result["result"]["items"]] == ["Glendale Freeway"]


def test_scope_failures_never_fall_back_to_sensor_index(ask):
    for q, payload in [
        ("杭州近一周哪条路恶化最多？", {"mode": "latest"}),
        ("测点764949最近一周的恶化幅度", {"mode": "latest"}),
        ("最近一周最恶化", {"mode": "latest", "hours": [8, 30]}),
    ]:
        out = ask(q, payload={"task": "road_week", "road": payload})
        assert not out["trace"]["query_executed"]
        assert out["result"]["kind"] == "road_clarify"


def test_knowledge_and_data_are_independent(ask):
    a = ask("匝道控制如何缓解拥堵？请给知识库来源。", payload={"task": "knowledge"})
    assert a["result"]["sources"] == ["ramp"]
    b = ask("对比一下它和信号配时的适用条件，别给地图。", payload={"task": "knowledge"})
    assert b["result"]["sources"] == ["ramp", "timing"]
    c = ask("Tốc độ trung bình là gì?", lang="vi", payload={"task": "knowledge"})
    assert "speed" in c["result"]["sources"]


def test_graph_edges_required_for_guidance(monkeypatch):
    g = knowledge_graph.graph().copy()
    monkeypatch.setattr(knowledge_graph, "graph", lambda: g)
    road = {"peak": {"days_down": 1, "days_total": 6}}
    options = diagnostic_advice(road)["options"]
    assert [o["id"] for o in options] == ["M03", "M04"]
    assert all(o["missing"] and not o["actionable"] for o in options)
    g.remove_edge("measure:M03", "card:incident")
    assert "M03" not in [o["id"] for o in diagnostic_advice(road)["options"]]
    monkeypatch.setattr(knowledge_graph, "graph", lambda: None)
    assert not diagnostic_advice(road)["options"]


def test_no_time_target_when_only_sparse_hours_decline(ask):
    out = ask(
        "最近一周凌晨1点至5点，恶化最多的道路怎么疏导？",
        sections=["ranking", "hours", "advice"],
        hours=[1, 5],
        limit=1,
    )
    (item,) = out["result"]["items"]
    assert item["drop"] > 0 and item["peak"]["drop"] <= 0
    assert "合格小时未见降速" in out["answer"]
    assert not out["result"]["advice"]
    assert out["trace"]["tools"] == ["weekly_diagnosis"]


def test_evidence_sensitivity(ask):
    out = ask("最近一周哪些路变堵了？", sections=["ranking"])
    f, g = out["result"]["items"]
    assert not f["reversals"]
    (reversal,) = g["reversals"]
    assert reversal["excluded_date"] == "2012-06-27"
    assert reversal["drop"] == pytest.approx(-0.0688, abs=0.00005)
    assert "均速不再下降" in out["answer"]


def test_single_pending_subject_retains_identity():
    from engine.turn_plan import Turn
    from engine.turn_state import bind_edit

    pending = {
        "day": "2012-06-01",
        "sensor": "771667",
        "hours": [7, 9],
        "metric": "speed",
    }
    plan = Turn(op="edit", change={"hours": [16, 18]}, cohort="selected", pick=1)
    _, resolved = bind_edit(plan, None, pending)
    assert resolved.hours == (16, 18) and resolved.sensor == "771667"
    with pytest.raises(ValueError):
        bind_edit(plan.model_copy(update={"pick": 2}), None, pending)


def test_explanation_cites_the_original_road_metric(ask):
    ask("最近一周道路周降速榜", sections=["ranking"])
    got = ask("刚才这份周环比怎么算的？请引用知识库", payload={"task": "knowledge"})
    assert "994/1344" in got["answer"]
    assert got["result"]["sources"] == ["road_week"]
    assert not got["trace"]["query_executed"]


@pytest.mark.parametrize("lock", [True, False])
def test_changes_require_a_current_selection(ask, lock):
    ask("最近一周的降速排行", sections=["ranking"])
    ask("只给第二名建议", "follow", ranks=[2], sections=["advice"])
    quote = "只看这条路" if lock else None
    q = "改成17点至19点，" + (quote or "重排")
    got = ask(
        q,
        "follow",
        hours=[17, 19],
        ranks=[2],
        selection_quote=quote,
        sections=["ranking"],
    )
    names = [row["name"] for row in got["result"]["items"]]
    assert names == (
        ["Glendale Freeway"] if lock else ["Glendale Freeway", "Foothill Freeway"]
    )


def test_requested_number_of_peak_hours_does_not_depend_on_road_count(ask):
    single = ask("第二条路降速最多在哪个时段？", sections=["hours"], ranks=[2])
    assert "Glendale Freeway" in single["answer"] and "08:00" in single["answer"]
    assert "09:00–10:00" not in single["answer"]
    multiple = ask("列出这条路降幅最大的三个小时", sections=["hours"], ranks=[2], hour_limit=3)
    assert "09:00–10:00" in multiple["answer"] and "18:00–19:00" in multiple["answer"]
    assert "其他降幅靠前" in multiple["answer"]
