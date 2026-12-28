"""Calendar provenance through planning, a temporary comparison and an audit."""
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from engine import road_decision, road_answer, evidence_scope, road_state
from engine.query_scope import extract
from engine.session_state import SessionState
from engine.turn_plan import Request, RoadPlan


def run(session, question="", *, context=None, compose=False, **change):
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA", version="local"),
                            _local=SimpleNamespace(action_context=context), _fire_exec=Mock(),
                            llm=Mock())
    plan = Request(task="road_week", road=dict(mode="follow" if session.last else "latest", **change))
    state = dict(agent=agent, last=session.last, question=question, lang="en", signals={},
                 scope=extract(question), validated=plan.complete(question))
    out = road_decision.decide(state)["output"]
    if compose:
        out = road_answer.compose(dict(state, output=out), out)
    assert not out["actions"] and not agent.llm.mock_calls
    session.remember(question, out, out["trace"].get("effective_params", {}), False)
    return out


def test_trial_audit_then_new_hour_keeps_rank_calendar():
    session = SessionState()
    base = run(session, sections=["ranking", "hours"])
    original = base["result"]
    road = next(row for row in original["items"] if row["reversals"])
    day = road["reversals"][0]["excluded_date"]
    sample = next(d for d in road["daily"] if d["current_date"] == day)
    labels = [sample["previous_date"], day]
    weekday = date.fromisoformat(day).weekday()
    # A proposed mask removes an unrelated day in addition to the indicated pair.
    mask = [i for i in range(7) if i != (weekday + 1) % 7]
    label = "星期" + "一二三四五六日"[weekday]
    trial = run(session, label, operation="calculate", exclude_dates=labels, weekdays=mask,
                focus="all", sections=["ranking", "explain"], delivery={"form":"text"}, compose=True)
    assert trial["trace"]["calendar_binding"] == "date_pair_only"
    assert trial["trace"]["composition"] == "verified_preview"
    assert trial["result"]["current_dates"] == [d for d in original["current_dates"] if d != day]
    assert trial["result"]["road_context"]["exclude_dates"] == [day]
    assert trial["result"]["road_context"]["weekdays"] == []
    assert road["name"] in trial["answer"] and "faster" in trial["answer"]
    assert session.last["active_result_id"] == base["result_id"]
    with patch.object(evidence_scope, "_paired_hours", side_effect=AssertionError):
        detail = run(session, operation="audit", include_dates=labels, names=[road["name"]],
                     sections=["explain"], context={"result_id": trial["result_id"]})
    assert detail["trace"]["source_result_id"] == base["result_id"]
    assert not detail["trace"]["query_executed"]
    row, = detail["result"]["items"]
    assert row["pairs"] == sample["pairs"] and row["drop"] == sample["drop"]
    hour = road["peak"]["hour"]
    fresh = run(session, operation="calculate", hours=[hour, hour+1],
                names=[road["name"]], sections=["explain"])["result"]
    assert fresh["current_dates"] == original["current_dates"]
    assert fresh["items"][0]["drop"] == pytest.approx(road["peak"]["drop"])
    assert "audit" not in fresh["road_context"]
    out = run(session, operation="inspect", names=[road["name"]], sections=["explain"],
              delivery={"form":"text", "fields":["road","comparable_days","slower_days"]},
              compose=True)
    assert out["trace"]["composition"] == "verified_fields"
    assert "—" not in out["answer"]
    advice = run(session, operation="inspect", names=[road["name"]], sections=["advice","explain"])
    assert advice["result"]["advice"][0]["hour"] == hour


def test_compound_filter_is_independent_and_explicit_commit_survives():
    session = SessionState()
    initial = run(session, sections=["ranking"])["result"]
    days = initial["current_dates"]
    allowed = [d for d in days if date.fromisoformat(d).weekday() < 5]
    trial = run(session, "weekdays", operation="calculate", weekdays=range(5),
                weekday_quote="weekdays", exclude_dates=allowed[:1], sections=["ranking","explain"])
    assert not trial["result"]["preview"]
    assert trial["result"]["current_dates"] == allowed[1:]
    committed = run(session, operation="calculate", preview=False, exclude_dates=allowed[-1:],
                    sections=["ranking","explain"])
    assert session.last["active_result_id"] == committed["result_id"]
    assert committed["result"]["current_dates"] == allowed[:-1]


def test_unsupported_intersection_and_stale_audit_fail_closed():
    session = SessionState()
    base = run(session, sections=["ranking"])["result"]
    dates = base["current_dates"][:1]
    bad = run(session, "weekends", weekdays=[0,1], weekday_quote="weekdays", exclude_dates=dates)
    assert bad["result"]["reason"] == "calendar_binding"
    stale = run(session, operation="audit", ranks=[1], include_dates=dates, context={"result_id":"stale"})
    assert stale["result"]["reason"] == "missing_parent"
    with patch.object(evidence_scope, "_paired_hours", side_effect=AssertionError):
        other = run(session, operation="audit", hours=[3,4], include_dates=dates,
                    ranks=[1], snapshot_only=True)
    assert other["result"]["reason"] == "snapshot"
    assert not other["trace"]["query_executed"]


def test_historical_ranking_does_not_inherit_a_transient_audit():
    session = SessionState()
    original = run(session, sections=["ranking"])["result"]
    run(session, operation="audit", ranks=[1], hours=[5,6], include_dates=original["current_dates"][:1])
    changed = run(session, operation="calculate", hours=[7,10], sections=["ranking"])["result"]
    plan = RoadPlan(mode="follow", operation="audit", reference="original", ranks=[1])
    read, _ = evidence_scope.audit(changed, plan, "en")
    assert read["scope"]["hours"] == [0,24]
    assert read["calendar"]["current_dates"] == original["current_dates"]
    assert read["items"][0]["pairs"] == original["ranking"][0]["pairs"]

def test_equivalent_date_labels_reuse_the_same_filtered_ranking():
    session = SessionState()
    base = run(session, sections=["ranking"])["result"]
    first = run(session, operation="calculate", sections=["ranking"],
                exclude_dates=base["previous_dates"][:1])
    second = run(session, operation="calculate", sections=["ranking"],
                 exclude_dates=base["current_dates"][:1])
    assert first["result"]["road_context"]["exclude_dates"] == base["current_dates"][:1]
    assert not second["trace"]["query_executed"]
    assert first["result"]["ranking"] == second["result"]["ranking"]


def test_preview_weekday_identifies_one_pair_and_keeps_original_ranking():
    session = SessionState()
    base = run(session, sections=["ranking", "hours"])
    parent = base["result"]
    pair = [parent["previous_dates"][-1], parent["current_dates"][-1]]
    weekday = date.fromisoformat(pair[1]).weekday()
    label = "星期" + "一二三四五六日"[weekday]
    trial = run(session, f"两周的最后一个{label}都拿掉", scope_intent="preview",
                exclude_dates=pair, weekdays=[weekday], ranks=[2], focus="all",
                sections=["ranking", "explain"])
    assert trial["result"]["kind"] == "road_week"
    assert trial["result"]["preview"]
    assert trial["result"]["current_dates"] == parent["current_dates"][:-1]
    assert trial["result"]["previous_dates"] == parent["previous_dates"][:-1]
    assert trial["result"]["road_context"]["exclude_dates"] == pair[1:]
    assert trial["result"]["items"][0]["name"] == parent["ranking"][1]["name"]
    assert trial["result"]["items"][0]["drop"] < 0
    assert trial["result"]["ranking"][0]["name"] == parent["ranking"][0]["name"]
    assert session.last["active_result_id"] == base["result_id"]


@pytest.mark.parametrize("question,mask", [
    ("星期三", [2]), ("剔除星期三", [0, 1, 3, 4, 5, 6]),
])
def test_unquoted_date_and_complement_inherit_parent_weekdays(question, mask):
    parent = road_state.Window(hours=(7, 10), weekdays=(0, 2, 4))
    request = RoadPlan(mode="follow", operation="preview", weekdays=mask,
                       exclude_dates=["2012-06-20", "2012-06-27"])
    bound = road_state.bind_calendar(request, question)
    assert request.weekdays == tuple(mask)
    assert bound.weekdays is None
    assert road_state.bind_calendar(bound, question) == bound
    child = parent.apply(bound)
    assert child.hours == parent.hours and child.weekdays == parent.weekdays
    assert road_state.paired_calendar(child.weekdays, child.exclude_dates)["current_dates"] == [
        "2012-06-22", "2012-06-25"]


def test_date_label_cannot_add_a_day_outside_the_parent_or_restore_an_empty_set():
    parent = road_state.Window(weekdays=(0, 1))
    include = RoadPlan(mode="follow", operation="calculate", weekdays=[2],
                       include_dates=["2012-06-27"])
    with pytest.raises(road_state.Unavailable, match="^calendar$"):
        parent.apply(road_state.bind_calendar(include, "星期三"))
    exclude = RoadPlan(mode="follow", operation="preview", weekdays=[2],
                       exclude_dates=["2012-06-20"])
    with pytest.raises(road_state.Unavailable, match="^calendar$"):
        road_state.Window(weekdays=(2,)).apply(road_state.bind_calendar(exclude, "星期三"))


def test_independent_quoted_weekday_is_never_discarded_to_make_data_available():
    plan = RoadPlan(mode="follow", operation="preview", weekdays=[2],
                    weekday_quote="只看周三", exclude_dates=["2012-06-27"])
    bound = road_state.bind_calendar(plan, "只看周三，剔除6月27日")
    assert bound == plan
    with pytest.raises(road_state.Unavailable, match="^calendar$"):
        road_state.Window().apply(bound)
    with pytest.raises(road_state.Unavailable, match="^calendar_binding$"):
        road_state.bind_calendar(plan.model_copy(update={"weekdays": (1,)}), "只看周三，剔除6月27日")


@pytest.mark.parametrize("mask", [None, [2], [0, 1, 3, 4, 5, 6]],
                         ids=["already-bound", "date-label", "complement"])
def test_graph_binds_calendar_before_commit_and_keeps_parent_for_audit(mask):
    from engine.adapters import from_metr_la
    from engine.agent import TrafficAgent

    model = Mock()
    model.chat.return_value = ""
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=model)
    sid = uuid4().hex

    def ask(question, road, *predicates):
        model.chat_json.side_effect = [dict(request=dict(task="road_week", road=road)), *predicates]
        out = agent.answer(question, lang="zh", lang_mode="manual", session_id=sid)
        assert not out["actions"]
        return out

    base = ask("比较最近两周的道路降速排名", dict(
        mode="latest", scope_intent="calculate", sections=["ranking", "hours"]))
    parent = base["result"]
    pair = [parent["previous_dates"][-1], parent["current_dates"][-1]]
    first, second = parent["ranking"][:2]
    trial = ask("两周的最后一个星期三都拿掉，原来的前两名怎么样了？", dict(
        mode="follow", scope_intent="preview", weekdays=mask, exclude_dates=pair,
        ranks=[1, 2], sections=["ranking", "explain"], delivery={"form": "text"}),
        dict(op="subtract", quote="两周的最后一个星期三都拿掉"))
    result = trial["result"]
    assert result["kind"] == "road_week" and result["preview"]
    assert trial["trace"]["task_contract"]["operation"] == "preview"
    assert "weekdays" not in trial["trace"]["intent_plan"]["road"]
    assert result["previous_dates"] == parent["previous_dates"][:-1]
    assert result["current_dates"] == parent["current_dates"][:-1]
    assert result["ranking"][0]["name"] == first["name"]
    assert result["items"][1]["name"] == second["name"] and result["items"][1]["drop"] < 0
    assert first["name"] in trial["answer"] and second["name"] in trial["answer"]

    audit = ask("只核对原榜第二条在这两个星期三的速度，不重算。", dict(
        mode="follow", scope_intent="audit", weekdays=[2], include_dates=pair,
        ranks=[2], snapshot_only=True, sections=["explain"]),
        dict(op="restrict", quote="这两个星期三"))
    assert audit["trace"]["source_result_id"] == base["result_id"]
    assert not audit["trace"]["query_executed"]
    row, = audit["result"]["items"]
    assert row["name"] == second["name"]
    assert row["drop"] == second["daily"][-1]["drop"] > 0


def test_graph_rejects_conflicting_calendar_before_commit():
    from engine import unified_graph

    plan = dict(intent_type="road_week", road=dict(
        mode="follow", operation="preview", weekdays=[1], weekday_quote="只看周三",
        exclude_dates=["2012-06-27"]))
    result = unified_graph.validate(dict(plan=plan, last={}, question="只看周三，剔除6月27日"))
    assert result["validated"] is None
    assert result["error"]["code"] == "needs_user"
    assert "calendar_binding" in result["decision"].reasons
