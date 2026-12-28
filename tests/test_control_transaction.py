"""Cross-boundary invariants. No traffic fixture, provider or network needed."""
from unittest.mock import Mock

import pytest

from engine import control, intent_decision, road_request, unified_graph
from engine.turn_plan import Request


def staged(**fields):
    state = dict(revision=8,last=dict(active_result_id="a",displayed_result_id="b",
                                    result=dict(road_revision="c")))
    proposed = dict(intent_type="query_tool", params={"source": "new"})
    accepted = dict(validated=proposed, **fields)
    accepted["decision"] = intent_decision.decide(proposed, accepted, 1, [])
    return state, accepted


def test_no_mutable_aliases_or_reopening_proposal():
    state, result = staged(jobs=[dict(sensors=["local"])])
    update = control.commit_update(state, result)
    assert not set(update).intersection({"jobs","validated","turn","decision","confirmed_action"})
    result["jobs"][0]["sensors"].clear()
    result["decision"].validated["params"].clear()
    state.update(update, validated={"intent_type":"navigate"}, confirmed_action="map")
    first = control.invoke(state,"execute_task",lambda s:s)
    first["jobs"][0]["sensors"].clear()
    first["validated"].clear()
    first["decision"].validated.clear()
    again = control.invoke(state,"verify_task",lambda s:s)
    assert again["jobs"] == [{"sensors":["local"]}]
    assert again["validated"] == {"intent_type":"query_tool","params":{"source":"new"}}
    assert again["confirmed_action"] is None
    assert unified_graph.after_task(dict(state,groups=[])) == "execute_task"


@pytest.mark.parametrize("field",["revision","active_result_id","displayed_result_id","road_revision"])
def test_invalid_parent_does_not_dispatch(field):
    state, result = staged()
    frame = control.TurnFrame.commit(state, result)
    owner = state if field=="revision" else state["last"]["result"] if field=="road_revision" else state["last"]
    owner[field]="changed"
    with pytest.raises(RuntimeError,match="checkpoint"):
        frame.inputs(state,"execute")


def test_misrouted_or_rejected_grants_are_not_usable():
    state, result = staged(error={"code":"invalid_plan"},confirmed_action="navigate")
    frame = control.TurnFrame.commit(state,result)
    with pytest.raises(RuntimeError,match="route"):
        frame.inputs(state,"execute")
    assert frame.inputs(state,"repair_plan")["confirmed_action"] is None


@pytest.mark.parametrize("patch",[
    dict(ranks=[4]), dict(hours=[13,15]), dict(snapshot_only=False),
    dict(reference="original"), dict(include_dates=[]), dict(weekdays=[6]),
    dict(delivery={"form":"text"}), dict(scope_intent="calculate"),
    dict(preview=True), dict(view="map"),
])
def test_projection_repair_is_not_authority_to_edit_operands(patch):
    request = dict(mode="follow",scope_intent="audit",ranks=[3],hours=[10,12],
                   snapshot_only=True,delivery={"form":"table"})
    lock = road_request.OperandLock.capture(request)
    lock.verify(dict(request,delivery={"form":"table","fields":["road"]}))
    with pytest.raises(road_request.Conflict):
        lock.verify(dict(request,**patch))


def test_resolve_by_signed_observation_in_current_subject_only():
    model = Mock()
    data = dict(items=[dict(name="West",peak=dict(hour=3,daily=[
        dict(previous_date="2020-03-06",current_date="2020-03-13",drop=-2.55,pairs=3),
        dict(previous_date="2020-03-07",current_date="2020-03-14",drop=1,pairs=0)]))])
    book = road_request.address_book(data)
    assert len(book)==1 and book[0]["change"]==2.55
    request = dict(mode="follow",scope_intent="audit",ranks=[2])
    def bind():
        return road_request.address_row(model,"show only the gain",request,
                                        {"names":["East","West"]},book)
    model.chat_json.return_value=dict(target="row",direction="increase",quote="gain")
    result=bind()
    assert result["hours"]==[3,4] and result["include_dates"]==["2020-03-13"]
    assert result["snapshot_only"] and result["names"]==["West"]
    for sign,quote in [("increase","not in input"),("decrease","gain")]:
        model.chat_json.return_value=dict(target="row",direction=sign,quote=quote)
        with pytest.raises(road_request.Conflict):
            bind()
    model.chat_json.return_value=dict(target="whole")
    assert bind()==request


def test_quoted_actions_can_be_reviewed_without_navigation():
    question = '请核实“导出数据能揭示施工原因”。'
    proposal=Request(task="review_quote").complete(question)
    state=dict(question=question,last=dict(tool="weekly_diagnosis"),plan=proposal)
    result=unified_graph.validate(state)
    frame=control.TurnFrame.commit(state,result)
    assert frame.task.intent=="knowledge" and frame.task.source=="quotation"
    assert frame.inputs(state,"execute")["confirmed_action"] is None
    with pytest.raises(ValueError):
        Request(task="review_quote").complete("missing")


@pytest.mark.parametrize("delta", [
    {"sections":["advice"]}, {"focus":"all"}, {"delivery":{"form":"table","limit":2}},
    {"scope_intent":None,"operation":"inspect","purpose":"rank"},
])
def test_repair_is_compared_after_alias_lowering(delta):
    from engine.task_control import resolve_request
    base=dict(mode="follow",scope_intent="inspect",focus="selected",sections=["hours"],
              delivery={"form":"table","fields":["invalid"]})
    lock=road_request.OperandLock.capture(base)
    with pytest.raises(road_request.Conflict):
        lock.verify(resolve_request(dict(task="road_week",road=dict(base,**delta)))["road"])


def test_same_route_and_revision_do_not_make_two_results_equivalent():
    from engine.task_control import BoundTask
    state, _ = staged()
    def rank(i):
        selected=dict(intent_type="road_week",road=dict(mode="follow",ranks=[i],sections=["hours"]))
        return unified_graph.validate(dict(state,plan=selected))
    first=rank(1)
    first["bound_task"]=BoundTask.bind(rank(2)["decision"],8)
    with pytest.raises(RuntimeError):
        control.TurnFrame.commit(state,first)
    state["last"].update(result_id="r1")
    frame=control.TurnFrame.commit(state,rank(1))
    state["last"].update(result_id="r2")
    with pytest.raises(RuntimeError):
        frame.inputs(state,"road_decision")


def test_card_replay_has_no_implicit_target_operand():
    from engine.turn_plan import Turn
    proposal=dict(op="ui",ui={"mode":"execute","target":"map"})
    assert control.replays_card(Turn(**proposal))
    for key,value in [("positions",[2]),("subject","758765")]:
        assert not control.replays_card(Turn(**proposal,**{key:value}))
    with pytest.raises(ValueError):
        Turn(**proposal,subjects=["719045"])
    assert not control.replays_card(Turn(op="ui",ui={"mode":"execute","position":1}))


@pytest.mark.parametrize("sign,amount,expected",[
    ("increase",None,"2020-04-03"),("decrease","1.23","2020-04-04"),
    ("increase","1.23",None),("decrease",None,None)])
def test_filter_on_real_deltas_not_model_index(sign,amount,expected):
    model=Mock()
    model.chat_json.return_value=dict(target="row",direction=sign,quote="change",magnitude=amount)
    table=[dict(road="W",day=f"2020-04-0{i}",hour=14,change=delta)
           for i,delta in enumerate([3.78,-1.234,-4],3)]
    def resolve():
        return road_request.address_row(model,"change 1.23",dict(mode="follow",scope_intent="audit",
                ranks=[1],hours=[15,16]),dict(names=["E","W"],selected=["W"]),table)
    if expected:
        result=resolve()
        assert result["names"]==["W"] and result["include_dates"]==[expected]
        assert result["hours"]==[14,15] and result["snapshot_only"]
    else:
        with pytest.raises(road_request.Conflict):
            resolve()


def test_split_envelope_has_one_schema_even_for_protocol_fields():
    from engine.task_control import resolve_request
    road=dict(mode="latest",sections=["ranking"])
    combined=dict(task="road_week",road=dict(road,scope_intent="calculate"))
    split=dict(task="road_week",road=road,scope_intent="calculate")
    assert resolve_request(split)==combined
    assert Request.model_validate(split)==Request.model_validate(combined)
    with pytest.raises(ValueError,match="conflicting road"):
        resolve_request(dict(combined,scope_intent="inspect"))


@pytest.mark.parametrize("replacement", ["original", "new"])
def test_invalid_order_can_be_repaired_only_for_the_same_bound_read(replacement):
    active = dict(names=["West", "North", "South"], hours=[7, 9])
    road = dict(mode="follow", scope_intent="inspect", ranks=[3], rank_source="previous",
                sections=["hours", "advice"], focus="selected", view="none")
    layout = dict(form="text", cite=True)
    model = Mock()
    first = dict(task="road_week", road=road, delivery=layout)
    corrected = dict(road, rank_source=replacement, delivery=layout)
    for patch in ({}, dict(ranks=[2]), dict(reference="previous"), dict(view="road_hour_grid"),
                  dict(hours=[8, 9], scope_intent="calculate"), dict(delivery=dict(form="text"))):
        model.chat_json.return_value = dict(request=dict(task="road_week", road=dict(corrected, **patch)))
        result = road_request.plan(model, "read", first, [], active, {})["road"]
        if patch:
            assert result["mode"] == "unsupported"
        else:
            assert result["operation"] == "inspect" and result["ranks"] == [3]
            assert result["delivery"] == layout and result["view"] == "none"
    for change in (dict(mode="latest", scope_intent="calculate"),
                   dict(scope_intent="calculate", hours=[8, 10])):
        model.chat_json.return_value = dict(request=dict(task="road_week", road=dict(corrected, **change)))
        raw = dict(first, road=dict(road, **change))
        assert road_request.plan(model, "rank", raw, [], active, {})["road"]["mode"] == "unsupported"


def test_undeclared_delivery_option_is_not_locked_but_all_declared_constraints_stay_bound():
    active = dict(names=["West", "North"], hours=[0, 24])
    road = dict(mode="follow", scope_intent="inspect", sections=["hours", "advice"],
                ranks=[1], rank_source="original", options=1, hour_limit=1)
    layout = dict(form="text", lines=2, cite=True)
    first = dict(task="road_week", road=road, delivery=dict(layout, rewrite=True))
    model = Mock()
    for patch in ({}, dict(rank_source="new"), dict(options=2), dict(delivery=dict(layout, lines=1)),
                  dict(delivery=dict(layout, form="table")), dict(delivery=dict(layout, view="road_coverage")),
                  dict(delivery=dict(layout, rewrite=True))):
        repaired = dict(dict(road, delivery=layout), **patch)
        model.chat_json.return_value = dict(request=dict(task="road_week", road=repaired))
        result = road_request.plan(model, "read", first, [], active, {})["road"]
        if patch:
            assert result["mode"] == "unsupported"
        else:
            assert result["operation"] == "inspect" and result["delivery"] == layout
            assert result["options"] == result["hour_limit"] == 1


@pytest.mark.parametrize("last,quoted", [
    ({"result_id": "current"}, False), ({}, False), ({"result_id": "current"}, True)
])
def test_knowledge_uses_only_committed_reference(monkeypatch, last, quoted):
    from types import SimpleNamespace
    from engine import agent as app

    agent = object.__new__(app.TrafficAgent)
    agent.ds = SimpleNamespace(source="METR-LA")
    agent.tool_catalog = {}
    agent.llm = None
    agent._last_get = Mock(side_effect=AssertionError("do not reopen the session"))
    lookup = Mock(return_value={"answer": "checked", "result": {}, "trace": {}})
    monkeypatch.setattr(app.knowledge, "answer", lookup)
    plan = {"intent_type": "knowledge"}
    if quoted:
        plan["content_source"] = "quotation"
    decision = intent_decision.decide(plan, {"validated": plan}, 1, [])
    answer = agent._unified_dispatch(dict(question="How was this measured?", lang="en",
                                          decision=decision, last=last))
    assert answer["answer"] == "checked"
    assert lookup.call_count == 1
    assert lookup.call_args.kwargs["last"] == ({} if quoted else last)
    agent._last_get.assert_not_called()


def test_repair_gets_pydantic_diagnostic_without_reusing_partial_plan():
    from types import SimpleNamespace
    from engine.llm_client import _extract_json

    with pytest.raises(ValueError) as err:
        _extract_json('{"request":{"task":"navigate","target":"map"}')
    llm = Mock()
    llm.chat_json.side_effect = [err.value, {"request": {"task": "knowledge"}}]
    agent = SimpleNamespace(llm=llm, tool_catalog={"compare_periods": "", "dashboard_stats": ""})
    state = dict(agent=agent, question="What is speed?", history=[])
    state.update(unified_graph.model_plan(state))
    assert state["error"]["code"] == "invalid_json"
    assert "EOF" in state["error"]["syntax"] and "navigate" not in state["error"]["syntax"]
    next_step = unified_graph.repair_plan(state)
    assert llm.chat_json.call_count == 2
    assert state["error"]["syntax"] in llm.chat_json.call_args.args[0][0]["content"]
    assert next_step["plan"]["intent_type"] == "knowledge"
    assert "target" not in next_step["plan"]


@pytest.mark.parametrize("last,date", [({"date": "2012-03-05"}, "2012-03-05"), ({}, None)])
def test_memory_reads_the_committed_turn_even_after_session_changes(last, date):
    from types import SimpleNamespace
    from engine.agent import TrafficAgent
    actor = object.__new__(TrafficAgent)
    actor.ds = SimpleNamespace(source="METR-LA", version="test")
    actor._session_store = SimpleNamespace(enabled=True)
    actor.tool_catalog = {}
    actor._history = actor._last_get = actor._focus_get = actor.session_snapshot = Mock(
        side_effect=AssertionError("reopened a committed turn"))
    plan = {"intent_type": "memory"}
    decision = intent_decision.decide(plan, {"validated": plan}, 1, [])
    state = dict(question="还保留了哪些查询条件？", decision=decision, last=last, lang="zh",
                 history=[dict(role="user", content="你好"), dict(role="assistant", content="好")],
                 focus=[])
    out = actor._unified_dispatch(state)
    assert out["result"]["turns_in_current_session"] == 1
    assert out["result"]["available"] == bool(date)
    assert out["result"]["context_scope"] == (["日期 " + date] if date else [])
    assert not out.get("actions") and not out["trace"]["query_executed"]
    actor._history.assert_not_called()


@pytest.mark.parametrize("quote", ["that former road", "   ", None, "keep those roads"])
def test_selection_source_is_the_current_request(quote):
    active = dict(names=["A", "B", "C"], hours=[7, 11], selected=["B"],
                  displayed=[dict(name="B", peak_hour=7)])
    road = dict(mode="follow", scope_intent="calculate", focus="selected",
                hours=[0,24], reset_hours=True, sections=["ranking"], ranks=[2])
    if quote is not None:
        road["selection_quote"] = quote
    llm = Mock()
    out = road_request.plan(llm, "For the whole day, keep those roads", dict(task="road_week", road=road), [], active, {})
    if quote in (None, "keep those roads"):
        assert out["road"]["ranks"] == [2]
    else:
        assert out["road"]["mode"] == "unsupported"
    llm.chat_json.assert_not_called()


@pytest.mark.parametrize("hour,scope,op", [
    (16,"ranking","parent"), (16,"ranking","restrict"), (16,"ranking","unknown"),
    (16,"explain",None), (17,"ranking",None)])
def test_weekly_peak_and_single_day_do_not_own_the_same_statistic(hour, scope, op):
    active = dict(names=["North"], hours=[6,20], selected=["North"],
                  displayed=[dict(name="North",peak_hour=16)],
                  subset=dict(roads=["North"],hours=[16,17],include_dates=["2012-06-22"]))
    road = dict(mode="follow", scope_intent="inspect", names=["North"],
                hours=[hour,hour+1], sections=[scope])
    model = Mock()
    question = "Read the existing figures"
    model.chat_json.return_value = dict(op=op, quote=question)
    out = road_request.plan(model, question, dict(task="road_week",road=road), [], active, {})
    if op in ("parent", "restrict"):
        assert out["road"]["operation"] == "audit"
        assert out["road"]["hours"] == [16,17]
        assert out["road"]["include_dates"] == ([] if op == "parent" else ["2012-06-22"])
    elif scope == "explain":
        assert out["road"]["operation"] == "inspect" and "hours" not in out["road"]
    else:
        assert out["road"]["mode"] == "unsupported"
    assert model.chat_json.call_count == int(op is not None)


def test_road_clarification_is_visible_but_not_a_new_result():
    from engine import reply_state
    from engine.session_state import SessionState

    card = dict(names=["first", "second"], selected=["second"], hours=[7, 9])
    session = SessionState(last=dict(tool="weekly_diagnosis", result_id="accepted",
                                     result=dict(kind="road_week", road_context=card)))
    session.append_reply("morning", "two roads", dict(kind="road_week", substantive=True))
    pending = dict(tool="general", answer="which window?", result=dict(
        kind="road_clarify", needs_user=True, reason="invalid"))
    session.remember("change the window", pending, {}, True)
    view = SessionState.restore(session.last, session.focus, session.history).snapshot()
    assert view["last"]["result_id"] == "accepted"
    assert view["previous_reply"]["anchor"]["question"] == "morning"
    assert not view["previous_reply"]["substantive"]
    assert [m["content"] for m in reply_state.history_messages(view["history"])[-2:]] == [
        "change the window", "which window?"]
    context = reply_state.planner_context(view)
    assert context["road_unresolved"]
    assert context["road_week"] == card
    assert context["last_substantive"]["kind"] == "road_week"
