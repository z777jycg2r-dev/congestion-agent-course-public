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
