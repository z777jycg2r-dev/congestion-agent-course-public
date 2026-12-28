"""The date selector and the operation on that selector have separate provenance."""
from copy import deepcopy
from unittest.mock import Mock
import pytest
from engine.task_control import bind_date_predicate, compile_road

DATE = "2012-06-23"
Q = "Read the matched day separately"
def request(**kw):
    return {"task":"road_week", "road":{"mode":"follow", "scope_intent":"preview", **kw}}


@pytest.mark.parametrize("sign,src,dest", [
    ("restrict","exclude_dates","include_dates"),
    ("subtract","include_dates","exclude_dates"),
    ("restrict","include_dates","include_dates"),
    ("subtract","exclude_dates","exclude_dates"),
])
def test_operand_cannot_pick_its_own_polarity(sign,src,dest):
    text = "Keep those dates" if sign == "restrict" else "Remove that pair"
    model = Mock()
    model.chat_json.return_value = {"quote":text, "op":sign, "dates":["2012-06-01"], "tool":"open_map"}
    raw = request(**{src:[DATE]},ranks=[2])
    original = deepcopy(raw)
    out = bind_date_predicate(model, text, raw, None)
    assert out == request(**{dest:[DATE]},ranks=[2]) and raw == original
    assert compile_road(out["road"])["operation"] == "preview"
    payload = model.chat_json.call_args.args[0][-1]["content"]
    assert DATE in payload and src not in payload and "ranks" not in payload


@pytest.mark.parametrize("response", [None, {}, {"quote":"invented", "op":"restrict"},
                          {"quote":"day", "op":"unknown"}, {"quote":"day","op":"open_map"}])
def test_unbound_or_foreign_choices_stop(response):
    model = Mock()
    model.chat_json.return_value = response
    with pytest.raises(ValueError):
        bind_date_predicate(model,Q,request(include_dates=[DATE]),{})


def test_a_previous_filter_is_not_a_requested_edit():
    model = Mock()
    model.chat_json.return_value = dict(quote="verify",op="unchanged")
    frame = dict(hours=[7,11],exclude_dates=[DATE])
    raw = request(scope_intent="audit", **frame, snapshot_only=True, ranks=[2],sections=["explain"])
    answer = bind_date_predicate(model,"verify this entry",raw,frame)
    assert compile_road(answer["road"])["operation"] == "inspect"
    assert answer["road"]["ranks"] == [2]
    for altered in ({"hours":[9,11]}, {"exclude_dates":[]}, {"exclude_dates":["2012-06-22"]}):
        with pytest.raises(ValueError):
            bind_date_predicate(model,"verify",raw,{**frame,**altered})


def test_no_operand_and_explicit_reset_skip_inference():
    model = Mock()
    for candidate in (request(),request(include_dates=[]),request(exclude_dates=[])):
        assert bind_date_predicate(model,Q,candidate,None)==candidate
    model.chat_json.assert_not_called()


def test_veto_is_compatible_with_read_only_explanations():
    from engine.turn_plan import Request, Turn
    request = Request(task="interpretation", delivery={"form":"text", "sentences":1})
    turn = request.complete("Condense that explanation")["turn"]
    assert Turn(**turn, ui={"mode":"forbid"}).layout.style == "sentence"
    with pytest.raises(ValueError):
        Turn(**turn, ui={"mode":"execute", "target":"map"})
    with pytest.raises(ValueError):
        Request(task="interpretation", delivery={"form":"text", "tool":"dashboard_stats"})


def test_displayed_explanation_takes_precedence_over_hidden_snapshot():
    from engine.turn_plan import Turn
    from engine.turn_state import revision_plan
    from engine.query_scope import Scope
    state = dict(scope=Scope(), previous_reply=dict(kind="information",topic="interpretation",
                  substantive=True,answer="A single sample cannot support this conclusion."))
    turn = Turn(op="reformat", source="displayed", ui={"mode":"forbid"})
    assert revision_plan(state,turn)["turn"]["info"] == "interpretation"
    assert not revision_plan(state,Turn(op="reformat",source="active"))
    assert not revision_plan(state,Turn(op="reformat",source="first"))


def test_lifted_mask_has_same_provenance_as_nested_mask():
    from engine.task_control import resolve_request
    with pytest.raises(ValueError):
        resolve_request({**request(include_dates=[DATE]),"include_dates":[]})
    proposed = resolve_request({**request(), "exclude_dates":[DATE]})
    assert proposed == request(exclude_dates=[DATE])


@pytest.mark.parametrize("quote,amount", [("two roads",2),("三条道路",3),("第3条",None)])
def test_cardinality_and_identity_are_distinct(quote,amount):
    from engine.turn_plan import RoadPlan
    plan = RoadPlan(mode="follow",selection_quote=quote)
    assert plan.quoted_quantity() == amount
