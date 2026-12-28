"""A projection changes what we see, never the underlying population."""
from types import SimpleNamespace
import pytest
from engine import road_state, road_delivery, evidence_scope
from engine.turn_plan import RoadPlan, Delivery

@pytest.mark.parametrize("rank,start", [(1, 10), (2, 8)])
def test_audit_grain_survives_inspection_then_clears(rank, start):
    agent = SimpleNamespace(_local=SimpleNamespace(), ds=SimpleNamespace(version="v"))
    state = dict(agent=agent, last={}, question="weekly")
    parent, _ = road_state.resolve(state, RoadPlan(mode="latest", sections=["ranking"]))
    name = parent["items"][rank - 1]["name"]
    selected = [parent["current_dates"][-1]]
    plan = RoadPlan(mode="follow", operation="audit", names=[name],
                    hours=[start, start+1], include_dates=selected)
    result, _ = evidence_scope.audit(parent, plan, "en")
    parent["road_context"]["audit"] = result["scope"]
    state.update(last=dict(result=parent, tool="weekly_diagnosis", result_id="a"))
    read = RoadPlan(mode="follow", operation="inspect", sections=["explain"])
    view, fresh = road_state.resolve(state, read)
    assert not fresh and [r["name"] for r in view["items"]] == [name]
    obs = result["items"][0]
    assert obs["days_total"] == int(bool(obs["pairs"]))
    _, rows = road_delivery.grid(view, ["road","comparable_days","slower_days"], "en")
    assert rows == [[name, str(obs["days_total"]), str(obs["days_down"])]]
    assert view["ranking"] == parent["ranking"]
    new = RoadPlan(mode="follow", operation="calculate", sections=["ranking"], hours=[13,16])
    assert "audit" not in road_state.resolve(state, new)[0]["road_context"]


@pytest.mark.parametrize("label", ["4月9日", "04 月 09 号", "2011年 4 月 9 日", "2011-04-09"])
def test_local_date_is_one_grounded_token(label):
    from engine.road_answer import _numeric_claims
    book = {"calendar": ["2011-04-09", "2011-04-10"]}
    assert _numeric_claims(label, book) is None
    assert _numeric_claims(label + " 4 mph", book)
    assert _numeric_claims("2010年4月9日", book)
    assert _numeric_claims("4 月 8 日", book)


@pytest.mark.parametrize("interval", ["3–4 PM", "3:00 pm to 4:00 pm", "15:00–16:00"])
def test_hour_spelling_does_not_authorize_an_unrelated_value(interval):
    from engine.road_answer import _numeric_claims
    book = {"window": {"hours": [14, 17]}}
    assert _numeric_claims(interval, book) is None
    assert _numeric_claims(interval+" 3 mph", book)
    assert _numeric_claims("3–4 am", book)


def test_reformat_uses_only_unambiguous_visible_cells():
    r = road_state.Window((14, 20)).calculate()
    r.update(kind="road_week", items=r["ranking"][:1], road_context={"hours":[14,20]})
    fields = ("previous","current")
    _, rows = road_delivery.grid(r, fields, "en")
    reply = dict(role="assistant",content="\n".join(rows[0]))
    series = road_delivery.visible_series(r, r, reply)
    assert series == fields
    assert len(road_delivery.series_table(r, series, "vi").splitlines()) == 4
    assert not road_delivery.visible_series(r, dict(r,road_context={"hours":[13,20]}), reply)
    assert not road_delivery.visible_series(r, r, dict(reply,role="user"))
    assert not road_delivery.visible_series(r, r, dict(reply,content=reply["content"]+"\n999 mph"))


def test_unpaired_does_not_mean_zero_samples_on_both_sides():
    r = road_state.Window((17, 19)).calculate()
    missing = [item for row in r["ranking"] for item in row["unpaired"]["peak"]]
    assert any(item["previous_readings"] == 0 and item["current_readings"] > 0 for item in missing)


def test_layout_repair_cannot_drop_a_subject_or_an_interval(monkeypatch):
    from engine import road_answer
    monkeypatch.setattr(road_answer, "_check", lambda *args: None)
    long = "North 06:00–07:00 " + "review demand " * 40 + "South 08:00–09:00"
    answers = iter(["North 06:00–07:00", "North and South 06:00–07:00"])
    client = SimpleNamespace(chat=lambda *a, **kw: next(answers))
    evidence = dict(selected=[dict(road="North"), dict(road="South")])
    assert road_answer._condense(client,long,Delivery(sentences=1),"en",evidence,[],{}) == long


def test_aggregate_values_do_not_leak_into_inspection_evidence():
    from engine import road_answer
    scope = dict(hours=[11,12], observations={"A":dict(days_down=1, days_total=2,
        previous=47, current=48, pairs=12, expected_pairs=16)})
    book=road_answer._inspection_book(scope, [dict(name="A",previous=57,current=54)], "en")
    assert book["selected"][0]["before"] == 47
    assert road_answer._bind_measures("A 57 mph", book)
    assert road_answer._numeric_claims("A 6/7 days",book)
    assert not road_answer._numeric_claims("A 1/2 days",book)


def test_labeled_series_uses_unique_typed_values():
    r = road_state.Window((14, 20)).calculate()
    r.update(kind="road_week", items=r["ranking"][:1], road_context={"hours":[14,20]})
    metrics = ("current", "previous")
    a,b = road_delivery.grid(r, metrics, "en")[1][0]
    message = dict(role="assistant",content=f"Now: {a}.\nThen: {b}.")
    assert road_delivery.visible_series(r,r,message) == metrics
    assert not road_delivery.visible_series(r,r,dict(message,content=f"{b} to {a}\n{a}"))
