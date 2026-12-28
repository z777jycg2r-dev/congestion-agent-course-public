"""The model's evidence projection and the verifier must speak the same units."""
import json
import pytest
from engine import road_answer
from engine.turn_plan import Delivery


@pytest.fixture
def facts():
    days = [dict(dates=[f"2019-08-0{d}", f"2019-08-{d+7:02d}"], drop=v)
            for d,v in [(1, 2), (2, -1), (3, 1)]]
    return dict(
        previous=["2019-08-01", "2019-08-07"], current=["2019-08-08", "2019-08-14"],
        window=dict(hours=[5, 10]),
        selected=[dict(road="Ruby Street", before=30, after=32, drop=-2, pairs="50/70",
                       comparable_days=3, days_slower=2, daily=days, eligible_hours=5,
                       eligible_declining_hours=1, peak=dict(hour=7, before=29, after=26,
                                                              drop=3, comparable=2, slower=1))],
        coverage_exclusions=[dict(road="Bay Avenue", pairs="2/70")],
    )


@pytest.mark.parametrize("text", [
    "Ruby Street 提速最多：本周均速 32 mph。",
    "2019-08-08 至 2019-08-14 对比 2019-08-01 至 2019-08-07，Ruby Street 快了 2 mph。",
    "Ruby Street 整段变快，幅度为 2 mph。",
    "Bay Avenue 配对只有 2/70。",
    "Ruby Street 全天变慢的 2 天是 2019-08-08、2019-08-10。",
    "Ruby Street 全窗口 3 个可比日里 2 天慢。",
    "|Metric|Value|\n|---|---|\n|Declining hours|1/5|",
])
def test_distinct_projected_facts(facts, text):
    assert not road_answer._check(text, Delivery(), facts, ())


@pytest.mark.parametrize("text", [
    "Ruby Street 提速最多：本周均速 30 mph。",
    "Ruby Street 整段变慢，幅度为 2 mph。",
    "Ruby Street 2019-08-09 全天快了 2 mph。",
    "Ruby Street 全天变慢的 2 天是 2019-08-08、2019-08-09。",
    "Ruby Street 全天变慢的 2 天是 2019-08-08、2019-08-08。",
    "Bay Avenue 配对只有 50/70。", "Ruby Street 只有 2/70 对。", "只有 2/70 对。",
    "Bay Avenue 提速 2 mph。", "Ruby Street 1/5 天变慢。",
    "|Metric|Value|\n|---|---|\n|Declining hours|2/3|",
])
def test_reject_swaps_and_cross_population_claims(facts, text):
    assert road_answer._check(text, Delivery(), facts, ())


def test_repair_cannot_retrieve_other_subjects_or_disallowed_grains(facts):
    facts["focus_basis"] = "peak"
    facts["slowest"] = dict(road="Elsewhere", after=13)
    [peak] = json.loads(road_answer._repair_contract(facts))
    assert (peak["road"], peak["basis"], peak["speed_change"]) == ("Ruby Street", "peak", "-3.00 mph")


def test_only_qualitative_advice_can_inherit_a_single_header(facts):
    render = road_answer._subject_frame
    facts.update(required_subjects=["Ruby Street"], outside_subjects=["Old Road"])
    assert render("Check available capacity.", facts, {"advice"}, Delivery()).startswith("Ruby Street")
    wrong = render("Old Road is fine.", facts, {"advice"}, Delivery())
    assert road_answer._check(wrong, Delivery(), facts, ())
    for body in ["Measured 32 mph.", "2/3 days", "Check at 05:00."]:
        assert render(body, facts, {"advice"}, Delivery()) == body
    facts["required_subjects"].append("Other")
    assert render("Do not proceed.", facts, {"advice"}, Delivery()) == "Do not proceed."


def test_rebinding_requires_an_active_echo_and_explicit_evidence():
    from unittest.mock import Mock
    from engine.task_control import bind_date_predicate
    pair = ["2012-06-15", "2012-06-22"]
    active = dict(names=["R"], weekdays=[4], subset=dict(roads=["R"], include_dates=pair))
    road = dict(mode="follow", scope_intent="audit", include_dates=pair, hours=[9, 10], ranks=[1])
    model = Mock()
    model.chat_json.return_value = dict(quote="whole period", op="parent")
    def resolve(**kw):
        return bind_date_predicate(model, "whole period please", dict(road=dict(road, **kw)), active)["road"]
    assert resolve() == dict(road, include_dates=[])
    assert road["include_dates"] == pair
    for change in (dict(snapshot_only=True), dict(scope_intent="relation"),
                   dict(include_dates=["2012-06-18"]), dict(weekdays=[3])):
        with pytest.raises(ValueError):
            resolve(**change)
    model.chat_json.return_value = dict(quote="unspoken", op="parent")
    with pytest.raises(ValueError):
        resolve()


def test_materialized_records_bind_population_and_reject_foreign_tokens(facts):
    from engine import road_draft
    subject = facts["selected"][0]
    subject["hourly"] = [[6, 3.45, "slower", "4/10", "40%", False]]
    subject["reversals"] = [dict(removed_date_pair=["2019-08-01", "2019-08-08"],
                                 same_hour=None, window_mean=dict(pairs=12, direction="faster",
                                                                 change_mph=0.56))]
    options = road_draft.evidence_lines(facts, "en")
    assert len(options) == 4
    assert all("Ruby Street" in r.text for r in options.values())
    assert "Insufficient coverage" in options["r4"].text and "4/10" in options["r4"].text
    assert "2019-08-08" in options["r3"].text and "faster by 0.56" in options["r3"].text
    assert not road_draft.evidence_lines(dict(facts, inspection={"hours":[6,7]}), "en")
    assert len(road_draft.evidence_lines(dict(facts, focus_basis="peak"), "zh")) == 1
    for keys in (["r1","r1"], ["r12"], [True], ["r1",{}], "r1"):
        with pytest.raises(ValueError):
            road_draft.read_records(json.dumps({"records":keys}), options)
    records = road_draft.read_records('{"records":["r2","r4"]}', options)
    facts["required_subjects"] = ["Ruby Street"]
    body = "This observation fails the coverage requirement."
    text, error = road_answer._join_records(body, records, Delivery(), facts)
    assert not error and body in text and "4/10" in text and "07:00" in text
    for field in ("999 mph", "https://example.org", "11/22 days"):
        assert road_answer._join_records(field, records, Delivery(), facts)[1]
    assert road_answer._join_records(body, records, Delivery(form="line"), facts)[1]


def test_default_single_weekly_card_uses_paired_operands_not_raw_levels():
    from engine.turn_plan import Layout
    from engine.turn_view import project
    row = dict(sensor="991122", w1=7, w0=8, paired_w0=2.5, paired_w1=2.7, delta=.2, pairs=123)
    default = project([row], "delta", Layout(), "zh")
    assert all(x in default for x in ("2.500", "2.700", "+0.2000", "123"))
    assert "7.000" not in default
    assert project([row], "delta", Layout(style="value"), "zh") == "+0.2000"
    assert "2.500" not in project([row], "delta", Layout(columns=["delta"]), "zh")


def test_corrected_quotation_requires_second_validation():
    from unittest.mock import Mock
    from engine import grounded
    model = Mock()
    args = ('Rewrite "Do this".', {"a": ["Title", "Body"]}, "en", model, None, [], {})
    bad = dict(answer='Here is your correction: "Display it".', compact=True, sources=["a"])
    for attempt in [dict(answer="Corrected."), dict(answer="99 mph."), dict(answer="Corrected.", tool="map")]:
        model.chat_json.side_effect=[bad, attempt, dict(supported=True)]
        result = grounded.contextual_answer(*args, quotation=True)
        if attempt == {"answer":"Corrected."}:
            assert result == (["a"],"Corrected.",True,None)
        else:
            assert result is None
    model.chat_json.side_effect=[bad,dict(answer="Unsupported."),dict(supported=False)]
    assert not grounded.contextual_answer(*args, quotation=True)
