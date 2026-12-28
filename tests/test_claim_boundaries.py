"""Evidence boundaries independent of any deployed model or recorded prompt."""
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import road_answer, road_decision, turns
from engine.query_scope import Scope, extract
from engine.session_state import SessionState
from engine.turn_plan import Delivery, Request, Turn


@pytest.fixture
def weekly():
    return dict(
        window=dict(hours=[6, 10]),
        selected=[dict(
            road="Oak Way", before=51, after=49, drop=2, pairs="78/90",
            days_slower=3, comparable_days=7,
            peak=dict(hour=8, before=48, after=44, drop=4, pairs="17/20",
                      slower=2, comparable=5),
            hourly=[[7, -1.5, "faster", "14/20", "70%", True]],
        )],
    )


def check(text, book, **rules):
    return road_answer._check(text, Delivery(**rules), book, ())


@pytest.mark.parametrize("bad", [
    "08:00–09:00 lost 2 mph", "整窗降速 4 mph", "Peak had 3/7 slower days",
    "全天变慢 2/5 天", "07:00–08:00 slower by 1.50 mph",
    "Whole window had 17/20 pairs", "Peak had 78/90 pairs",
    "Peak lost 44 mph", "全时段均速为 2 mph", "Peak gained 4 mph",
    "08:00–09:00 44 → 48 mph", "Peak lost 4 mph, 3/7 slower days",
    "Peak had 7 comparable days", "Whole window: 2 slower days",
    "Peak 2/5 pairs", "Peak 17/20 days",
])
def test_each_measure_requires_its_own_population_and_role(weekly, bad):
    assert check(bad, weekly), bad


@pytest.mark.parametrize("good", [
    "Oak Way lost 2 mph over the whole window. Peak loss was 4 mph.",
    "08:00–09:00 48 → 44 mph, 2/5 slower days. 07:00–08:00 gained 1.5 mph.",
    "全天 3/7 天变慢，峰时 2/5 天变慢。", "整段均速从 51 降至 49 mph，降幅 2 mph。",
    "Oak Way giảm 2 mph cả ngày. Giờ cao điểm giảm 4 mph.",
    "Whole window 78/90 pairs. Peak 17/20 pairs.",
])
def test_explicitly_separated_populations_remain_citable(weekly, good):
    assert check(good, weekly) is None


def test_table_headers_bind_each_cell(weekly):
    header = "|Road|Peak loss|Window loss|\n|---|---|---|\n"
    assert not check(header + "|Oak Way|4 mph|2 mph|", weekly, form="table")
    assert check(header + "|Oak Way|2 mph|4 mph|", weekly, form="table")


def test_point_and_road_roles_are_not_interchangeable(weekly):
    weekly["point_reference"] = dict(sensor="199001", day="2019-03-01", hours=[8, 9], level_mph=63.75)
    level = "199001 read 63.75 mph. "
    assert not check(level + "Oak Way lost 4 mph.", weekly)
    for invalid in ("199001 lost 63.75 mph.", "199001 gained 63.75 mph.",
                    level + "Oak Way gained 4 mph.", level + "Oak Way lost 2 mph.",
                    level + "Oak Way's mean speed was 4 mph.",
                    "199001 的降幅为 63.75 mph。", "199001 giảm 63.75 mph."):
        assert check(invalid, weekly), invalid


def state_for(session, purpose, **params):
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA", version="test"),
                            _local=SimpleNamespace(action_context=None), _fire_exec=Mock(), llm=Mock())
    state = dict(agent=agent, last=session.last, lang="en", question="Explain.",
                 scope=Scope(), signals={}, history=[])
    request = Request(task="road_week", road=dict(mode="follow" if session.last else "latest",
                                                 purpose=purpose, **params))
    state["validated"] = request.complete(state["question"])
    state["output"] = road_decision.decide(state)["output"]
    return state


def save(session, state):
    out = state["output"]
    session.remember("", out, out["trace"].get("effective_params", {}), False)
    return out["result"]


def write(state, *answers):
    llm = state["agent"].llm
    llm.chat.side_effect = [*answers, '{"accept":true}']
    out = road_answer.compose(state, state["output"])
    assert not out["actions"]
    payload = json.JSONDecoder().raw_decode(llm.chat.call_args_list[0].args[0][-1]["content"])[0]
    return out, payload["evidence"]


@pytest.fixture(scope="module")
def audit():
    session = SessionState()
    row = save(session, state_for(session, "rank"))["items"][0]
    peak = row["peak"]
    day = next(d for d in peak["daily"] if d["drop"] < 0)
    save(session, state_for(session, "subset", ranks=[1], hours=[peak["hour"], peak["hour"] + 1],
                            include_dates=[day["current_date"]]))
    return session, row, day


def test_frequency_is_not_a_union_even_next_to_a_valid_child_speed(audit):
    session, row, day = audit
    peak = row["peak"]
    down, count = peak["days_down"], peak["days_total"]
    bad = f"This subset alone had {down}/{count} slower days."
    child = f"{day['previous']:.2f} → {day['current']:.2f} mph."
    good = f"{child} Inspection had 0/1 slower days."
    out, book = write(state_for(deepcopy(session), "explain"), bad, good)
    assert out["answer"] == good and out["trace"]["writer_attempts"] == 2
    assert "peak" not in book["selected"][0] and not book["actions"]
    for invalid in (child + " " + bad, f"{count} comparable days, {down} slower days.",
                    f"{count} comparable days and {down} slower days.", f"{down}/{count}",
                    f"子集有{count}个可比天，其中{down}天降速。"):
        assert check(invalid, dict(book, locale=None)), invalid


def test_explicit_relation_contains_only_the_matching_parent_hour(audit):
    session, row, day = audit
    freq = f"{row['peak']['days_down']}/{row['peak']['days_total']}"
    good = f"Inspection: 0/1 slower days. Parent: {freq} slower days."
    out, book = write(state_for(deepcopy(session), "relation"), good)
    assert out["answer"] == good
    assert "drop" not in book["selected"][0]
    assert check(f"Inspection: {freq} slower days. Parent: 0/1 slower days.", book)
    assert check(f"Parent lost {row['drop']:.2f} mph.", book)
    assert not check(f"Inspection gained {abs(day['drop']):.2f} mph.", book)


def test_scalar_cannot_bypass_active_inspection(audit):
    state = state_for(deepcopy(audit[0]), "explain", delivery=dict(form="value"), measure="recurrence")
    out = road_answer.compose(state, state["output"])
    assert out["answer"] == "0/1"
    state["agent"].llm.chat.assert_not_called()


def test_source_renderer_owns_availability_even_after_edit():
    state = state_for(SessionState(), "advice", ranks=[1], delivery=dict(cite=True))
    state["agent"].llm.chat_json.return_value = dict(ids=[], count=1)
    road = state["output"]["result"]["items"][0]["name"]
    body = f"{road} requires a check of demand and the availability of alternative travel times before a trial."
    denied = f"{road}: I cannot provide a knowledge base link."
    edit = json.dumps(dict(accept=False, answer=denied))
    out, _ = write(state, denied, body, edit)
    assert out["trace"]["writer_attempts"] == 2 and out["trace"]["editor"] == "kept"
    assert out["answer"].startswith(body) and "](/knowledge" in out["answer"]


def test_bound_inspection_excludes_parent_and_recovers_counts_on_rejection(audit):
    from engine.turn_plan import RoadPlan

    session, row, _ = audit
    state = state_for(deepcopy(session), "explain")
    state["bound_task"] = SimpleNamespace(road=RoadPlan.model_validate(state["validated"]["road"]))
    peak = row["peak"]
    wrong = f"{peak['days_total']} comparable days, {peak['days_down']} slower days."
    out, book = write(state, wrong, wrong)
    assert "parent_recurrence" not in book and "inspection" not in book
    assert out["trace"]["composition"] == "verified_inspection"
    assert row["name"] in out["answer"] and "0" in out["answer"] and "1" in out["answer"]


def test_point_and_week_mocked_prose_repair():
    session = SessionState()
    row = save(session, state_for(session, "rank"))["items"][0]
    peak = row["peak"]
    h = peak["hour"]
    request = state_for(session, "explain")
    request["question"] = f"Mean speed at sensor {row['site_ids'][0]} on 2012-04-10?"
    request["scope"] = extract(request["question"])
    point = turns.process(request, Turn(op="query", change=dict(
        metric="speed", day="2012-04-10", sensor=row["site_ids"][0], hours=[h, h + 1])))
    session.remember("", point, {}, False)
    level = session.last["snapshots"][-1]["rows"][0]["speed"]
    bad = f"{row['site_ids'][0]} lost {level:.2f} mph. {row['name']} gained {peak['drop']:.2f} mph."
    good = bad.replace("lost", "read").replace("gained", "lost")
    out, _ = write(state_for(session, "explain", ranks=[1]), bad, good)
    assert out["answer"] == good and out["trace"]["writer_attempts"] == 2


def test_rewrite_direction_is_checked_independently_of_digit_signature(audit):
    session, row, day = audit
    state = state_for(deepcopy(session), "rewrite")
    source = f"{row['name']} 变快 {abs(day['drop']):.2f} mph。"
    state["history"] = [dict(role="assistant", content=source)]
    text = f"{row['name']} gained {abs(day['drop']):.2f} mph."
    llm = state["agent"].llm
    llm.chat.side_effect = [text.replace("gained", "lost"), text]
    out = road_answer.compose(state, state["output"])
    assert out["answer"] == text and llm.chat.call_count == 2


@pytest.mark.parametrize("clock", ["8–9 AM", "08–09点", "08:00–09:00"])
def test_local_clocks_are_bound_before_measures(weekly, clock):
    assert check(f"{clock} lost 2 mph", weekly)
    assert not check(f"{clock} lost 4 mph", weekly)


@pytest.mark.parametrize("template", [
    "Peak on 2023-01-09, lost {} mph.",
    "| Date | Peak loss |\n|---|---|\n|2023-01-09|{} mph|",
    "| Peak loss | Date |\n|---|---|\n|{} mph|2023-01-09|",
])
def test_day_binds_the_whole_record(weekly, template):
    weekly["selected"][0]["peak"]["daily"] = [
        dict(dates=["2023-01-02", "2023-01-09"], before=53, after=44, drop=9)]
    assert check(template.format(9), weekly) is None
    assert check(template.format(4), weekly)


@pytest.mark.parametrize("sep", [". It occurred on ", "; ", ", "])
def test_denominator_survives_continuation(weekly, sep):
    prefix = "Peak loss was 4 mph" + sep
    assert check(prefix + "2/5 slower days.", weekly) is None
    assert check(prefix + "3/7 slower days.", weekly)


def test_count_modifiers_and_level_extrema(weekly):
    assert check("峰时在 5 个可比日中有 2 天变慢。", weekly) is None
    assert check("Oak Way 后周最慢为 49 mph。", weekly) is None
    assert check("Oak Way 后周最慢为 2 mph。", weekly)


def test_single_pair_compact_and_requested_sites():
    from engine.evidence_scope import _render
    args = (Delivery(sentences=1), SimpleNamespace(hours=(8, 9)),
            dict(previous_dates=["2023-01-02"], current_dates=["2023-01-09"]),
            [dict(name="Oak", previous=53, current=44, drop=9, pairs=1, sensors=["758641"])], "zh")
    text = _render(*args)
    assert "53.00 → 44.00 mph" in text and "08:00–09:00" in text
    assert "758641" not in text and "\n" not in text
    assert "758641" in _render(*args, SimpleNamespace(audit_detail="sites"))
    change = _render(Delivery(), *args[1:], SimpleNamespace(audit_detail="change"))
    assert "变慢 9.00 mph" in change and "758641" not in change
    assert text == _render(Delivery(), *args[1:], SimpleNamespace(audit_detail="speeds"))


def test_local_dates_are_row_keys_and_lists_are_calendar_facts(weekly):
    weekly["selected"][0]["peak"]["daily"] = [
        dict(dates=["2023-01-02", "2023-01-09"], before=53, after=44, drop=9),
        dict(dates=["2023-01-03", "2023-01-10"], before=54, after=44, drop=10)]
    assert check("1月9日，峰时降幅 9 mph。", weekly) is None
    assert check("1月9日，峰时降幅 4 mph。", weekly)
    assert check("峰时变慢日期为1月9、10日。", weekly) is None
    assert check("峰时变慢日期为1月9、11日。", weekly)


def test_parent_counts_need_a_population_switch(weekly):
    weekly["inspection"] = dict(window=dict(hours=[8, 9]), selected=[
        dict(road="Oak Way", before=56, after=50, drop=6, days_down=1, days_total=1)])
    assert check("Subset lost 6 mph. It had 3/7 slower days.", weekly)
    assert check("Subset lost 6 mph. Full week had 3/7 slower days.", weekly) is None
    assert check("Subset lost 2 mph.", weekly)
