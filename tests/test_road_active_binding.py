"""Offline checks from the public road request through the saved checkpoint."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from engine import evidence_scope, road_request, task_control
from engine.intent_decision import IntentDecision
from engine.query_scope import Scope
from engine.session_state import SessionState


def run(session, scope, op=None, *, member=None, **fields):
    prior = session.last.get("result", {})
    active = task_control.context_for_planner(prior.get("road_context"))
    raw = dict(task="road_week", road=dict(mode="follow" if prior else "latest",
                                           scope_intent=scope, **fields))
    question = "Check the observation"
    model = Mock()
    replies = [dict(op=op, quote=question)] if op else []
    context = {}
    if member:
        replies.append(dict(target="row", direction=member, quote=question))
        context["paired_observations"] = road_request.address_book(prior)
    model.chat_json.side_effect = replies
    validated = road_request.plan(model, question, raw, [], active, context)
    decision = IntentDecision("road_decision", (), {}, validated, None)
    task = task_control.BoundTask.bind(decision, 1)
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA", version="test"),
                            _local=SimpleNamespace(), _fire_exec=Mock(), llm=Mock())
    state = dict(agent=agent, last=session.last, question=question, lang="en", scope=Scope(),
                 signals={}, revision=1, bound_task=task)
    out = task_control.execute_road(state)["output"]
    assert not out["actions"] and not agent.llm.mock_calls
    session.remember(question, out, out["trace"].get("effective_params", {}), False)
    return out


@pytest.fixture
def inspected():
    session = SessionState()
    parent = run(session, "calculate", hours=[19, 21], sections=["ranking"])["result"]
    row = parent["ranking"][0]
    peak = row["peak"]
    day = next(d for d in peak["daily"] if d["drop"] < 0)
    hours = [peak["hour"], peak["hour"] + 1]
    run(session, "audit", ranks=[1], hours=hours)
    return session, row, day, hours


@pytest.mark.parametrize("scope", ["audit", "inspect", "relation"])
def test_echo_reads_same_inspection_even_by_rank(inspected, scope):
    session, row, day, hours = inspected
    pair = [day["previous_date"], day["current_date"]]
    ranking = deepcopy(session.last["result"]["ranking"])
    with patch.object(evidence_scope, "_paired_hours", side_effect=AssertionError):
        fields = ["date_pair", "interval", "previous", "current"]
        detail = run(session, "audit", "restrict", include_dates=pair, snapshot_only=True,
                     delivery=dict(form="text", fields=fields))
        assert detail["result"]["scope"]["hours"] == hours
        assert detail["result"]["items"][0]["drop"] == day["drop"]
        assert detail["answer"].startswith(" → ".join(pair))
        out = run(session, scope, "unchanged", include_dates=pair, hours=hours,
                  ranks=[1], sections=["explain"])
    assert not out["trace"]["query_executed"]
    ctx = out["result"]["road_context"]
    assert ctx["audit"] == detail["result"]["scope"]
    assert ctx["hours"] == [19, 21] and ctx["include_dates"] == []
    assert out["result"]["ranking"] == ranking
    if scope == "relation":
        assert ctx["purpose"] == "relation" and ctx["relation"]["child_pairs"] == [pair]
        assert evidence_scope.inspection_parent(out["result"], ctx["audit"]) == ctx["relation"]
        assert ctx["relation"]["parents"][row["name"]]["days_down"] == row["peak"]["days_down"]
    else:
        assert "relation" not in ctx and ctx["purpose"] == "explain"


@pytest.mark.parametrize("scope", ["audit", "inspect"])
def test_matching_rank_read_and_hour_only_relation(inspected, scope):
    session, row, day, hours = inspected
    fields = ["date_pair", "interval", "previous", "current"]
    read_one = dict(ranks=[1], hours=hours, delivery=dict(form="table", fields=fields))
    pair = run(deepcopy(session), scope, member="increase", **read_one)
    assert not pair["trace"]["query_executed"]
    assert pair["result"]["origin"] == "snapshot"
    assert pair["result"]["scope"]["hours"] == hours
    assert pair["result"]["scope"]["include_dates"] == [day["current_date"]]
    assert pair["result"]["items"][0]["drop"] == day["drop"] < 0
    assert all(f'{day[k]:.2f}' in pair["answer"] for k in ("previous", "current"))
    ambiguous = run(deepcopy(session), scope, member="decrease", **read_one)
    assert ambiguous["result"]["needs_user"] and not ambiguous["trace"]["query_executed"]
    whole = run(deepcopy(session), "audit", ranks=[1], hours=hours, member="increase")
    assert whole["result"]["items"][0]["drop"] == pytest.approx(row["peak"]["drop"])
    assert whole["result"]["items"][0]["drop"] > 0
    assert whole["result"]["items"][0]["days_total"] == row["peak"]["days_total"]
    audit = run(session, "audit", "restrict", include_dates=[day["current_date"]])["result"]["scope"]
    read = run(session, "inspect", ranks=[1], sections=["explain"])
    assert read["result"]["road_context"]["audit"] == audit
    relation = run(session, "relation", hours=hours)
    assert relation["result"]["road_context"]["relation"]["child_pairs"] == [
        [day["previous_date"], day["current_date"]]]


@pytest.mark.parametrize("in_scope", [True, False])
def test_implicit_exception_must_belong_to_inspected_days(inspected, in_scope):
    session, row, day, hours = inspected
    selected = day if in_scope else next(d for d in row["peak"]["daily"] if d["drop"] > 0)
    run(session, "audit", "restrict", include_dates=[selected["current_date"]])
    prior = deepcopy(session.last["result"]["road_context"])
    out = run(session, "audit", member="increase")
    assert not out["trace"]["query_executed"]
    if in_scope:
        assert out["result"]["scope"]["hours"] == hours
        assert out["result"]["items"][0]["drop"] == day["drop"]
    else:
        assert out["result"]["needs_user"]
        assert session.last["result"]["road_context"] == prior


def test_child_focus_does_not_renumber_or_overwrite_parent():
    ctx = dict(names=["A", "B"], selected=["A"], audit=dict(roads=["B"], hours=[8, 9]))
    active = task_control.context_for_planner(ctx)
    assert active["selected"] == ["B"] and active["names"] == ["A", "B"]
    assert ctx["selected"] == ["A"]


def test_relation_cannot_switch_to_sensor_samples():
    with pytest.raises(ValueError):
        task_control.compile_road(dict(mode="follow", scope_intent="relation",
                                      samples=[dict(sensor="123456", day="2012-06-22", hour=8)]))


def test_pair_read_and_relation_keep_filtered_parent():
    session = SessionState()
    weekdays = list(range(5))
    omitted = ["2012-06-25"]
    # Apply the two constraints independently, without a combined date/weekday proposal.
    run(session, "calculate", hours=[7, 12], weekdays=weekdays, sections=["ranking"])
    parent = run(session, "calculate", "subtract", exclude_dates=omitted,
                 sections=["ranking"], preview=False)["result"]
    row = parent["ranking"][0]
    hour = next(h for h in row["hourly"] if h["hour"] != row["peak"]["hour"])
    bounds = [hour["hour"], hour["hour"] + 1]
    detail = run(deepcopy(session), "audit", member="decrease", ranks=[1], hours=bounds)
    assert detail["result"]["scope"]["roads"] == [row["name"]]
    assert detail["result"]["scope"]["hours"] == bounds
    assert detail["result"]["calendar"]["current_dates"] == parent["current_dates"]
    assert detail["result"]["items"][0]["pairs"] == hour["pairs"]
    day = parent["ranking"][0]["daily"][0]
    label = [day["previous_date"]]
    scope = run(session, "audit", "restrict", ranks=[1], include_dates=label,
                snapshot_only=True)["result"]["scope"]
    assert scope["weekdays"] == weekdays and scope["exclude_dates"] == omitted
    result = run(session, "relation", "unchanged", include_dates=label,
                 sections=["ranking", "explain"])["result"]
    assert result["road_context"]["audit"] == scope
    assert result["road_context"]["purpose"] == "relation"
    assert result["road_context"]["exclude_dates"] == omitted
    assert result["road_context"]["weekdays"] == weekdays
    assert result["current_dates"] == parent["current_dates"]
    assert result["road_history"] == parent["road_history"]


def test_narrowing_to_one_pair_cannot_clear_a_parent_exclusion():
    session = SessionState()
    parent = run(session, "calculate", "subtract", hours=[7, 12], sections=["ranking"],
                 exclude_dates=["2012-06-25"])["result"]
    out = run(session, "audit", "restrict", ranks=[1], include_dates=parent["current_dates"][:1],
              exclude_dates=[])
    assert out["result"]["reason"] == "calendar" and not out["trace"]["query_executed"]
    assert session.last["result"] == parent


@pytest.mark.parametrize("damage", ["revision", "hours", "calendar", "reference"])
def test_retained_inspection_requires_same_parent(inspected, damage):
    session, _, day, _ = inspected
    run(session, "audit", "restrict", include_dates=[day["current_date"]])
    parent = session.last["result"]
    audit = parent["road_context"]["audit"]
    if damage == "reference":
        out = run(session, "relation", reference="original")
    else:
        if damage == "calendar":
            parent["current_dates"].remove(day["current_date"])
            parent["previous_dates"].remove(day["previous_date"])
        else:
            audit[damage] = "stale" if damage == "revision" else [5, 6]
        out = run(session, "inspect", sections=["explain"])
    assert out["result"]["needs_user"] and not out["trace"]["query_executed"]


@pytest.mark.parametrize("scope,owner", [
    ("inspect", "subset"), ("audit", "subset"), ("relation", "subset"),
    ("calculate", "parent"), ("preview", "parent"),
])
def test_date_projection_uses_only_relevant_filters(scope, owner):
    frame = dict(hours=[7, 12], weekdays=list(range(5)), exclude_dates=["2012-06-25"])
    subset = dict(frame, hours=[8, 9], include_dates=["2012-06-26"])
    ctx = dict(frame, names=["A", "B"], audit=dict(subset, roads=["B"], observations={"B": {}}))
    active = task_control.context_for_planner(ctx)
    raw = dict(road=dict(mode="follow", scope_intent=scope, ranks=[2], include_dates=["2012-06-26"]))
    original = deepcopy((raw, active))
    llm = Mock()
    op = "unchanged" if scope in ("inspect", "relation") else "restrict"
    llm.chat_json.return_value = dict(op=op, quote="read")
    task_control.bind_date_predicate(llm, "read", raw, active)
    payload = json.loads(llm.chat_json.call_args.args[0][-1]["content"])
    assert payload["active"] == (subset if owner == "subset" else frame)
    assert (raw, active) == original


@pytest.mark.parametrize("change", [
    dict(hours=[7, 12]), dict(weekdays=[]), dict(include_dates=["2012-06-27"]),
    dict(names=["A"]), dict(ranks=[1]), dict(reference="original"), dict(reset_hours=True),
    dict(focus="all"), dict(limit=2), dict(samples=[{}]),
])
@pytest.mark.parametrize("scope", ["audit", "inspect", "relation"])
def test_unchanged_cannot_erase_a_conflicting_operand(change, scope):
    frame = dict(hours=[7, 12], names=["A", "B"], weekdays=list(range(5)))
    child = dict(hours=[8, 9], roads=["B"], weekdays=[1], include_dates=["2012-06-26"])
    active = dict(frame, subset=child)
    road = dict(mode="follow", scope_intent=scope, include_dates=child["include_dates"])
    llm = Mock()
    llm.chat_json.return_value = dict(op="unchanged", quote="read")
    with pytest.raises(ValueError):
        task_control.bind_date_predicate(llm, "read", dict(road=dict(road, **change)), active)


@pytest.mark.parametrize("edit", [
    dict(hours=[6, 8]), dict(reset_hours=True), dict(include_dates=["2012-06-24"]),
    dict(include_dates=["2012-06-23", "2012-06-24"]), dict(include_dates=[]),
])
def test_audit_cannot_expand_filtered_parent(edit):
    session = SessionState()
    parent = run(session, "calculate", "restrict", hours=[7, 12], sections=["ranking"],
                 include_dates=["2012-06-22", "2012-06-23"])["result"]
    with patch.object(evidence_scope, "_paired_hours", side_effect=AssertionError):
        out = run(session, "audit", "restrict" if edit.get("include_dates") else None,
                  ranks=[1], **edit)
    assert out["result"]["needs_user"] and not out["trace"]["query_executed"]
    assert session.last["result"] == parent


@pytest.fixture
def history_turn():
    """Run planning, graph binding, execution and publication in one session."""
    from uuid import uuid4
    from engine.adapters import from_metr_la
    from engine.agent import TrafficAgent

    model, execute = Mock(), Mock()
    agent = TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=model)
    sid = uuid4().hex

    def ask(question, *, lang="zh", mode="follow", scope_intent="inspect", **fields):
        road = dict(mode=mode, scope_intent=scope_intent, **fields)
        # Invalid proposals get one bounded repair using the same operands.
        model.chat_json.side_effect = [dict(request=dict(task="road_week", road=deepcopy(road)))
                                       for _ in range(2)]
        out = agent.answer(question, lang=lang, lang_mode="manual", session_id=sid,
                           action_executor=execute)
        execute.assert_not_called()
        assert not out["actions"] and not out["trace"]["task_contract"]["explicit_grant"]
        return out

    return ask


@pytest.fixture
def archived_ranking(history_turn):
    old = history_turn("列17到18点的降速榜", mode="latest", scope_intent="calculate",
                       hours=[17, 18], sections=["ranking"])
    live = history_turn("改为17到19点重新排名", scope_intent="calculate",
                        hours=[17, 19], sections=["ranking"])
    assert old["result"]["ranking"][0]["name"] != live["result"]["ranking"][0]["name"]
    return old["result"], live["result"]


@pytest.mark.parametrize("position", [1, 2])
@pytest.mark.parametrize("point", [None, dict(op="query", change=dict(metric="w1", sensor="717462"))])
def test_historical_label_binds_answer_and_preserves_active_ranking(history_turn, archived_ranking, position, point):
    old, live = archived_ranking
    row = old["items"][position - 1]
    name = row["name"]
    if point:
        with patch("engine.intent_planner.build_plan",
                   return_value=dict(intent_type="structured_turn", turn=point)):
            observed = history_turn("先查测点717462的本周平均拥堵指数。")
        assert observed["tool"] == "verified_query"
        assert observed["result"]["items"][0]["sensor"] == point["change"]["sensor"]
    out = history_turn(f"17到18点旧表里「{name}」的时段、两周均速和配对数是多少？不要开地图。",
                       sections=["explain"], delivery=dict(
                           form="text", fields=["road", "interval", "previous", "current", "pairs"]))
    assert out["trace"]["tools"] == ["read_road_ranking"]
    assert out["trace"]["history_index"] == 0 and not out["trace"]["query_executed"]
    assert out["trace"]["intent_plan"]["road"]["names"] == [name]
    assert out["trace"]["task_contract"]["operation"] == "inspect"
    assert out["result"]["preview"] and out["result"]["items"] == [row]
    assert out["result"]["road_context"]["hours"] == [17, 18]
    answer = out["answer"]
    assert answer.startswith(name + " · ") and "17:00–18:00" in answer
    assert f"{row['previous']:.2f} mph" in answer and f"{row['current']:.2f} mph" in answer
    assert f"{row['pairs']}/{row['expected_pairs']}" in answer
    assert all(other["name"] not in answer for other in live["items"] if other["name"] != name)
    current = history_turn("现在榜首是哪条路？", ranks=[1], sections=["ranking"])
    assert current["result"]["items"] == live["ranking"][:1]
    assert current["result"]["road_context"]["hours"] == [17, 19]
    assert not current["trace"]["query_executed"]


@pytest.mark.parametrize("selector", [dict(ranks=[1]), dict(limit=1), dict(names=["Glendale Freeway"])])
def test_historical_label_cannot_override_current_selection(history_turn, archived_ranking, selector):
    old, live = archived_ranking
    label = old["items"][1]["name"]
    top = live["ranking"][0]
    out = history_turn(f"17到18点的「{label}」先放下。只报当前榜首{top['name']}的路名和配对数。",
                       sections=["explain"], delivery=dict(form="text", fields=["road", "pairs"]),
                       **selector)
    assert not out["trace"]["query_executed"] and "history_index" not in out["trace"]
    assert out["result"]["road_context"]["hours"] == [17, 19]
    assert out["result"]["items"] == [top]
    assert top["name"] in out["answer"] and f"{top['pairs']}/{top['expected_pairs']}" in out["answer"]


def test_historical_label_cannot_replace_weekday_edit(history_turn, archived_ranking):
    old, live = archived_ranking
    label = old["items"][1]["name"]
    out = history_turn(f"先放下17到18点的「{label}」，按当前时段只看工作日，重排所有路。",
                       scope_intent="calculate", weekdays=list(range(5)), focus="all", sections=["ranking"])
    ctx = out["result"]["road_context"]
    assert ctx["hours"] == live["road_context"]["hours"] and ctx["weekdays"] == list(range(5))
    assert not ctx["selected"] and out["result"]["items"] == out["result"]["ranking"]
    assert "history_index" not in out["trace"] and "17:00–19:00" in out["answer"]


@pytest.mark.parametrize("matches", [0, 2])
def test_historical_label_needs_one_matching_table(history_turn, matches):
    if matches:
        history_turn("列17到18点的降速榜", mode="latest", scope_intent="calculate",
                     hours=[17, 18], sections=["ranking"])
        history_turn("同一时段改成周一到周六", scope_intent="calculate",
                     weekdays=list(range(6)), sections=["ranking"])
    live = history_turn("看所有日期17到19点降速排名", mode="follow" if matches else "latest",
                        scope_intent="calculate", hours=[17, 19], weekdays=[], sections=["ranking"])["result"]
    history = live["road_history"]
    assert len(history) == matches
    assert all(c["hours"] == [17, 18] and "2" in c["names"] for c in history)
    out = history_turn("17到18点旧表里「2」有哪些测点？不要打开地图。", sections=["explain"])
    assert out["result"]["needs_user"] and not out["result"].get("items")
    assert not out["trace"]["query_executed"] and "history_index" not in out["trace"]
    current = history_turn("只看当前排名第一条。", ranks=[1], sections=["ranking"])
    assert current["result"]["items"] == live["ranking"][:1]


def test_unquoted_count_with_spurious_road_name_cannot_open_history(history_turn, archived_ranking):
    old, live = archived_ranking
    assert "2" in old["road_context"]["names"] and "2" not in live["road_context"]["names"]
    out = history_turn("17到18点的旧榜先不看，只列当前榜的前2条。",
                       sections=["explain"], names=["2"], selection_quote="2",
                       delivery=dict(form="text", fields=["road", "interval", "pairs"]))
    trace = out["trace"]
    # The parser did see the old clock. The numeral is only a count in the question.
    assert trace["observed_scope"]["hours"] == [17, 18]
    assert "history_index" not in trace and not trace["query_executed"]
    assert not out["result"]["preview"] and out["result"]["ranking"] == live["ranking"]
    assert out["result"]["items"] == live["ranking"][:2]
    assert not out["result"]["road_context"]["selected"]
    assert trace["query_scope"]["hours"] == out["result"]["road_context"]["hours"] == [17, 19]
    assert "17:00–19:00" in out["answer"] and "17:00–18:00" not in out["answer"]


def test_historical_label_with_selection_quote_alone_binds_old_row(history_turn, archived_ranking):
    old, live = archived_ranking
    row = next(r for r in old["items"] if r["name"] == "2")
    out = history_turn("17到18点旧表里的「2」，列出路名、时段和配对数，不开地图。",
                       sections=["explain"], selection_quote="2",
                       delivery=dict(form="text", fields=["road", "interval", "pairs"]))
    road = out["trace"]["intent_plan"]["road"]
    assert road["names"] == [road["selection_quote"]] == [row["name"]]
    assert out["result"]["preview"] and out["result"]["items"] == [row]
    assert out["result"]["road_context"]["hours"] == [17, 18]
    assert out["answer"].startswith("2 · 17:00–18:00")
    assert f"{row['pairs']}/{row['expected_pairs']}" in out["answer"]
    current = history_turn("再看当前榜第一名。", ranks=[1], sections=["ranking"])
    assert current["result"]["items"] == live["ranking"][:1]


@pytest.mark.parametrize("echo", [[17, 18], [16, 17], [17.0, 18.0]])
def test_historical_read_checks_provider_clock_before_operand_lock(history_turn, archived_ranking, echo):
    old, live = archived_ranking
    row = next(r for r in old["items"] if r["name"] == "2")
    out = history_turn("17到18点那张表里写的「2」有哪些测点？只查旧表，别改当前榜，也别开地图。",
                       sections=["explain"], hours=echo,
                       requirements=["列出旧表中该道路对应的测点编号"])
    if echo == [17, 18] and type(echo[0]) is int:
        assert out["result"]["preview"] and out["result"]["items"] == [row]
        assert out["trace"]["intent_plan"]["road"]["names"] == [row["name"]]
        assert out["trace"]["task_contract"]["operation"] == "inspect"
        assert out["result"]["road_context"]["hours"] == [17, 18]
        assert out["trace"]["tools"] == ["read_road_ranking"]
        assert not out["trace"]["query_executed"] and not out["result"]["advice"]
        from engine.road_answer import evidence
        book = evidence(dict(last=dict(result=live), output=out, lang="zh"), out["result"])
        assert book["selected"][0]["sensors"] == row["site_ids"]
        assert not ({"prior", "prior_window", "prior_roads_now"} & book.keys())
    else:
        assert "history_index" not in out["trace"] and not out["trace"]["query_executed"]
        assert not out.get("result", {}).get("items")
    current = history_turn("现在的榜首呢？", ranks=[1], sections=["ranking"])
    assert current["result"]["items"] == live["ranking"][:1]


@pytest.mark.parametrize("columns", [
    ["road", "interval", "window_drop"],
    ["road", "peak_time", "peak_drop"],
    ["road", "period", "window_drop"],
])
def test_clock_calendar_and_peak_are_distinct_columns(history_turn, archived_ranking, columns):
    _, live = archived_ranking
    row = live["ranking"][0]
    out = history_turn("只列所选字段。", sections=["ranking"], ranks=[1],
                       delivery=dict(form="line", fields=columns))
    clock = live["road_context"]["hours"]
    peak = row["peak"]
    assert peak["hour"] != clock[0] or clock[1] - clock[0] > 1
    values = dict(road=row["name"], interval=f"{clock[0]:02}:00–{clock[1]:02}:00",
                  period=f"{live['previous_start']}–{live['previous_end']} → {live['current_start']}–{live['current_end']}",
                  peak_time=f"{peak['hour']:02}:00–{peak['hour']+1:02}:00",
                  peak_drop=f"{peak['drop']:.2f} mph", window_drop=f"{row['drop']:.2f} mph")
    assert out["answer"] == " · ".join(values[field] for field in columns)
    assert out["result"]["road_context"]["hours"] == clock and not out["trace"]["query_executed"]

    with patch("engine.road_state.Window.calculate", side_effect=AssertionError) as calculate, \
            patch("engine.road_decision.diagnostic_advice", side_effect=AssertionError) as advice:
        saved = archived_ranking[0]["ranking"][0]
        table = history_turn("上一张榜的第一条，按指定列给表格。", reference="previous",
                             sections=["ranking"], ranks=[1], delivery=dict(form="table", fields=columns))
        assert table["result"]["preview"] and table["result"]["items"] == [saved]
        assert table["trace"]["delivery_fields"] == columns
        assert table["answer"].splitlines()[2].startswith(f"| {saved['name']} |")
        read = history_turn("17到18点旧表里「2」有哪些测点？", sections=["explain"])
        assert read["result"]["items"] == archived_ranking[0]["items"][1:2]
        current = history_turn("现在的榜首呢？", ranks=[1], sections=["ranking"])
        assert current["result"]["items"] == [row]
        calculate.assert_not_called()
        advice.assert_not_called()


@pytest.mark.parametrize("question,rank", [
    ("只看第二名，它原来有几对？用一行告诉我。",2),
    ("第3位的配对数是多少？",3),
    ("不要第二名，只说榜首。",1),
    ("第二天我用来汇报，给我榜首的配对数。",1),
])
def test_card_ordinal_binds_before_road_selection(history_turn,question,rank):
    parent = history_turn("列17到18点的降速榜", mode="latest", scope_intent="calculate",
                          hours=[17,18], sections=["ranking"])["result"]
    read = history_turn(question, sections=["ranking"],ranks=[1],rank_source="original",
                        delivery=dict(form="line",fields=["road","pairs"]))
    target = parent["ranking"][rank - 1]
    assert read["result"]["items"] == [target]
    assert read["trace"]["effective_params"]["selected"] == [target["name"]]
    assert read["trace"]["tools"] == ["read_road_ranking"]


@pytest.fixture
def morning_selection(history_turn):
    """Use real rankings and inert proposals across the two language switches."""
    daily = history_turn("Đường nào giảm tốc trong tuần cuối?", lang="vi", mode="latest",
                         scope_intent="calculate", sections=["ranking"])["result"]
    morning = history_turn("Xếp hạng ba đường giảm tốc nhiều nhất từ 7 giờ đến 9 giờ.",
                           lang="vi", scope_intent="calculate", hours=[7, 9],
                           sections=["ranking"], limit=3, limit_quote="ba đường")["result"]
    quote = "đường đứng thứ ba trong bảng vừa rồi"
    third = history_turn(f"Chỉ lấy {quote}.", lang="vi", ranks=[3],
                         selection_quote=quote, sections=["ranking"])
    row = morning["ranking"][2]
    assert third["result"]["items"] == [row] and row["name"] == "West Temple Street"
    # The recorded English read echoed the earlier Vietnamese quote. The
    # selected row is independently known, but that quote cannot authorize an edit.
    read = history_turn("Keep that specific road. One line in English, please. No map.",
                        lang="en", names=[row["name"]], selection_quote=quote, view="none",
                        sections=["hours"], delivery=dict(form="line", fields=["road", "peak_time", "peak_drop"]))
    assert read["result"]["items"] == [row] and not read["trace"]["query_executed"]
    assert "selection_quote" not in read["trace"]["intent_plan"]["road"]
    assert row["name"] in read["answer"] and "08:00–09:00" in read["answer"]
    return daily, morning


def test_restore_all_day_then_compare_only_new_display(history_turn, morning_selection):
    daily, morning = morning_selection
    restored = history_turn("把榜单恢复到全天，我要两条路的周降幅。不要混用早高峰的数据。",
                            scope_intent="calculate", hours=[0, 24], reset_hours=True,
                            focus="all", limit=2, limit_quote="两条路", sections=["ranking"],
                            delivery=dict(form="table", fields=["road", "window_drop"]))
    ctx = restored["result"]["road_context"]
    assert restored["trace"]["query_executed"] and ctx["hours"] == [0, 24]
    assert ctx["selected"] == [] and restored["result"]["items"] == daily["ranking"][:2]
    assert morning["ranking"][2]["name"] not in restored["answer"]
    for row in daily["ranking"][:2]:
        assert f"| {row['name']} | {row['drop']:.2f} mph |" in restored["answer"]
    comparison = history_turn("只比较这两条路，哪个降速最大小时更值得优先盯防？用复现频率解释。",
                              sections=["hours", "explain"],
                              priority=dict(metric="recurrence", direction="max", scope="displayed"))
    assert not comparison["trace"]["query_executed"]
    priority = comparison["result"]["priority"]
    assert priority["leaders"] == ["Foothill Freeway"]
    assert [(r["name"], r["hour"], r["days_down"], r["days_total"]) for r in priority["rows"]] == [
        ("Foothill Freeway", 1, 4, 5), ("Glendale Freeway", 8, 2, 5)]
    assert "4/5" in comparison["answer"] and "2/5" in comparison["answer"]


def test_stale_selection_cannot_authorize_reset_or_replace_checkpoint(history_turn, morning_selection):
    _, morning = morning_selection
    rejected = history_turn("恢复全天，重排两条路，按周降幅列出。",
                            scope_intent="calculate", hours=[0, 24], reset_hours=True,
                            focus="selected", ranks=[3], rank_source="original",
                            selection_quote="that specific road", sections=["ranking"])
    assert rejected["result"]["kind"] == "road_clarify" and rejected["result"]["needs_user"]
    assert not rejected["trace"]["query_executed"] and not rejected["result"].get("items")
    read = history_turn("先核对刚才早间榜的第三名。", ranks=[3], sections=["ranking"])
    assert not read["trace"]["query_executed"] and read["result"]["items"] == morning["ranking"][2:3]
    assert read["result"]["road_context"]["hours"] == [7, 9]


def test_explicit_current_reference_keeps_original_road_on_reset(history_turn, morning_selection):
    daily, morning = morning_selection
    out = history_turn("改看全天，仍只看早间榜第三名这条路。", scope_intent="calculate",
                       hours=[0, 24], reset_hours=True, focus="selected", ranks=[3],
                       rank_source="original", selection_quote="早间榜第三名", sections=["ranking"],
                       delivery=dict(form="table", fields=["road", "window_drop"]))
    name = morning["ranking"][2]["name"]
    expected = next(r for r in daily["other_roads"] if r["name"] == name)
    assert out["trace"]["query_executed"] and out["result"]["road_context"]["hours"] == [0, 24]
    assert out["result"]["items"] == [expected] and expected["drop"] < 0
    assert name in out["answer"] and all(r["name"] not in out["answer"] for r in daily["ranking"])


def test_weekly_planner_receives_referents_without_private_history_fields():
    from engine import intent_planner, reply_state

    row = dict(name="Harbor Road", peak_hour=6)
    card = dict(hours=[6, 9], names=["Elm Road", row["name"]], selected=[row["name"]],
                displayed=[row], ranks=[2], delivery=dict(form="line"),
                selection_quote="old-quote-marker", offered_options=["old-option-marker"])
    session = SessionState(last=dict(tool="weekly_diagnosis", result=dict(road_context=card)))
    session.append_reply("Chọn đường thứ hai.", "Harbor Road",
                         dict(kind="road_week", substantive=True, internal="old-trace-marker"))
    context = reply_state.planner_context(session.snapshot())
    context["paired_observations"] = [dict(road=row["name"], sensor="private-pair-marker")]
    client = Mock()
    client.chat_json.return_value = dict(request=dict(task="road_week", road=dict(
        mode="follow", scope_intent="calculate", hours=[0, 24], focus="all", sections=["ranking"])))
    plan = intent_planner.build_plan(client, "Re-rank all roads over the full day.",
                                     {"compare_periods": "", "dashboard_stats": ""},
                                     history=reply_state.history_messages(session.history),
                                     reply_context=context)
    assert plan["road"]["operation"] == "calculate"
    messages = client.chat_json.call_args.args[0]
    assert "Elm Road" in messages[0]["content"] and row["name"] in messages[0]["content"]
    assert "Harbor Road" in messages[-1]["content"]
    for private in ("Chọn đường thứ hai.", "old-quote-marker", "old-option-marker", "old-trace-marker", "private-pair-marker"):
        assert all(private not in message["content"] for message in messages)

    session.append_reply("Use English", "Language changed", dict(kind="system_runtime", substantive=True))
    context = reply_state.planner_context(session.snapshot())
    client.chat_json.side_effect = [
        dict(request=dict(task="data")),
        dict(turn=dict(op="query", change=dict(metric="w1", sensor="717462"))),
    ]
    intent_planner.build_plan(client, "查测点 717462 的周均指数", {"compare_periods":"","dashboard_stats":""},
                              history=reply_state.history_messages(session.history), reply_context=context)
    for call in client.chat_json.call_args_list[-2:]:
        text = str(call.args[0])
        assert "Chọn đường thứ hai." not in text and "old-quote-marker" not in text
        assert "查测点 717462" in text and "Harbor Road" in text
