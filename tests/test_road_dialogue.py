"""Test graph transactions, not wording or the live service."""

from unittest.mock import Mock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from engine.adapters import from_metr_la
from engine.agent import TrafficAgent
from engine.road_answer import _check, _row, _compact
from engine.turn_plan import Delivery, Request, RoadPlan
from engine.weekly_diagnosis import weekly_diagnosis


@pytest.fixture(scope="module")
def model():
    return TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=Mock())


@pytest.fixture
def ask(model):
    sid = uuid4().hex

    def send(q, *, reply="", calendar_edit=None, **fields):
        model.llm.chat_json.side_effect = None
        model.llm.chat_json.return_value = {
            "request": {"task": "road_week", "road": fields}
        }
        if calendar_edit:
            # The independent date projection receives the user's words and
            # an unsigned operand. The legacy planner cannot authorize it.
            model.llm.chat_json.side_effect = [model.llm.chat_json.return_value, calendar_edit]
        model.llm.chat.return_value = reply
        out = model.answer(q, lang="zh", lang_mode="manual", session_id=sid)
        assert not out.get("actions")
        return out

    return send


def test_typed_shape():
    p = Request.model_validate(
        dict(
            task="road_week",
            road=dict(mode="follow"),
            delivery=dict(form="text", options=2),
        )
    )
    assert p.road.options == 2
    with pytest.raises(ValidationError):
        Request.model_validate(
            dict(
                task="road_week",
                road=dict(mode="follow", options=1),
                delivery=dict(options=2),
            )
        )
    with pytest.raises(ValidationError):
        RoadPlan(mode="follow", operation="inspect", hours=[7, 9])


def test_ordinal_survives_focus_and_presentation(ask):
    first = ask(
        "早班时段8至9点查道路降速",
        mode="latest",
        sections=["ranking"],
        hours=[8, 9],
        limit=2,
    )
    second = first["result"]["items"][1]
    focus = ask("只保留第二名", mode="follow", ranks=[2], sections=["hours"])
    assert not focus["trace"]["query_executed"]
    assert focus["result"]["items"] == [second]
    name = second["name"]
    short = ask(
        "用一行重复路名",
        mode="follow",
        scope_intent="inspect",
        delivery=dict(form="line"),
        reply=name,
    )
    assert short["answer"] == name and not short["trace"]["query_executed"]
    assert short["trace"]["composition"] == "evidence-writer"
    whole = ask("原榜第一名", mode="follow", ranks=[1], sections=["hours"])
    assert whole["result"]["items"] == [first["result"]["items"][0]]
    hidden = ask("原榜第四名", mode="follow", ranks=[4], sections=["ranking"])
    assert hidden["result"]["items"] == [first["result"]["ranking"][3]]


def test_remove_weekday_and_recover_from_invalid_time(ask):
    ask(
        "工作日上午道路周排名",
        mode="latest",
        weekdays=list(range(5)),
        hours=[7, 9],
        sections=["ranking"],
    )
    invalid = ask("改成 08:30 至 10:30", mode="follow", hours=[8.5, 10.5])
    assert invalid["result"]["reason"] == "time"
    assert not invalid["trace"]["query_executed"]
    answer = ask(
        "取消星期限制，只看8点到9点",
        mode="follow",
        scope_intent="calculate",
        weekdays=[],
        hours=[8, 9],
        limit=2,
    )
    result = answer["result"]
    assert result["road_context"]["weekdays"] == []
    assert len(result["current_dates"]) == 7
    assert result["road_context"]["hours"] == [8, 9]
    assert result["items"] == weekly_diagnosis(start_hour=8, end_hour=9)["roads"][:2]


def test_bad_scope_never_grants_rounded_query(ask):
    answer = ask(
        "18:30到20:30的道路排名", mode="latest", hours=[18, 21], sections=["ranking"]
    )
    assert not answer["trace"]["query_executed"]
    assert answer["result"]["reason"] == "time"
    answer = ask("2012-05-30起的周比较", mode="latest", sections=["ranking"])
    assert answer["result"]["reason"] == "calendar"


def test_advice_depends_on_graph(ask, monkeypatch):
    from engine import road_decision

    original = road_decision.diagnostic_advice

    def missing(*args, **kwargs):
        return dict(original(*args, **kwargs), options=[], paths=[], citations=[])

    monkeypatch.setattr(road_decision, "diagnostic_advice", missing)
    out = ask(
        "查周排名第一条的措施",
        mode="latest",
        sections=["advice"],
        ranks=[1],
        delivery={"form": "text"},
        reply="立即封路",
    )
    assert not out["trace"]["graph_paths"]
    assert "立即封路" not in out["answer"]
    assert out["trace"]["composition"] == "no_graph_evidence"


@pytest.fixture(scope="module")
def ledger():
    data = weekly_diagnosis()
    return {"selected": [_row(r) for r in data["roads"][:2]]}


@pytest.mark.parametrize(
    "bad", ["Δ -0.19 mph", "Δ 0.13 mph", "Δ 27 mph", "Δ 0.19 km/h"]
)
def test_speeds_bind_road_measure_and_unit(ledger, bad):
    assert _check("Foothill Freeway " + bad, Delivery(), ledger, [])


def test_numeric_locale_and_markdown(ledger):
    assert not _check(
        "Foothill Freeway giảm 0,19 mph", Delivery(), dict(ledger, locale="vi"), []
    )
    assert _check(
        "| Road | Drop |\n|---|---|\n| Glendale Freeway |",
        Delivery(form="table"),
        ledger,
        [],
    )
    assert not _check(
        "Check [records](/knowledge?lang=en#incident).",
        Delivery(sentences=1),
        ledger,
        ["/knowledge?lang=en#incident"],
    )
    assert _check("[bad](javascript:alert(1))", Delivery(), ledger, [])
    assert len(_compact(weekly_diagnosis()["roads"][0], 30)) <= 30


def test_reset_does_not_import_road_names(ask):
    ask("7至9点列道路", mode="latest", hours=[7, 9], sections=["ranking"])
    ask("看第三条", mode="follow", ranks=[3], sections=["hours"])
    restored = ask(
        "回到全天重新排前两名",
        mode="follow",
        scope_intent="calculate",
        focus="all",
        hours=[0, 24],
        limit=2,
        names=["West Temple Street", "Hollywood Freeway"],
        sections=["ranking"],
    )
    result = restored["result"]
    assert result["items"] == result["ranking"][:2]
    assert all(r["drop"] > 0 for r in result["items"])


def test_comparison_is_derived_before_rounding(ask):
    ranking = ask("17到19点排名", mode="latest", hours=[17, 19], sections=["ranking"])[
        "result"
    ]["ranking"]
    ask("只给第二条建议", mode="follow", sections=["advice"], ranks=[2])
    answer = ask(
        "这两路降幅相差多少，只说数值和单位",
        mode="follow",
        measure="window_gap",
        sections=["explain"],
        delivery={"form": "value"},
    )
    assert answer["answer"] == f"{ranking[0]['drop'] - ranking[1]['drop']:.2f} mph"
    assert not answer["trace"]["query_executed"]
    assert answer["trace"]["composition"] == "verified_scalar"


def test_formula_stays_in_the_computation_layer(ask):
    answer = ask(
        "最新两周道路排名是怎么算的？请给原始依据",
        mode="latest",
        sections=["method", "explain"],
        delivery={"cite": True},
        reply="错误的权重",
    )
    text = answer["answer"]
    assert "等权" in text and "994/1344" in text
    assert "[道路周对比计算方法](/knowledge/source?id=road_week)" in text
    assert "8 × 7 × 24" in text and "0.19 mph" in text


def test_writer_uses_current_language_and_separate_lines(ledger):
    book = dict(ledger, locale="vi")
    rules = Delivery(lines=2)
    assert _check("One line", rules, book, [])
    assert _check(
        "Mean loss over both hours\nLargest hourly drop in speed", rules, book, []
    )
    assert not _check("Tốc độ giảm trung bình\nMức giảm cao nhất", rules, book, [])


def test_named_binding_and_city_boundary():
    from engine.road_state import bind_road_mentions

    catalog = ["Northern Avenue", "Elm Parkway", "Elm Lane"]
    prior = {"items": [{"name": "Northern Avenue"}]}
    plan = RoadPlan(mode="follow", operation="inspect", selection_quote="Northern")
    ref, remaining = bind_road_mentions(plan, "Northern 与外地比较", catalog, prior)
    assert ref.names == ("Northern Avenue",)
    assert "northern" not in remaining and "外地" in remaining
    _, remaining = bind_road_mentions(RoadPlan(mode="latest"), "Northern", catalog, {})
    assert "northern" in remaining


def test_field_constraints_do_not_count_table_headers_as_data(ledger):
    text = "| 道路 | 变化 |\n|---|---|\n| 路甲 | 0.19 mph |\n| 路乙 | 0.13 mph |"
    assert not _check(text, Delivery(form="table", lines=2), ledger, [])


def test_subset_and_full_list_are_distinct(ask):
    first = ask(
        "早上8点到9点的道路降幅前两条",
        mode="latest",
        hours=[8, 9],
        limit=2,
        sections=["ranking"],
    )
    cohort = first["result"]["ranking"]
    assert len(cohort) > 2
    full = ask(
        "请把榜单展开，所有降速道路的名称和降幅",
        mode="follow",
        scope_intent="inspect",
        focus="all",
        sections=["ranking"],
        delivery={"form": "table", "fields": ["road", "window_drop"]},
    )
    assert full["result"]["items"] == cohort
    assert full["trace"]["composition"] == "verified_fields"
    assert len(full["answer"].splitlines()) == len(cohort) + 2
    assert all(line.count("|") == 3 for line in full["answer"].splitlines())


def test_incomplete_editor_cannot_replace_draft():
    from engine.road_answer import _audit

    client = Mock()
    info = dict(
        language="English", shape={}, facts=[], evidence={"actions": []}, links=[]
    )
    client.chat.return_value = '{"accept":false,"answer":"first part"}'
    client.last_finish_reason = "length"
    with pytest.raises(ValueError):
        _audit(client, info, "ask", "valid")
    client.last_finish_reason = "stop"
    client.chat.return_value = '{"accept":false,"answer":"fragment'
    with pytest.raises(ValueError):
        _audit(client, info, "ask", "valid")
    client.chat.return_value = '{"accept":true}'
    assert _audit(client, info, "ask", "valid") == "valid"


def test_finish_reason_is_per_request_context():
    from contextvars import Context
    from engine.llm_client import SJTUClient

    client = SJTUClient(api_key="offline")
    client.last_finish_reason = "stop"
    other = Context()
    assert other.run(lambda: client.last_finish_reason) is None
    other.run(setattr, client, "last_finish_reason", "length")
    assert client.last_finish_reason == "stop"


def test_sample_audit_reads_each_side_and_preserves_checkpoint(ask):
    parent = ask(
        "最近两周上午七到九点道路降速",
        mode="latest",
        hours=[7, 9],
        sections=["ranking"],
    )
    sensors = parent["result"]["ranking"][0]["site_ids"][:2]
    pairs = [
        dict(sensor=sid, hour=hour, day=f"2012-06-{21 + i}")
        for i, (sid, hour) in enumerate(zip(sensors, (7, 8)))
    ]
    audit = ask(
        "核对测点 " + " 和 ".join(sensors) + " 的配对样本",
        mode="follow",
        scope_intent="inspect",
        samples=pairs,
    )
    assert audit["result"]["kind"] == "sample_audit"
    assert [r["sensor"] for r in audit["result"]["items"]] == sensors
    assert audit["trace"]["source_result_id"] == parent["result_id"]
    for row in audit["result"]["items"]:
        assert row["eligible"] == (
            min(row["previous_count"], row["current_count"]) >= 10
        )
    same = ask("原来的榜首是哪条", mode="follow", ranks=[1], sections=["ranking"])
    assert same["result"]["road_context"]["hours"] == [7, 9]
    assert same["result"]["items"][0]["name"] == parent["result"]["items"][0]["name"]


def test_writer_cannot_recrop_a_verified_window(ledger):
    book = dict(ledger, window=dict(hours=[8, 13]))
    assert _check("09:00–13:00", Delivery(), book, [])
    assert not _check("08:00–13:00", Delivery(), book, [])


def test_reset_quantity_does_not_choose_a_former_group(ask):
    ask("七至九点按路排名", mode="latest", hours=[7, 9], sections=["ranking"])
    ask("接着看次名", mode="follow", ranks=[2], sections=["hours"])
    out = ask(
        "恢复全天榜，给我三条路",
        mode="follow",
        scope_intent="calculate",
        hours=[0, 24],
        reset_hours=True,
        selection_quote="三条路",
        focus="selected",
        sections=["ranking"],
    )["result"]
    assert out["items"] == out["ranking"][:3]
    assert not out["road_context"]["selected"]


def test_literal_road_binds_prior_time_slice(ask):
    earlier = ask(
        "从17点到18点有哪些降速路组",
        mode="latest",
        hours=[17, 18],
        sections=["ranking"],
    )["result"]
    road = next(r for r in earlier["ranking"] if r["name"].isdigit())
    ask("换成晚五到七点", mode="follow", hours=[17, 19], sections=["ranking"])
    now = ask(
        f"17到18点那张表里写的「{road['name']}」有哪些测点？",
        mode="follow",
        scope_intent="inspect",
        sections=["explain"],
    )["result"]
    assert now["road_context"]["hours"] == [17, 18]
    assert [r["site_ids"] for r in now["items"]] == [road["site_ids"]]


def test_omission_hour_and_window_are_distinct_estimands():
    from engine.road_answer import _sensitivity

    base = weekly_diagnosis()
    group = next(r for r in base["roads"] if r["reversals"] and r["peak"]["drop"] > 0)
    rem = group["reversals"][0]
    effect = _sensitivity(group, rem)
    fresh = weekly_diagnosis(exclude_dates=[rem["excluded_date"]])
    same = next(r for r in fresh["roads"] if r["name"] == group["name"])
    peak = next(h for h in same["hourly"] if h["hour"] == group["peak"]["hour"])
    for actual, independent in [
        (effect["window_mean"], same),
        (effect["same_hour"], peak),
    ]:
        assert actual["pairs"] == independent["pairs"]
        assert actual["change_mph"] == pytest.approx(abs(independent["drop"]))
        assert actual["direction"] == (
            "faster" if independent["drop"] < 0 else "slower"
        )
    assert effect["same_hour"]["expected_pairs"] == peak["expected_pairs"]


def test_graph_options_keep_their_own_measures():
    from engine.road_answer import _interventions
    from engine.diagnostic_advice import diagnostic_advice

    road = {"peak": {"days_total": 6, "days_down": 4}}

    def select(keys):
        case = diagnostic_advice(road, lang="en")
        assert [o["id"] for o in case["options"]] == ["shift", "M02"]
        book = {"actions": [case]}
        count = _interventions(
            book, {"ids": keys, "count": 1}, RoadPlan(mode="follow"), {}
        )
        assert count == 1
        return [o["id"] for o in case["options"]], book["intervention_library"]

    options, library = select([])
    assert options == ["shift"] and not library
    options, library = select(["M02"])
    assert options == ["M02"] and [item["id"] for item in library] == options
    options, library = select(["M01"])
    assert not options and [item["id"] for item in library] == ["M01"]


def test_cardinality_is_visible_without_extra_table_rows(ask):
    out = ask(
        "列出前五条道路的名称、降幅和配对数",
        mode="latest",
        sections=["ranking"],
        limit=5,
        limit_quote="前五条",
        delivery=dict(form="table", fields=[]),
        reply="| 路名 | 降幅 | 配对 |\n|---|---|---|\n| Foothill Freeway | 0.19 mph | 994/1344 |\n| Glendale Freeway | 0.13 mph | 2815/3864 |",
    )
    assert out["trace"]["available_count"] == out["result"]["declining"] == 2
    assert len(out["answer"].splitlines()) == 4
    assert "仅 2 组" in out["answer"].splitlines()[0]


def test_inspecting_an_hour_does_not_replace_the_parent_window(ask):
    ask("七到八点的道路变化", mode="latest", hours=[7, 8], sections=["ranking"])
    full = ask("重排七到九点", mode="follow", hours=[7, 9], sections=["ranking"])
    road = full["result"]["items"][0]
    inspected = ask(
        "这条路七到八点的降幅为什么不计入峰时？",
        mode="follow",
        names=[road["name"]],
        scope_intent="inspect",
        sections=["hours", "explain"],
    )
    assert inspected["result"]["road_context"]["hours"] == [7, 9]
    assert inspected["result"]["items"][0]["hourly"] == road["hourly"]


def test_scoped_reference_cannot_create_a_tool_action():
    from engine.knowledge import weekly_binding

    model = Mock()
    for proposal, expected in [
        ({"use": "general"}, []),
        ({"use": "analysis"}, ["explain"]),
        ({"use": "intervention"}, ["advice", "explain"]),
        ({"use": "analysis", "command": "open_map"}, None),
        ({"use": "intervention", "known_evidence": "unverified"}, None),
    ]:
        model.chat_json.return_value = proposal
        assert weekly_binding(model, "follow up", {}) == expected


def test_closed_table_has_one_intervention_from_the_same_graph(ask):
    out = ask(
        "第二条路只给路名和一条建议",
        mode="latest",
        ranks=[2],
        sections=["advice"],
        options=1,
        delivery={"form": "table", "fields": ["road", "advice"]},
    )
    options = out["result"]["advice"][0]["options"]
    assert len(options) >= 2
    assert options[0]["text"] in out["answer"]
    assert options[1]["text"] not in out["answer"]
    assert out["result"]["road_context"]["offered_options"] == [options[0]["id"]]


@pytest.mark.parametrize("mention,expected", [("调信号灯", ["M01"]), ("未提及", [])])
def test_action_choice_is_grounded_in_the_question(mention, expected):
    from types import SimpleNamespace
    from engine.road_answer import _selection

    llm = Mock()
    llm.chat_json.return_value = {
        "ids": ["M01"],
        "mention": mention,
        "reuse": False,
        "prior": False,
        "count": 1,
    }
    state = dict(
        agent=SimpleNamespace(llm=llm), lang="zh", question="调信号灯要核实什么？"
    )
    choice = _selection(state, Delivery(), {"advice"}, True)
    assert choice["ids"] == expected and choice["count"] == 1
    assert "优化信号相位" in llm.chat_json.call_args.args[0][0]["content"]


def test_repetition_does_not_bridge_calendar_gaps_or_equal_days():
    from engine.road_answer import _runs

    days = [
        dict(current_date=f"2024-02-{day}", drop=loss)
        for day, loss in [(29, 1), (27, 2), (28, 0), (25, 1), (24, 3)]
    ]
    assert _runs(days) == [["2024-02-24", "2024-02-25"], ["2024-02-27"], ["2024-02-29"]]
    assert _runs([]) == []


def test_omission_count_is_for_the_window_only():
    from engine.road_answer import _row

    data = weekly_diagnosis(start_hour=8, end_hour=12)
    for group in data["roads"]:
        row = _row(group)
        assert row["window_non_declining_omissions_total"] == len(group["reversals"])
        if row["peak"]:
            runs = row["peak"]["slower_calendar_runs"]
            assert sum(map(len, runs)) == row["peak"]["slower"]


def test_writer_separates_library_criteria_from_graph_monitoring():
    from copy import deepcopy
    from engine.road_answer import _interventions, _source_view
    from engine.diagnostic_advice import diagnostic_advice
    from engine.measures import MEASURES

    road = {"peak": {"days_total": 5, "days_down": 3}}
    original = diagnostic_advice(road, lang="vi")
    saved = deepcopy(original)
    book = {"actions": [dict(original)]}
    _interventions(book, {"count": 2}, RoadPlan(mode="follow"), {})
    _source_view(book)
    assert original == saved
    assert set(book["proposal_sources"]) == {"shift"}
    proposal, reference = book["actions"][0]["options"]
    assert proposal == saved["options"][0]
    assert reference == {"library_ref": "M02", "card": "measures"}
    assert book["intervention_library"] == [m for m in MEASURES if m["id"] == "M02"]


def test_requested_fields_without_layout_are_bound_to_current_result(ask):
    out = ask(
        "晚班十七至二十一时，去掉六月二十七日及其对应日，按降幅列前两组，只给路名和降幅",
        mode="latest",
        hours=[17, 21],
        calendar_edit={"op":"subtract","quote":"去掉六月二十七日及其对应日"},
        exclude_dates=["2012-06-27"],
        sections=["ranking"],
        limit=2,
        limit_quote="前两组",
        delivery={"fields": ["road", "window_drop"]},
        reply="unverified text",
    )
    assert out["trace"]["composition"] == "verified_fields"
    rows = out["result"]["items"]
    assert len(rows) == 2 and rows[0]["reversals"]
    for line, row in zip(out["answer"].splitlines()[2:], rows, strict=True):
        assert line == f"| {row['name']} | {row['drop']:.2f} mph |"


def test_stop_conditions_remain_separate_from_success_criteria():
    from engine.road_answer import _source_view
    from engine.measures import MEASURES
    from engine.diagnostic_advice import PILOT_CONTROLS

    for measure in MEASURES:
        key = measure["id"]
        book = dict(
            intervention_library=[measure], actions=[], focus_interventions=[key]
        )
        _source_view(book)
        assert book.get("pilot_controls", {}).get(key) == PILOT_CONTROLS.get(key)
        assert "stop_if" not in measure


def test_presentation_scope_requires_distinct_verified_subjects():
    from engine.road_decision import _presentation_scope

    previous = dict(names=["North", "South", "East"], selected=["South"], ranks=[2])
    state = dict(
        last={"result": {"road_context": previous}},
        agent=Mock(),
        question="Summarize the first and third corridors, one line each",
    )
    request = RoadPlan(
        mode="follow",
        ranks=[2],
        sections=["advice"],
        delivery=dict(form="text", lines=2),
    )
    model = state["agent"].llm.chat_json
    trace = {}
    for invalid in ([1, 4], [1, 1], [1], ["2", 3], [True, 2]):
        model.return_value = dict(each=True, quote="first and third", ranks=invalid)
        assert _presentation_scope(state, request, trace) is request
    model.return_value = dict(each=True, quote="all three", ranks=[1, 3])
    assert _presentation_scope(state, request, trace) is request
    model.return_value = dict(each=True, quote="first and third", ranks=[1, 3])
    selected = _presentation_scope(state, request, trace)
    assert tuple(selected.ranks) == (1, 3)
    assert selected.delivery == request.delivery
    assert selected.sections == request.sections
    assert trace["presentation_ranks"] == [1, 3]


def test_out_of_scope_subject_cannot_borrow_a_valid_speed():
    book = {
        "selected": [{"road": "East", "drop": 1.2}],
        "outside_subjects": ["Western Avenue"],
    }
    assert (
        _check("Western Avenue 1.20 mph", Delivery(), book, [])
        == "unselected road in the reply, use only the displayed subjects"
    )
    assert _check("East 1.20 mph", Delivery(), book, []) is None


def test_raw_precision_and_fallback_keep_improved_subjects():
    from engine.road_answer import _preview_rows

    book = dict(
        selected=[dict(road="North", rank=1, before=50.0, after=49.91, drop=0.09)],
        prior_roads_now=[
            dict(
                road="South",
                rank=None,
                before=41,
                after=41.123456789,
                drop=-0.123456789,
            )
        ],
    )
    for precision in range(1, 10):
        assert (
            _check(
                f"South {0.123456789:.{precision}f} mph faster", Delivery(), book, []
            )
            is None
        )
    assert _check("South 0.123456788 mph faster", Delivery(), book, [])
    output = _preview_rows(book, "zh")
    assert "1. North" in output and "South" in output and "快 0.12 mph" in output


def test_multi_subject_preview_has_one_population_per_speed(ask):
    ask("比较道路周降幅", mode="latest", sections=["ranking"])
    out = ask(
        "把最后一天和前周同一天去掉，前两条现在各是什么结果？",
        mode="follow",
        scope_intent="preview",
        calendar_edit={"op":"subtract","quote":"把最后一天和前周同一天去掉"},
        exclude_dates=["2012-06-27"],
        ranks=[1, 2],
        sections=["explain"],
        delivery={"form": "text"},
        reply="do not mix before and after selection",
    )
    assert out["trace"]["composition"] == "verified_preview"
    for fact in [
        "2012-06-27",
        "1. Foothill Freeway",
        "Glendale Freeway",
        "64.95 → 65.02",
        "快 0.07",
        "慢 0.21",
    ]:
        assert fact in out["answer"]
    assert "64.78" not in out["answer"]


def test_action_catalog_requires_explicit_semantic_choice():
    from types import SimpleNamespace
    from engine.road_answer import _selection

    llm = Mock()
    state = {"lang": "zh", "agent": SimpleNamespace(llm=llm), "question": "可选措施"}
    for select, accepted in [(True, True), (False, False), ("true", False)]:
        llm.chat_json.return_value = dict(
            ids=[], mention="", count=2, catalog_only=select
        )
        choice = _selection(state, Delivery(), {"advice"}, True, grouped=True)
        assert bool(choice.get("catalog_only")) == accepted


@pytest.mark.parametrize("question,focus,extra", [
    ("改成全天，只看 Hollywood Freeway 的结果", "all", {}),
    ("Recalculate for this same road over the entire day.", "all",
     {"selection_quote": "this same road"}),
    ("把选中项按全天口径重排", "selected", {}),
    ("沿用原来的对象，改为全天比较", "auto", {}),
])
def test_rank_window_reset_preserves_requested_road(ask, question, focus, extra):
    first = ask("早七到九点降速榜", mode="latest", scope_intent="calculate",
                hours=[7, 9], sections=["ranking"])["result"]["items"][0]
    assert first["name"] == "Hollywood Freeway"
    out = ask(question, mode="follow", scope_intent="calculate", focus=focus,
              names=[first["name"]], hours=[0, 24], sections=["ranking"], **extra)
    result = out["result"]
    assert result["road_context"]["hours"] == [0, 24]
    assert result["road_context"]["selected"] == [first["name"]]
    assert [row["name"] for row in result["items"]] == [first["name"]]
    assert result["items"][0]["drop"] < 0


def test_rank_full_cohort_reset_keeps_new_filter_and_limit(ask):
    old = ask("早七到九点的降速榜", mode="latest", scope_intent="calculate",
              hours=[7, 9], sections=["ranking"])["result"]
    out = ask("Re-rank all roads from 08:00 to 09:00, top 2.", mode="follow",
              scope_intent="calculate", focus="all", names=[old["items"][0]["name"]],
              limit=2, limit_quote="top 2", hours=[8, 9], sections=["ranking"])
    result = out["result"]
    assert result["road_context"]["hours"] == [8, 9]
    assert result["road_context"]["selected"] == []
    assert result["items"] == result["ranking"][:2]
    assert [r["name"] for r in result["items"]] == ["Arroyo Seco Parkway", "Glendale Freeway"]


def test_rank_reset_does_not_turn_preview_into_full_ranking(ask):
    first = ask("早七到九点道路排名", mode="latest", scope_intent="calculate",
                hours=[7, 9], sections=["ranking"])["result"]["items"][0]
    trial = ask("临时按全天口径看刚才那条路", mode="follow", scope_intent="preview",
                names=[first["name"]], focus="all", hours=[0, 24], sections=["ranking"])
    assert trial["result"]["preview"]
    assert [row["name"] for row in trial["result"]["items"]] == [first["name"]]
    again = ask("原榜首位", mode="follow", scope_intent="inspect", ranks=[1], sections=["ranking"])
    assert not again["trace"]["query_executed"]
    assert again["result"]["road_context"]["hours"] == [7, 9]
    assert again["result"]["items"] == [first]


def test_coverage_transition_stays_with_the_selected_window():
    from engine.road_answer import _preview_rows
    from engine.road_draft import evidence_lines

    row = dict(road="A", rank=1, before=40.0, after=39.0, drop=1.0,
               pairs="6/8", coverage="75.00%", peak=dict(hour=9, drop=2.0))
    change = dict(order_changed=True, threshold="60%",
                  previous_pair_coverage={"A": "5/10 (50.00%)", "B": "3/8 (37.50%)"})
    book = dict(selected=[row], window=dict(hours=[8, 10]), ranking_transition=change)
    summary = _preview_rows(book, "en")
    assert "5/10" in summary and "6/8" in summary and "60%" in summary
    assert "3/8" not in summary and "40.00 → 39.00" in summary
    lines = [line.text for line in evidence_lines(book, "en").values()]
    assert any("6/8" in line for line in lines)
    assert all("5/10" not in line for line in lines)  # current ranking only
    assert all("5/10" not in line for line in lines if "Peak loss" in line)
