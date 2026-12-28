"""Offline, isolated checks at the typed road presentation boundary."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import road_answer, road_decision, road_draft
from engine.query_scope import Scope
from engine.turn_plan import Delivery


@pytest.fixture(scope="module")
def base():
    state = dict(
        agent=SimpleNamespace(
            ds=SimpleNamespace(source="METR-LA", version="test"),
            llm=Mock(),
            _local=SimpleNamespace(action_context={}),
            _fire_exec=Mock(),
        ),
        validated={"road": {"mode": "latest", "sections": ["ranking", "hours"]}},
        scope=Scope(),
        last={},
        question="",
        lang="en",
        history=[],
        signals={},
    )
    return road_decision.decide(state)["output"]


def present(base, purpose, responses=(), source="", lang="en", **extra):
    llm = Mock()
    llm.chat.side_effect = list(responses)
    llm.chat_json.side_effect = AssertionError("must not delegate typed purpose")
    plan = dict(
        mode="follow",
        purpose=purpose,
        operation="inspect",
        sections=["explain"],
        **extra,
    )
    out = deepcopy(base)
    out["trace"] = dict(intent_plan={"road": plan}, query_executed=False)
    out["result"]["road_context"]["sections"] = plan["sections"]
    state = dict(
        agent=SimpleNamespace(llm=llm),
        validated={"road": plan},
        output=out,
        last=base,
        question="request",
        lang=lang,
        history=[dict(role="assistant", content=source)] if source else [],
    )
    return road_answer.compose(state, out), llm


@pytest.mark.parametrize(
    "span", ["2020年9月3日至16日", "2020 年 9 月 3–9 日与 9 月 10–16 日"]
)
def test_period_endpoints_do_not_grant_unrelated_figures(span):
    book = dict(
        previous=["2020-09-03", "2020-09-09"], current=["2020-09-10", "2020-09-16"]
    )
    assert road_answer._check(span, Delivery(), book, ()) is None
    assert road_answer._check(span + " 16 件", Delivery(), book, ())
    assert road_answer._check(span.replace("16", "17"), Delivery(), book, ())
    assert road_answer._check(span.replace("2020", "2021"), Delivery(), book, ())


def test_preview_calendar_preserves_only_actual_exclusion():
    parent = dict(
        previous_dates=["2021-11-28", "2021-11-29"],
        current_dates=["2021-12-05", "2021-12-06"],
    )
    result = dict(
        previous_dates=["2021-11-29"],
        current_dates=["2021-12-06"],
        preview=True,
        road_context={"exclude_dates": ["2021-12-05"]},
    )
    cal = road_draft.CalendarScope.from_results(result, parent)
    assert cal.excluded == (("2021-11-28", "2021-12-05"),)
    book = dict(calendar=cal.retained, excluded_pairs=cal.excluded)
    assert not road_answer._check("2021-11-28 / 2021-12-05", Delivery(), book, ())
    assert road_answer._check("2021-11-27", Delivery(), book, ())


def test_visible_source_is_the_only_rewrite_prompt(base):
    name = base["result"]["items"][0]["name"]
    source = f"{name} · 01:00–02:00 · 核实需求"
    ok = f"{name} · 01:00–02:00 · Check demand."
    out, llm = present(base, "rewrite", [ok + " 4/5", ok], source)
    assert out["answer"] == ok and llm.chat.call_count == 2
    assert "4/5" not in str(llm.chat.call_args_list[0])
    assert "dropping" not in str(llm.chat.call_args_list[0])
    assert out["trace"]["composition"] == "source_rewrite"


def test_rewrite_never_falls_back_to_the_whole_ranking(base):
    out, _ = present(base, "rewrite", ["At 21:00", "At 22:00"], "At 15:00")
    assert out["trace"]["composition"] == "rewrite_unverified"
    assert "mph" not in out["answer"]


def test_members_and_ratio_bypass_choice(base):
    out, llm = present(base, "members")
    llm.chat.assert_not_called()
    for row in base["result"]["items"]:
        assert all(x in out["answer"] for x in row["site_ids"])
    out, llm = present(
        base, "peak", delivery={"fields": ["road", "recurrence"], "form": "table"}
    )
    llm.chat.assert_not_called()
    for row in base["result"]["items"]:
        peak = row["peak"]
        assert f"{peak['days_down']}/{peak['days_total']}" in out["answer"]


def test_relation_supplies_both_grains_and_keeps_them_on_timeout(base):
    parent = deepcopy(base)
    result = parent["result"]
    row = result["items"][0]
    peak = row["peak"]
    day = peak["daily"][0]
    result["road_context"]["audit"] = dict(
        observations={
            row["name"]: dict(day, days_down=int(day["drop"] > 0), days_total=1)
        },
        hours=[peak["hour"], peak["hour"] + 1],
        include_dates=[day["current_date"]],
    )
    out, llm = present(parent, "relation", [TimeoutError()])
    prompt = llm.chat.call_args.args[0][-1]["content"]
    data = json.JSONDecoder().raw_decode(prompt)[0]["evidence"]
    assert data["inspection"]["selected"][0]["pairs"] == day["pairs"]
    assert data["selected"][0]["peak"]["comparable"] == peak["days_total"]
    assert out["trace"]["composition"] == "verified_relation"
    assert "Parent" in out["answer"] and "Inspection" in out["answer"]
    assert f"{peak['days_down']}/{peak['days_total']}" in out["answer"]
    assert f"{int(day['drop'] > 0)}/1" in out["answer"]
    assert f"remaining {peak['days_total'] - 1} comparable days, {peak['days_down'] - int(day['drop'] > 0)} slowed" in out["answer"]


def test_empty_explanation_identifies_both_gates(base):
    parent = deepcopy(base)
    parent["result"].update(
        items=[], eligible=0, declining=0, excluded_roads=[{"coverage": 0.5}]
    )
    out, llm = present(parent, "explain")
    llm.chat.assert_not_called()
    assert (
        "50.00%" in out["answer"]
        and "60%" in out["answer"]
        and "lower" in out["answer"]
    )


def test_record_uses_canonical_graph_text_and_trusted_card_only():
    from engine import road_delivery
    from engine.diagnostic_advice import OPTIONS

    book = dict(
        selected=[dict(road="A", peak=dict(hour=11, slower=3, comparable=4))],
        actions=[
            dict(
                road="A",
                check_hour=11,
                basis="matched_days",
                options=[dict(id="shift", card="recurring", text="unknown")],
            )
        ],
        proposal_sources={"shift": "graph"},
    )
    answer = road_delivery.proposal_record(book, {"recurring": "Evidence"}, "en")
    assert "3/4" in answer and "11:00–12:00" in answer
    assert OPTIONS["shift"][2] in answer and "/knowledge?lang=en#recurring" in answer
    assert "unknown" not in answer
    assert road_delivery.proposal_record(book, {}, "en") is None
    book["actions"][0]["check_hour"] = 12
    assert road_delivery.proposal_record(book, {"recurring": "Evidence"}, "en") is None


def test_legacy_projection_needs_no_calendar_or_bounds(base):
    from engine import road_delivery

    result = deepcopy(base["result"])
    result["road_context"].pop("hours")
    result.pop("previous_dates")
    result.pop("current_dates")
    _, rows = road_delivery.grid(result, ("road", "recurrence"), "en")
    assert len(rows) == len(result["items"])
    for field in ("interval", "date_pair"):
        assert road_delivery.project_fields(result, Delivery(fields=(field,)), "en") is None


@pytest.mark.parametrize("form", ["line", "value"])
def test_explicit_row_count_is_shared_by_projection_and_validator(base, form):
    from engine import road_delivery

    result = base["result"]
    count = len(result["items"])
    assert count > 1
    rules = Delivery(form=form, lines=count, fields=("road", "peak_time", "recurrence"))
    text = road_delivery.project_fields(result, rules, "en")
    assert len(text.splitlines()) == count
    assert road_delivery.fits(text, rules)
    assert not road_delivery.fits(text, Delivery(form=form))
    assert not road_answer._check("A\nB", Delivery(form=form, lines=2), {}, ())
    assert road_answer._check("A\nB", Delivery(form=form), {}, ())
    assert road_answer._check("A", Delivery(form=form, lines=2), {}, ())


@pytest.mark.parametrize("purpose", ["members", "method", "compare", "peak"])
def test_composite_request_preserves_full_evidence(base, purpose, monkeypatch):
    monkeypatch.setattr(road_answer, "_selection", Mock(side_effect=AssertionError))
    needs = ["identify members", "describe limits of inference"]
    out, llm = present(
        base, purpose, ["Membership alone does not establish direction."],
        requirements=needs, delivery={"form": "text", "fields": ["road"]},
    )
    payload = json.JSONDecoder().raw_decode(llm.chat.call_args.args[0][-1]["content"])[0]
    assert payload["requirements"] == needs
    assert not payload["shape"].get("fields")
    assert all(r["daily"] and r["sensors"] for r in payload["evidence"]["selected"])
    assert out["trace"]["composition"] == "evidence-writer"
    road_answer._selection.assert_not_called()


def _decide_for_delivery(base, question, **road):
    # Use the real tool projection, including its graph paths and citations.
    llm = Mock(last_finish_reason="stop")
    state = dict(
        agent=SimpleNamespace(
            ds=SimpleNamespace(source="METR-LA", version=base["result"]["version"]),
            llm=llm, _local=SimpleNamespace(action_context={}), _fire_exec=Mock(),
        ),
        validated={"road": road}, scope=Scope(), signals={}, history=[], lang="zh",
        last=deepcopy(base) if road["mode"] == "follow" else {}, question=question,
    )
    return state, road_decision.decide(state)["output"], llm


def test_empty_text_preserves_tool_next_step_without_dispatch(base):
    state, out, llm = _decide_for_delivery(
        base, "早上七点到八点哪些路变慢了？列前三，再说说怎么办。",
        mode="latest", operation="calculate", purpose="advice", hours=[7, 8],
        limit=3, limit_quote="前三", sections=["ranking", "advice"], delivery={"form": "text"},
    )
    result = out["result"]
    assert result["road_context"]["hours"] == [7, 8]
    assert not result["eligible"] and not result["items"] and not result["advice"]
    assert max(r["coverage"] for r in result["excluded_roads"]) < result["coverage_threshold"]
    tool_answer = out["answer"]
    delivered = road_answer.compose(state, out)
    assert tool_answer and tool_answer in delivered["answer"]
    assert f"{result['coverage_threshold']:.0%}" in delivered["answer"]
    assert "缺测" in delivered["answer"] and "核查" in delivered["answer"]
    assert not delivered["actions"] and not delivered["trace"].get("graph_paths")
    llm.chat.assert_not_called()
    llm.chat_json.assert_not_called()


def test_map_explanation_passes_distinct_layers_to_writer_and_auditor(base):
    from engine import geo, knowledge

    excluded = base["result"]["excluded_roads"][0]
    state, out, llm = _decide_for_delivery(
        base, f"地图上17点 {excluded['name']} 标红，为什么全天降速榜是别的路？不要跳转。",
        mode="latest", operation="calculate", purpose="explain", view="none",
        sections=["ranking", "explain"], requirements=["比较地图与周降速排名的口径"],
        delivery={"form": "text"},
    )
    result = out["result"]
    names = [r["name"] for r in result["items"]]
    draft = "、".join(names) + (
        " 的排名比较两周配对均速的降幅。默认地图按测点和小时展示固定窗口的拥堵指数，"
        "红点对应较低车速，不能单凭颜色推断该路组最近一周的变化方向。"
    )
    llm.chat.side_effect = [draft, json.dumps({"accept": True})]
    delivered = road_answer.compose(state, out)
    writer, auditor = llm.chat.call_args_list
    info = json.JSONDecoder().raw_decode(writer.args[0][-1]["content"])[0]
    review = json.loads(auditor.args[0][-1]["content"])
    window = geo.load_network()["meta"]["window"]
    assert info["required_road_labels"] == names
    book = info["evidence"]
    assert book == review["record"]
    layer = book["map_scope"]
    assert layer["label"] == window["label"]
    assert [layer["start"], layer["end"]] == [window[k][:10] for k in ("start", "end")]
    assert book["window"]["hours"] == [0, 24]
    assert book["previous"] == [result["previous_start"], result["previous_end"]]
    assert book["current"] == [result["current_start"], result["current_end"]]
    missing = {row["road"]: row["pairs"] for row in book["coverage_exclusions"]}
    assert missing[excluded["name"]] == f"{excluded['pairs']}/{excluded['expected_pairs']}"
    legend = book["map_legend"]
    assert legend["single_date_only"] == knowledge.NOTES["daymap"]["i18n"]["zh"][1]
    assert "index" in layer["meaning"].casefold()
    default = legend["W1_default"].casefold()
    assert "high" in default and "index" in default
    assert "low" in default and "speed" in default
    assert not delivered["actions"]
    llm.chat_json.assert_not_called()


@pytest.mark.parametrize("with_advice", [False, True])
def test_method_sources_follow_requested_sections(base, with_advice):
    needs = ["说明排名算法、数据量和配对覆盖要求，引用依据"]
    sections = ["method", "explain"]
    if with_advice:
        needs.append("同时给出有依据的疏导建议")
        sections.append("advice")
    state, out, llm = _decide_for_delivery(
        base, "。".join(needs), mode="follow", operation="inspect", purpose="explain",
        sections=sections, requirements=needs, delivery={"form": "text", "cite": True},
    )
    result = out["result"]
    llm.chat_json.return_value = {"ids": [], "count": 1}
    draft = "、".join(r["name"] for r in result["items"]) + (
        " 按前周减本周的配对均速差排名。每个有效测点小时对等权，"
        "道路和候选小时独立检查覆盖。"
        f"共映射{result['mapped_sites']}个测点，全网有效配对 {result['pairs']}/{result['expected_pairs']}。"
    )
    ids = ["road_week"]
    if with_advice:
        for case in result["advice"]:
            option = case["options"][0]
            draft += f"\n{case['road']} · {option['text']}"
            ids.append(option["card"])
    llm.chat.side_effect = [
        json.dumps({"body": draft, "citation_ids": ids}), json.dumps({"accept": True}),
    ]
    delivered = road_answer.compose(state, out)
    writer, auditor = llm.chat.call_args_list
    info = json.JSONDecoder().raw_decode(writer.args[0][-1]["content"])[0]
    review = json.loads(auditor.args[0][-1]["content"])
    assert not delivered["trace"]["query_executed"]
    assert delivered["trace"]["source_result_id"] == base["result_id"]
    assert info["requirements"] == review["requirements"] == needs
    assert info["facts"] == review["verified"]
    facts = " ".join(info["facts"])
    for row in result["items"]:
        peak = row["peak"]
        if peak["drop"] > 0:
            assert f"{peak['pairs']} equally weighted valid sensor-hour pairs" in facts
    assert road_draft.catalog(result, "zh")["road_week"] in facts
    assert all(field in facts for field in ("road_week", "network_pairs", "sensors_mapped"))
    book = info["evidence"]
    assert review["record"] == book
    original = base["result"]
    assert book["sensors_mapped"] == original["mapped_sites"]
    assert book["network_pairs"] == f"{original['pairs']}/{original['expected_pairs']}"
    assert book["coverage_rule"] == original["coverage_rule"]
    assert f"{original['coverage_threshold']:.0%}" in book["sample_rule"]
    assert f"{result['min_samples_per_hour']}/{result['expected_samples_per_hour']}" in book["sample_rule"]
    assert info["citation_ids"] == review["sources"] == book["evidence_links"]
    assert "/knowledge/source?id=road_week" in delivered["answer"]
    if not with_advice:
        assert info["citation_ids"] == ["road_week"]
        assert not book["actions"] and not result["advice"]
        assert "knowledge_graph" not in delivered["trace"]["tools"]
        llm.chat_json.assert_not_called()
    else:
        assert "knowledge_graph" in delivered["trace"]["tools"]
        cards = {opt["card"] for a in book["actions"] for opt in a["options"]}
        assert cards and set(info["citation_ids"]) == {"road_week", *cards}
        for action in book["actions"]:
            expected = next(a for a in result["advice"] if a["road"] == action["road"])
            assert action["prerequisite_checks"] == {
                opt["id"]: opt["missing"] for opt in expected["options"][:1] if opt.get("missing")
            }
            for option in action["options"]:
                key = option.get("library_ref") or option["id"]
                card = option["card"]
                path = [f"observation:{action['pattern']}", f"measure:{key}", f"card:{card}"]
                assert path in delivered["trace"]["graph_paths"]
                assert f"/knowledge?lang=zh#{card}" in delivered["answer"]


@pytest.mark.parametrize("keys", [["r3", "r7"], ["r3"], ["r3", "invalid"]])
def test_rejected_body_cannot_replace_selected_facts(base, keys):
    state, out, llm = _decide_for_delivery(
        base, "比较两路峰时", mode="follow", operation="inspect", purpose="explain",
        sections=["hours", "explain"], requirements=["按各自合格小时比较"])
    llm.chat.side_effect = [
        "无依据的降幅 9999 mph", json.dumps(dict(body="错误的降幅 9999 mph", records=keys)),
    ]
    delivered = road_answer.compose(state, out)
    assert llm.chat.call_count == 2 and not delivered["actions"]
    menu = json.loads(llm.chat.call_args.args[0][-1]["content"])["records"]
    assert "9999" not in delivered["answer"] and "editor" not in delivered["trace"]
    assert delivered["trace"]["writer_errors"]
    if set(keys) == {"r3", "r7"}:
        assert delivered["answer"] == "\n".join("- " + menu[k] for k in keys)
        assert delivered["trace"]["verified_records"] == keys
    else:
        assert "verified_records" not in delivered["trace"]


def test_incomplete_advice_retry_uses_selected_sources_and_limits(base):
    from engine.diagnostic_advice import PILOT_CONTROLS

    state, out, llm = _decide_for_delivery(
        base, "Đề xuất biện pháp và điều kiện áp dụng cho từng đường.",
        mode="follow", operation="inspect", purpose="advice", sections=["advice", "explain"],
        requirements=["Kiểm tra trước khi áp dụng"], delivery={"form": "text", "cite": True})
    state["lang"] = "vi"
    state["output"] = out = road_decision.decide(state)["output"]
    llm.chat_json.return_value = dict(ids=[], count=2, projection="full")
    llm.chat.side_effect = ['{"body":', "9999 mph"]
    delivered = road_answer.compose(state, out)
    assert llm.chat.call_count == 2
    retry = json.loads(llm.chat.call_args_list[1].args[0][-1]["content"])
    assert retry["records"] and retry["safety"]["M02"] == PILOT_CONTROLS["M02"]
    assert retry["proposal_references"][0]["option"] == "shift"
    assert all(m["id"] != "shift" for m in retry["library"])
    assert "9999" not in delivered["answer"] and not delivered["actions"]
    result = delivered["result"]
    for case in result["advice"]:
        assert case["road"] in delivered["answer"]
        shown = result["road_context"]["presented_options"][case["road"]]
        for opt in case["options"]:
            assert (opt["text"] in delivered["answer"]) == (opt["id"] in shown)
    assert "/knowledge?lang=vi#" in delivered["answer"]


def test_current_selection_binds_its_own_stop_condition(base):
    from engine.diagnostic_advice import PILOT_CONTROLS

    state, out, llm = _decide_for_delivery(
        base, "改试绕行时要监测什么？", mode="follow", operation="inspect", ranks=[1],
        purpose="advice", sections=["advice", "explain"], requirements=["说明停止条件"])
    previous = state["last"]["result"]["road_context"]
    name = out["result"]["items"][0]["name"]
    previous.update(offered_options=["shift"], presented_options={name: ["shift"]})
    llm.chat_json.return_value = dict(ids=["M02"], count=1, mention="绕行", prior=True)
    llm.chat.side_effect = [f"{name} 的支路通行恶化就立即暂停分流。"]
    delivered = road_answer.compose(state, out)
    selection = llm.chat_json.call_args.args[0][0]["content"]
    assert PILOT_CONTROLS["M02"]["stop_if"] in selection
    assert delivered["trace"]["reference_library"] == ["M02"]
    info = json.JSONDecoder().raw_decode(llm.chat.call_args.args[0][-1]["content"])[0]
    assert info["evidence"]["pilot_controls"] == {"M02": PILOT_CONTROLS["M02"]}
    assert not info["evidence"]["proposal_sources"] and not delivered["actions"]


@pytest.mark.parametrize("src,dst", [
    ("zh", "vi"), ("zh", "en"), ("vi", "zh"), ("vi", "en"), ("en", "zh"), ("en", "vi")])
def test_complete_transition_translation_keeps_each_denominator(base, src, dst):
    card = deepcopy(base)
    result = card["result"]
    name = result["items"][0]["name"]
    result["road_history"] = [dict(names=[], hours=[7, 10], pair_coverage={name: "4/8 (50.00%)"})]
    state = dict(lang=dst, last=card, agent=SimpleNamespace(llm=Mock()), question="Translate")
    book = road_answer.evidence(state, result)
    raw = road_answer._preview_rows(book, src)
    assert "4/8 (50.00%)" in raw
    card["answer"] = raw
    out = road_answer._rewrite(state, {"result": result, "trace": {}}, Delivery(form="rewrite"))
    assert out["answer"] == road_answer._preview_rows(book, dst)
    assert "4/8 (50.00%)" in out["answer"]
    state["agent"].llm.chat.assert_not_called()
    card["answer"] = raw.replace("4/8", "5/8")
    state["agent"].llm.chat.side_effect = TimeoutError()
    out = road_answer._rewrite(state, {"result": result, "trace": {}}, Delivery(form="rewrite"))
    assert out["trace"]["composition"] == "rewrite_unverified"
