"""Exercise the public planner with inert replies and real local checkpoints."""
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import evidence_scope, intent_planner, road_answer, road_request, task_control
from engine.intent_decision import IntentDecision
from engine.query_scope import Scope
from engine.turn_plan import Request, Turn


def propose(card, question, *replies):
    ctx = dict(road_week=card["road_context"],
               paired_observations=road_request.address_book(card))
    before = deepcopy((ctx, replies))
    client = Mock()
    client.chat_json.side_effect = replies
    plan = intent_planner.build_plan(client, question,
            {"compare_periods": "", "dashboard_stats": ""}, reply_context=ctx)
    assert client.chat_json.call_count == len(replies)
    assert before == (ctx, replies)
    return plan


def execute(plan, card=None, question="", *, advice=False):
    task = task_control.BoundTask.bind(IntentDecision("road_decision", (), {}, plan, None), 1)
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA", version="test"),
                            _local=SimpleNamespace(), llm=Mock(), _fire_exec=Mock())
    agent.llm.chat_json.side_effect = [dict(projection="check", count=1, ids=[])] if advice else []
    last = dict(result_id="prior", tool="weekly_diagnosis", result=card) if card else {}
    state = dict(agent=agent, last=last, lang="en", scope=Scope(), signals={}, history=[],
                 question=question, revision=1, bound_task=task, validated=plan)
    out = task_control.execute_road(state)["output"]
    if card:
        if out["result"]["kind"] == "road_week":
            out = road_answer.compose(state, out)
        assert not out["trace"]["query_executed"] and not out["actions"]
        assert agent.llm.chat_json.call_count == int(advice)
    return out


def ranking(start, end):
    return execute(dict(intent_type="road_week", road=dict(
        mode="latest", operation="calculate", hours=[start, end], sections=["ranking"]
    )))["result"]


def inspect(**values):
    return dict(request=dict(task="road_week", road=dict(
        mode="follow", scope_intent="inspect", **values)))


def test_method_subject_uses_displayed_road_instead_of_sensor_namespace():
    card = ranking(0, 24)
    row = card["items"][0]
    question = "Explain " + row["name"].split()[0]
    plan = propose(card, question, dict(request=dict(task="data")),
                   dict(turn=dict(op="explain", focus="method", subject=row["name"])))
    assert plan["road"]["names"] == [row["name"]]
    out = execute(plan, card, question)
    assert out["trace"]["composition"] == "verified_method"
    assert f'{row["pairs"]}/{row["expected_pairs"]}' in out["answer"]
    assert f'{row["drop"]:.2f} mph' in out["answer"]


@pytest.mark.parametrize("change", [dict(subject="123456"), dict(subject="South"),
                                    dict(source="previous"), dict(focus="missing_slots"),
                                    dict(ui={"mode": "execute"}), dict(change={"hours": [2, 3]})])
def test_method_has_no_authority_to_retarget_or_drop_an_operand(change):
    active = dict(names=["South Avenue", "South Street"], displayed=[dict(name="South Street")])
    turn = dict(op="explain", focus="method", subject="South Street")
    assert road_request.method_read({**turn, **change}, active, "South Street") is None


@pytest.mark.parametrize("projection", [True, False])
def test_ranked_peak_label_and_requested_check_survive_a_sentence_limit(projection):
    parent = ranking(0, 4)
    card = execute(dict(intent_type="road_week", road=dict(mode="follow", operation="inspect",
                   ranks=[2], sections=["hours"])), parent)["result"]
    row, = card["items"]
    hour = row["peak"]["hour"]
    args = dict(sections=["hours"], ranks=[2], delivery=dict(form="text", sentences=1))
    if projection:
        args["delivery"]["fields"] = ["peak_time"]
    else:
        args.update(hours=[hour, hour+1], selection_quote="old selection")
    plan = propose(card, "one precaution", inspect(**args), dict(use="intervention"))
    assert plan["road"]["operation"] == "inspect" and "hours" not in plan["road"]
    assert "advice" in plan["road"]["sections"] and "fields" not in plan["road"]["delivery"]
    out = execute(plan, card, "one precaution", advice=True)
    assert out["trace"]["composition"] == "verified_check"
    assert row["name"] in out["answer"] and f"{hour:02}:00" in out["answer"]
    assert out["result"]["road_context"]["hours"] == [0, 4]
    assert "check" in out["answer"].lower()


def test_literal_time_only_and_cross_metric_read_do_not_gain_advice():
    card = ranking(17, 19)
    plan = propose(card, "time only", inspect(sections=["hours"], ranks=[2],
                   delivery=dict(form="text", fields=["peak_time"], sentences=1)), dict(use="general"))
    assert plan["road"]["delivery"]["fields"] == ["peak_time"]
    assert plan["road"]["sections"] == ["hours"]
    interpretation = propose(card, "comparable?", dict(request=dict(task="interpretation")))
    assert Turn.model_validate(interpretation["turn"]).info == "interpretation"


def test_rank_binds_only_its_own_displayed_clock_without_repair():
    card = dict(road_context=dict(names=["A","B"], selected=["B"], hours=[0,4],
                                  displayed=[dict(name="B", peak_hour=0)]))
    raw = inspect(ranks=[2], hours=[0,1], sections=["advice","explain"],
                  requirements=["state one check"], delivery=dict(form="text", sentences=1))
    road = propose(card, "check", raw)["road"]
    assert road["operation"] == "inspect" and road["ranks"] == [2] and "hours" not in road
    for patch in [dict(ranks=[1]), dict(ranks=[True]), dict(hours=[1,2]), dict(ranks=[3]),
                  dict(names=["A"]), dict(reference="previous"), dict(scope_intent="calculate")]:
        other = dict(raw["request"]["road"], **patch)
        assert "hours" in road_request.normalize_reference(other, card["road_context"], "check")


def test_bound_daily_pair_preserves_only_requested_projection():
    card = ranking(19, 21)
    row = card["items"][0]
    day, = [d for d in row["peak"]["daily"] if d["drop"] < 0]
    amount = f'{-day["drop"]:.2f}'
    question = "gain " + amount
    raw = inspect(sections=["hours"], names=[row["name"]], requirements=["identify the pair"],
                  delivery=dict(form="table", fields=["date_pair", "peak_time", "previous", "current"]))
    ref = dict(type="json_object", target="row", quote=question, direction="increase",
               subject="current", detail="speeds")
    plan = propose(card, question, raw, ref)
    assert plan["road"]["snapshot_only"]
    out = execute(plan, card, question)
    assert out["result"]["origin"] == "snapshot"
    assert out["trace"]["delivery_fields"] == ["date_pair", "interval", "previous", "current"]
    for key in ("previous", "current"):
        assert day[key + "_date"] in out["answer"] and f"{day[key]:.2f} mph" in out["answer"]
    assert len(out["answer"].splitlines()) == 3
    for bad in [dict(type="other"), dict(extra=True), dict(direction="decrease")]:
        assert propose(card, question, raw, dict(ref, **bad))["road"]["mode"] == "unsupported"
    assert propose(card, "gain 9.99", raw, dict(ref, quote="gain 9.99"))["road"]["mode"] == "unsupported"


@pytest.mark.parametrize("fields", [["peak_time"], ["road", "peak_time", "pairs"]])
def test_explicit_advice_keeps_other_table_columns(fields):
    spec = task_control.compile_road(dict(mode="follow", scope_intent="inspect",
        sections=["hours", "advice"], delivery=dict(form="table", fields=fields)))
    assert list(spec["delivery"]["fields"]) == fields + ["advice"]


def test_incompatible_selected_road_cannot_claim_another_roads_observation():
    active = dict(names=["A", "B"], selected=["A"],
                  displayed=[dict(name="A", peak_hour=3), dict(name="B", peak_hour=3)])
    rows = [dict(road="B", change=1, day="2012-06-21", hour=3)]
    model = Mock()
    model.chat_json.return_value = dict(target="row", quote="gain", direction="increase")
    request = dict(mode="follow", scope_intent="inspect", ranks=[2],
                   delivery=dict(fields=["date_pair", "peak_time"]))
    with pytest.raises(road_request.Conflict):
        road_request.address_row(model, "gain", request, active, rows)


@pytest.mark.parametrize("op,question", [
    ("parent", "把钟点固定，前后两个报告周各自汇总，纳入所有能对上的日子。"),
    ("restrict", "两个报告周里各取先前圈出的那一天，钟点照旧。"),
    ("parent", "Keep that time slot and pool every eligible day in each reporting week."),
    ("restrict", "Use only the two dates we singled out, one per week, in that same slot."),
])
def test_same_clock_can_refer_to_a_week_or_just_one_pair(op, question):
    card = ranking(7, 12)
    row = card["items"][0]
    name, peak = row["name"], row["peak"]
    day = peak["daily"][-1]
    pair = [day["previous_date"], day["current_date"]]
    hours = [peak["hour"], peak["hour"] + 1]
    seed = execute(dict(intent_type="road_week", road=dict(
        mode="follow", operation="audit", ranks=[1], hours=hours,
        include_dates=pair, snapshot_only=True)), card)
    card["road_context"]["audit"] = seed["result"]["scope"]
    proposal = dict(request=dict(task="road_week", road=dict(
        mode="follow", scope_intent="audit", names=[name], hours=hours,
        include_dates=pair, sections=["hours", "explain"]), delivery=dict(form="text")))
    plan = propose(card, question, proposal, dict(quote=question, op=op))
    task = task_control.BoundTask.bind(IntentDecision("road_decision", (), {}, plan, None), 1)
    detail, _ = evidence_scope.audit(card, task.road, "en")
    weekly = op == "parent"
    expected = peak if weekly else day
    assert peak["days_total"] > 1
    assert detail["calendar"]["current_dates"] == (card["current_dates"] if weekly else pair[1:])
    for key in ("previous", "current", "pairs", "expected_pairs"):
        assert detail["items"][0][key] == pytest.approx(expected[key])

    card["road_context"]["audit"] = detail["scope"]
    follow = "Only give the road, count of matched days and count of slower days in that result."
    echo = {} if weekly else dict(include_dates=pair)
    replies = [] if weekly else [dict(op="unchanged", quote=follow)]
    projection = dict(form="text", fields=["road", "comparable_days", "slower_days"])
    read = propose(card, follow, inspect(ranks=[1], sections=["hours"], hours=hours,
                   delivery=projection, **echo), *replies)
    out = execute(read, card, follow)
    total = peak["days_total"] if weekly else 1
    slower = peak["days_down"] if weekly else int(day["drop"] > 0)
    assert out["answer"] == f"{name} · {total} · {slower}"
    assert out["result"]["road_context"]["audit"] == detail["scope"]


@pytest.mark.parametrize("scope", ["inspect", "audit"])
def test_unchanged_slot_preserves_citation_and_rejects_a_peak_request(scope):
    pair = ["2012-06-19", "2012-06-26"]
    child = dict(roads=["Elm"], hours=[15, 16], include_dates=pair[1:])
    active = dict(names=["Park", "Elm"], hours=[14, 18], subset=child)
    road = dict(mode="follow", scope_intent=scope, ranks=[2], sections=["hours"],
                hours=[15, 16], include_dates=pair, delivery=dict(form="text", cite=True))
    model = Mock()
    question = "刚才这个时段的结果有几天能用来比较？请注明依据。"
    model.chat_json.return_value = dict(op="unchanged", quote=question)
    bound = task_control.bind_date_predicate(model, question, dict(road=road), active)
    plan = task_control.compile_road(bound["road"])
    assert plan["operation"] == "inspect" and plan["purpose"] == "explain"
    assert plan["delivery"] == road["delivery"] and plan["ranks"] == [2]
    assert not set(task_control.WINDOW).intersection(plan)
    for conflict in (dict(delivery=dict(fields=["peak_time"])), dict(measure="peak_drop"),
                     dict(hours=[16, 17]), dict(sections=["ranking", "hours"])):
        with pytest.raises(ValueError):
            task_control.bind_date_predicate(model, question, dict(road=dict(road, **conflict)), active)


def present_bound(card, question, replies, **road):
    plan = Request(task="road_week", road=dict(mode="follow", view="none", **road)).complete(question)
    task = task_control.BoundTask.bind(IntentDecision("road_decision", (), {}, plan, None), 1)
    agent = SimpleNamespace(ds=SimpleNamespace(source="METR-LA", version="test"),
                            _local=SimpleNamespace(), llm=Mock(), _fire_exec=Mock())
    agent.llm.chat.side_effect = replies
    state = dict(agent=agent, last=dict(result_id="prior", tool="weekly_diagnosis", result=card),
                 lang="zh", question=question, history=[], signals={}, scope=Scope(),
                 revision=1, bound_task=task, validated=plan)
    state.update(task_control.execute_road(state))
    out = road_answer.compose(state, state["output"])
    assert not out["actions"]
    agent.llm.chat_json.assert_not_called()
    prompt = agent.llm.chat.call_args_list[0].args[0][-1]["content"]
    return out, json.JSONDecoder().raw_decode(prompt)[0]


@pytest.mark.parametrize("chars", [None, 48])
def test_rejected_method_drafts_keep_only_a_fitting_cited_calculation(chars):
    card = ranking(0, 24)
    row, other = card["items"]
    wrong = f"{row['name']} 的降速由 99999 对算出。"
    delivery = dict(form="text", cite=True)
    if chars:
        delivery["chars"] = chars
    out, _ = present_bound(card, f"{row['name']} 的降幅和配对数怎么算？",
        [wrong, wrong], scope_intent="inspect", names=[row["name"]],
        sections=["explain", "method"], requirements=["解释降速算法和配对分母"],
        delivery=delivery)
    trace, text = out["trace"], out["answer"]
    assert trace["delivery_reason"] == "writer_rejected"
    assert trace["writer_attempts"] == len(trace["writer_errors"]) == 2
    assert trace["source_result_id"] == "prior" and not trace["query_executed"]
    assert "99999" not in text and other["name"] not in text
    if chars:
        assert trace["composition"] != "verified_method" and len(text) <= chars
        return
    assert trace["composition"] == "verified_method"
    assert trace["citation_ids"] == ["road_week"]
    assert "/knowledge/source?id=road_week" in text and "W1/W0" in text
    assert row["name"] in text and f'{row["drop"]:.2f} mph' in text
    assert f'{row["mapped_sites"]} × 7 × 24 = {row["expected_pairs"]}' in text
    assert f'{row["pairs"]}/{row["expected_pairs"]}' in text


@pytest.mark.parametrize("ranks", [[2], [1, 2]])
def test_written_preview_binds_omitted_dates_to_retained_window(ranks):
    card = ranking(0, 24)
    question = "去掉末尾的星期三后，原第二名方向如何，榜首变了吗？"
    text = ("剔除 2012-06-20 与 2012-06-27 后，Glendale Freeway 全天窗口均速 "
            "64.95 → 65.02 mph，快了 0.07 mph。\n\n"
            "Foothill Freeway 仍居第一，59.88 → 59.67 mph，慢了 0.21 mph。")
    out, info = present_bound(card, question, [text], scope_intent="preview", ranks=ranks,
        exclude_dates=["2012-06-20", "2012-06-27"], sections=["ranking", "explain"],
        requirements=["交代原第二名的快慢及幅度", "核对原榜首名次"], delivery=dict(form="text"))
    assert out["trace"]["composition"] == "evidence-writer" and out["answer"] == text
    book = info["evidence"]
    assert book["focus_basis"] == "window" and "prior" not in book
    assert book["previous_ranks"] == {"Foothill Freeway": 1, "Glendale Freeway": 2}
    assert all("daily" not in row and "peak" not in row for row in book["selected"])
    assert book["window"]["selected"] == [card["ranking"][r - 1]["name"] for r in ranks]


def test_written_preview_rejects_reversed_speed_without_expanding_one_road():
    card = ranking(0, 24)
    wrong = "剔除 2012-06-20 与 2012-06-27 后，Glendale Freeway 慢了 0.07 mph。"
    out, _ = present_bound(card, "只看原第二名，去掉最后一对后是快是慢？", [wrong, wrong],
        scope_intent="preview", ranks=[2], exclude_dates=["2012-06-20", "2012-06-27"],
        sections=["ranking", "explain"], requirements=["只说明原第二名的方向和变化量"],
        delivery=dict(form="text"))
    assert out["trace"]["delivery_reason"] == "writer_rejected"
    assert "Glendale Freeway" in out["answer"] and "快 0.07 mph" in out["answer"]
    assert "Foothill Freeway" not in out["answer"]


@pytest.mark.parametrize("reject", [False, True])
def test_bound_relation_uses_same_labeled_evidence_for_writer_and_recovery(reject):
    card = ranking(19, 21)
    audit = execute(dict(intent_type="road_week", road=dict(
        mode="follow", operation="audit", ranks=[1], hours=[20, 21],
        include_dates=["2012-06-25"], snapshot_only=True)), card)
    card["road_context"]["audit"] = audit["result"]["scope"]
    wrong = "核验子集有 6 天变慢，原统计只有 1 天可比。"
    good = "不能推翻。核验子集 60.21 → 61.13 mph 是一次变快。原统计峰时 6 天降速，并非每天降速。"
    out, info = present_bound(card, "单次提速和整周频次说得通吗？", [wrong, wrong if reject else good],
        scope_intent="relation", sections=["explain"], requirements=["解释子集和原统计的关系"],
        delivery=dict(form="text", cite=True))
    assert not out["trace"]["query_executed"] and out["trace"]["writer_attempts"] == 2
    display = info["facts"][-1]
    assert "核验子集" in display and "0/1" in display
    assert "原统计" in display and "6/7" in display
    if reject:
        assert out["trace"]["composition"] == "verified_relation"
        assert out["answer"] == display
    else:
        assert out["trace"]["composition"] == "evidence-writer"
        assert out["answer"] == good


@pytest.mark.parametrize("op", ["relation", "unchanged", "unknown"])
def test_read_scope_projection_has_no_write_operands(op):
    parent = dict(names=["North"], hours=[7, 11], subset=dict(
        roads=["North"], hours=[9, 10], include_dates=["2012-06-24"]))
    raw = dict(road=dict(mode="follow", scope_intent="inspect", sections=["explain"],
                         requirements=["assess how representative the observation is"]))
    question = "Is the observation representative?"
    llm = Mock()
    llm.chat_json.return_value = dict(op=op, quote=question)
    if op == "unknown":
        with pytest.raises(ValueError):
            task_control.bind_date_predicate(llm, question, raw, parent)
    else:
        result = task_control.bind_date_predicate(llm, question, raw, parent)
        assert result["road"] == dict(raw["road"], scope_intent="relation" if op == "relation" else "inspect")
    assert llm.chat_json.call_args.kwargs["schema"] is task_control.EvidenceScope
    for invalid in [dict(op="relation", quote="invented"), dict(op="relation", quote=question, ranks=[1])]:
        llm.chat_json.return_value = invalid
        with pytest.raises(ValueError):
            task_control.bind_date_predicate(llm, question, raw, parent)


def test_retry_connects_interpretation_to_verified_pair_without_retyping_counts():
    card = ranking(19, 21)
    audit = execute(dict(intent_type="road_week", road=dict(
        mode="follow", operation="audit", ranks=[1], hours=[20, 21],
        include_dates=["2012-06-25"], snapshot_only=True)), card)
    card["road_context"]["audit"] = audit["result"]["scope"]
    body = "这次提速不否定原统计，原统计并不要求每天都变慢。"
    out, _ = present_bound(card, "是否矛盾？",
        ["核验子集有 6 天变慢，原统计只有 1 天可比。",
         json.dumps(dict(body=body, records=["r1"], citation_ids=[]))],
        scope_intent="relation", sections=["explain"], requirements=["比较两种范围"])
    assert out["trace"]["verified_records"] == ["r1"]
    assert all(part in out["answer"] for part in [body, "0/1", "6/7"])
    assert not out["actions"] and not out["trace"]["query_executed"]


def test_editor_corrects_only_the_explanation_of_comparable_days():
    card = ranking(0, 24)
    body = "不能。多数可比日反而变快，另有可比日无有效配对。"
    revised = "不能。多数可比日变快，无有效配对的日期不计入可比日，降速不足以证明施工。"
    selected = ["r4", "r3"]
    replies = Mock(side_effect=[
        "Glendale Freeway 降速 998 mph。",
        json.dumps(dict(body=body, records=selected, citation_ids=[])),
        json.dumps(dict(accept=False, answer=revised, records=["r1"])),
    ])
    out, _ = present_bound(card, "光凭这点能认定是施工吗？", replies,
        scope_intent="inspect", ranks=[2], sections=["explain"],
        requirements=["解释降速与施工的证据边界"], delivery=dict(form="text"))
    assert replies.call_count == 3
    menu = json.loads(replies.call_args_list[1].args[0][-1]["content"])["records"]
    details = [menu[key] for key in selected]
    assert "无有效配对 2012-06-24, 2012-06-25" in details[0]
    assert "2/5" in details[1] and "108/161" in details[1]
    messages = replies.call_args.args[0]
    review = json.loads(messages[-1]["content"])
    assert review["draft"] == body and review["read_only_records"] == details
    assert review["record"]["selected"][0]["peak"]["comparable"] == 5
    assert review["record"]["selected"][0]["comparable_days"] == 7
    assert out["answer"] == revised + "\n\n" + "\n".join("- " + row for row in details)
    assert out["trace"]["editor"] == "revised" and out["trace"]["writer_attempts"] == 2
    assert set(out["trace"]["verified_records"]) == set(selected)
    assert not out["trace"]["query_executed"]


@pytest.mark.parametrize("review,status", [
    (json.dumps(dict(accept=True)), "kept"),
    (json.dumps(dict(accept=False, answer="Glendale Freeway 降速 998 mph。")), "kept"),
    ('{"accept":false,"answer":"截断', "unavailable"),
    (TimeoutError(), "unavailable"),
])
def test_record_editor_failure_or_acceptance_preserves_checked_delivery(review, status):
    card = ranking(0, 24)
    body = "仅凭降速无法确定原因。"
    replies = Mock(side_effect=["Glendale Freeway 降速 998 mph。",
        json.dumps(dict(body=body, records=["r3"])), review])
    out, _ = present_bound(card, "能确定原因吗？", replies, scope_intent="inspect",
        ranks=[2], sections=["explain"], requirements=["解释证据边界"])
    assert replies.call_count == 3 and out["trace"]["editor"] == status
    menu = json.loads(replies.call_args_list[1].args[0][-1]["content"])["records"]
    assert out["answer"] == body + "\n\n- " + menu["r3"]
    assert out["trace"]["verified_records"] == ["r3"]
    assert out["trace"]["writer_attempts"] == 2 and not out["trace"]["query_executed"]


@pytest.mark.parametrize("edit", [
    {"accept":False, "answer":"这几天的车速变化无法单独证明施工。"},
    {"accept":False, "answer":"车速下降了 9999 mph。"},
    {"accept":True},
])
def test_rejected_prose_does_not_delegate_fact_delivery_to_another_editor(edit):
    card = ranking(0, 24)
    replies = Mock(side_effect=["Glendale Freeway 降速 998 mph。",
        json.dumps(dict(body="错误数字 998 mph", records=["r3"])), json.dumps(edit)])
    out, _ = present_bound(card, "能确定原因吗？", replies, scope_intent="inspect",
        ranks=[2], sections=["explain"], requirements=["解释证据边界"])
    assert replies.call_count == 2
    facts = json.loads(replies.call_args_list[1].args[0][-1]["content"])
    assert facts["previous_validation_error"]
    assert all(c.kwargs["response_format"] == {"type": "json_object"} for c in replies.call_args_list)
    assert facts["eligibility"][0]["eligible_hours"] >= facts["eligibility"][0]["eligible_declining_hours"]
    assert out["trace"]["composition"] == "verified_fallback"
    assert out["trace"]["verified_records"] == ["r3"]
    assert "998" not in out["answer"] and "9999" not in out["answer"]
    assert out["answer"] == "- " + facts["records"]["r3"]
    assert not out["trace"]["query_executed"] and not out.get("actions")


@pytest.mark.parametrize("scope", ["inspect", "relation", "dated"])
def test_relation_uses_only_the_inspection_on_its_own_checkpoint(scope):
    card = ranking(19, 21)
    result = execute(dict(intent_type="road_week", road=dict(
        mode="follow", operation="audit", ranks=[1], hours=[20, 21],
        include_dates=["2012-06-25"], snapshot_only=True)), card)["result"]
    card["road_context"]["audit"] = result["scope"]
    name, = result["scope"]["roads"]
    road = dict(mode="follow", scope_intent="relation", sections=["explain"],
                names=[name], requirements=["解释例外与原统计的关系"], view="none")
    req = dict(task="road_week", road=road, delivery=dict(form="text", cite=True))
    question = "这天提速跟原来的降速天数矛盾吗？不要画图。"
    replies = []
    if scope == "inspect":
        road["scope_intent"] = "inspect"
        replies.append(dict(op="relation", quote=question))
    elif scope == "dated":
        road.update(hours=[20, 21], include_dates=["2012-06-18"])
        replies.append(dict(op="unchanged", quote=question))
    plan = propose(card, question, dict(request=req), *replies)
    assert plan["road"]["purpose"] == "relation" and plan["road"]["operation"] == "inspect"
    assert not ({"subset", *task_control.WINDOW} & plan["road"].keys())
    out = execute(plan, card, question)
    ctx = out["result"]["road_context"]
    assert ctx["hours"] == [19, 21] and ctx["audit"] == result["scope"]
    assert ctx["relation"]["child_pairs"] == [["2012-06-18", "2012-06-25"]]
    assert ctx["relation"]["parents"][name] == dict(
        basis="peak", hours=[20, 21], days_total=7, days_down=6, days_up=1)
    switched = ranking(18, 21)
    switched["road_context"]["audit"] = result["scope"]
    assert execute(plan, switched, question)["result"]["needs_user"]


@pytest.mark.parametrize("scope", ["inspect", "relation"])
def test_parent_clock_cannot_be_elided_when_reading_an_inspected_hour(scope):
    card = ranking(17, 19)
    name = card["ranking"][1]["name"]
    card["road_context"]["audit"] = execute(dict(intent_type="road_week", road=dict(
        mode="follow", operation="audit", ranks=[2], hours=[17, 18],
        include_dates=["2012-06-25"], snapshot_only=True)), card)["result"]["scope"]
    road = dict(mode="follow", scope_intent=scope, sections=["explain"], names=[name],
                hours=[17, 19], requirements=["解释整窗降速"])
    question = f"请解释「{name}」17:00–19:00 整窗的降速。"
    plan = propose(card, question, dict(request=dict(task="road_week", road=road)))
    assert plan["road"] == dict(mode="unsupported", reason="date")


@pytest.mark.parametrize("parent_clock", [True, False])
def test_read_only_context_echo_requires_a_corrected_plan(parent_clock):
    child = dict(roads=["Elm"], hours=[15, 16], include_dates=["2012-06-26"],
                 weekdays=[], exclude_dates=[])
    card = dict(road_context=dict(names=["Park", "Elm"], hours=[14, 18], audit=child))
    question = "Does this exception invalidate the frequency?"
    road = dict(mode="follow", scope_intent="relation", sections=["explain"], names=["Elm"],
                requirements=["Compare this exception to the frequency"], view="none")
    echoed = dict(road, subset={k:v for k,v in child.items() if v})
    if parent_clock:
        echoed["hours"] = [14, 18]
    first = dict(request=dict(task="road_week", road=echoed))
    repair = dict(request=dict(task="road_week", road=road))
    check = [dict(op="relation", quote=question)] if parent_clock else []
    bound = propose(card, question, first, repair, *check)["road"]
    assert bound["purpose"] == "relation" and bound["operation"] == "inspect"
    assert bound["names"] == ["Elm"] and "hours" not in bound and "subset" not in bound
    for changed in (dict(names=["Park"]), dict(view="road_hour_grid"), dict(hours=[15, 16])):
        other = dict(request=dict(task="road_week", road=dict(road, **changed)))
        assert propose(card, question, first, other)["road"]["mode"] == "unsupported"
    if parent_clock:
        for op in ("unchanged", "unknown"):
            failed = propose(card, question, first, repair, dict(op=op, quote=question))
            assert failed["road"]["mode"] == "unsupported"


def test_model_cannot_supply_an_inspection_or_overlong_date_mask():
    child = dict(roads=["Elm"], hours=[15, 16], include_dates=["2012-06-26"])
    card = dict(road_context=dict(names=["Park", "Elm"], hours=[14, 18], audit=child))
    road = dict(mode="follow", scope_intent="relation", sections=["explain"], ranks=[2])
    repeated = dict(include_dates=child["include_dates"] * 15)
    for request in (dict(road=road, subset=child), dict(road=dict(road, subset=dict(hours=[15, 16]))),
                    dict(road=dict(road, subset=dict(child, hours=[15.0, 16]))),
                    dict(road=dict(road, subset=dict(child, include_dates=["2012-06-27"]))),
                    dict(road=dict(road, subset=dict(child, **repeated))),
                    dict(road=dict(road, subset=dict(child, view="map"))),
                    dict(road=dict(road, **repeated))):
        plan = propose(card, "same result?", dict(request=dict(task="road_week", **request)))
        assert plan["road"]["mode"] == "unsupported"
    request = dict(task="road_week", road=dict(road, hours=[14, 18], subset=child))
    plan = propose(card, "请核对14点到18点的整窗。", dict(request=request))
    assert plan["road"]["mode"] == "unsupported"

@pytest.mark.parametrize("op", ["parent", "restrict"])
def test_hourly_scope_after_inspection_resolves_a_single_calendar(op):
    card = ranking(0, 24)
    row = card["items"][1]
    name, peak = row["name"], row["peak"]
    hour = peak["hour"]
    hours = [hour, hour + 1]
    day = peak["daily"][-1]
    seed = execute(dict(intent_type="road_week", road=dict(
        mode="follow", operation="audit", names=[name], hours=hours,
        include_dates=[day["current_date"]], snapshot_only=True)), card)
    card["road_context"]["audit"] = seed["result"]["scope"]
    question = "Both weeks in this hour" if op == "parent" else "Keep this pair only"
    proposal = inspect(names=[name], hours=hours, sections=["ranking","hours","explain"],
                       requirements=["Compare speeds and coverage"])
    plan = propose(card, question, proposal, dict(op=op, quote=question))
    task = task_control.BoundTask.bind(IntentDecision("road_decision", (), {}, plan, None), 1)
    detail, answer = evidence_scope.audit(card, task.road, "en")
    expected = peak if op == "parent" else day
    assert len(detail["calendar"]["current_dates"]) == (7 if op == "parent" else 1)
    for key in ("previous","current","pairs","expected_pairs"):
        assert detail["items"][0][key] == pytest.approx(expected[key])
    assert f"{expected['pairs']}/{expected['expected_pairs']}" in answer
    assert ("Paired coverage" in answer) == (op == "parent")


@pytest.mark.parametrize("section,fields", [
    ("hours", ["road", "comparable_days", "slower_days"]),
    ("ranking", ["current", "road", "previous"]),
])
def test_bound_read_projects_requested_columns_in_order(section, fields):
    card = ranking(0, 24)
    question = "Return only these columns in order: " + ", ".join(fields)
    plan = propose(card, question, inspect(sections=[section],
                                          delivery=dict(form="table", fields=fields)))
    out = execute(plan, card, question)
    assert out["trace"]["delivery_fields"] == fields
    assert out["trace"]["composition"] == "verified_fields"
    assert all(len(row.strip("|").split("|")) == len(fields)
               for row in out["answer"].splitlines())


def test_qualitative_obligation_cannot_be_erased_by_suggested_columns():
    card = ranking(0, 24)
    needs = ["Explain why the evidence cannot establish a cause"]
    plan = propose(card, needs[0], inspect(sections=["hours"], requirements=needs,
                                          delivery=dict(form="table", fields=["road", "peak_time"])))
    assert plan["road"]["requirements"] == needs
    assert "explain" in plan["road"]["sections"]
    assert not plan["road"]["delivery"].get("fields")


def test_full_window_and_peak_are_distinct_even_when_projected_together():
    card = ranking(0, 24)
    fields = ["road", "window_recurrence", "recurrence", "window_comparable_days",
              "comparable_days", "slower_days", "window_slower_days"]
    question = "Compare all-day and peak-hour recurrence, no recalculation."
    plan = propose(card, question, inspect(sections=["hours", "ranking"],
                                          delivery=dict(form="table", fields=fields)))
    out = execute(plan, card, question)
    assert out["trace"]["delivery_fields"] == fields
    assert "| Foothill Freeway | 6/7 | 4/5 | 7 | 5 | 4 | 6 |" in out["answer"]
    assert "| Glendale Freeway | 4/7 | 2/5 | 7 | 5 | 2 | 4 |" in out["answer"]
    assert "full window" in out["answer"] and "Peak hour" in out["answer"]


@pytest.mark.parametrize("lang,window,peak", [
    ("zh", "整窗", "峰时"), ("en", "full window", "Peak hour"),
    ("vi", "toàn khung giờ", "Giờ giảm mạnh nhất"),
])
def test_recurrence_follows_selected_road_order_and_retained_calendar(lang, window, peak):
    from engine import road_delivery
    card = ranking(7, 9)
    card["items"] = card["items"][::-1]
    labels, rows = road_delivery.grid(card, ["road", "window_recurrence", "recurrence"], lang)
    assert window in labels[1] and peak in labels[2]
    for item, row in zip(card["items"], rows, strict=True):
        daily = [d for d in item["daily"] if d["pairs"]]
        assert row[:2] == [item["name"], f"{sum(d['drop'] > 0 for d in daily)}/{len(daily)}"]
        h = item["peak"]
        assert row[2] == (f"{h['days_down']}/{h['days_total']}" if h["drop"] > 0 else "—")
