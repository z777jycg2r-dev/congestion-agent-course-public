"""Offline protocol checks. Model proposals are inert data."""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import intent_planner, task_control
from engine.turn_plan import Request, Turn

CARD = dict(names=["A", "B"], hours=[6, 15], limit=4,
            displayed=[dict(name="A", peak_hour=7), dict(name="B", peak_hour=11)])


def propose(request, *, context=None, question="inspect"):
    before = deepcopy(request)
    stub = Mock()
    stub.chat_json.side_effect = [{"request": request}]
    result = intent_planner.build_plan(
        stub, question, {"compare_periods": "", "dashboard_stats": ""},
        reply_context=context if context is not None else {"road_week": CARD},
    )
    assert request == before
    stub.chat_json.assert_called_once()
    return result


def proposal(scope="explain", **fields):
    road = dict(mode="follow", scope_intent=scope, sections=["explain"])
    return {"task": "road_week", "road": {**road, **fields}}


def test_section_echo_canonicalized_before_repair_and_layout_preserved():
    raw = proposal(focus="all", view="none")
    raw["delivery"] = dict(form="text", sentences=1)
    result = propose(raw)
    assert result == propose({**raw, "road": dict(raw["road"], scope_intent="inspect")})
    road = result["road"]
    assert road["operation"] == "inspect" and road["view"] == "none"
    assert road["delivery"]["sentences"] == 1
    old = propose(proposal(limit=4, limit_quote="top four"))
    assert old["road"]["purpose"] == "explain"


@pytest.mark.parametrize("changes", [
    dict(hours=[6, 15]), dict(mode="latest"), dict(sections=["ranking"]),
    dict(weekdays=[]), dict(view="road_hour_grid"), dict(limit=2),
    dict(operation="calculate"), dict(priority={}), dict(samples=[]),
])
def test_ambiguous_section_cannot_authorize_an_edit(changes):
    assert propose(proposal(**changes))["road"]["mode"] == "unsupported"


def test_inspection_requires_compatible_subjects_for_parent_relation():
    context = {"road_week": dict(CARD, audit=dict(roads=["B"], hours=[11, 12],
                                                 include_dates=["2012-06-23"]))}
    result = propose(proposal(view="none"), context=context)
    assert result["road"]["purpose"] == "relation"
    assert result["road"]["operation"] == "inspect"
    assert propose(proposal("inspect"), context=context)["road"]["purpose"] == "explain"
    assert propose(proposal(ranks=[1]), context=context)["road"]["mode"] == "unsupported"


def mixed(**changes):
    opts = dict(ranks=[2], hours=[11, 12], delivery=dict(form="text"))
    return propose(proposal("relation", **{**opts, **changes}),
                   context={"active_metric": "speed", "suspended_road": CARD})


def test_cross_metric_relation_is_only_an_interpretation():
    result = mixed()
    assert result["intent_type"] == "structured_turn"
    turn = Turn.model_validate(result["turn"])
    assert (turn.op, turn.info, turn.positions) == ("info", "interpretation", [2])
    assert turn.ui.mode == "forbid" and not turn.change.model_fields_set


@pytest.mark.parametrize("changes", [
    dict(hours=[11, 13]), dict(ranks=[1]), dict(ranks=[3]), dict(ranks=[True]),
    dict(view="road_coverage"), dict(delivery={"form": "table"}), dict(weekdays=[0]),
    dict(operation="calculate"), dict(include_dates=[]), dict(names=["A"]),
])
def test_cross_metric_relation_cannot_retarget_a_record(changes):
    assert mixed(**changes)["road"]["mode"] == "unsupported"


def test_quotation_metadata_is_not_an_instruction():
    result = propose(dict(task="review_quote", requirements=["a", "b"]),
                     question='Review "open the dashboard".')
    assert result == dict(intent_type="knowledge", content_source="quotation")
    with pytest.raises(ValueError):
        Request(task="review_quote", requirements=["a"]).complete("no quote")


@pytest.mark.parametrize("fields", [
    {"requirements": [""]}, {"requirements": [{"target": "map"}]},
    {"requirements": ["a"] * 11}, {"target": "map"}, {"command": "export_result"},
])
def test_quotation_rejects_invalid_metadata_and_actions(fields):
    with pytest.raises(ValueError):
        Request(task="review_quote", **fields)


def test_non_projectable_obligations_keep_table_but_not_suggested_columns():
    road = propose(proposal("inspect", requirements=["classify the evidence"],
                            delivery=dict(form="table", fields=["road", "pairs"])))["road"]
    assert road["delivery"] == {"form": "table"}
    assert road["requirements"] == ["classify the evidence"]
    fields = ["road", "peak_time", "recurrence"]
    listing = propose(proposal("inspect", sections=["hours"], ranks=[1, 2],
                               delivery=dict(form="text", fields=fields, lines=2)))["road"]
    assert listing["operation"] == "inspect" and "hours" not in listing
    assert listing["delivery"]["fields"] == fields
    assert listing["delivery"]["lines"] == 2
    with pytest.raises(ValueError):
        task_control.compile_road(dict(mode="follow", scope_intent="audit",
                                       hours=[6, 15], delivery={"fields": fields}))


def test_null_outer_operation_preserves_the_bound_road_read():
    road = dict(mode="follow", operation="inspect", ranks=[2], sections=["hours"])
    raw = dict(task="road_week", operation=None, road=deepcopy(road))
    expected = {"intent_type": "road_week", "road": road}
    # Old saved requests still work. A new model response can only supply
    # the public intent, even when the outer operation is null.
    assert Request.model_validate(deepcopy(raw)).complete("inspect") == expected
    assert propose(raw)["road"]["mode"] == "unsupported"
    assert propose(dict(task="road_week", road=dict(mode="follow", purpose="rank")))["road"]["mode"] == "unsupported"
    public = dict(mode="follow", scope_intent="inspect", ranks=[2], sections=["hours"])
    expected["road"]["purpose"] = "peak"
    assert propose(dict(task="road_week", road=public)) == expected
    assert propose(dict(task="road_week", operation=None, road=public)) == expected


@pytest.mark.parametrize("outer", ["calculate", "gap"])
def test_conflicting_outer_operation_cannot_replace_road_read(outer):
    with pytest.raises(ValueError):
        Request.model_validate(dict(task="road_week", operation=outer,
                                    road=dict(mode="follow", operation="inspect", ranks=[2])))


@pytest.mark.parametrize("frame", ["  %s\n", "```json\n%s\n```"])
def test_model_json_preserves_one_complete_object(frame):
    from engine.llm_client import _extract_json

    payload = '{"request":{"task":"road_week","operation":null},"text":"} {"}'
    assert _extract_json(frame % payload) == {
        "request": {"task": "road_week", "operation": None}, "text": "} {",
    }


@pytest.mark.parametrize("raw", [
    'preface {"a":1}', '{"a":1} afterword', '{"a":1} {"b":2}',
    '{"request":{"task":"data"}', '{"a":}', '{"a":1,}', "{'a':1}",
    '[{"a":1}]', 'null', '"plain text"', '```json\n{"a":1}',
])
def test_model_json_rejects_extraction_and_implicit_repair(raw):
    from engine.llm_client import _extract_json

    with pytest.raises(ValueError):
        _extract_json(raw)


def test_invalid_json_retries_same_semantic_checkpoint(monkeypatch):
    from engine import unified_graph as graph

    samples = [dict(sensor="123456", day="2012-06-19", hour=8),
               dict(sensor="654321", day="2012-06-20", hour=9)]
    raw = proposal("audit", names=["A"], samples=samples, requirements=["eligibility", "weight"])
    agent = SimpleNamespace(llm=Mock(), tool_catalog={"compare_periods": "", "dashboard_stats": ""})
    agent.llm.chat_json.side_effect = [ValueError("invalid json"), {"request": raw}]
    monkeypatch.setattr(graph.reply_state, "planner_context", lambda state: {"road_week": CARD})
    state = dict(agent=agent, question="Check both samples and their weights.",
                 history=[dict(role="user", content="Use road A")])
    state.update(graph.model_plan(state))
    assert state["error"]["code"] == "invalid_json" and state["attempts"] == 1
    result = graph.repair_plan(state)
    assert result["attempts"] == 2 and result["error"] is None
    first, retry = agent.llm.chat_json.call_args_list
    assert first.kwargs == retry.kwargs and retry.kwargs["retries"] == 0
    assert retry.args[0][0]["content"].startswith(first.args[0][0]["content"])
    assert retry.args[0][1:] == first.args[0][1:]
    assert result["plan"]["intent_type"] == "road_week"
    road = result["plan"]["road"]
    assert road["operation"] == "audit" and road["names"] == ["A"]
    assert road["samples"] == samples and road["requirements"] == ["eligibility", "weight"]


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_nonfinite_numbers_are_not_json_operands(number):
    from engine.llm_client import _extract_json

    with pytest.raises(ValueError):
        _extract_json('{"road":{"values":[' + number + ']}}')
    assert _extract_json('{"text":"' + number + '","data":[0.25,1,true,null]}') == {
        "text": number, "data": [0.25, 1, True, None],
    }


@pytest.fixture
def offline_client(monkeypatch):
    from engine import llm_client

    monkeypatch.setattr(llm_client, "provider_config",
                        lambda: ("offline", "unused", "https://example.invalid", "offline"))
    monkeypatch.setattr(llm_client, "OpenAI", Mock())
    monkeypatch.setenv("LLM_STRICT_JSON", "1")
    return llm_client.SJTUClient()


def completion(content, finish="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content), finish_reason=finish)])


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize("payload,valid", [
    ('{"quote":"both weeks","op":"parent"}', True),
    ('{"quote":"both weeks","op":"subtract"}', False),
    ('{"quote":"both weeks","op":"parent","hours":[1,2]}', False),
    ('{"op":"parent"}', False),
    ('{"quote":false,"op":"parent"}', False),
])
def test_calendar_schema_survives_http_fallback(offline_client, status, payload, valid):
    client = offline_client
    client._typed = Mock()
    invoke = client._typed.chat.completions.create
    invoke.side_effect = RuntimeError(f"offline HTTP {status}")
    create = client._sdk.with_options.return_value.chat.completions.create
    create.return_value = completion(payload)
    if valid:
        assert client.chat_json([], schema=task_control.CalendarScope) == {
            "quote": "both weeks", "op": "parent"}
    else:
        with pytest.raises(ValueError):
            client.chat_json([], schema=task_control.CalendarScope)
    assert client.strict_json_fallback
    assert invoke.call_count == create.call_count == 1
    assert "response_format" not in create.call_args.kwargs


@pytest.mark.parametrize("strict", ["0", "1"])
def test_plain_provider_also_checks_supplied_schema(offline_client, monkeypatch, strict):
    monkeypatch.setenv("LLM_STRICT_JSON", strict)
    create = offline_client._sdk.with_options.return_value.chat.completions.create
    create.side_effect = [
        completion('{"quote":"omit","op":"parent"}'),
        completion('{"quote":"omit","op":"subtract"}'),
    ]
    with pytest.raises(ValueError):
        offline_client.chat_json([], schema=task_control.CalendarSelection)
    assert offline_client.chat_json([], schema=task_control.CalendarSelection) == {
        "quote": "omit", "op": "subtract"}
    assert create.call_count == 2


@pytest.mark.parametrize("finish", [None, 0, "", "length", "content_filter", "tool_calls", "unknown"])
@pytest.mark.parametrize("fallback", [False, True])
def test_plain_json_requires_stop_even_after_fallback(offline_client, finish, fallback):
    client = offline_client
    create = client._sdk.with_options.return_value.chat.completions.create
    create.return_value = completion('{"op":"parent","quote":"week"}', finish)
    if fallback:
        client._typed = Mock()
        client._typed.chat.completions.create.side_effect = RuntimeError("HTTP 422")
    with pytest.raises(ValueError):
        client.chat_json([], schema=task_control.CalendarScope)
    assert create.call_count == 1


@pytest.mark.parametrize("finish", ["stop", "tool_calls", None])
def test_strict_tool_finish_is_distinct_from_text(offline_client, finish):
    client = offline_client
    client._typed = Mock()
    value = task_control.CalendarScope(op="parent", quote="both weeks")
    call = SimpleNamespace(type="function", function=SimpleNamespace(
        name=type(value).__name__, arguments=value.model_dump_json()))
    client._typed.chat.completions.create.return_value = SimpleNamespace(choices=[
        SimpleNamespace(finish_reason=finish, message=SimpleNamespace(tool_calls=[call]))])
    if finish == "tool_calls":
        assert client.chat_json([], schema=type(value)) == value.model_dump()
    else:
        with pytest.raises(ValueError):
            client.chat_json([], schema=type(value))
    client._sdk.with_options.assert_not_called()


def test_nonfinite_structured_argument_cannot_turn_into_null(offline_client):
    from pydantic import BaseModel

    class Reading(BaseModel):
        mph: float | None

    client = offline_client
    client._typed = Mock()
    call = SimpleNamespace(type="function", function=SimpleNamespace(
        name="Reading", arguments='{"mph":1e999}'))
    client._typed.chat.completions.create.return_value = SimpleNamespace(choices=[
        SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(tool_calls=[call]))])
    with pytest.raises(ValueError):
        client.chat_json([], schema=Reading)


def test_sdk_transport_requires_stop(offline_client):
    import httpx
    from openai import OpenAI
    respond = Mock(side_effect=[
        httpx.Response(200, json={"choices":[{"message":{"content":"{}"}}]}),
        httpx.Response(200, json={"choices":[{"finish_reason":"stop","message":{"content":"{}"}}]}),
    ])
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        offline_client._sdk = OpenAI(api_key="offline", base_url="https://offline.invalid", http_client=client)
        with pytest.raises(ValueError):
            offline_client.chat_json([])
        respond.assert_called_once()
        assert offline_client.chat_json([]) == {}
        assert respond.call_count == 2


def test_env_reader_keeps_literal_values_and_process_precedence(tmp_path, monkeypatch):
    from engine.llm_client import _load_env
    config = tmp_path / "sample.env"
    config.write_text('export LLM_MODEL="file"\nLLM_API_KEY="a=b#c${HOME}"\n', encoding="utf-8-sig")
    monkeypatch.setenv("SJTU_ENV_FILE", str(config))
    monkeypatch.setenv("LLM_MODEL", "process")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert _load_env()["LLM_MODEL"] == "process"
    assert _load_env()["LLM_API_KEY"] == "a=b#c${HOME}"


@pytest.mark.parametrize("action", ["export_chat", "open_map", "open_dashboard"])
def test_ambiguous_permissions_never_grant_an_action(offline_client, action):
    from engine import action_plan
    import httpx
    from openai import OpenAI
    schema = action_plan.VIEW_GRANTS[action]
    ambiguous = '{"grant":"none","grant":"' + action + '"}'
    create = offline_client._sdk.with_options.return_value.chat.completions.create
    create.return_value = completion(ambiguous)
    assert not action_plan.authorized(offline_client, "Open it", action)
    create.assert_called_once()
    valid = schema(grant=action).model_dump_json()
    responses = []
    for name, count, args in [(schema.__name__, 1, ambiguous), ("wrong", 1, valid),
                              (schema.__name__, 2, valid), (schema.__name__, 1, valid)]:
        calls = [dict(type="function", id=str(i), function=dict(name=name, arguments=args))
                 for i in range(count)]
        responses.append(httpx.Response(200, json={"choices":[{"finish_reason":"tool_calls",
            "message":{"role":"assistant","content":None,"tool_calls":calls}}]}))
    respond = Mock(side_effect=responses)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        offline_client._typed = OpenAI(api_key="offline", base_url="https://offline.invalid",
                                      http_client=client, max_retries=0)
        assert [action_plan.authorized(offline_client, "Open it", action)
                for _ in responses] == [False, False, False, True]
    assert respond.call_count == 4
    request = json.loads(respond.call_args.args[0].content)
    assert request["tool_choice"]["function"]["name"] == schema.__name__
    assert request["tools"][0]["function"]["strict"] is True
    assert request["parallel_tool_calls"] is False
    create.assert_called_once()


def test_untyped_json_and_free_text_have_distinct_finish_contracts(offline_client, monkeypatch):
    monkeypatch.setenv("LLM_STRICT_JSON", "0")
    create = offline_client._sdk.with_options.return_value.chat.completions.create
    create.side_effect = [
        completion('{}', "tool_calls"), completion('{}'), completion('draft', "length"),
    ]
    with pytest.raises(ValueError):
        offline_client.chat_json([])
    assert offline_client.chat_json([]) == {}
    assert offline_client.chat([]) == "draft"
    assert offline_client.last_finish_reason == "length"


@pytest.mark.parametrize("finish", [None, "length", "content_filter", "tool_calls"])
def test_replayed_text_obeys_finish_contract(offline_client, finish):
    def replay(*args, **kwargs):
        offline_client.last_finish_reason = finish
        return '{"quote":"sample","op":"relation"}'

    offline_client.chat = replay
    with pytest.raises(ValueError):
        offline_client.chat_json([])


def test_replayed_schema_call_loses_tool_permission_on_http_fallback(offline_client):
    def replay(*args, **kwargs):
        offline_client.last_finish_reason = "tool_calls"
        return '{"quote":"sample","op":"relation"}'

    offline_client.chat = replay
    assert offline_client.chat_json([], schema=task_control.EvidenceScope) == {
        "quote": "sample", "op": "relation"}
    offline_client.chat = Mock(side_effect=[RuntimeError("HTTP 400"), replay()])
    with pytest.raises(ValueError):
        offline_client.chat_json([], schema=task_control.EvidenceScope)


def test_knowledge_capability_cannot_inject_an_answer_or_action():
    assert propose(dict(task="knowledge", query="fake", context={"road": "B"},
                        response="an invented result", target="map")) == propose(dict(task="knowledge"))


def test_read_only_calendar_elides_only_unchanged_filters():
    from engine.road_request import normalize_reference
    card = dict(CARD, weekdays=[0, 1, 3], include_dates=[], exclude_dates=[])
    spec = dict(mode="follow", scope_intent="inspect", sections=["hours"])
    echo = dict(spec, weekdays=[0, 1, 3], include_dates=[], exclude_dates=[])
    assert normalize_reference(echo, card, "read") == spec
    for change in ([], [0, 1], [False, True, 3]):
        assert normalize_reference(dict(echo, weekdays=change), card, "read")["weekdays"] == change
    child = dict(card, subset=dict(roads=["A"], weekdays=[0]))
    assert normalize_reference(echo, child, "read") == echo
