"""Contract and graph tests. No network and no model judge."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import result_tools as rt
from engine.unified_graph import run_unified


def previous():
    return dict(tool="compare_periods", result_id="server-card", result=dict(
        n_ranked=3, ranking_top=[dict(road_id=k, delta_c=v)
                                for k, v in zip("ABC", [0.3, 0.1, -0.01])],
        absolute_top=[dict(road_id="B", mean_c_w1=4.2)]))


def read(**params):
    return dict(intent_type="query_tool", tool="analyze_result", params=params, confidence=.96)


def agent_for(*plans):
    a = SimpleNamespace(llm=Mock(), _history=lambda: [], _last_get=previous,
                        _signals=lambda q:{}, describe_data=lambda:"test",
                        _local=SimpleNamespace(action_context=None), tool_catalog={})
    a.llm.chat_json.side_effect = plans
    a._unified_dispatch = Mock(return_value=dict(result={},trace={},tool="general"))
    return a


def test_server_data_and_graph_repair():
    a = agent_for(ValueError("invalid json"), read(view="change",op="gap",positions=[3,1]))
    out = run_unified(a, "Compare ranks 3 and 1")
    assert out["via"] == "result-analysis"
    assert out["result"]["gap"] == .31
    assert out["result_id"] == "server-card"
    assert out["trace"]["graph_nodes"] == [
        "load_context","model_plan","validate","repair_plan","validate","read_result","present","publish"]
    assert out["trace"]["steps"][1]["error"] == "invalid_json"
    assert out["trace"]["model_judged"]
    a._unified_dispatch.assert_not_called()


@pytest.mark.parametrize("bad",[
    dict(view="change",op="pick",positions=[0]),
    dict(view="change",op="pick",positions=[True]),
    dict(view="change",op="pick",positions=[4]),
    dict(view="days",op="pick",positions=[1]),
    dict(view="change",op="gap",positions=[1,1]),
    dict(view="change",op="pick",positions=[1],source_result_id="foreign"),
    dict(view="change",op="pick",positions=[1],value=8),
    dict(view="change",op="max",positions=[2]),
    dict(view="change",op="pick",positions=["1"]),
])
def test_invalid_read_rejected(bad):
    with pytest.raises(ValueError):
        rt.validate(bad,rt.project(previous()))


def test_cross_session_and_filter_isolation():
    plan = read(view="change",op="pick",positions=[1])
    for question,context in [("换成5月14号",None), ("第一名",dict(result_id="foreign"))]:
        a = agent_for(plan,plan)
        a._local.action_context = context
        out = run_unified(a,question)
        assert "read_result" not in out["trace"]["graph_nodes"]


def test_read_does_not_modify_source_and_missing_is_not_zero():
    prev = previous()
    prev["result"]["ranking_top"][1]["delta_c"] = None
    original = deepcopy(prev)
    a = agent_for(read(view="change",op="gap",positions=[1,2]))
    a._last_get = lambda:prev
    out = run_unified(a,"前两名差多少")
    assert out["result"]["needs_user"] and "gap" not in out["result"]
    assert prev == original


def test_partial_table_rejects_population_claims():
    prev = previous()
    prev["result"]["n_ranked"] = 9
    assert "change" not in rt.project(prev)


def test_rank_evidence_and_extrema():
    views = dict(hours=[{"label":str(i),"value":i} for i in range(12)])
    args = dict(op="gap",view="hours",positions=[3,4])
    with pytest.raises(ValueError):
        rt.bind(args,views,"第二和第三名差多少")
    spec = rt.bind(args,views,"最快和最慢的速度差多少")
    assert spec.op=="spread"
    assert rt.render(spec,rt.compute(spec,views),"zh")[1] == 11


def test_composition_never_fills_rows_from_previous_query():
    from engine.unified_graph import execute

    a = agent_for()
    a._unified_dispatch.return_value = dict(
        tool="dashboard_stats", trace={"query_executed": True},
        result={"ranked_days": [{"date": "2012-05-13", "mean": 31.5}]})
    state = dict(agent=a, plan={"analysis":dict(op="gap", view="change", positions=[1,2])},
                 last=previous(), question="compare the first two",
                 validated={"intent_type":"query_tool"})
    out = execute(state)
    assert "messages" not in out
    assert out["output"]["trace"]["analysis_status"] == "unavailable"


def test_server_injects_views_and_lang():
    schema = rt.analyze_result.tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == {"request"}


def test_rank_operands_carried_across_date_filter_but_not_a_new_task():
    new = {"days": [{"value": 56.8}, {"value": 57.0}, {"value": 57.3}]}
    old = dict(view="days", op="gap", positions=[1,3], gap=1.1)
    request = rt.derive_request(None, new, "如果换成4月呢？", old)
    assert request == dict(view="days", op="gap", positions=[1,3])
    assert rt.derive_request(None, new, "重新查询4月的逐日均速", old) is None
    assert rt.derive_request(None, {"hours":[]}, "换成4月", old) is None


def test_fixed_period_followup_keeps_original_card_id():
    plan = dict(intent_type="query_tool",tool="compare_periods",params={},
                analysis={"view":"level","op":"pick","positions":[1]},confidence=.99)
    a = agent_for(plan)
    out = run_unified(a, "再看看当周指数第一名")
    assert out["result"]["source_result_id"] == "server-card"
    assert out["result"]["view"] == "level" and not out["trace"]["query_executed"]
    a._unified_dispatch.assert_not_called()
