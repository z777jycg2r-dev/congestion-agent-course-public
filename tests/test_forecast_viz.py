"""Offline checks for the point/score contract, including unequal target sets."""

import json
from datetime import datetime, timedelta
from math import sqrt
from pathlib import Path
from uuid import uuid4

import pytest

from engine.adapters import from_metr_la
from engine.forecast import evaluate_forecast
from engine.schema import CongestionRecord, Dataset
from engine.time_utils import SHANGHAI
from engine.visualizations.forecast import forecast_metrics, forecast_trace, project


@pytest.fixture(scope="module")
def la():
    path = Path(__file__).resolve().parents[1] / "data" / "METR-LA.h5"
    if not path.exists():
        pytest.skip("optional local METR-LA archive")
    return from_metr_la(str(path))


def synthetic(n=100, missing=(), replacements=None):
    start = datetime(2023, 1, 4, 12, 30, tzinfo=SHANGHAI)
    ds = Dataset("LA", "METR-LA", "test", start + timedelta(minutes=n * 15), 15)
    for i in reversed(range(n)):
        if i not in missing:
            ds.add(
                CongestionRecord(
                    "METR-123456",
                    "sample",
                    start + timedelta(minutes=15 * i),
                    (replacements or {}).get(i, 3.0),
                )
            )
    return ds


@pytest.mark.parametrize(
    "minutes,n,expected",
    [
        (15, 538, [(0.5277, 1.4921), (1.5094, 2.6879)]),
        (30, 537, [(0.8722, 2.2576), (1.5011, 2.6780)]),
        (60, 535, [(1.4234, 3.1331), (1.4917, 2.6707)]),
    ],
)
def test_recompute_test_errors(la, minutes, n, expected):
    raw = evaluate_forecast(la, "METR-717462", trace_horizon=minutes)
    v = project(raw, minutes)
    assert v["scope"]["calibration"] == "full_28_days"
    assert v["summary"] == dict(n_train=1612, n_val=537, n_test=539)
    points = v["datasets"]["points"]
    assert len(points) == n
    for i, row in enumerate(points):
        origin = datetime.fromisoformat(row["origin_time"])
        assert origin == datetime(2012, 4, 16) + timedelta(minutes=(2149 + i) * 15)
        assert datetime.fromisoformat(row["target_time"]) == origin + timedelta(
            minutes=minutes
        )
    metrics = project(raw, minutes, kind="forecast_metrics")
    assert "points" not in metrics["datasets"]
    for score, (mae, rmse) in zip(
        [m for m in metrics["datasets"]["metrics"] if m["horizon_min"] == minutes],
        expected,
        strict=True,
    ):
        method = score["method"]
        errors = [abs(row[method] - row["observed"]) for row in points]
        assert errors == [row[method + "_abs_error"] for row in points]
        assert score["mae"] == pytest.approx(sum(errors) / n)
        assert score["rmse"] == pytest.approx(sqrt(sum(e**2 for e in errors) / n))
        assert raw["horizons"][f"{minutes}min"][method] == dict(MAE=mae, RMSE=rmse, n=n)
        assert score["same_sample"] and score["common_n"] == n
    assert len(json.dumps(v, allow_nan=False, separators=(",", ":"))) < 150 * 1024


def test_source_clock_and_real_gaps(la):
    v = forecast_trace(la, "717462")
    row = next(
        x for x in v["datasets"]["points"] if x["target_time"] == "2012-05-11T20:00"
    )
    assert row["origin_time"] == "2012-05-11T19:45"
    assert row["train_n"] == 2
    assert [
        row[k]
        for k in (
            "observed",
            "persistent",
            "hist_mean",
            "persistent_abs_error",
            "hist_mean_abs_error",
        )
    ] == pytest.approx([1.301, 9.078, 9.51, 7.777, 8.209])
    scores = forecast_metrics(la, "METR-767573")["datasets"]["metrics"]
    assert [s["n"] for s in scores[:2]] == [504, 506]
    assert not scores[0]["same_sample"]


def test_missing_target_is_not_a_missing_prediction():
    ds = synthetic(missing={81}, replacements={85: float("nan")})
    v = forecast_trace(ds, "123456")
    p = v["datasets"]["points"]
    assert p[0]["observed"] is None and p[0]["observed_reason"] == "no_observation"
    assert p[0]["persistent"] == 3 and p[0]["persistent_abs_error"] is None
    assert p[1]["persistent"] is None and p[1]["persistent_reason"] == "no_origin"
    assert p[2]["persistent_abs_error"] == 0
    assert p[2]["train_n"] == 0 and p[2]["hist_mean_reason"] == "no_training_match"
    m = v["datasets"]["metrics"]
    assert m[0]["mae"] == m[0]["rmse"] == 0 and m[0]["n"] == 15
    assert m[1]["mae"] is m[1]["rmse"] is None and m[1]["n"] == 0
    json.dumps(v, allow_nan=False)


def test_equal_counts_do_not_guarantee_equal_samples():
    # 1000 slots, test starts at 800. Target 802 has no training match, 804 has no origin.
    ds = synthetic(1000, missing={802 - 672, 803})
    d = forecast_trace(ds, "123456")["datasets"]
    a, b = d["metrics"][:2]
    assert a["n"] == b["n"] == 197 and a["common_n"] == 196
    assert not a["same_sample"] and not b["same_sample"]
    assert d["points"][1]["hist_mean"] is None
    assert d["points"][3]["hist_mean"] == 3


def test_history_never_uses_validation_or_test_values():
    # For target 2700 the 2028 slot is in validation, 1356 and 684 are in training.
    ds = synthetic(
        3000, replacements={12: 2, 684: 3, 1356: 4, 2028: 10, 2699: 8, 2700: 9}
    )
    point = forecast_trace(ds, "123456")["datasets"]["points"][299]
    assert point["train_n"] == 3 and point["hist_mean"] == 3
    assert point["persistent"] == 8 and point["observed"] == 9


def test_no_invented_trace_or_cross_horizon_reuse():
    ds = synthetic()
    raw = evaluate_forecast(ds, "METR-123456")
    assert "points" not in raw
    with pytest.raises(ValueError):
        project(raw)
    raw = evaluate_forecast(ds, "METR-123456", trace_horizon=30)
    with pytest.raises(ValueError):
        project(raw, 15)
    project(raw, 30)["datasets"]["points"].clear()
    assert raw["points"]
    with pytest.raises(ValueError):
        evaluate_forecast(ds, "METR-123456", (17,))
    with pytest.raises(ValueError):
        forecast_trace(synthetic(49), "123456")
    ds.source = "other"
    with pytest.raises(ValueError):
        forecast_metrics(ds, "123456")


@pytest.mark.parametrize(
    "sensor,horizon",
    [
        ("000000", 15),
        ("123456", True),
        ("123456", 15.0),
        ("123456", 45),
        ("123456<script>", 30),
    ],
)
def test_reject_unsupported_scope(sensor, horizon):
    with pytest.raises(ValueError):
        forecast_trace(synthetic(), sensor, horizon)


def test_selected_baseline_without_visualization(la, monkeypatch):
    from unittest.mock import Mock

    from engine.agent import TrafficAgent
    from engine.visualizations import attach

    monkeypatch.setenv("TCA_VISUALIZATIONS", "1")
    model = Mock(spec=["chat_json"])
    agent = TrafficAgent(la, llm=model)
    session_id = uuid4().hex
    model.chat_json.return_value = {"request": dict(
        task="forecast", road_id="717462", horizon_min=15, model_version="hist_mean", view="none"
    )}
    out = agent.answer("用历史同槽均值给717462做15分钟回测，只看误差，不用画图。", session_id=session_id)
    assert out["trace"]["decision"]["route"] == "forecast"
    assert out["result"]["model_version"] == "hist_mean"
    assert out["result"]["test_error"] == dict(MAE=1.5094, RMSE=2.6879, n=538)
    assert out["answer"].count("MAE") == 1 and "1.5094" in out["answer"] and "2.6879" in out["answer"]
    assert "persistent" not in out["answer"] and "0.5277" not in out["answer"]
    payload = {"result_id": out["result_id"]}
    attach(payload, out, la, {})
    assert not payload.get("visualizations") and "viz_status" not in payload
    assert not out.get("actions")
    model.chat_json.return_value = {"request": dict(task="forecast", horizon_min=60, view="none")}
    follow = agent.answer("改成一小时，还是只要误差。", session_id=session_id)
    assert follow["result"]["road_id"] == "METR-717462"
    assert follow["result"]["model_version"] == "hist_mean"
    assert follow["result"]["test_error"] == dict(MAE=1.4917, RMSE=2.6707, n=535)
    assert follow["_forecast_view"] == "none" and not follow.get("actions")


def test_forecast_text_only_does_not_duplicate_scores_or_hide_normal_charts():
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not installed")
    html = (Path(__file__).resolve().parents[1] / "static/index.html").read_text(encoding="utf-8")
    script = html[html.index("function renderResult("):html.index("function gColor(")]
    script += html[html.index("function addA("):html.index("function addErr(")]
    subprocess.run([node, "-"], input=script + r"""
const assert = require('node:assert/strict');
const LANG='zh', LANG_MODE='auto', SESSION_ID='test', EXPORTS=[], EXPORT_Q=[], HISTORY=[];
let REPLAY=false, lastSave, mounts=0;
const PENDING_Q='backtest', PENDING_DQ='', chat={}, ac={querySelector:()=>({after(){}})};
const document={body:{classList:{add(){}}},getElementById:()=>null,createElement:()=>({dataset:{}})};
const window={TCAViz:{mount(){mounts++}}}, TCAViz=window.TCAViz;
const addMsg=()=>({querySelector:()=>ac,closest:()=>null}), initMaps=()=>{}, persistTurn=()=>{};
const rich=String, esc=String, L=String, threadLabel=s=>s, num=(n,d)=>n.toFixed(d);
const mapLinkHTML=()=>'', evdTags=()=>'', evidencePanel=()=>'', procPanel=()=>'';
for (const method of ['hist_mean','persistent']) {
  const d={tool:'predict_traffic', via:'forecast', answer:'MAE 1.5094 · RMSE 2.6879 · n=538',
    trace:{intent_plan:{params:{view:'none'}}}, result:{model_version:method,horizon_min:15,
      test_error:{MAE:1.5094,RMSE:2.6879,n:538}}};
  const original=JSON.stringify(d);
  for (REPLAY of [false,true]) {
    addA(d);
    assert.equal(ac.innerHTML.split('MAE').length,2);
    assert.ok(ac.innerHTML.includes(d.answer));
    assert.doesNotMatch(ac.innerHTML,/LibCity|class="kpi"/);
    assert.match(ac.innerHTML,/data-kind="json"/);
    assert.equal(JSON.stringify(EXPORTS.at(-1)),original);
  }
  for (const view of [undefined,'forecast_metrics','forecast_trace']) {
    const before=mounts;
    addA({...d,trace:{intent_plan:{params:{view}}},visualizations:[{}]});
    assert.equal(mounts,before+1);
    assert.match(ac.innerHTML,/class="kpi"/);
    assert.ok(ac.innerHTML.includes(method==='hist_mean'?'历史均值':'持续值'));
  }
}
const point={tool:'historical_forecast',result_id:'same',answer:'Explanation',
  result:{available:true,scope:{metric_version:'TCA-207-P85-v1',sensor:'716339',
    issued_at:'2012-06-12T17:15',horizon_minutes:60},target_bucket_end:'2012-06-12T18:15',
    predicted_mean_mph:9.46,predicted_relative_loss_percent:87.01}};
for (REPLAY of [false,true]) {
  for (const view of ['none','card']) {
    addA({...point,trace:{query_executed:false,view}});
    assert.equal(ac.innerHTML.includes('class="kpi"'),view==='card');
    assert.ok(ac.innerHTML.includes(point.answer));
    assert.equal(EXPORTS.at(-1).result_id,point.result_id);
  }
}
""", text=True, check=True, timeout=10)


def test_follow_up_binds_backtest_to_both_writer_and_reviewer(la, monkeypatch):
    from unittest.mock import Mock

    from engine import knowledge, tools
    from engine.agent import TrafficAgent

    model = Mock(spec=["chat_json"])
    agent = TrafficAgent(la, llm=model)
    session_id = uuid4().hex
    model.chat_json.side_effect = [
        {"request": dict(task="forecast", road_id="717462", horizon_min=30)},
        {"request": dict(task="forecast", horizon_min=60)},
        {"request": dict(task="knowledge")},
        {"sources": ["forecast_metrics"], "answer": "这里指论文中的误差。", "compact": True},
        {"supported": True},
    ]
    first = agent.answer("给717462做半小时回测。", session_id=session_id)
    assert first["result"]["model_version"] == "persistent"
    assert first["result"]["test_error"] == dict(MAE=0.8722, RMSE=2.2576, n=537)
    previous = agent.answer("那一小时呢？", session_id=session_id)
    assert previous["result"]["model_version"] == "persistent"
    assert previous["result"]["test_error"] == dict(MAE=1.4234, RMSE=3.1331, n=535)
    evaluate = Mock(side_effect=AssertionError("unexpected backtest"))
    monkeypatch.setattr(tools, "evaluate_forecast", evaluate)
    out = agent.answer("上面说的 MAE 是啥？别再算一次。", session_id=session_id)
    evaluate.assert_not_called()
    assert not out["trace"]["query_executed"] and not out.get("actions")
    assert out["trace"]["source_result_id"] == previous["result_id"]
    obs = out["trace"]["observation"]
    assert obs["record"] == "predict_traffic" and obs["unit"] == "score_point"
    assert obs["sensor"] == "717462" and obs["horizon_min"] == 60
    assert obs["model_version"] == "persistent" and obs["test_error"] == previous["result"]["test_error"]
    writer, reviewer = [json.loads(c.args[0][1]["content"]) for c in model.chat_json.call_args_list[-2:]]
    assert writer["observation"] == reviewer["observation"] == obs
    assert writer["cards"]["forecast_metrics"] == reviewer["evidence"]["forecast_metrics"]
    assert "论文" not in out["answer"] and "平均绝对误差" in out["answer"]
    assert out["result"]["citations"] == [{"id": "forecast_metrics", "href": "/knowledge/source?id=forecast_metrics"}]
    assert "def _score" in knowledge.source("forecast_metrics")
    assert agent.session_snapshot(session_id)["last"]["result_id"] == previous["result_id"]


@pytest.mark.parametrize("lang,question", [
    ("en", "What does that RMSE mean?"), ("vi", "MAE ở trên là gì?"),
])
def test_local_metric_source_survives_a_missing_draft(la, lang, question):
    from engine import grounded, knowledge, tools

    result = tools.predict_traffic(la, "METR-767573", 15, "hist_mean")
    last = dict(tool="predict_traffic", result_id="bound", result=result)
    out = knowledge.answer(question, lang=lang, last=last, contextual=True)
    assert out["trace"]["observation"]["test_error"]["n"] == 506
    assert out["trace"]["observation"]["model_version"] == "hist_mean"
    assert knowledge.BACKTEST["i18n"][lang][1] in out["answer"]
    assert "DCRNN" not in out["answer"]
    assert grounded.observation_scope(dict(last, displayed_result_id="other")) is None
    assert grounded.observation_scope(dict(last, pending_scope={"metric": "speed"})) is None
    assert grounded.observation_scope(dict(last, result=dict(result, model_version="persistent"))) is None
    assert grounded.observation_scope(dict(last, result=dict(result, test_error={}))) is None


@pytest.mark.parametrize("quote", ["missing", "invented", "local"])
def test_backtest_can_only_publish_its_own_method_even_if_reviewer_errs(la, quote):
    from unittest.mock import Mock

    from engine import grounded, knowledge, tools

    result = tools.predict_traffic(la, "METR-717462", 60, "persistent")
    last = dict(tool="predict_traffic", result_id="bound", result=result)
    wrong = "这里指 DCRNN 论文报告的误差，与本站无关。"
    method = knowledge.BACKTEST["i18n"]["zh"][1]
    excerpt = grounded._sentences(method)[0]
    model = Mock(spec=["chat_json"])
    draft = dict(sources=["forecast_metrics"], compact=True, answer=wrong)
    if quote != "missing":
        draft.update(quotes=[excerpt if quote == "local" else wrong], measure="")
    model.chat_json.side_effect = [draft, {"supported": True, "unstated_assumptions": []}]
    out = knowledge.answer("上面说的 MAE 是啥？别再算一次。", last=last, llm=model, contextual=True)
    assert excerpt in out["answer"] and wrong not in out["answer"] and "DCRNN" not in out["answer"]
    assert out["trace"]["source_result_id"] == "bound" and not out["trace"]["query_executed"]
    assert out["result"]["observation"]["test_error"] == result["test_error"]
    assert out["result"]["passages"]["forecast_metrics"] == method
    assert knowledge.BACKTEST["href"] in out["answer"] and not out.get("actions")
    payload = json.loads(model.chat_json.call_args_list[0].args[0][1]["content"])
    assert list(payload["cards"]) == ["forecast_metrics"]
    if quote == "local":
        assert out["trace"]["publication"] == "verified"
        assert json.loads(model.chat_json.call_args.args[0][1]["content"])["answer"] == excerpt
        assert method not in out["answer"]
    else:
        assert out["trace"]["publication"] == "invalid_citation"
        assert out["synth_via"] == "verified-card-fallback"


@pytest.mark.parametrize("minutes,n,mae,wins", [
    (15,485300,3.175119,199), (30,481300,4.038463,196), (60,475566,5.040173,114)])
def test_207_holdout_reproduction(la, minutes, n, mae, wins):
    from engine.forecast import tree_backtest
    out = tree_backtest(la, minutes)
    assert "training weeks" in out["baselines"]["seasonal"]
    assert out["p85"]["n"] == out["mph"]["n"] == n
    assert out["p85"]["mae"]["tree"] == pytest.approx(mae, abs=1e-6)
    assert out["p85"]["tree_wins"] == wins
    assert out["scope"]["sites"] == 207
    if minutes == 30:
        tree, = [v for v in out["alerts"] if v["model"] == "tree"]
        assert (tree["hit"],tree["missed"],tree["false_alarms"]) == (1373,9298,551)
        assert tree["recall"] == pytest.approx(100*1373/10671)


def test_207_forecast_point_scope(la):
    from engine.forecast import tree_backtest
    point = tree_backtest(la, 30, "717462", "2012-06-20T18:00")
    assert point["target_bucket_end"] == "2012-06-20T18:30"
    assert point["predicted_mean_mph"] == pytest.approx(9.49404, abs=1e-5)
    assert point["predicted_relative_loss_percent"] == pytest.approx(84.96109, abs=1e-5)
    assert "actual" not in point
    for sid, start in [("717462", None), (None,"2012-06-20T18:00"), ("763995","2012-06-14"),
                       ("717462","2012-06-20T18:05"),
                       ("717462","2012-06-20T18:00Z")]:
        with pytest.raises(ValueError):
            tree_backtest(la, 30, sid, start)
    for sensor, time in [("717462","2012-06-27T23:45"), ("999999","2012-06-20T18:00"),
                         ("717462","2012-05-31T00:00"), ("717804","2012-05-31T00:15")]:
        assert not tree_backtest(la, 30, sensor, time)["available"]
    assert tree_backtest(la, 60, "763995", "2012-06-14T00:00")["available"]


@pytest.fixture
def forecast_model(la, monkeypatch, tmp_path):
    from unittest.mock import Mock

    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_deepseek import ChatDeepSeek

    from engine import forecast
    from engine.agent import TrafficAgent

    monkeypatch.setenv("SESSION_DB", str(tmp_path / "forecast.sqlite"))
    monkeypatch.setattr("socket.socket.connect", Mock(side_effect=AssertionError("offline")))
    lookup = Mock(wraps=forecast.tree_backtest)
    monkeypatch.setattr(forecast, "tree_backtest", lookup)
    generate = Mock()
    monkeypatch.setattr(ChatDeepSeek, "_generate", generate)
    agent = TrafficAgent(la, llm=Mock(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid"))

    def reply(text, *calls):
        msg = AIMessage(content=text, tool_calls=list(calls))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    return agent, lookup, generate, reply


def test_forecast_reuse_and_invalid_issue_on_same_thread(la, forecast_model):
    import agent_web

    agent, lookup, generate, reply = forecast_model
    sid = uuid4().hex

    def ask(question, name, args, ref=None):
        generate.reset_mock()
        generate.side_effect = [
            reply("", dict(name=name, id=uuid4().hex, args=args)), reply("Done."),
            reply('{"supported":true,"unstated_assumptions":[]}'),
        ]
        return agent_web._ask_graph(agent, question, sid, "en", "manual", ref)

    graph = agent_web._web_graph(agent)
    try:
        args = dict(horizon_min=60, sensor="716339", issued_at="2012-06-12T17:15")
        first = ask("Show the one-hour forecast.", "historical_forecast", args)
        rid = first["result_id"]
        assert first["trace"]["view"] == "card" and first["result"]["available"]
        tools = {t["function"]["name"]: t["function"]["parameters"]["properties"]
                 for t in generate.call_args_list[0].kwargs["tools"]}
        assert "15-minute" in tools["historical_forecast"]["issued_at"]["description"]
        assert set(tools["reuse_result"]["view"]["enum"]) == {"card", "none"}
        # No tool call: the checker and editor still need the same constraints as the planner.
        generate.reset_mock()
        generate.side_effect = [
            reply("Không thể xác định điều kiện."),
            reply('{"supported":false,"unstated_assumptions":["Check the permitted input times."]}'),
            reply("Không hỗ trợ 17:17 vì thời điểm dự báo phải cách nhau 15 phút."),
            reply('{"supported":true,"unstated_assumptions":[]}'),
        ]
        follow = agent_web._ask_graph(agent, "Đổi sang 17:17 được không? Không làm tròn.",
                                       sid, "vi", "manual", rid)
        assert not follow["trace"]["tool_calls"] and not follow["trace"]["query_executed"]
        assert not follow["actions"] and not follow["result"] and "result_id" not in follow
        edit = json.loads(generate.call_args_list[2].args[0][-1].content)
        for index in (1, 3):
            body = generate.call_args_list[index].args[0][-1].content
            context = json.loads(body.split("<context>")[1].split("</context>")[0])
            assert context == edit["evidence"] and not context["current"]
            contracts = context["tool_contracts"]
            assert set(contracts) == set(tools)
            assert contracts["historical_forecast"]["parameters"]["properties"] == tools["historical_forecast"]
            assert "runtime" not in tools["historical_forecast"]
        assert graph.get_state({"configurable": {"thread_id": sid}}).values["active_result_id"] == rid
        for question, params, view in [
            ("Explain the original values without a chart.", {}, "none"),
            ("Show the same card again.", {"view": "card"}, "card"),
        ]:
            reused = ask(question, "reuse_result", params, rid)
            assert reused["trace"]["view"] == view and not reused["trace"]["query_executed"]
            assert reused["result_id"] == rid and reused["result"] == first["result"]
            assert reused["filters"] == first["filters"] and not reused["actions"]

        bad = dict(args, issued_at="2012-06-12T17:17")
        out = ask("What about 17:17? Do not round.", "historical_forecast", bad, rid)
        error, = out["trace"]["evidence"]
        assert error["status"] == "error" and error["artifact"] is None
        assert error["content"] == generate.call_args_list[1].args[0][-1].content
        assert "issued_at" in error["content"] and "15-minute" in error["content"]
        assert bad["issued_at"] not in error["content"] and "Please fix" not in error["content"]
        review = generate.call_args_list[-1].args[0][-1].content
        reviewed = json.loads(review.split("<context>")[1].split("</context>")[0])
        assert "17:17" in reviewed["question"] and reviewed["current"] == {}
        assert reviewed["tool_errors"] == [{"tool":"historical_forecast", "error":error["content"]}]
        assert "00|15|30|45" in error["content"]
        assert not out.get("result_id") and not out["result"] and not out["trace"]["query_executed"]
        # No previous result in this second thread. The reviewer and the editor both need the failed constraint.
        sid = uuid4().hex
        generate.reset_mock()
        generate.side_effect = [
            reply("", dict(name="historical_forecast", id="bad", args=bad)),
            reply("Only 17:15 is available."),
            reply('{"supported":false,"unstated_assumptions":["Unsupported substitute."]}'),
            reply("17:17 is not a 15-minute boundary."),
            reply('{"supported":true,"unstated_assumptions":[]}'),
        ]
        first_bad = agent_web._ask_graph(agent, "Does 17:17 work?", sid, "en", "manual")
        assert not first_bad.get("result_id") and first_bad["trace"]["delivery"]["repaired"]
        assert first_bad["trace"]["delivery"]["evidence_ids"] == []
        edit = json.loads(generate.call_args_list[3].args[0][-1].content)
        for index in (2,4):
            body = generate.call_args_list[index].args[0][-1].content
            context = json.loads(body.split("<context>")[1].split("</context>")[0])
            assert context == edit["evidence"] and not context["current"]
            assert context["tool_errors"] == reviewed["tool_errors"]
        lookup.assert_called_once_with(la, 60, args["sensor"], args["issued_at"])
    finally:
        graph.checkpointer.conn.close()
        agent_web._web_graph.cache_clear()


@pytest.mark.parametrize("accepted", [True, False], ids=["repaired", "rejected-twice"])
def test_b3_forecast_followup_review(la, forecast_model, request, accepted):
    import agent_web
    from engine.grounded import ScopeVerdict

    agent, lookup, generate, reply = forecast_model
    agent.llm.model = "deepseek-flash"
    graph = agent_web._web_graph(agent)
    request.addfinalizer(agent_web._web_graph.cache_clear)
    request.addfinalizer(graph.checkpointer.conn.close)
    sid = uuid4().hex
    config = {"configurable": {"thread_id": sid}}
    approved = ScopeVerdict(supported=True, unstated_assumptions=[]).model_dump_json()
    args = dict(sensor="716339", issued_at="2012-06-12T17:15", horizon_min=60)
    generate.side_effect = [
        reply("", dict(name="historical_forecast", id="forecast", args=args)),
        reply("Giờ dự báo là 18:15 ngày 12/06/2012, tốc độ dự báo 9,46 mph."),
        reply(approved),
        reply("The unrounded relative slowdown on that card was 87.00537872314453%."),
        reply(approved),
    ]
    first = agent_web._ask_graph(
        agent, "Cho tôi xem thẻ dự báo lịch sử cho trạm 716339, phát lúc 17:15 ngày 12/06/2012, "
        "dự báo trước 60 phút. Ghi rõ giờ dự báo và tốc độ.", sid, "vi", "manual",
    )
    rid = first["result_id"]
    assert first["result"]["available"] and first["trace"]["query_executed"]
    agent_web._ask_graph(
        agent, "What was the unrounded relative slowdown on that card? One sentence only. "
        "No new chart or lookup.", sid, "en", "manual", rid,
    )
    before = graph.get_state(config).values
    assert before["active_result_id"] == rid

    # public10/B3: inject the actual published out.answer (also after.last) as the draft.
    question = ("Vẫn trạm đó, cùng ngày, trước 60 phút. Đổi giờ phát sang 17:17 được không? "
                "Đừng tự làm tròn, nếu không có thì nói ngắn gọn lý do.")
    draft = ("Không thể xác nhận: dữ liệu không nêu quy tắc giờ phát phải nằm trên mốc 15 phút, "
             "nên không có cơ sở để nói 17:17 là giờ phát không hợp lệ.")
    revision = ("Không thể phát lúc 17:17 vì giờ phát phải nằm trên mốc 15 phút (:00, :15, :30, :45)."
                if accepted else "Không có quy định về giờ phát nên có thể dùng 17:17.")
    reason = "The issued_at contract explicitly requires 15-minute boundaries."
    rejected = ScopeVerdict(supported=False, unstated_assumptions=[reason]).model_dump_json()
    generate.reset_mock()
    generate.side_effect = [reply(draft), reply(rejected), reply(revision), reply(approved if accepted else rejected)]
    if accepted:
        out = agent_web._ask_graph(agent, question, sid, "vi", "manual", rid)
        assert out["answer"] == revision
        assert not out["result"] and not out["actions"] and "result_id" not in out
        trace = out["trace"]
        assert not trace["tool_calls"] and not trace["query_executed"] and not trace["evidence"]
        delivery = trace["delivery"]
        assert delivery["repaired"] and [c["grounded"] for c in delivery["checks"]] == [False, True]
        assert not delivery["published_messages"] and not delivery["evidence_ids"]
    else:
        with pytest.raises(ValueError) as error:
            agent_web._ask_graph(agent, question, sid, "vi", "manual", rid)
        assert str(error.value) == "unverified_delivery"

    after = graph.get_state(config).values
    assert after["active_result_id"] == rid and after["result_refs"] == before["result_refs"]
    if accepted:
        assert [m.text for m in after["messages"][len(before["messages"]):]] == [question, revision]
    else:
        assert after["messages"] == before["messages"]
    lookup.assert_called_once_with(la, 60, args["sensor"], args["issued_at"])
    planner, review, editor, recheck = generate.call_args_list
    assert not editor.kwargs.get("tools")
    edit = json.loads(editor.args[0][-1].content)
    assert edit["draft"] == draft and edit["question"] == question and edit["discrepancy"] == reason
    evidence = edit["evidence"]
    assert not evidence["current"] and not evidence["tool_errors"]
    assert evidence["previous_observations"] == {"forecast": first["trace"]["evidence"][0]["content"]}
    contract = next(t["function"] for t in planner.kwargs["tools"] if t["function"]["name"] == "historical_forecast")
    assert evidence["tool_contracts"] == {t["function"]["name"]: t["function"] for t in planner.kwargs["tools"]}
    assert "15-minute" in contract["parameters"]["properties"]["issued_at"]["description"]
    for call, candidate in ((review, draft), (recheck, revision)):
        body = call.args[0][-1].content
        assert body.split("<output>")[1].split("</output>")[0].strip() == candidate
        assert json.loads(body.split("<context>")[1].split("</context>")[0]) == evidence


def test_forecast_issue_schema_preserves_exact_quarter_hours():
    from pydantic import ValidationError
    from agent_web import historical_forecast

    validate = historical_forecast.tool_call_schema.model_validate
    assert validate({"horizon_min": 30}).issued_at is None
    for minute in range(60):
        issue = f"2012-06-12T17:{minute:02d}"
        args = dict(sensor="716339", horizon_min=60, issued_at=issue)
        if minute % 15:
            with pytest.raises(ValidationError, match="issued_at"):
                validate(args)
        else:
            assert validate(args).issued_at == issue


@pytest.mark.parametrize("tool", ["predict_traffic", "detect_anomalies"])
def test_sampled_tools_bind_bare_id_to_same_sample(la, tool):
    import agent_web
    from types import SimpleNamespace
    from pydantic import ValidationError
    runtime = SimpleNamespace(context={"agent":agent_web.TrafficAgent(la, llm=None)})
    run = getattr(agent_web, tool).func
    bare, record = run(runtime, road_id="773062")
    prefixed, _ = run(runtime, road_id="METR-773062")
    assert bare["road_id"] == prefixed["road_id"] == "METR-773062"
    if tool == "detect_anomalies":
        assert (bare["n_w1_records"], bare["n_anomalies"], bare["anomaly_rate"]) == (672, 6, .0089)
    else:
        assert bare["metrics"] == prefixed["metrics"] and bare["metrics"]
    with pytest.raises(ValidationError):
        run(runtime, road_id="999999")
