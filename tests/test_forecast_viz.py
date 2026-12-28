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
        (15, 538, [(0.5374, 1.4706), (1.5024, 2.6618)]),
        (30, 537, [(0.8767, 2.2295), (1.4942, 2.6520)]),
        (60, 535, [(1.4273, 3.1022), (1.4850, 2.6447)]),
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
    ] == pytest.approx([1.367, 8.937, 9.44, 7.57, 8.073])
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
    assert out["result"]["test_error"] == dict(MAE=1.5024, RMSE=2.6618, n=538)
    assert out["answer"].count("MAE") == 1 and "1.5024" in out["answer"] and "2.6618" in out["answer"]
    assert "persistent" not in out["answer"] and "0.5374" not in out["answer"]
    payload = {"result_id": out["result_id"]}
    attach(payload, out, la, {})
    assert not payload.get("visualizations") and "viz_status" not in payload
    assert not out.get("actions")
    model.chat_json.return_value = {"request": dict(task="forecast", horizon_min=60, view="none")}
    follow = agent.answer("改成一小时，还是只要误差。", session_id=session_id)
    assert follow["result"]["road_id"] == "METR-717462"
    assert follow["result"]["model_version"] == "hist_mean"
    assert follow["result"]["test_error"] == dict(MAE=1.485, RMSE=2.6447, n=535)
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
  const d={tool:'predict_traffic', via:'forecast', answer:'MAE 1.5024 · RMSE 2.6618 · n=538',
    trace:{intent_plan:{params:{view:'none'}}}, result:{model_version:method,horizon_min:15,
      test_error:{MAE:1.5024,RMSE:2.6618,n:538}}};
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
    assert first["result"]["test_error"] == dict(MAE=0.8767, RMSE=2.2295, n=537)
    previous = agent.answer("那一小时呢？", session_id=session_id)
    assert previous["result"]["model_version"] == "persistent"
    assert previous["result"]["test_error"] == dict(MAE=1.4273, RMSE=3.1022, n=535)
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
