"""Domain tools whose arguments are independent of observation filters."""

from uuid import uuid4

from engine import tools
from engine.forecast import HORIZONS, METHODS
from engine.turn_view import local


_FORECAST_ERRORS = {
    "parameters": (
        "无法按这些条件回测。请确认测点、预测时距和基线方法。",
        "I can't run this backtest with those settings. Please check the sensor, horizon and baseline.",
        "Không thể kiểm thử với các điều kiện này. Vui lòng kiểm tra cảm biến, thời hạn dự báo và phương pháp cơ sở.",
    ),
    "sensor": (
        "无法确定要回测的测点。请指定一个测点编号。",
        "I couldn't identify the sensor for the backtest. Please specify one sensor ID.",
        "Tôi chưa xác định được cảm biến cần kiểm thử. Vui lòng cung cấp mã của một cảm biến.",
    ),
    "unknown_sensor": (
        "该测点不在当前回测样本中。请从周榜中选择测点。",
        "That sensor is outside the backtest sample. Please choose a sensor from the weekly ranking.",
        "Cảm biến này không thuộc mẫu kiểm thử. Vui lòng chọn một cảm biến trong bảng xếp hạng tuần.",
    ),
    "unsupported": (
        "回测使用完整样本时段，支持提前 15、30 或 60 分钟的持续值和历史同槽均值。",
        "Backtests use the full sample period and compare persistence with historical slot means at 15, 30 or 60 minutes.",
        "Kiểm thử dùng toàn bộ kỳ mẫu, so sánh giá trị duy trì với trung bình lịch sử cùng khung giờ cho 15, 30 hoặc 60 phút.",
    ),
    "no_observations": (
        "有效样本不足，无法计算所选基线的回测误差。",
        "There are too few valid observations to evaluate the selected baseline.",
        "Không đủ quan sát hợp lệ để tính sai số kiểm thử của phương pháp đã chọn.",
    ),
}


def _forecast_failure(state, reason):
    """Finish a rejected forecast locally, without publishing a result handle."""
    ran = reason == "no_observations"
    trace = {
        "tool": "predict_traffic",
        "lang": state["lang"],
        "query_executed": ran,
        "intent_plan": state["plan"],
        "constraint_error": reason,
    }
    return {
        "answer": local(state["lang"], *_FORECAST_ERRORS[reason]),
        "tool": "general",
        "via": "constraint",
        "synth_via": "deterministic",
        "tool_status": "unavailable" if ran else "not_run",
        "result": {"kind": "constraint_error", "needs_user": True, "error": {"code": reason}},
        "trace": trace,
        "actions": [],
    }


def forecast(state, params):
    agent, scope = state["agent"], state["scope"]
    prior = state["last"]
    old = prior.get("result") if prior.get("tool") == "predict_traffic" else {}
    old = old or {}
    if not isinstance(params, dict) or params.keys() - {
        "road_id",
        "horizon_min",
        "model_version",
        "view",
    }:
        return _forecast_failure(state, "parameters")
    if not old and prior.get("snapshots"):
        snapshot = prior["snapshots"][-1]
        if len(snapshot["selected"]) == 1 and snapshot["version"] == agent.ds.version:
            old = {"road_id": snapshot["rows"][snapshot["selected"][0] - 1]["sensor"]}
    prior_sensor = str(old.get("road_id") or "").removeprefix("METR-")
    sensor = str(params.get("road_id", prior_sensor) or "").removeprefix("METR-")
    if not sensor or sensor != (scope.sensor or prior_sensor):
        return _forecast_failure(state, "sensor")
    rid = "METR-" + sensor
    if not any(r.road_id == rid for r in agent.ds.records):
        return _forecast_failure(state, "unknown_sensor")
    minutes = params.get("horizon_min", old.get("horizon_min", 15))
    model = params.get("model_version", old.get("model_version", "persistent"))
    if (
        type(minutes) is not int
        or minutes not in HORIZONS
        or scope.start
        or scope.hours
        or model not in METHODS
    ):
        return _forecast_failure(state, "unsupported")
    view = params.get("view", "forecast_metrics")
    if view not in ("forecast_metrics", "forecast_trace", "none"):
        return _forecast_failure(state, "parameters")
    evaluation = tools.evaluate_forecast(
        agent.ds, rid, horizons_min=(minutes,) if view == "none" else HORIZONS,
        trace_horizon=minutes if view == "forecast_trace" else None,
    )
    result = tools.predict_traffic(agent.ds, rid, minutes, model, evaluation=evaluation)
    error = result.get("test_error")
    if not error or not error["n"]:
        return _forecast_failure(state, "no_observations")
    title = local(
        state["lang"],
        "拥堵指数历史回测",
        "Congestion index backtest",
        "Kiểm thử chỉ số ùn tắc",
    )
    method = local(state["lang"], *{
        "hist_mean": ("历史同槽均值", "Historical slot mean", "Trung bình lịch sử cùng khung giờ"),
        "persistent": ("持续值", "Persistence", "Giá trị duy trì"),
    }[result["model_version"]])
    answer = (
        f"{title} · {sensor} · {result['horizon_min']} min · {method} ({result['model_version']})\n"
        f"MAE {error['MAE']} · RMSE {error['RMSE']} · n={error['n']}"
    )
    if view == "forecast_metrics" and params.get("view"):
        # Both the labels and the chart use the same backtest invocation.
        answer = (
            title
            + " · "
            + sensor
            + "\n\n"
            + "\n".join(
                f"{r['horizon_min']} min · {r['method']} · MAE {r['mae']:.4f} · RMSE {r['rmse']:.4f} · n={r['n']}"
                for r in evaluation["metrics"]
                if r["n"]
            )
        )
    agent._fire_exec(result, "predict_traffic", state["question"])
    return dict(
        answer=answer,
        tool="predict_traffic",
        via="forecast",
        **({"_evaluation": evaluation} if view != "none" else {}),
        _forecast_view=view,
        result=result,
        result_id=uuid4().hex,
        trace=dict(
            tool="predict_traffic", query_executed=True, intent_plan=state["plan"]
        ),
    )


def ranking_edit(state, proposal):
    """Adapt a date-range patch only if the observed bounds agree exactly."""
    from engine.dialogue import rank_edit

    last, scope = state["last"], state["scope"]
    if (
        last.get("tool") != "dashboard_stats"
        or scope.issue
        or not scope.start
        or not scope.end
        or scope.start >= scope.end
        or not isinstance(proposal, dict)
        or proposal.get("op") != "edit"
        or proposal.get("source", "active") != "active"
        or set(proposal) - {"op", "source", "change"}
    ):
        return None
    patch = proposal.get("change", {})
    if not isinstance(patch, dict) or patch.keys() - {"date_from", "date_to", "day"}:
        return None
    start, end = scope.bounds
    if (
        patch.get("date_from", start) != start
        or patch.get("date_to", end) != end
        or patch.get("day", start) != start
    ):
        return None
    bound = rank_edit(scope, state["question"], last.get("result") or {}, "edit_rank")
    if not bound:
        return None
    return dict(
        intent_type="query_tool",
        tool="dashboard_stats",
        act="edit_rank",
        params=dict(
            metric="day_rank",
            date_from=start,
            date_to=end,
            order=bound.rank_order,
            select_n=bound.rank_count,
        ),
    )
