"""Domain tools whose arguments are independent of observation filters."""

from uuid import uuid4

from engine import tools
from engine.turn_view import local


def forecast(state, params):
    agent, scope = state["agent"], state["scope"]
    prior = state["last"]
    old = prior.get("result") if prior.get("tool") == "predict_traffic" else {}
    old = old or {}
    if not isinstance(params, dict) or params.keys() - {
        "road_id",
        "horizon_min",
        "model_version",
    }:
        raise ValueError("forecast parameters")
    sensor = str(params.get("road_id", old.get("road_id"))).removeprefix("METR-")
    if sensor != (scope.sensor or str(old.get("road_id")).removeprefix("METR-")):
        raise ValueError("unbound sensor")
    rid = "METR-" + sensor
    if not any(r.road_id == rid for r in agent.ds.records):
        raise ValueError("unknown sensor")
    minutes = params.get("horizon_min", old.get("horizon_min", 15))
    model = params.get("model_version", old.get("model_version", "persistent"))
    if (
        minutes not in (15, 30, 60)
        or scope.start
        or scope.hours
        or model not in ("persistent", "hist_mean")
    ):
        raise ValueError("unsupported horizon, window or model")
    result = tools.predict_traffic(agent.ds, rid, minutes, model)
    error = result.get("test_error")
    if not error or not error["n"]:
        raise ValueError("no test observations")
    title = local(
        state["lang"],
        "拥堵指数历史回测",
        "Congestion index backtest",
        "Kiểm thử chỉ số ùn tắc",
    )
    answer = (
        f"{title} · {sensor} · {minutes} min · {model}\n"
        f"MAE {error['MAE']} · RMSE {error['RMSE']} · n={error['n']}"
    )
    agent._fire_exec(result, "predict_traffic", state["question"])
    return dict(
        answer=answer,
        tool="predict_traffic",
        via="forecast",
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
