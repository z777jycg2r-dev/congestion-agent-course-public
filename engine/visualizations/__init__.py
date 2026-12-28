"""Bind a read-only presentation to the result that was actually executed."""

import logging
import os
from time import monotonic
from .schema import publish, revision

log = logging.getLogger(__name__)


def profile_text(detail, lang, style="auto", *, layout=None):
    from engine.turn_view import local
    from functools import partial

    t = partial(local, lang)
    summary = detail["summary"]
    rows = {r["hour"]: r for r in detail["datasets"]["hourly"]}
    if layout and "hours" in layout.columns:
        from engine.turn_view import project

        keys = (summary["peak_hour"], summary["largest_increase_hour"])
        hours = list(dict.fromkeys(h for h in keys if h is not None))
        if layout.sort_by == "time":
            hours.sort()
        if hours:
            projected = [dict(rows[h], sensor=summary["sensor"], hours=f"{h:02}:00–{h + 1:02}:00")
                         for h in hours]
            return project(projected, "w1", layout, lang)
    lines = []
    for label, key, metric in [
        (t("本周最堵", "W1 peak", "Đỉnh W1"), "peak_hour", "w1"),
        (
            t("增幅最大", "Largest increase", "Tăng mạnh nhất"),
            "largest_increase_hour",
            "delta",
        ),
    ]:
        h = summary[key]
        value = (
            f"{h:02}:00–{h + 1:02}:00 · {rows[h][metric]:.5f}"
            if h is not None
            else t("无上升", "No increase", "Không tăng")
            if summary["pairs"]
            else t("无配对", "No pairs", "Không có cặp")
        )
        lines.append((label, value))
    if style == "table":
        return (
            "| "
            + summary["sensor"]
            + " | W1 / ΔC |\n|---|---|\n"
            + "\n".join(f"| {k} | {v} |" for k, v in lines)
        )
    if style in ("lines", "sentence"):
        body = t("，", ", ", ", ").join(f"{label} {value}" for label, value in lines)
        return summary["sensor"] + " · " + body + (t("。", ".", ".") if style == "sentence" else "")
    return summary["sensor"] + "\n" + "\n".join(" · ".join(row) for row in lines)


def _project(out, ds, previous):
    rid = out["result_id"]
    result = out["result"]
    trace = out.get("trace") or {}
    plan = trace.get("intent_plan") or {}
    if out.get("actions") or result.get("available") is False:
        return
    if result.get("kind") == "verified_view" and trace.get("verified_projection"):
        scope = result["scope"]
        layout = plan.get("layout") or {}
        view = plan.get("view", "auto")
        if (
            view == "none"
            or scope["metric"] == "speed"
            or len(result["parents"]) != 1
            or plan.get("op") not in ("read", "query", "edit", "explain")
            or result.get("format") == "value"
            or layout.get("max_chars")
            or (
                view == "auto"
                and (
                    result.get("format") in ("lines", "sentence")
                    or layout.get("columns") == ["sensor"]
                )
            )
        ):
            return
        from . import weekly

        if view == "weekly_profile" and out.get("_projection_data"):
            return out["_projection_data"], [rid]
        if (
            view == "score_pairs"
            or plan.get("focus") == "missing_slots"
            or plan.get("op") == "explain"
        ):
            sensor = (result.get("excluded") or result["items"][0])["sensor"]
            return weekly.score_pairs(ds, sensor, scope), [rid]
        return weekly.weekly_rank(ds, scope), [rid]
    if out.get("via") == "forecast" and result.get("supported"):
        from . import forecast

        view = out.get("_forecast_view")
        if view and view != "none":
            return forecast.project(
                out["_evaluation"], result["horizon_min"], kind=view
            ), [rid]
    if result.get("kind") == "road_week" and out.get("via") == "road-decision":
        from . import roads

        plan = plan.get("road") or {}
        view = plan.get("view", "auto")
        delivery = plan.get("delivery") or {}
        sections = result["road_context"]["sections"]
        if (
            view == "none"
            or delivery.get("form", "normal") not in ("normal", "text")
            or (
                delivery.get("form") == "text"
                and view == "auto"
                and "advice" not in sections
            )
            or any(delivery.get(k) for k in ("lines", "sentences", "chars"))
            or plan.get("style") in ("brief", "table")
        ):
            return
        if result.get("road_context", {}).get("audit") and view == "auto":
            return
        if view == "scope_compare" or "_comparison" in out:
            from engine.window_comparison import relation
            comparison = relation(out,previous)
            if comparison:
                return comparison, [trace["source_result_id"],rid]
            if view == "scope_compare" or "_comparison" in out:
                return
        if (
            "advice" in sections
            and result.get("advice")
            and view in ("auto", "advice_path")
        ):
            return roads.advice_path(result), [rid]
        if result.get("items"):
            if view == "road_coverage" or (view == "auto" and "method" in sections):
                return roads.road_coverage(result), [rid]
            if view == "road_hour_grid" or set(sections) & {"hours", "ranking"}:
                return roads.road_hour_grid(result), [rid]


def attach(payload, out, ds, previous):
    if (
        os.getenv("TCA_VISUALIZATIONS") == "0"
        or getattr(ds, "source", None) != "METR-LA"
        or not payload.get("result_id")
    ):
        return
    start = monotonic()
    try:
        binding = _project(dict(out, result_id=payload["result_id"]), ds, previous)
        if not binding:
            return
        data, ids = binding
        chart = publish(data, ids)
        payload["visualizations"] = [chart]
        payload["viz_status"] = dict(
            kind=chart["kind"],
            rows=sum(map(len, chart["datasets"].values())),
            ms=round((monotonic() - start) * 1000, 2),
            source="query"
            if (out.get("trace") or {}).get("query_executed")
            else "snapshot",
        )
    except Exception as error:
        log.warning("view unavailable %s", type(error).__name__)
        payload["viz_status"] = {"error": "projection_unavailable"}


def drill(request, session, entry, ds, lang):
    """Read only. Never change the active ranking or re-plan an old conversation."""
    if (
        not session
        or not entry
        or session != entry["session_id"]
        or os.getenv("TCA_VISUALIZATIONS") == "0"
        or ds.source != "METR-LA"
        or not isinstance(request, dict)
        or set(request) != {"action", "ref", "revision", "value"}
        or entry.get("revision") != revision()
        or request["revision"] != revision()
        or entry["result_id"] != request["ref"]
    ):
        raise ValueError("expired")
    rid = entry["result_id"]
    result = entry["result"]
    action, value = request["action"], request["value"]
    if entry["tool"] == "verified_query" and result["scope"]["metric"] in (
        "delta",
        "w1",
        "w0",
    ):
        from . import weekly

        if not isinstance(value, str) or value not in entry.get("subjects", ()):
            raise ValueError("unbound")
        if action == "locate":
            return {"sensor": value}
        builder = {"profile": weekly.weekly_profile, "pairs": weekly.score_pairs}[
            action
        ]
        data = builder(ds, value, result["scope"])
    elif (
        entry["tool"] == "predict_traffic"
        and result.get("supported")
        and action == "horizon"
    ):
        from . import forecast

        data = forecast.build(ds, result["road_id"], value)
    elif entry["tool"] == "weekly_diagnosis" and action == "station":
        from . import roads

        if not isinstance(value, str) or value not in entry.get("subjects", ()):
            raise ValueError("unbound")
        data = roads.road_coverage(result, sensor=value)
    else:
        raise ValueError("unsupported")
    return {"visualizations": [publish(data, [rid])]}
