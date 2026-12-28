# -*- coding: utf-8 -*-
"""LangGraph conversation pipeline: full context, one planner, validated execution."""
from __future__ import annotations

from copy import deepcopy
import json
import re
import threading
import unicodedata
from time import monotonic
from typing import Any, Dict, TypedDict

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

from langgraph.types import Command
from engine import control, intent_decision, task_control
from engine.intent_decision import IntentDecision
from engine.view_goal import Selection
from engine import action_plan, dialogue, grounded, day_constraints, intent_planner, knowledge, query_scope, result_tools, task_graph, reply_state


class UnifiedState(TypedDict, total=False):
    agent: Any
    frame: control.TurnFrame
    question: str
    lang: str
    road_context: Any
    signals: Dict[str, Any]
    turn: Any
    scope: query_scope.Scope
    product: dict
    delivery_request: Any
    previous_reply: dict
    rejected_reference: bool
    observation: dict
    ui_lang: str
    lang_source: str
    lang_mode: str
    history: list
    focus: list
    last: Dict[str, Any]
    profile: str
    ordinal_date: Any
    plan: Dict[str, Any]
    revision: int
    bound_task: task_control.BoundTask
    decision: IntentDecision
    validated: Dict[str, Any] | None
    error: Dict[str, Any] | None
    attempts: int
    output: Dict[str, Any]
    views: dict
    messages: list
    events: list
    task_required: bool
    jobs: list
    groups: list
    pending: dict
    expected: dict
    confirmed_action: str | Selection | None


def _checkpoint_profile(state: UnifiedState) -> str:
    """Provide structured state on every turn; no keyword decides whether history exists."""
    last = state.get("last") or {}
    result = last.get("result") if isinstance(last.get("result"), dict) else {}
    compact = {
        "tool": last.get("tool"),
        "result_id": last.get("result_id"),
        "date": last.get("date") or result.get("date"),
        "date_from": last.get("date_from") or result.get("date_from"),
        "date_to": last.get("date_to") or result.get("date_to"),
        "road": last.get("road") or result.get("road"),
        "sensor_id": last.get("sensor_id") or result.get("sensor_id"),
        "kind": last.get("kind") or result.get("kind"),
        "road_search": last.get("road_search") or result.get("road_search"),
        "task_groups": [g["task"] for g in result.get("groups", []) if isinstance(g,dict) and "task" in g],
        "ranked_days": result.get("ranked_days") or [],
        "effective_params": last.get("effective_params") or {},
        "last_read": last.get("last_read"),
        "speed_draft": last.get("speed_draft"),
        "hours_filter": result.get("hours_filter"),
        "weekdays": result.get("weekdays"),
        "prior_mean": last.get("prior_mean"),
        "hour_focus": last.get("hour_focus"),
    }
    compact = {key: value for key, value in compact.items() if value not in (None, "", [], {})}
    facts, ordinal_date, _ = day_constraints.context_facts(state["question"], result)
    state["ordinal_date"] = ordinal_date
    profile = state["agent"].describe_data()
    if compact:
        profile += "\n\n上一份真实结果（只读检查点，不是本轮新查询）：" + json.dumps(
            compact, ensure_ascii=False)[:6000]
    if facts:
        profile += "\n\n上文实体解析事实：" + facts
    direction = day_constraints.explicit_day_order(state["question"])
    if direction:
        profile += ("\n\n当前句确定性日期排名约束：order=%s（asc=日均速最低=最拥堵；"
                    "desc=日均速最高=最不拥堵/最畅通）。" % direction)
    profile += (
        "\n\n上下文使用规则：历史每轮都提供。仅当当前句确实指代上文时继承对象；"
        "新的日期、道路或排名方向覆盖旧值，不得把旧日期当新查询条件。"
        "若上一份结果的 road_search.phase=choose 且给出 candidates/choices，当前句是在选择道路时，"
        "必须继续 query_tool 道路流程，不得把道路编号或名称当成 chat。"
        "最堵/最不堵日期排名使用全量207路看板，不使用12路抽样。"
    )
    return profile


def load_context(state: UnifiedState) -> Dict[str, Any]:
    agent = state["agent"]
    # Read one detached revision. An executor can mutate its local view
    # without changing the session that supplied the planning inputs.
    from engine.turns import bind_checkpoint, context
    checkpoint = {}
    snapshot = getattr(agent, "session_snapshot", None)
    if callable(snapshot):
        checkpoint = snapshot()
        revision = checkpoint.get("revision", 0)
        saved = checkpoint["history"]
        previous = checkpoint["previous_reply"]
        parent = checkpoint["last"]
    else:
        revision = 0
        # Minimal stateless CLI/test adapters.
        saved = list(agent._history() or [])[-12:]
        previous = reply_state.previous(saved)
        parent = dict(agent._last_get() or {})
    history = reply_state.history_messages(saved)
    last = bind_checkpoint(parent, getattr(agent, "ds", None))
    if last.get("tool")=="weekly_diagnosis" and last.get("active_result_id"):
        last=dict(last,result_id=last["active_result_id"])
    ctx = getattr(getattr(agent, "_local", None), "action_context", None)
    # An explicitly rejected reference cannot silently bind to another active
    # snapshot through the structured planner, a legacy tool or an explanation.
    # Hide this turn's data context without deleting the session's valid card.
    rejected = bool(ctx and (ctx.get("invalid_reference") or
                    last.get("tool") == "verified_query" and ctx.get("result_id") != last.get("result_id")))
    if last.get("tool") in ("verified_query", "dashboard_stats") and rejected:
        last, history, previous = {}, [], {}
    next_state = {"history": history, "last": last, "attempts": 0}
    merged = dict(state)
    merged.update(next_state)
    profile = context(last) + _checkpoint_profile(merged)
    if last.get("tool") in action_plan.MAP_CAPABLE_TOOLS and last.get("result_id"):
        profile = ("当前卡支持地图绘制。对当前选中的日期或道路要求绘制、标注、重画，用"
                   ' {"intent_type":"result_action","command":{"action":"open_map","arguments":{}}}。'
                   "看板只能在用户明确请求分析看板时打开。询问是否支持、否定和引用不能执行。\n" + profile)
    if state["signals"].get("realtime"):
        profile = "数据能力约束：只有历史数据。实时请求使用refuse_out_of_scope，不能假定今天是任何历史日期。\n" + profile
    scope = query_scope.extract(state["question"]).bind_population(state["question"], last, ctx, saved)
    scope = scope.follow(state["question"], last.get("result"))
    profile = "本轮解析约束（优先于历史，空值表示未知）：" + scope.model_dump_json(exclude_none=True) + "\n" + profile
    # Only the current session's verified checkpoint can back a read. Never
    # mix a stale browser card ID with another query's numbers.
    views = {}
    if (scope.can_replay() and not any(last.get(k) for k in ("pending_day","pending_map","road_search"))
            and (not ctx or ctx.get("result_id") == last.get("result_id"))):
        views = result_tools.project(last)
    if views and "hours" in views and last.get("prior_mean"):
        views.update(result_tools.recent_means(last))
    if views:
        profile = result_tools.describe(views) + "\n" + profile
    # A single-day table supplies a calendar, never its map marker as an
    # implicit subject. Keep the same card-identity check as for row reads.
    card = last.get("result") or {}
    observation = {}
    if (last.get("tool") == "dashboard_stats" and card.get("top10")
            and card.get("date_from") and card["date_from"] == card.get("date_to")
            and not rejected and (not ctx or ctx.get("result_id") == last.get("result_id"))
            and not any(last.get(k) for k in ("pending_day","pending_map","road_search","speed_draft"))):
        observation = {"date":card["date_from"]}
    # One read-only snapshot for both routing and answer generation.
    from engine.conversation import LABELS
    from inspect import signature
    from engine import tools
    from engine.time_utils import get_windows
    from engine.forecast import HORIZONS, METHODS
    catalog = getattr(agent, "tool_catalog", {})
    cutoff = getattr(getattr(agent, "ds", None), "cutoff", None)
    windows = get_windows(cutoff) if "visualize_heatmap" in catalog and cutoff else {}
    product = {
        "language": state.get("lang", "zh"),
        "interface_controls": {
            "zh": ["依据与导出", "导出诊断"],
            "en": ["Sources & export", "Export diagnostics"],
            "vi": ["Nguồn và xuất", "Xuất chẩn đoán"],
        }[state.get("ui_lang") or "zh"],
        "heatmap_windows": {w: [t.date().isoformat() for t in bounds[:2]]
                            for w, bounds in windows.items() if w in ("W0", "W1")},
        "heatmap_default": signature(tools.visualize_heatmap_tool).parameters["window"].default,
        "forecast_defaults": {k: signature(tools.predict_traffic).parameters[k].default
                              for k in ("horizon_min", "model_version")},
        "tools": {k: labels[0] for k, labels in LABELS.items() if k in catalog},
        "forecast_minutes": HORIZONS, "forecast_methods": METHODS,
        "forecast_sensors": sorted({str(r.road_id).removeprefix("METR-")
            for r in getattr(getattr(agent, "ds", None), "records", ())})
            if "predict_traffic" in catalog else [],
        "last_backtest": {k:card[k] for k in ("road_id", "horizon_min", "model_version")
                          if k in card} if last.get("tool")=="predict_traffic" else None,
        "description": '产品说明：仅支持洛杉矶 METR-LA 历史数据。回测检验样本测点的拥堵指数预测误差，无实时交通、未来路线预报、实时导航或实际信号控制。可以依据交通证据与措施库给出疏导建议，不能单凭速度断定施工或事故。单日地图查询历史小时均速，灰色表示缺测。热力图使用内置历史数据，无需上传，按24小时聚合，仅支持heatmap_windows内两个固定周，可直接用默认周。回测需选定样本测点，时距和方法可选，未指定时沿用上轮或用forecast_defaults。界面语言用顶部 ZH/EN/VI 按钮切换。回答下方可展开导出菜单，选择诊断按钮保存整段对话 JSON（含工具记录和附件预览），单张结果可另存 JSON 或 CSV。界面上这两个控件的名称依次见 interface_controls。可仅说明位置和功能。若引用按钮名须原样保留，勿自行翻译。不要声称进行了查询、下载或跳转。不可编造地点、数字、菜单或步骤。' if getattr(getattr(agent,"ds",None),"source",None)=="METR-LA" else "",
    }
    # Reuse the adapter's raw observations and sampled index metadata.
    # They have different calendars. Planning, repair and review share both.
    dataset = getattr(agent, "ds", None)
    meta = getattr(dataset, "meta", None) or {}
    if getattr(dataset, "source", None) == "METR-LA" and meta.get("raw_time_range"):
        product["hourly_map"] = dict(
            dates=[v[:10] for v in meta["raw_time_range"]],
            sensors=(meta.get("sensor_selection") or {}).get("n_total"),
            unit="mph", interval_minutes=60)
        if getattr(agent, "_date_range", None):
            product["sampled_index"] = dict(
                dates=list(agent._date_range[:2]),
                sensors=(meta.get("sensor_selection") or {}).get("n_used"),
                records=len(dataset.records))
        if card.get("kind") == "road_week" and not rejected:
            product["road_week"] = {k: card[k] for k in (
                "previous_start", "previous_end", "current_start", "current_end",
                "start_hour", "end_hour", "total_sites") if k in card}
            product["road_week"]["displayed"] = (card.get("road_context") or {}).get("displayed", [])
    return {"product": product, "observation":observation, "revision":revision,"history": history,
            "focus": [] if rejected else checkpoint.get("focus", []), "previous_reply": previous, "last": last, "attempts": 0, "scope": scope, "views": views,
            "profile": profile, "ordinal_date": merged.get("ordinal_date"), "rejected_reference": rejected}


def _road_choice_reply(question, road_state):
    """Positive proof that a reply names one candidate from the stored choices."""
    label = unicodedata.normalize("NFKC", question or "").casefold().strip().rstrip("。?!").strip()
    for name in road_state.get("choices") or []:
        if isinstance(name, str) and label in (
                name.casefold(), name.casefold().removesuffix(" freeway")):
            return True
    return False


def _fault_type(exc):
    if isinstance(exc, ValueError):
        return "parse_error"
    text = (type(exc).__name__ + " " + str(exc)).lower()
    if "rate" in text and "limit" in text or "429" in text:
        return "rate_limited"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if "auth" in text or "401" in text or "403" in text:
        return "auth_failed"
    if "balance" in text or "402" in text:
        return "insufficient_balance"
    return "model_error"


def model_plan(state: UnifiedState) -> Dict[str, Any]:
    if state["agent"].llm is None or (getattr(state["agent"], "runtime", None) or {}).get("llm") is False:
        return {"error": {"code": "planner_unavailable", "fault_type": "not_configured"},
                "attempts": 0}
    try:
        plan = intent_planner.build_plan(
            state["agent"].llm, state["question"], state["agent"].tool_catalog,
            state.get("profile") or "", history=state.get("history") or [],
            reply_context=dict(reply_state.planner_context(state), product=state.get("product", {})))
        delivery = plan.pop("_delivery", None)
        return {"plan": plan, "delivery_request": delivery, "error": None,
                "attempts": int(state.get("attempts") or 0) + 1}
    except ValueError as exc:
        issue = {"code": "invalid_json", "message": "只返回合法的 JSON 对象"}
        if isinstance(exc, ValidationError):
            reason = exc.errors(include_input=False, include_url=False)[0]
            if reason["type"] == "json_invalid":
                issue["syntax"] = reason["msg"]
        return {"error": issue, "attempts": 1}
    except Exception as exc:
        return {"error": {"code": "planner_unavailable", "message": str(exc),
                          "fault_type": _fault_type(exc),
                          "exception_type": type(exc).__name__},
                "attempts": int(state.get("attempts") or 0) + 1}


# An anchored projection has its own source of truth. The memory hint
# still protects unbound conversation and new queries.
_READ_BLOCK = dialogue.READ_BLOCK


def validate_read(state, proposed, signals):
    q = state["question"]
    forbidden = (any(signals.get(k) for k in _READ_BLOCK) or not state["scope"].can_replay()
                 or day_constraints.requests_map(q)
                 or day_constraints.explicit_day_order(q) or "incident" in knowledge.search(q)
                 or any(word in q for word in action_plan._EXPORT_WORDS))
    try:
        if forbidden or proposed.get("intent_type") != "query_tool":
            raise ValueError("new_query_or_action_required")
        spec = result_tools.bind(proposed.get("params"), state["views"], q)
    except ValueError as exc:
        reason = "invalid_arguments" if isinstance(exc, ValidationError) else str(exc)
        error = {"code": reason, "message": "检查可用表、操作及范围。不能替换缺失名次或忽略新条件。"}
        if reason == "rank_out_of_bounds" or state["attempts"] >= 2:
            error["code"] = "needs_user"
        return {"validated": None, "error": error}
    return {"validated": dict(proposed, params=spec.model_dump()), "error": None,
            "messages": read_messages(spec)}


def read_messages(spec):
    call = dict(name="analyze_result", args={"request": spec.model_dump()}, id="read")
    return [AIMessage(content="", tool_calls=[call])]


def revision_conflict(state):
    scope, sig, q = state["scope"], state["signals"], state["question"]
    prior = state.get("previous_reply") or {}
    source = prior.get("anchor") or prior
    menu = source.get("kind") in ("dataset_scope", "capability_overview")
    if (
        not source.get("answer")
        or source.get("truncated")
        or state.get("task_required")
        or state["plan"].get("tasks")
        or any(sig.get(k) for k in _READ_BLOCK)
        or "incident" in knowledge.search(q)
        or action_plan.card_download(q)
        or (
            not menu
            and (day_constraints.requests_map(q) or action_plan.has_ui_operation(q))
        )
    ):
        return True
    if not scope.can_replay() and state["plan"].get("format", "auto") == "auto":
        return True
    result = state["last"].get("result") or {}
    if scope.start and scope.bounds != (
        result.get("date_from") or result.get("date"),
        result.get("date_to") or result.get("date"),
    ):
        return True
    return bool(
        scope.relative
        or scope.issue
        or scope.roads
        or scope.site_count
        or dialogue.offset(q)
        or dialogue.translated_window(q, result) is not None
        or (dialogue.NETWORK.search(q) and (result.get("sensor_id") or result.get("road")))
        or (dialogue.ALL_DAY.search(q) and result.get("hours_filter"))
        or (scope.sensor and scope.sensor != result.get("sensor_id"))
        or (scope.hours and tuple(result.get("hours_filter") or ()) != scope.hours)
        or (scope.weekdays and tuple(result.get("weekdays") or ()) != scope.weekdays)
    )


def validate(state: UnifiedState) -> Dict[str, Any]:
    """Finish all lowering and validation before choosing one graph edge."""
    proposal = state.get("plan") or {}
    reasons = []
    if state.get("error") or not proposal:
        result = {"error": state.get("error") or {"code": "invalid_plan"}}
    else:
        # Each top-level task owns its own bindings. Read-only answers never
        # enter the data resolvers, even with a sensor, date or table in scope.
        kind = proposal.get("intent_type")
        if kind in ("scope_answer", "chat", "system_meta"):
            # Retain the existing checks for outstanding selections and memory,
            # bypass tool selection, data recovery and measurement edits.
            result = _validate(state, reasons)
        elif kind == "clarify":
            if proposal.get("tool"):
                result = {"error": {"code": "invalid_plan",
                          "message": "A clarification cannot select a tool. Choose a query only for an explicit data request."}}
            else:
                validated, error = intent_planner.validate_plan(
                    proposal, state["agent"].tool_catalog, state.get("signals"))
                result = {"validated": validated, "error": error}
        elif kind == "meta_export":
            # Only the final UI effect gate may release a download.
            result = {"validated":{"intent_type":kind}, "error":None}
        elif (kind == "query_tool" and proposal.get("tool") == "predict_traffic"
              and "predict_traffic" in state["agent"].tool_catalog
              and getattr(getattr(state["agent"], "ds", None), "source", None)=="METR-LA"):
            result = {"validated": {"intent_type":kind,"tool":"predict_traffic",
                        "params":deepcopy(proposal.get("params",{}))}, "error":None}
        else:
            result = _validate_candidate(dict(state, plan=deepcopy(proposal)), reasons)
            if result.get("validated") and not result.get("error"):
                from engine.view_goal import validate_grain
                conflict = validate_grain(state,result["validated"])
                if conflict:
                    result = {"error":conflict}
                    reasons.append("incompatible_grain")
    decision = intent_decision.decide(proposal, result, state.get("attempts") or 0, reasons)
    # A repair replaces the prior attempt's execution and authorization inputs.
    for key, empty in (("messages", []), ("confirmed_action", None)):
        if state.get(key):
            result.setdefault(key, empty)
    return dict(result, decision=decision, validated=deepcopy(decision.validated))


def _validate_candidate(state: UnifiedState, reasons: list[str]) -> Dict[str, Any]:
    def rebind(plan, reason):
        reasons.append(reason)
        return _validate_candidate(dict(state, plan=plan), reasons)

    candidate = state["plan"]
    last = state.get("last") or {}
    scope = state.get("scope")
    if candidate.get("intent_type") == "field_sample":
        # The semantic classifier can request the capability, never set facts or actions.
        return {"validated":{"intent_type":"field_sample"},"error":None}
    if candidate.get("intent_type") == "knowledge" and candidate.get("content_source") == "quotation":
        from engine.turn_plan import quoted_text
        if not quoted_text(state["question"]):
            return {"error": {"code": "needs_user", "message": "Quotation unavailable."}}
        reasons.append("quoted_material")
        return {"validated": {"intent_type":"knowledge","content_source":"quotation"}, "error":None}
    from engine.view_goal import bind as bind_view
    view = bind_view(state, candidate, reasons)
    if view is not None:
        return view
    if candidate.get("intent_type") == "navigate":
        target = candidate.get("target")
        if (not isinstance(target, str) or target not in action_plan.VIEW_ACTIONS
                or candidate.keys() - {"intent_type", "target", "confidence", "params"}
                or candidate.get("params") not in (None, {})):
            return {"error": {"code": "needs_user", "message": "Invalid page."}}
        action = action_plan.VIEW_ACTIONS[target]
        needs_binding = action_plan.requires_view_binding(state["question"], state["scope"], state["signals"])
        if needs_binding or not action_plan.authorized(
            state["agent"].llm, state["question"], action, page_only=True
        ):
            reasons.append("view_declined")
            out = action_plan.declined_view(state["lang"], candidate, needs_binding=needs_binding)
            return {"output": out, "error": None}
        out = action_plan.open_view(target, state["lang"])
        out["trace"]["intent_plan"] = candidate
        return {"output": out, "validated": candidate, "confirmed_action": action, "error": None}
    snapshots = last.get("snapshots")
    if candidate.get("intent_type") == "result_action" and (
        getattr(getattr(state["agent"], "_local", None), "action_context", None) or {}
    ).get("invalid_reference"):
        return {"error": {"code": "needs_user", "message": "指定结果已失效，请选择有效结果。"}}
    # An unbound command has no execution target. A separately confirmed
    # product question may still be answered by the read-only product writer.
    if (candidate.get("intent_type") == "result_action"
            and not getattr(state["agent"]._local, "action_context", None)
            and isinstance(candidate.get("command"), dict)
            and isinstance(candidate["command"].get("action"), str)
            and action_plan.ACTIONS.get(candidate["command"]["action"], {}).get("ui")
            and action_plan.ACTIONS[candidate["command"]["action"]]["requires_result"]
            and intent_planner._readonly_reply(state["agent"].llm, state["question"]) == "ability"):
        from engine.turn_plan import Request
        reasons.append("unbound_consultation")
        return {"validated": Request(task="capabilities").complete(state["question"]), "error": None}
    if state["last"].get("tool") == "weekly_diagnosis" and candidate.get("intent_type") == "result_action":
        ctx = getattr(state["agent"]._local, "action_context", None) or {}
        if (ctx.get("invalid_reference") or state["last"].get("road_unresolved")
                or ctx.get("result_id") != state["last"].get("result_id")):
            return {"error":{"code":"needs_user","message":"无法绑定当前道路周分析结果。"}}
    if candidate.get("intent_type") == "road_week":
        from engine import road_state
        from engine.turn_plan import RoadPlan
        try:
            road = RoadPlan.model_validate(candidate.get("road"))
            # Commit the resolved calendar so the executor only verifies it.
            bound = road_state.bind_calendar(road, state.get("question", ""))
        except road_state.Unavailable as exc:
            reasons.append(str(exc))
            return {"error": {"code": "needs_user", "message": str(exc)}}
        except ValueError:
            return {"error":{"code":"needs_user","message":"Invalid road objective."}}
        if bound != road:
            reasons.append("date_pair_only")
        return {"validated":dict(candidate, road=bound.model_dump(mode="json",exclude_defaults=True)), "error": None}
    if candidate.get("intent_type") == "knowledge":
        if (state["last"].get("tool") == "weekly_diagnosis"
                and knowledge.references_weekly_method(state["question"])):
            # Use the actual analytical method behind this result. A similar
            # weekly-index definition would cite the wrong measure and cohort.
            reasons.append("weekly_method")
            return {"validated":{"intent_type":"road_week","road":{"mode":"follow","sections":["method"]}},
                    "error":None}
        # Definitions and source requests have no sensor/date slots to fill.
        return _validate(state, reasons)
    # A measurement requires a subject. This is a slot constraint on the
    # measurement capability, never a route for a weekly or knowledge request.
    if (candidate.get("intent_type") in ("query_tool", "structured_turn")
            and getattr(scope, "sensor_reference", False) and not scope.sensor
            and getattr(getattr(state["agent"], "ds", None), "source", None) == "METR-LA"
            and not any(state["signals"].get(k) for k in dialogue.READ_BLOCK)):
        reasons.append("unbound_sensor")
        return {"output": query_scope.sensor_clarification(scope, state["lang"]), "error": None}
    if getattr(getattr(state["agent"], "ds", None), "source", None) == "METR-LA":
        from engine import auxiliary, road_search
        draft = last.get("road_search")
        if draft or (candidate.get("intent_type") in ("query_tool","clarify") and
                     road_search.query_choices(state["question"])):
            out = road_search.respond(state["agent"],state["question"],draft,state["lang"])
            if out:
                reasons.append("road_search")
                if out["trace"].get("query_executed"):
                    state["agent"]._fire_exec(out["result"],out["tool"],state["question"])
                return {"output":out,"error":None}
    if candidate.get("intent_type") == "query_tool":
        from engine.turn_state import observation_turn, peak_turn
        params = candidate.get("params") or {}
        legacy_peak = candidate.get("tool") == "analyze_time_slots"
        dashboard_hour = candidate.get("tool") == "dashboard_stats" and params.get("metric") == "hourly"
        # A missing or rejected reference is different from an explicitly
        # unfiltered request. Only the latter can use a whole-history tool.
        needs_card = (snapshots and not state.get("observation")) or state.get("rejected_reference")
        if legacy_peak and scope:
            needs_card = needs_card or scope.start or scope.hours or scope.weekdays or scope.issue
        if (legacy_peak or dashboard_hour) and needs_card:
            try:
                bound = peak_turn(state)
            except ValueError as exc:
                from engine.turns import fail
                return {"output": fail(state, str(exc)), "error": None}
            return rebind({"intent_type": "structured_turn", "turn": bound}, "hourly_snapshot")
        bound = observation_turn(state) if snapshots else None
        if bound:
            if (candidate.get("params") or {}).get("output") in ("map", "dashboard"):
                return {"error": {"code": "unbound_view" if state["attempts"] < 2 else "needs_user",
                        "message": "请用结构化 turn 绑定当前查询快照，区分读取数据和实际执行界面操作。"}}
            return rebind({"intent_type": "structured_turn", "turn": bound}, "observation_snapshot")
    # Bind a planned comparison to the session-owned ranked view before
    # attempting to interpret it as a new query. The view is provided only
    # for an unchanged scope and matching card ID.
    if (not snapshots and len(state["views"])==1
            and candidate.get("intent_type") in ("structured_turn","query_tool","revise_reply")
            and candidate.get("operation")=="gap"):
        operands=result_tools.rank_selection(state["question"],state["views"],last,{"intent_type":"structured_turn"})
        if operands and operands["op"]=="gap":
            return validate_read(state,dict(intent_type="query_tool",tool="analyze_result",params=operands),state["signals"])
    if (snapshots and state["last"].get("tool")=="verified_query"
            and candidate.get("intent_type")=="result_action"):
        command=candidate.get("command")
        if isinstance(command,dict) and command.get("action") in ("export_result","switch_view"):
            # Authorize before dispatch so stale commands can be repaired. A
            # fresh proposal must stand on the current utterance alone.
            command_name = command["action"]
            if not action_plan.authorized(state["agent"].llm, state["question"], command_name):
                return {"error":{"code":"unconfirmed_action" if state["attempts"]<2 else "needs_user",
                    "message":"本轮未授权文件导出或视图切换。不要重放前一动作。若用户想重排当前查询结果，使用turn.op=reformat，单行用layout.style=lines。"}}
            from engine.turns import fail
            ctx = getattr(state["agent"]._local,"action_context",None)
            if (not ctx or ctx.get("result_id")!=last.get("result_id") or last.get("pending_scope")
                or not action_plan.matches_card(state["scope"],last["result"])):
                return {"output":fail(state,"unbound stored result"),"error":None}
            # A bound action is terminal. Date/sensor attributes qualify its card,
            # and cannot become parameters of a different operation.
            approved, error = action_plan.validate_action(command, ctx)
            if error:
                return {"error": error}
            return {"validated": dict(candidate, command=approved),
                    "confirmed_action": command_name, "error": None}
        return {"error":{"code":"unbound_action" if state["attempts"]<2 else "needs_user",
                "message":"当前卡是已验证快照。重读用turn.op=read，界面操作用turn.op=ui并填写ui.mode与ui.target。"}}
    if candidate.get("intent_type") == "revise_reply" and state.get("previous_reply"):
        from engine.turn_state import interpretation_revision
        explanation = interpretation_revision(state)
        if explanation:
            return rebind(explanation, "interpretation_revision")
    # The conversational writer has no access to the original rows. Ask the
    # planner to bind data-dependent revisions to their actual sources.
    if snapshots and (
        (candidate.get("intent_type") == "revise_reply" and
         (state.get("previous_reply") or {}).get("kind") == "verified_view")
        or (candidate.get("intent_type") in reply_state.INTENTS and state["scope"].sensor)
    ):
        return {"error": {"code": "unbound_projection" if state["attempts"]<2 else "needs_user",
            "message": "已有数据卡，改写或解释数据只能返回turn对象。翻译或重排用op=reformat保留原有行，选行用op=read并指定positions、layout。解释计算用op=explain和subject。多组改写用op=compare，给source、other两个快照ID与layout.style=sentence。"}}
    if candidate.get("intent_type") == "structured_turn":
        from engine.turn_plan import Turn
        from engine.turns import fail
        # Edits are dispatched by the stored result type. The planner may
        # express a range edit using the generic turn protocol.
        from engine.auxiliary import ranking_edit
        ranked = ranking_edit(state, candidate.get("turn"))
        if ranked is not None:
            return rebind(ranked, "ranking_edit")
        try:
            turn = Turn.model_validate(candidate.get("turn"))
        except ValidationError as exc:
            if state["attempts"] < 2:
                return {"error":{"code":"invalid_turn","fields":[[list(e["loc"]),e["msg"][:120]] for e in exc.errors()[:5]]}}
            out = fail(state,"invalid_turn")
            out["trace"]["fields"] = [list(e["loc"]) for e in exc.errors()[:5]]
            return {"output":out,"error":None}
        # Bind a new unbounded daily sensor ranking before Query inserts a
        # default single row. Existing ledgers retain their rank operands.
        change = turn.change
        if (not snapshots and turn.op == "query" and scope.start and scope.start == scope.end == change.day
                and change.metric == "speed" and change.group in (None, "sensors") and change.order == "asc"
                and not change.model_dump(exclude_defaults=True, exclude={"metric","day","group","order"})
                and not turn.model_dump(exclude_defaults=True, exclude={"op","change"})
                and not scope.model_dump(exclude_defaults=True, exclude={"start","end"})
                and not state.get("rejected_reference")):
            return rebind(dict(intent_type="query_tool",tool="dashboard_stats",confidence=1.0,
                               params={"metric":"top_lowest","date":change.day.isoformat()}),
                          "daily_sensor_ranking")
        # Both hourly operations and inline extrema consume the table's
        # calendar. A row ID copied by the planner is not a user selection.
        if (state.get("observation") and turn.stat and turn.source == "active"
                and change.metric in (None, "speed")
                and (change.day is None or change.day.isoformat() == state["observation"]["date"])
                and not change.model_dump(exclude_defaults=True, exclude={"day","metric","sensor","group"})
                and not turn.positions and not turn.subjects and turn.subject in (None,scope.sensor)
                and not result_tools.positions_in(state["question"]) and not turn.selection_quote
                and turn.ui.mode in ("none","forbid") and turn.cohort != "selected"
                and (turn.op == "hours" or not turn.layout.model_dump(exclude_defaults=True))):
            return rebind(dict(intent_type="query_tool",tool="dashboard_stats",confidence=1.0,
                               params={"metric":"hourly"},analysis={"view":"hours","op":turn.stat}),
                          "table_hourly")
        if not snapshots and turn.op=="reformat" and state.get("previous_reply"):
            from engine.turn_state import revision_plan
            proposal=revision_plan(state,turn)
            if proposal:
                return rebind(proposal, "reply_reformat")
        if not snapshots and turn.op in ("gap","read") and state["views"]:
            selection=result_tools.rank_selection(state["question"],state["views"],last,candidate)
            if selection:
                return validate_read(state,dict(intent_type="query_tool",tool="analyze_result",params=selection),state["signals"])
        if not snapshots and turn.op=="edit" and (last.get("result") or {}).get("kind")=="observed_speed":
            # An observation card already carries validated filters, so the
            # existing observation executor can interpret its own edits.
            candidate=dict(intent_type="query_tool",tool="observed_speed",act="edit_speed",params={},confidence=0.98)
            return rebind(candidate, "observation_edit")
        if turn.op=="info":
            return {"turn":turn,"validated":candidate,"error":None}
        if (turn.op=="ui" and turn.ui.mode=="execute" and turn.ui.target=="dashboard"
                and not snapshots and state["last"].get("tool") in action_plan.MAP_CAPABLE_TOOLS
                and state["attempts"]<2):
            return {"error":{"code":"unbound_view","message":
                "该卡不支持直接打开看板。绘制选中日或道路用result_action command.action=open_map。"
                "仅明确要求看板才可用新query绑定全网日期后ui.execute dashboard。"}}
        if (turn.op=="ui" and turn.ui.mode=="execute" and turn.ui.target=="map"
                and not turn.ui.condition and turn.source=="active" and state["last"].get("tool") in action_plan.MAP_CAPABLE_TOOLS):
            local = state["agent"]._local
            ctx = getattr(local,"action_context",None)
            executor = getattr(local,"action_executor",None)
            if (ctx and executor and ctx.get("result_id")==state["last"].get("result_id")
                    and state["scope"].can_replay() and control.replays_card(turn)):
                reasons.append("bound_map_action")
                return {"turn":turn,"validated":candidate,"error":None}
        if (not snapshots and turn.op not in ("query","ui") and turn.source!="pending"
                and state["attempts"]<2 and (state["last"].get("tool") or turn.op=="edit")):
            return {"error":{"code":"no_snapshot","message":"没有turn快照。单句话内自我更正请以最终日期和时段生成完整query，全网均速用group=network。有旧工具时沿用最近工具和参数，使用query_tool修改，日期排名用dashboard_stats，预测用predict_traffic。"}}
        original_turn = turn
        if turn.op=="compare" and turn.other and not state["scope"].start and turn.layout.style=="sentence":
            from engine.turn_state import linked_sources
            turn=linked_sources(state,turn)
        # A relative comparison is a query over the same subject and time
        # window, even when a different card happens to exist for that date.
        if turn.op=="compare" and not turn.compare_offset and snapshots:
            offset=dialogue.offset(state["question"])
            if offset and snapshots[-1]["scope"].get("sensor") and not state["scope"].start:
                turn=turn.model_copy(update={"compare_offset":offset,"other":None,"source":"active"})
        ordinals = result_tools.positions_in(state["question"])
        if turn.op in ("gap","subtract") and len(ordinals)==2 and len(set(ordinals))==2:
            if turn.other or sorted(turn.positions)!=sorted(ordinals):
                return {"error":{"code":"operand_mismatch" if state["attempts"]<2 else "needs_user",
                    "message":f"明确引用了两个不同名次{ordinals}，请用同一查询的positions，不能用跨日期快照代替名次。"}}
        if turn.op in ("gap","subtract","compare") and not turn.other and not turn.compare_offset and not turn.subjects:
            from engine.turns import lookup
            try:
                source = lookup(state, turn.source)
                operands = turn.positions or source["selected"]
                if len(set(operands)) != 2 or len(operands)!=2 or max(operands)>len(source["rows"]):
                    raise ValueError("unbound operands")
            except ValueError:
                if state["attempts"] < 2:
                    return {"error": {"code": "unbound_operands",
                        "message": "当前快照不含两条所选记录。单点、不同时间的比较要用source、other指定两个不同快照ID，不用positions。不得替换缺失名次。"}}
                return {"output":fail(state,"unbound_operands"),"error":None}
        if turn.other:
            from engine.turns import lookup
            try:
                left = lookup(state,turn.source)
                right = lookup(state,turn.other)
                if left["id"]==right["id"]:
                    raise ValueError("same result")
            except ValueError:
                return {"error":{"code":"invalid_sources" if state["attempts"]<2 else "needs_user",
                    "message":"只有不同查询才能用两个快照 ID。按计算对象修正：同榜两行用 positions；同一测点的配对周变化用 edit 和 change.metric=delta；都不填 other。缺少必要的比较对象时澄清。"}}
        if snapshots and turn.op in ("read","reformat") and turn.positions:
            from engine.turns import lookup
            try:
                active=lookup(state,turn.source)
            except ValueError:
                return {"output":fail(state,"missing result"),"error":None}
            if turn.op=="reformat" and turn.positions!=active["selected"]:
                if turn.selection_quote and turn.selection_quote in state["question"]:
                    turn = turn.model_copy(update={"op":"read"})
                elif state["attempts"]<2:
                    return {"error":{"code":"selection_conflict",
                            "message":"重排与指定名次冲突。用户明确给了新名次则用op=read，positions与selection_quote逐字引用新名次，保留layout。只改排版则用reformat不填positions。"}}
            if (turn.op=="read" and len(turn.positions)>len(active["selected"]) and
                    (not turn.selection_quote or turn.selection_quote not in state["question"])):
                return {"error":{"code":"unbound_rows" if state["attempts"]<2 else "needs_user",
                        "message":"增加显示行需用selection_quote引用原话中的新名次。仅改格式或翻译用reformat，保留已选行。"}}
        if turn.op in ("gap","subtract") and not turn.other and len(ordinals)==1:
            if state["attempts"]<2:
                return {"error":{"code":"missing_operand","message":"本句只提一个名次，未给第二个差值对象。用read返回指定名次的编号和指标，或澄清。"}}
            out=fail(state,"missing_operand")
            out["answer"]={"zh":"想和哪一名比较？","en":"Compare with which rank?","vi":"So với hạng nào?"}[state["lang"]]
            return {"output":out,"error":None}
        if turn != original_turn:
            reasons.append("snapshot_binding")
            candidate = dict(candidate, turn=turn.model_dump(mode="json", exclude_defaults=True))
        return {"turn":turn, "validated":candidate,"error":None}
    if candidate.get("intent_type") == "revise_reply" or (
        candidate.get("intent_type") == "query_tool"
        and candidate.get("tool") == "analyze_result"
    ):
        selection = result_tools.rank_selection(
            state["question"], state["views"], state["last"], candidate
        )
        if selection:
            return validate_read(
                state,
                dict(
                    candidate,
                    intent_type="query_tool",
                    tool="analyze_result",
                    params=selection,
                ),
                state["signals"],
            )
    if candidate.get("intent_type") == "revise_reply":
        if revision_conflict(state):
            return {
                "validated": None,
                "error": {
                    "code": "revision_conflict"
                    if state["attempts"] < 2
                    else "needs_user",
                    "message": "只能重排已有答复。用户在补答或重申日期、时段、星期或测点请用 query_tool 校验，按上一次查询继承其他条件。事故证据用 knowledge，记忆或导出用相应意图。缺参则澄清。",
                },
            }
        proposal, error = intent_planner.validate_plan(
            candidate,
            state["agent"].tool_catalog,
            dict(state["signals"], question=state["question"]),
        )
        if proposal and not error:
            proposal = _presentation(state, proposal, reasons)
        return {"validated": proposal, "error": error}
    state = task_graph.normalize_ranking(state)
    if state["plan"] != candidate:
        reasons.append("single_ranking")
    branch = task_graph.validate(state)
    if branch is not None:
        reasons.append("task_binding")
        if branch.get("validated") and not branch.get("jobs"):
            branch["validated"] = _bind_query(dict(state, scope=branch["scope"]), branch["validated"], reasons)
        return branch
    plan = state["plan"]
    scope = state["scope"]
    blocked = any(state["signals"].get(k) for k in dialogue.BLOCK)
    if scope.issue=="subject" and scope.mean and not any(
            state["signals"].get(k) for k in dialogue.BLOCK if k!="unsupported_condition"):
        reasons.append("missing_speed_slot")
        return {"scope":scope,"validated":{"intent_type":"missing_speed_slot"},"error":None}
    local_data = getattr(getattr(state["agent"], "ds", None), "source", None) == "METR-LA"
    if local_data and not blocked and scope.relative and re.search(r"今年|去年|明年|this year", state["question"], re.I):
        reasons.append("relative_date")
        return {"scope":scope,"validated":{"intent_type":"clarify","reason":"date"},"error":None}
    if local_data and not any(state["signals"].get(k) for k in _READ_BLOCK):
        extreme = dialogue.hour_extreme(state)
        if extreme:
            read = dict(plan,intent_type="query_tool",tool="analyze_result",params=dict(view="hours",op=extreme))
            return validate_read(state,read,state["signals"])
        if dialogue.compare_recent(state):
            recent = dict(plan,intent_type="query_tool",tool="analyze_result",
                          params=dict(view="recent",op="gap",positions=[1,2],detail=plan.get("detail","normal")))
            return validate_read(state, recent, state["signals"])
    if local_data and not blocked:
        observation = state.get("observation")
        # A full-day typed ranking also carries a calendar. Use its checked
        # parent scope, never the first displayed row or a model-supplied ID.
        if (snapshots and scope.mean and not scope.start and plan.get("intent_type") == "query_tool"
                and not any(last.get(k) for k in ("projection","speed_draft","pending_day","pending_map","road_search"))):
            from engine.turn_state import hourly_source
            try:
                parent = hourly_source(state)
            except ValueError:
                parent = None
            card = last.get("result") or {}
            if parent and card.get("parents") == [parent["id"]] and card.get("scope") == parent["scope"]:
                prior = parent["scope"]
                if (prior.get("metric") == "speed" and prior.get("group") == "sensors"
                        and prior.get("day") and not (prior.get("sensor") or prior.get("sensors") or prior.get("hours"))
                        and not scope.sensor_reference):
                    observation = {"date":prior["day"]}
        if observation and plan.get("intent_type") == "query_tool" and (
                (plan.get("tool") == "daily_profile" and (
                    not (plan.get("params") or {}).get("road_id")
                    or scope.sensor and plan["params"]["road_id"] in (scope.sensor,"METR-"+scope.sensor)))
                or (plan.get("tool") == "dashboard_stats" and (plan.get("params") or {}).get("metric") == "hourly")):
            if query_scope.affirmed(query_scope.POINT_REFERENCE, state["question"]) and not scope.sensor:
                return {"output":query_scope.sensor_clarification(scope.model_copy(update={"issue":"subject"}),state["lang"]),"error":None}
            state = dict(state, scope=scope.model_copy(update={"mean":True}))
        scope = dialogue.resolve(state, observation=observation)
        if scope != state["scope"]:
            reasons.append("dialogue_scope")
        if scope.issue and not scope.roads and not scope.relative and not dialogue.EXCLUDE.search(state["question"]) and not scope.mean:
            reasons.append("scope_conflict")
            return {"scope":scope,"validated":{"intent_type":"clarify","reason":scope.issue},"error":None}
        if scope.mean and scope.issue in ("time","date","subject") and not scope.relative and not scope.roads:
            reasons.append("missing_speed_slot")
            return {"scope":scope,"validated":{"intent_type":"missing_speed_slot"},"error":None}
    updated = _validate(dict(state, scope=scope), reasons)
    if updated.get("error") and state["attempts"] < 2:
        return updated
    return dict(updated, scope=scope)


def _presentation(state, validated, reasons):
    from engine.agent import language_switch

    plan = state["plan"]
    spec = reply_state.Presentation.model_validate(plan)
    validated = dict(validated, **spec.model_dump(), detail=plan.get("detail", "normal"))
    if language_switch(state["question"]):
        reasons.append("language_switch")
        validated.update(intent_type="system_meta", topic="language", format="auto")
    elif validated["topic"] == "language" and validated["intent_type"] in ("memory", "chat"):
        reasons.append("language_topic")
        validated["intent_type"] = "system_meta"
    elif validated["intent_type"] == "revise_reply":
        validated["format"] = reply_state.resolve_format(validated)
    return validated


def _validate(state: UnifiedState, reasons: list[str]) -> Dict[str, Any]:
    signals = dict(state.get("signals") or {})
    signals["question"] = state["question"]
    signals["unified_graph"] = True
    if state.get("ordinal_date"):
        signals["ordinal_date"] = state["ordinal_date"]
    last = state.get("last") or {}
    last_result = last.get("result") if isinstance(last.get("result"), dict) else {}
    question = state["question"]
    road_state = last_result.get("road_search") or last.get("road_search") or {}
    signals["pending_road_date"] = road_state.get("phase") == "date"
    scope = state["scope"]
    signals["scope_bounds"] = scope.bounds
    if scope.mean and scope.start and scope.start==scope.end and (
            dialogue.offset(question) or re.search(r"(?:最后一|最末一|第一)天",question)):
        signals["question"] = scope.start.isoformat()
    proposed = state.get("plan") or {}
    # compare_periods has no parameters and exactly one fixed pair of windows.
    # Reuse its materialized card when the requested second step can run there.
    # Never generalize this to tools whose source data or arguments vary.
    if (proposed.get("intent_type") == "query_tool" and proposed.get("analysis")
            and proposed.get("tool") == last.get("tool") == "compare_periods"
            and not proposed.get("params") and last.get("result_id")
            and {"change", "level"} <= state["views"].keys()
            and not re.search(r"重查|重新|重算|刷新|refresh|recalculate|again|tính lại", question, re.I)):
        read = dict(proposed, tool="analyze_result", params=proposed["analysis"])
        return validate_read(state, read, signals)
    # Only protect operations with UI side effects. A request to interpret
    # a value can legitimately resolve to a read or a knowledge lookup.
    if (state["views"] and proposed.get("intent_type") in ("knowledge", "result_action")
            and action_plan.explains_metric(question) and not knowledge.search(question)):
        active = (last.get("last_read") or {}).get("view")
        if active in state["views"] or len(state["views"]) == 1:
            read = dict(intent_type="query_tool", tool="analyze_result",
                        params=dict(view=active if active in state["views"] else next(iter(state["views"])), op="basis"))
            return validate_read(state, read, signals)
    if (proposed.get("intent_type") == "knowledge" and (state["views"] or last.get("snapshots"))
            # The scope of a verified observation is also a grounding source.
            # Absence of lexical card matches must not overwrite a semantic
            # request about what can be inferred from that observation.
            and grounded.observation_scope(last) is None
            and knowledge.lookup_terms(question) is None and state["attempts"] == 1):
        return {"validated": None, "error": {
            "code": "no_retrieval_target",
            "message": "知识库没有匹配的检索对象。有快照时解释读数、差值由来用 turn.op=explain 和 subject 指定测点。其他旧结果才用 analyze_result。"
                       "两个周榜是否同一测点用 leaders。不可从数据推出原因，无法回答就澄清。"}}
    if proposed.get("tool") == "analyze_result":
        return validate_read(state, proposed, signals)
    positions = result_tools.positions_in(question)
    if (len(positions)==1 and "days" in state["views"] and day_constraints.requests_map(question)
            and len(state["views"]["days"])>1 and not knowledge.search(question)
            and not day_constraints.explicit_day_order(question)
            and proposed.get("intent_type") in ("query_tool","result_action")
            and not any(signals.get(k) for k in ("hard_refusal","region_out","realtime","year_out","unsupported_metric","chicago_word"))):
        days = state["views"]["days"]
        if not 1 <= positions[0] <= len(days):
            return {"validated":None,"error":{"code":"needs_user","message":"日期排名超出原卡范围"}}
        reasons.append("ranked_date")
        return {"validated":{"intent_type":"map_ranked_date","date":days[positions[0]-1]["label"]},"error":None}
    if (proposed.get("intent_type") not in reply_state.INTENTS
            and getattr(getattr(state["agent"], "ds", None), "source", None) == "METR-LA"):
        if signals.get("year_out") or (signals.get("chicago_word") and
                                      "chicago_query" not in state["agent"].tool_catalog):
            reasons.append("dataset_boundary")
            proposed = dict(proposed, intent_type="refuse_out_of_scope", tool=None, params={})
        else:
            # Use the same eligibility checks as execution. A dated map or site
            # extremum has a known date and cannot be a ranking across days.
            if scope.start and scope.start == scope.end:
                from engine.direct_queries import dated_site_match
                signals["dated_observation"] = bool(
                    state["agent"]._map_date_params(question) or dated_site_match(question))
            # Scope can complete an underspecified measurement tool, never
            # promote a conversation, refusal or card operation to a query.
            resolved = scope.resolve_plan(proposed, question, signals)
            if resolved != proposed:
                proposed = resolved
                reasons.append("measurement_scope")
    bound = scope.bind(proposed)
    if bound != proposed:
        reasons.append("calendar_scope")
    proposed = bound
    validated, error = intent_planner.validate_plan(
        proposed, state["agent"].tool_catalog, signals)
    if error and error.get("code")=="hard_guard" and signals.get("realtime"):
        reasons.append("realtime_boundary")
        return {"validated":{"intent_type":"refuse_out_of_scope", "reason":"realtime_unavailable",
                             "proposed_intent": proposed.get("intent_type")},"error":None}
    # A low speed is not incident evidence. The curated incident note is the
    # only grounded answer to an accident-confirmation question.
    if (not error and validated and not signals.get("year_out")
            and not signals.get("chicago_word") and "incident" in knowledge.search(question)
            and validated.get("intent_type") != "knowledge"):
        validated = None
        error = {"code": "incident_evidence_required",
                 "message": "事故确认必须依据 incident 证据说明，不得由速度结果推断或重算",
                 "expected_intent": "knowledge"}
    # A command that operates on a trusted stored result must never become a
    # new map/query and overwrite that result. This is an execution-integrity
    # check, not a pre-model route: the model has already planned this turn.
    local = getattr(state["agent"], "_local", None)
    action_context = getattr(local, "action_context", None)
    bound_read = False
    if not error and validated and action_context:
        should_use_stored = scope.can_replay() and action_plan.should_handle(question, action_context)
        if (validated.get("intent_type") == "query_tool" and should_use_stored
                and validated.get("tool")=="visualize_map" and action_plan.has_ui_operation(question)):
            validated = None
            error = {"code": "stored_result_action_required",
                     "message": "该句是在操作上一份可信结果，不得发起新查询或覆盖旧结果",
                     "expected_intent": "result_action"}
        elif (validated.get("intent_type") == "result_action" and not should_use_stored
                and not (scope.can_replay() and proposed.get("command"))):
            validated = None
            error = {"code": "stored_result_action_not_applicable",
                     "message": "该句包含新的计算/知识请求，不是对上一份结果的纯操作",
                     "expected_intent": "query_tool 或 knowledge"}
        elif validated["intent_type"] == "result_action":
            command = proposed.get("command")
            if command is None:
                command = {"action": "answer_from_context", "arguments": {}}
            command, error = action_plan.validate_action(command, action_context)
            if not error:
                validated["command"] = command
                bound_read = (command["action"] == "answer_from_context"
                              and action_context.get("result_id") == last.get("result_id"))
    if not error and validated and (validated["intent_type"] in reply_state.INTENTS
                                    or (validated["intent_type"] == "memory" and proposed.get("topic") == "language")):
        validated = _presentation(state, validated, reasons)
    if not error and validated and road_state.get("choices") \
            and validated.get("intent_type") != "query_tool" \
            and _road_choice_reply(question, road_state):
        validated = None
        error = {"code": "road_selection_required",
                 "message": "上一份结果正在等待选路，当前句命中道路候选，必须继续道路流程",
                 "expected_intent": "query_tool",
                 "road_search": road_state}
    # A bare numeric turn may be a road/sensor choice, a count, or a date
    # fragment. Without a positive candidate match the model must use the
    # stored context or clarify; it is neither a greeting nor a stored-result
    # UI action by itself.
    if not error and validated \
            and validated.get("intent_type") not in ("query_tool", "clarify") \
            and re.fullmatch(r"[0-9]{1,12}", question.strip()):
        validated = None
        error = {"code": "numeric_context_required",
                 "message": "纯数字输入需要结合上下文解析，不得当成寒暄",
                 "expected_intent": "query_tool 或 clarify"}
    # Bind intervention retrieval to the analytical product that owns the
    # active evidence. Never pass model-authored "known_evidence" as observed
    # data, or let the legacy index sample replace a paired speed cohort.
    if (not error and validated and last.get("tool") == "weekly_diagnosis"
            and (last.get("result") or {}).get("kind") == "road_week"):
        sections = None
        if validated.get("intent_type") == "query_tool" and validated.get("tool") == "retrieve_measures":
            sections = ["advice", "explain"]
        elif validated.get("intent_type") == "knowledge":
            sections = knowledge.weekly_binding(state["agent"].llm, question, last["result"].get("road_context") or {})
        if sections:
            reasons.append("weekly_evidence")
            validated = dict(intent_type="road_week",
                             proposed_tool=validated.get("tool") or validated["intent_type"],
                             road=dict(mode="follow", operation="inspect", sections=sections))
    if (not error and validated and signals.get("memory_ask") and not bound_read
            and validated["intent_type"] not in ("memory", "road_week")
            and not (validated["intent_type"] == "system_meta" and validated.get("topic") == "language")):
        validated = None
        error = {"code": "memory_facts_required",
                 "message": "用户在索取当前会话真实记忆，应返回 memory 而非系统能力说明",
                 "expected_intent": "memory"}
    # A second malformed/non-executable model plan is a model/protocol failure,
    # not proof that the user's wording was unclear. Preserve the validation
    # evidence and allow only the explicitly labelled post-failure fallback.
    if error and int(state.get("attempts") or 0) >= 2 and error.get("code") not in (
            "rank_map_conflict", "rank_order_conflict", "range_overflow", "dated_map_required",
            "rank_map_required", "day_count_mismatch", "single_day_conflict",
            "stored_result_action_not_applicable", "stored_result_action_required"):
        error = {"code": "planner_unavailable", "fault_type": "invalid_schema",
                 "message": "model plan failed validation after one repair",
                 "validation_error": error}
        validated = None
    if validated and not error and proposed != state.get("plan"):
        validated["scope_adjusted"] = True
        validated["proposed_tool"] = (state.get("plan") or {}).get("tool")
        validated["proposed_intent"] = (state.get("plan") or {}).get("intent_type")
    if validated and not error:
        validated["detail"] = proposed.get("detail","normal")
        if validated["intent_type"] == "query_tool":
            validated = _bind_query(state, validated, reasons)
    return {"validated": validated, "error": error}


def _bind_query(state, validated, reasons):
    """Apply server-owned filters once, including single rankings from task edits."""
    params = validated["params"]
    scope = state["scope"]
    if params.get("metric") == "day_rank" and scope.weekdays:
        params["weekdays"] = scope.weekdays
        reasons.append("weekday_filter")
    day = state.get("ordinal_date")
    if (day and not scope.start and params.get("metric") != "day_rank"
            and not any(state["signals"].get(k) for k in dialogue.BLOCK)):
        qnorm = re.sub(r"\s+", "", state["question"].lower())
        if ("dashboard_stats" in state["agent"].tool_catalog and "2012-03-01" <= day <= "2012-06-27"
                and any(k in qnorm for k in ("几点", "小时", "逐时", "每小时", "日内"))):
            validated = dict(validated, tool="dashboard_stats",
                             params=dict(metric="hourly", date=day, date_from_ordinal=True))
            reasons.append("ordinal_hourly")
        elif params.get("date") != day:
            params["model_original_date"] = params.pop("date", None)
            params.update(date=day, date_from_ordinal=True)
            reasons.append("ordinal_date")
    analysis = state["plan"].get("analysis")
    if analysis:
        try:
            validated["analysis"] = result_tools.Analysis.model_validate(analysis).model_dump()
        except ValidationError:
            # A malformed optional step cannot invalidate the primary query.
            reasons.append("invalid_analysis")
            validated["analysis_invalid"] = True
    return validated


def repair_plan(state: UnifiedState) -> Dict[str, Any]:
    try:
        plan = intent_planner.build_plan(
            state["agent"].llm, state["question"], state["agent"].tool_catalog,
            state.get("profile") or "", error=state.get("error"),
            history=state.get("history") or [],
            request=state.get("delivery_request"),
            reply_context=dict(reply_state.planner_context(state), product=state.get("product", {})))
        plan.pop("_delivery", None)
        # The committed proposal had no bound UI target. Reuse the normal
        # read validator for the same day, or let the view binder decline it.
        previous = state.get("decision")
        if previous and "unbound_view" in previous.reasons:
            from engine.turn_plan import Turn
            try:
                read = Turn.model_validate(plan.get("turn"))
            except ValidationError:
                read = None
            if not (read and plan.get("intent_type") == "structured_turn" and read.op == "query"
                    and read.ui.mode in ("none", "forbid") and read.change.metric == "speed"
                    and read.change.day == state["scope"].start and read.change.hours in (None, (0, 24))
                    and (read.change.group == "network" or read.change.order)
                    and read.layout.grain != "hour"
                    and not read.model_dump(exclude_defaults=True, exclude={"op","change","ui","layout","view"})
                    and not read.change.model_dump(exclude_defaults=True,
                            exclude={"metric","day","hours","order","group","limit"})):
                plan = previous.proposal
        return {"plan": plan, "error": None, "attempts": int(state.get("attempts") or 0) + 1}
    except Exception as exc:
        return {"plan": {}, "error": {"code": "planner_unavailable", "message": str(exc),
                          "fault_type": _fault_type(exc),
                          "exception_type": type(exc).__name__},
                "attempts": int(state.get("attempts") or 0) + 1}


def route_after_validate(state: UnifiedState) -> str:
    return (state.get("bound_task") or state["decision"]).route


def handle_conversation(state: UnifiedState) -> Dict[str, Any]:
    """A read-only branch. Editing a reply must not run the data pipeline."""
    validated = state["decision"].validated
    if validated.get("intent_type") == "scope_answer":
        # Direct path. No data resolver can reinterpret a product question.
        from engine.conversation import respond
        out = respond(state, validated)
    else:
        out = state["agent"]._unified_dispatch(state)
    trace = out.setdefault("trace", {})
    trace.setdefault("intent_plan",validated)
    trace.setdefault("query_executed",False)
    trace["reply_context_supplied"] = bool(state.get("previous_reply"))
    return {"output":out}


def execute(state: UnifiedState) -> Dict[str, Any]:
    output = state["agent"]._unified_dispatch(state)
    result = {"output": output}
    decision = state.get("decision")
    validated = (decision.validated if decision else state.get("validated")) or {}
    if (validated.get("intent_type") == "query_tool"
            and (output.get("trace") or {}).get("query_executed")
            and output.get("tool") in ("compare_periods", "dashboard_stats", "observed_speed")):
        # Bind against the *new* materialized result. Old views must never
        # fill a missing column or a missing row on the new card.
        views = result_tools.project(output)
        previous = (state["last"].get("result") or {}).get("analysis")
        # Direct node callers may supply a draft without a graph decision.
        analysis = (validated if decision else state.get("plan") or {}).get("analysis")
        analysis = result_tools.derive_request(analysis, views, state["question"], previous)
        if not analysis:
            if validated.get("analysis_invalid"):
                output["trace"]["analysis_status"] = "unavailable"
            return result
        try:
            spec = result_tools.bind(analysis, views, state["question"])
        except ValueError:
            output["trace"]["analysis_status"] = "unavailable"
        else:
            result.update(views=views, messages=read_messages(spec))
    return result


def analysis_note(lang):
    return {"zh": "已保留查询结果，但这些数据不足以完成追加分析。",
            "vi": "Đã giữ kết quả, nhưng chưa đủ dữ liệu để phân tích thêm."}.get(
                lang, "The result is available, but the requested analysis could not be verified.")


def present(state):
    decision = state.get("decision")
    validated = (decision.validated if decision else state.get("validated")) or {}
    if state.get("messages"):
        msg = state["messages"][-1]
        if "output" in state:
            fresh = state["output"]
            fresh["trace"]["analysis_status"] = msg.status
            if msg.status == "success":
                fresh["result"]["analysis"] = msg.artifact
                fresh["answer"] = msg.content + "\n\n" + fresh["answer"]
            else:
                fresh["answer"] += "\n\n" + analysis_note(state["lang"])
            return {"output": fresh}
        rid = state["last"].get("result_id")
        ok = msg.status == "success"
        result = dict(kind="result_analysis", source_result_id=rid, needs_user=not ok,
                      query_executed=False, **(msg.artifact or {}))
        note = {"zh":"原卡没有足够的有效数据，无法比较。",
                "vi":"Không đủ dữ liệu để so sánh."}.get(state["lang"],"Not enough valid values to compare.")
        answer = msg.content if ok else note
        source = state["last"].get("result") or {}
        if ok and result["view"] == "hours" and source.get("date"):
            answer = f"{source['date']} · {source.get('scope_label') or ''}\n\n{answer}"
        out = dict(answer=answer, tool="general", via="result-analysis",
                   result=result, result_id=rid, synth_via="verified-facts", planner_status="ok",
                   tool_status="ok" if ok else "failed",
                   trace=dict(tool="analyze_result", source_result_id=rid, query_executed=False,
                              intent_plan=validated, tool_status=msg.status))
    else:
        out = state["output"]
        detail = validated.get("detail")
        text = None if out.get("answer") else result_tools.summary(out, state["lang"], detail, state["question"])
        if text and not out.get("answer"):
            out = dict(out, answer=text, synth_via="verified-facts")
    if (out.get("result") or {}).get("kind")=="road_week" and out.get("via")=="road-decision":
        from engine.road_answer import compose
        from engine.window_comparison import project
        out = project(state,out) or compose(state,out)
        delivery=(validated.get("road") or {}).get("delivery") or {}
        if delivery.get("form","normal") in ("normal","text") and not any(
            delivery.get(k) for k in ("chars","sentences","lines","fields")):
            from engine.paragraphs import paragraphs
            out["answer"]=paragraphs(out["answer"],state["lang"])
    elif (out.get("via") in ("conversation","knowledge","result-analysis")
          and validated.get("format", "auto") == "auto"
          and validated.get("intent_type") != "revise_reply" and out.get("answer")):
        from engine.paragraphs import paragraphs
        out["answer"]=paragraphs(out["answer"],state["lang"])
    if (out.get("trace") or {}).get("analysis_status") == "unavailable":
        out["answer"] += "\n\n" + analysis_note(state["lang"])
    if state.get("views") and (out.get("result") or {}).get("kind") == "intent_clarify":
        positions = result_tools.positions_in(state["question"])
        largest = max(map(len, state["views"].values()))
        if positions and max(positions)>largest and state["lang"]=="zh":
            out["answer"] = f"这张卡最多列到第 {largest} 名，没有第 {max(positions)} 名。请选一个已列出的名次。"
    return {"output":out}


def measured(node_name, fn):
    # Keep only timing and machine-readable codes. No prompts, responses or credentials.
    def invoke(state):
        start = monotonic()
        result = control.invoke(state, node_name, fn)
        event = dict(node=node_name, ms=round((monotonic()-start)*1000))
        error = result.get("error") or {}
        if error:
            detail = error.get("validation_error")
            event["error"] = (detail if isinstance(detail,dict) else error).get("code")
        if result.get("plan"):
            event.update(intent_decision.labels(result["plan"], "proposed"))
        if result.get("decision"):
            event.update(result["decision"].trace())
        emitted=result.get("output") or {}
        if emitted:
            record=emitted.get("trace") or {}
            event["recomputed"]=bool(record.get("query_executed"))
            event["actions_proposed"]=len(emitted.get("actions") or [])
            if node_name=="present":
                event["writer_rejections"]=len(record.get("writer_errors") or [])
                event["has_answer"]=bool((emitted.get("answer") or "").strip())
        return dict(result, events=state.get("events", []) + [event])
    return invoke


def after_task(state):
    if state.get("error"):
        return "repair_plan"
    if state.get("output"):
        return "present"
    frame = state.get("frame")
    if len(state["groups"]) < (len(frame._jobs) if frame else len(state["jobs"])):
        return "execute_task"
    return "merge_results"


def structured_turn(state):
    from engine.turns import process
    turn = state["turn"]
    if "bound_map_action" in state["decision"].reasons:
        from engine.turns import fail
        local = state["agent"]._local
        ctx = local.action_context
        if (not ctx or ctx.get("invalid_reference") or
                ctx.get("result_id") != state["last"].get("result_id")):
            return {"output":fail(state,"target conflict")}
        response = local.action_executor(state["question"],ctx,{"action":"open_map","arguments":{}})
        for action in response.get("actions",[]):
            if ((turn.ui.day and action.get("date")!=turn.ui.day.isoformat()) or
                    (turn.ui.sensor and action.get("sensor_id")!=turn.ui.sensor)):
                return {"output":fail(state,"target conflict")}
        return {"output":response}
    return {"output":process(state,turn)}


def _compile():
    """Bind once per attempt, execute the selected capability, then publish once."""
    from engine import auxiliary, sample_evidence, turn_effects

    graph = StateGraph(UnifiedState)
    graph.add_sequence([
        ("load_context", measured("load_context", load_context)),
        ("model_plan", measured("model_plan", model_plan)),
    ])
    graph.add_edge(START, "load_context")
    validation = measured("validate", validate)

    def commit(state):
        update = control.commit_update(state, validation(state))
        return Command(update=update, goto=update["frame"].task.route)

    graph.add_node("validate", commit, destinations=intent_decision.ROUTES)
    graph.add_node("repair_plan", measured("repair_plan", repair_plan))
    graph.add_edge("model_plan", "validate")
    graph.add_edge("repair_plan", "validate")

    # All terminal capabilities share the same presentation and effect boundary.
    readers = ToolNode([result_tools.analyze_result], handle_tool_errors=(ValueError,))
    for name, operation in (
        ("conversation", handle_conversation),
        ("read_result", readers.invoke),
        ("structured_turn", structured_turn),
        ("road_decision", task_control.execute_road),
        ("sample_evidence", sample_evidence.execute),
        ("forecast", lambda state: {
            "output": auxiliary.forecast(state, state["validated"]["params"])
        }),
        ("merge_results", task_graph.merge_results),
    ):
        graph.add_node(name, measured(name, operation))
        graph.add_edge(name, "present")

    graph.add_node("execute", measured("execute", execute))
    graph.add_conditional_edges("execute", lambda state:
        "read_result" if state.get("messages") else "present", ["read_result", "present"])
    graph.add_sequence([
        ("execute_task", measured("execute_task", task_graph.execute_task)),
        ("verify_task", measured("verify_task", task_graph.verify_task)),
    ])
    graph.add_conditional_edges("verify_task", after_task,
                                ["execute_task", "repair_plan", "merge_results", "present"])

    def publish(state):
        out = state["output"]
        turn_effects.finalize(state, out)
        return {"output": out}

    graph.add_sequence([
        ("present", measured("present", present)),
        ("publish", measured("publish", publish)),
    ])
    graph.add_edge("publish", END)
    return graph.compile()


_COMPILED = None
_LOCK = threading.Lock()


def run_unified(agent, question, lang="zh", road_context=None):
    global _COMPILED
    if _COMPILED is None:
        with _LOCK:
            if _COMPILED is None:
                _COMPILED = _compile()
    local = getattr(agent,"_local",None)
    initial = {
        "ui_lang":getattr(local,"ui_lang",None) or lang or "zh",
        "lang_source":getattr(local,"lang_source",None) or "question",
        "lang_mode":getattr(local,"lang_mode",None) or "auto",
        "agent": agent, "question": question, "lang": lang or "zh",
        "road_context": road_context, "signals": agent._signals(question),
    }
    state = _COMPILED.invoke(initial,config={"recursion_limit":32})
    state = state["frame"].inputs(state, "publish")
    out = state["output"]
    trace = out.setdefault("trace", {})
    if state.get("bound_task"):
        trace["task_contract"] = state["frame"].trace()
    result = out.get("result") or {}
    act = state["decision"].proposal.get("act")
    if act in dialogue.ACTS:
        trace["dialogue_act"] = act
    if result.get("kind")=="road_week":
        context=result["road_context"]
        trace["observed_scope"]=state["scope"].model_dump(mode="json",exclude_defaults=True)
        trace["query_scope"]={key:context.get(key) for key in ("hours","weekdays","include_dates","exclude_dates")}
    else:
        trace["query_scope"] = state["scope"].model_dump(mode="json", exclude_none=True)
    trace.update({
        "orchestrator": "langgraph",
        "steps": state["events"],
        "graph_nodes": [e["node"] for e in state["events"]],
        "planner_attempts": state.get("attempts") or 0,
        "history_messages": len(state.get("history") or []),
        "checkpoint_supplied": bool(state.get("last")),
        "model_judged": not bool((state.get("error") or {}).get("code") == "planner_unavailable"),
    })
    if (state.get("error") or {}).get("code") == "planner_unavailable":
        trace["model_judged"] = False
        trace.setdefault("fault_type", (state.get("error") or {}).get("fault_type") or "model_error")
    return out
