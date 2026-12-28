"""Bind a requested presentation to its data product before choosing a tool.

The semantic pass describes the goal, never fills coordinates or grants a
permission. A consultation stores a single, expiring reference, not an action.
"""
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from engine import action_plan, dashboard_data, dialogue, query_scope, result_tools
from engine.turn_plan import Turn, Sensor


class ViewGoal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    task: Literal["view"]
    product: Literal["hourly_map", "daily_dashboard"]
    mode: Literal["ask", "execute"]
    source: Literal["explicit", "consultation"] = "explicit"


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    product: Literal["hourly_map", "daily_dashboard"]
    day: date
    hour: int | None = Field(None, strict=True, ge=0, le=23)
    sensor: Sensor | None = None
    version: str


def instructions(reference):
    spec = """
单日数据分析用 task=data，包括用实测均速定位拥堵地点、比较测点、追问最慢时段。地点是分析维度，不代表请求操作界面。
仅当用户明确询问或要求打开某个单日视图时用
{"request":{"task":"view","product":"hourly_map"或"daily_dashboard","mode":"ask"或"execute","source":"explicit"或"consultation"}}。
hourly_map 是指定日期及整点的单日实测地图，可指定一个测点。daily_dashboard 是指定一天的全网看板，不支持小时或单点。
参数由服务器绑定，不输出日期或数值。咨询能否查看选 ask，仅本轮明确要求立即打开才选 execute。
explicit 表示本句直接指定条件。consultation 仅表示用户明确原样沿用紧邻上次咨询的全部条件。改变或取消条件不能用 consultation。
上述任务不适用于转述、取消、条件命令、仅需计算、重新定位已有结果、周指数、道路排名或首页跳转。
"""
    return spec + ("\n上一次可引用的咨询目标（仅参数，无执行许可）：" + str(reference)
                   if reference else "\n无可引用的咨询目标。")


def _target(product):
    return "map" if product == "hourly_map" else "dashboard"


def select(state, goal, raw, *, daily_map=False):
    agent = state["agent"]
    context = getattr(getattr(agent, "_local", None), "action_context", None) or {}
    if (getattr(getattr(agent, "ds", None), "source", None) != "METR-LA"
            or context.get("invalid_reference")
            or any(state["signals"].get(k) for k in dialogue.BLOCK)
            or result_tools.positions_in(state["question"])
            or raw.start != raw.end
            or raw.model_dump(exclude_defaults=True, exclude={"start","end","hours","sensor","mean"})):
        raise ValueError("unbound view")
    day, hours, sensor = raw.start, raw.hours, raw.sensor
    if goal.source == "consultation":
        prev = Selection.model_validate(state["last"].get("consultation"))
        if prev.product != goal.product or prev.version != agent.ds.version:
            raise ValueError("incompatible view")
        if (day and day != prev.day or sensor and sensor != prev.sensor
                or hours and (prev.hour is None or hours != (prev.hour, prev.hour + 1))):
            raise ValueError("not an exact reference")
        day, sensor = prev.day, prev.sensor
        hours = None if prev.hour is None else (prev.hour, prev.hour + 1)
    if not day or day.isoformat() not in dashboard_data.daily()["days"]:
        raise ValueError("unavailable day")
    if goal.product == "hourly_map":
        if (not hours and not daily_map) or (hours and hours[1] != hours[0] + 1):
            raise ValueError("one full hour required")
        if sensor and sensor not in dashboard_data.daily()["sensors"]:
            raise ValueError("unknown sensor")
    elif hours or sensor:
        raise ValueError("dashboard only supports network days")
    return Selection(product=goal.product, day=day, hour=hours[0] if hours else None,
                     sensor=sensor, version=agent.ds.version)


MAP_LEGEND = ("可查看单日地图上的测点小时均速，缺测点为灰色。",
    "The daily map shows hourly sensor speeds. Missing readings are gray.",
    "Bản đồ ngày hiển thị tốc độ trung bình giờ. Điểm thiếu dữ liệu có màu xám.")

def _consult(selection, lang):
    from engine.turn_view import local
    label = str(selection.day)
    if selection.hour is not None:
        label += f" {selection.hour:02}:00"
        if selection.sensor:
            label += " · " + selection.sensor
        detail = local(lang, *MAP_LEGEND)
    else:
        detail = local(lang, "可查看全网全天的分析看板。", "The dashboard covers the whole network for that day.",
                       "Bảng phân tích hiển thị toàn mạng trong ngày này.")
    return dict(tool="general", via="fact-projection", synth_via="verified-facts",
                result=dict(kind="information", field=selection.product),
                trace=dict(ui_mode="ask", query_executed=False), actions=[],
                answer=label + " · " + detail,
                _consultation=selection.model_dump(mode="json"))


def _ranking_question(state, goal, raw):
    """An existing road group can be explained, but is not a map coordinate."""
    last = state.get("last") or {}
    if (goal.mode != "ask" or goal.product != "hourly_map" or goal.source != "explicit"
            or last.get("tool") != "weekly_diagnosis"
            or last.get("displayed_result_id") not in (None, last.get("result_id"))
            or any(state["signals"].get(k) for k in dialogue.READ_BLOCK)
            or raw.model_dump(exclude_defaults=True, exclude={"roads", "mean"})):
        return None

    # Retain the executor's checks on the source, data version and rank. Match
    # names only against this ranking; never choose a representative sensor.
    ranks = result_tools.positions_in(state["question"])
    if raw.roads:
        ranking = (last.get("result") or {}).get("ranking") or []
        by_name = {row["name"]: row["rank"] for row in ranking}
        if any(name not in by_name for name in raw.roads):
            return None
        named = [by_name[name] for name in raw.roads]
        if ranks and set(ranks) != set(named):
            return None
        ranks = ranks or named
    return Turn(op="ui", positions=ranks, ui={"mode": "ask", "target": "map"})


def bind(state, candidate, reasons):
    """Compile both first-class goals and legacy proposals to one checked query."""
    kind = candidate.get("intent_type")
    explicit = kind == "view_goal"
    raw = None
    mixed = None
    if explicit:
        try:
            goal = ViewGoal.model_validate(candidate.get("goal"))
        except ValueError:
            return {"error":{"code":"needs_user", "message":"Invalid view goal."}}
    else:
        # Adapters for prior planner protocols. Only lower an unambiguous,
        # complete network map, preserving all other scoped plans as written.
        if kind != "structured_turn" and not getattr(state.get("scope"), "start", None):
            return None
        mode = "execute"
        if kind == "navigate":
            if (candidate.get("target") != "map" or candidate.get("params") not in (None,{})
                    or candidate.keys() - {"intent_type","target","params","confidence"}):
                return None
        elif kind == "query_tool":
            if (candidate.get("tool") != "visualize_map"
                    or "visualize_map" not in state["agent"].tool_catalog):
                return None
        elif kind == "structured_turn":
            try:
                plan = Turn.model_validate(candidate.get("turn"))
            except ValueError:
                return None
            if plan.op == "query" and plan.ui.mode == "execute":
                # A view's coordinates and metric do not prove that the user
                # wants a separate measurement. Bind the requested deliverable
                # first. Ambiguous projections use the existing quoted reader.
                request = state.get("delivery_request")
                if (request and request.task == "data"
                        and (request.answer in ("number", "timestamps") or request.speed_unit)):
                    return None
                raw = query_scope.extract(state["question"], bind_clock=True, bind_view=True)
                if raw.mean or raw.site_count or raw.rank_count:
                    from engine.intent_planner import _readonly_reply
                    if _readonly_reply(state["agent"].llm, state["question"]) in ("number", "fields"):
                        return None
                mixed = plan
            elif (plan.op != "ui" or plan.ui.target != "map" or plan.ui.mode not in ("ask","execute")
                    or plan.ui.detail == "cancel"
                    or not getattr(state.get("scope"), "start", None)
                    or plan.model_dump(exclude_defaults=True, exclude={"op","ui"})
                    or plan.ui.model_dump(exclude_defaults=True, exclude={"mode","target","day","detail"})
                    or plan.ui.day not in (None,state["scope"].start)):
                return None
            mode = plan.ui.mode
        else:
            return None
        if mixed is None:
            raw = query_scope.extract(state["question"], bind_clock=True, bind_view=True)
            if (not raw.hours or not raw.start or raw.start != raw.end
                    or raw.model_dump(exclude_defaults=True, exclude={"start","end","hours"})):
                return None
        product = "daily_dashboard" if mixed and mixed.ui.target == "dashboard" else "hourly_map"
        goal = ViewGoal(task="view", product=product, mode=mode)
    try:
        raw = raw or query_scope.extract(state["question"], bind_clock=True, bind_view=True)
        question = _ranking_question(state, goal, raw)
        if question is not None:
            # Keep view_goal as the accepted intent. No action permission or
            # reusable day/hour consultation can come from a ranking.
            reasons.append("weekly_map_scope")
            return {"turn": question, "validated": candidate, "error": None}
        selection = select(state, goal, raw, daily_map=mixed is not None)
        if mixed:
            # A grant for one location must never release a ranking or another slice.
            query = mixed.change.resolve()
            if (query.day != selection.day or query.hours != raw.hours
                    or query.sensor != selection.sensor or query.sensors
                    or query.group != ("sensors" if selection.sensor else "network")
                    or mixed.ui.day not in (None, selection.day)
                    or mixed.ui.sensor not in (None, selection.sensor)
                    or mixed.ui.position or mixed.subjects or mixed.cohort == "selected"):
                raise ValueError("view and query differ")
    except ValueError:
        reasons.append("unbound_view")
        if (state.get("attempts") == 1 and explicit and goal.source == "explicit"
                and goal.mode == "execute" and goal.product == "hourly_map"
                and raw and raw.start and raw.start == raw.end and raw.start == state["scope"].start
                and not raw.model_dump(exclude_defaults=True, exclude={"start","end","mean"})
                and not state.get("rejected_reference") and not any(state["signals"].get(k) for k in dialogue.BLOCK)):
            return {"error":{"code":"unbound_view", "message":
                    "单日小时地图缺少小时。请重新核对原始意图。只有用户需要数据分析时才用只读 turn.query 查询原日实测，禁止界面操作。若需要打开页面或条件不全，请澄清。"}}
        return {"output":action_plan.declined_view(state["lang"],candidate,needs_binding=True),
                "error":None}
    reasons.append("consultation_binding" if goal.source == "consultation" else "view_binding")
    if goal.mode == "ask":
        return {"output":_consult(selection,state["lang"]), "validated":candidate, "error":None}
    confirmation = {}
    if goal.mode == "execute":
        target = _target(goal.product)
        action = action_plan.VIEW_ACTIONS[target]
        ref = selection.model_dump(mode="json",exclude={"version"})
        command = dict(type=action,date=ref["day"],hour=ref["hour"],sensor_id=ref["sensor"])
        if not action_plan.authorized(state["agent"].llm,state["question"],action,
                                      geographic=target=="map", command=command,
                                      consultation=ref if goal.source=="consultation" else None):
            reasons.append("consultation_not_confirmed")
            return {"output":action_plan.declined_view(state["lang"],candidate,needs_binding=True),
                    "error":None}
        confirmation["confirmed_action"] = action
    if mixed:
        return {**confirmation, "turn":mixed, "validated":candidate, "error":None}
    change = dict(metric="speed",day=selection.day,group="network")
    if selection.hour is not None:
        change["hours"] = [selection.hour,selection.hour+1]
    if selection.sensor:
        change.update(sensor=selection.sensor,group="sensors")
    # No direct navigation. The standard observation executor verifies scope
    # and availability. turn_effects separately verifies this turn's permission.
    turn = Turn(op="query", change=change, ui=dict(mode="execute",target=_target(goal.product),
                                                   day=selection.day))
    return {**confirmation, "turn":turn, "validated":dict(intent_type="structured_turn",
                turn=turn.model_dump(mode="json",exclude_defaults=True)), "error":None}


def validate_grain(state, proposal):
    """Reject a day summary that cannot represent an explicit hourly slice.

    This validates the selected capability only. It cannot infer a navigation
    intent or substitute a different tool. The planner may repair once.
    """
    if (proposal.get("intent_type") != "query_tool"
            or proposal.get("tool") not in {"dashboard_stats", "daily_profile"}
            or getattr(getattr(state["agent"], "ds", None), "source", None) != "METR-LA"):
        return None
    scope = state["scope"]
    if not scope.start or scope.start != scope.end or scope.mean:
        return None
    raw = query_scope.extract(state["question"], bind_clock=True, bind_view=True)
    if not raw.hours and raw.issue != "time":
        return None
    return {"code":"incompatible_grain" if state["attempts"] < 2 else "needs_user",
            "message":"全日统计无法绑定所给小时。保留用户目标与时段，取数用 turn.query。"
                      "单日地图用 request.task=view。无法满足则澄清。"}
