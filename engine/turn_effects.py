"""Last boundary before returning a response. No data lookup or replanning."""

from uuid import uuid4

from engine import action_plan, view_goal


def permitted(state, action, out):
    trace = out["trace"]
    decision = state.get("decision")
    if not decision or decision.error or state.get("error"):
        return False
    if decision.route == "read_result":
        return False
    if not isinstance(action, dict) or not isinstance(action.get("type"), str):
        return False
    kind = action["type"]
    if not action_plan.ACTIONS.get(kind, {}).get("ui"):
        return False
    # Vetoes and explicit authorizations belong to this turn only.
    if kind == "export_chat":
        # Only a successful whole-chat plan may request a fresh grant.
        if (decision.intent != "meta_export" or decision.route != "execute"
                or action != {"type": kind}
                or out.get("planner_status") != "ok"
                or (out.get("result") or {}).get("kind") != "meta_export"):
            return False
    elif decision.intent not in {
        "navigate",
        "structured_turn",
        "map_ranked_date",
        "query_tool",
        "result_action",
    }:
        return False
    command = (decision.validated or {}).get("command") or {}
    if decision.intent == "result_action" and command.get("action") != kind:
        return False
    confirmed = state.get("confirmed_action")
    if isinstance(confirmed, view_goal.Selection):
        # Compare the published coordinates to the frozen grant, including
        # absent coordinates. JSON booleans and floats are not integer hours.
        return (
            kind == action_plan.VIEW_ACTIONS[view_goal._target(confirmed.product)]
            and action.get("date") == confirmed.day.isoformat()
            and type(action.get("hour")) is type(confirmed.hour)
            and action.get("hour") == confirmed.hour
            and action.get("sensor_id") == confirmed.sensor
        )
    if confirmed and kind != "export_chat":
        return kind == confirmed
    turn = state.get("turn")
    source = getattr(turn, "source", None)
    reference = source if source in ("faster", "slower") else None
    if kind == "open_map" and getattr(turn, "op", None) == "ui":
        winner = getattr(state.get("delivery_request"), "winner", None)
        if winner:
            direction = "faster" if winner == "higher" else "slower"
            if reference and direction != reference:
                return False
            reference = direction
    return action_plan.authorized(
        state["agent"].llm,
        state["question"],
        kind,
        condition=trace.get("condition"),
        context=state.get("last"),
        reference=reference,
        command=action,
        geographic=kind == "open_map" and bool(action.get("date")),
    )


def finalize(state, out):
    trace = out.setdefault("trace", {})
    decision = state.get("decision")
    if decision:
        trace["decision"] = decision.trace()
    turn = getattr(getattr(state.get("agent"), "_local", None), "turn", None)
    if isinstance(getattr(getattr(turn, "state", None), "revision", None), int):
        trace["base_revision"] = turn.state.revision
    result = out.get("result") or {}
    actions = out.get("actions") or []
    body = out.pop("_data_answer", "")
    if (
        not actions
        and out.get("via") == "day-map"
        and result.get("kind") == "daily_speed_map"
        and result.get("date")
        and result.get("available")
        and result.get("show_map")
    ):
        rid = out.setdefault("result_id", uuid4().hex[:16])
        body = out["answer"]
        actions = [
            dict(
                type="open_map",
                tool="daily_slowest_sensor",
                date=result["date"],
                result_id=rid,
                action_id=uuid4().hex,
            )
        ]
    if actions:
        approved = (
            isinstance(actions, list)
            and len(actions) == 1
            and permitted(state, actions[0], out)
        )
        trace["action_authorized"] = bool(approved)
        out["actions"] = actions if approved else []
        if approved and actions[0]["type"] == "export_chat":
            out["actions"] = [dict(type="export_chat", action_id=uuid4().hex)]
        if not approved:
            out.pop("action_plan", None)
            if result.get("kind") == "meta_export":
                out["via"] = "export-help"
                if isinstance(out.get("route"), dict):
                    out["route"]["via"] = out["via"]
                out["result"] = {"kind": "export_help", "query_executed": False}
                body = {
                    "zh": "未下载。要手动保存当前对话的诊断 JSON，可在「依据与导出」中选择「导出诊断」。文件含附件预览，分享前请检查隐私信息。",
                    "en": "No download started. To save this chat’s diagnostic JSON manually, choose Sources & export → Export diagnostics. Check attachment previews before sharing.",
                    "vi": "Chưa tải xuống. Để lưu JSON chẩn đoán của cuộc trò chuyện này, chọn Nguồn và xuất → Xuất chẩn đoán. Hãy kiểm tra bản xem trước tệp đính kèm trước khi chia sẻ.",
                }[state["lang"]]
            out["answer"] = body or action_plan.NO_ACTION[state["lang"]]
    trace["effect_count"] = len(out.get("actions") or [])
