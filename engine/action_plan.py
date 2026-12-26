# -*- coding: utf-8 -*-
"""受约束动作计划：把“刚才那个结果拿去操作”变成可校验的动作。

职责边界：
- 模型只输出动作名、参数意图和置信度，不计算任何数字。
- 代码校验动作是否存在、结果是否真实、参数是否合法。
- 缺参或歧义返回 needs_user，不静默选择、不缩水执行。
- 工具/动作失败时把结构化错误回灌模型一次，仍失败则如实澄清。

本模块不替换既有确定性路由器，只处理带可信上下文的界面操作类追问。
"""

import re
from engine.day_constraints import explicit_day_order
from engine.speed_metrics import PROFILE

ACTIONS = {
    "open_map": {"params": ("result_id",), "ui": True, "requires_result": True},
    "export_result": {"params": ("result_id", "format"), "ui": True, "requires_result": True},
    "switch_view": {"params": ("target",), "ui": True, "requires_result": False},
    "answer_from_context": {"params": ("result_id",), "ui": False, "requires_result": True},
    "clarify": {"params": ("reason",), "ui": False, "requires_result": False},
}

# dashboard_stats 的低速 Top10 结果带 sensor_id，可驱动 /la-map 定位传感器
# 2026-12-19：daily_slowest_sensor 的结果带 date+matches，agent_web._action_response
# 第300行早有专用 open_map 分支，此前漏列此工具导致"标出来"被判不支持。
# 2026-12-19：凡结果里带 date 的工具都能"标出来"——地图数据(day_layer)是通用的，
# 只需一个日期。前端 open_map 认 daily_slowest_sensor 的 URL 形态，后端会归一化 tool。
MAP_CAPABLE_TOOLS = ("chicago_query", "visualize_map", "dashboard_stats",
                     "daily_slowest_sensor", "daily_profile", "observed_speed",
                     "query_traffic", "analyze_time_slots", "predict_traffic")

# 2026-12-19：补口语说法"标一下/再标/画一下"，真实用户这么说
_MAP_WORDS = ("地图", "标出", "标注", "高亮", "画出来", "定位", "在图上",
              "标一下", "再标", "画一下", "标出来", "显示出来", "显示", "画一遍")
_EXPORT_WORDS = ("导出", "下载", "保存为", "发我文件")
_VIEW_WORDS = ("数据视图", "问答视图", "切到", "切换到", "返回问答")
# 2026-12-19：补日常指代词——用户真实说法是"这天/现在/那个"，不是"上一轮/该结果"。
_CONTEXT_WORDS = ("刚才", "这个结果", "这份结果", "上面", "上一轮", "它", "前述", "该结果",
                  "这天", "那天", "当天", "现在", "这个", "那个", "刚才那个",
                  "刚查的", "刚说的", "上面那个", "前一轮")
_EXPLAIN_WORDS = ("解释", "再说", "说明", "什么意思", "怎么来的", "怎么算的", "怎么算出来", "计算依据", "计算过程")


def _q(question):
    return re.sub(r"\s+", "", (question or "").strip().lower())


def has_operation_intent(question):
    q = _q(question)
    # 2026-12-15 治本：用户在"问为什么/是什么/能不能"时，即便句子含"地图"等词，
    # 也不是在下执行指令。turn6「当天的拥堵状况为啥不能在地图上表现出来」含"地图"，
    # 原实现命中 open_map → 甩一句"我会打开地图高亮"的空承诺（query_executed=false）。
    # 询问类先排除，交给正常的问答/解释链；只有明确动作请求才进动作卡。
    try:
        from engine.arbitration import is_asking_not_commanding
        if is_asking_not_commanding(question):
            return False
    except Exception:
        _ASK = ("为什么", "为啥", "为何", "怎么回事", "怎么不能", "是什么", "能不能")
        if any(w in q for w in _ASK):
            return False
    return any(w in q for w in _MAP_WORDS + _EXPORT_WORDS + _VIEW_WORDS + _EXPLAIN_WORDS)


def has_explicit_context(question):
    return any(w in _q(question) for w in _CONTEXT_WORDS)


def explains_metric(question):
    q = _q(question)
    return any(word in q for word in _EXPLAIN_WORDS) and not has_ui_operation(q)


def has_ui_operation(question):
    q = _q(question)
    return card_download(q) or any(word in q for word in _MAP_WORDS + _VIEW_WORDS)


def card_download(q):
    """Require positive evidence for the file action, not just a format name."""
    from engine import knowledge
    if knowledge.export_help(q) or knowledge.explicit_chat_export(q):
        return False
    return bool(re.search(r"导出|下载|保存为|发我文件|export|download",q)
                or (re.search(r"csv|json",q) and re.search(r"卡|结果|result",q)))


def should_handle(question, context):
    """只接“带真实结果的操作/解释追问”，普通问题仍走原路由。"""
    if not context or not context.get("result_id"):
        return False
    q = _q(question)
    from engine import knowledge
    if knowledge.export_help(q) or knowledge.explicit_chat_export(q):
        return False
    if card_download(q) and not re.search(r"统计|查询|比较|多少|哪条|哪天|20[0-9]{2}",q):
        return True
    # Asking how to read a map must not replay it, even during fallback.
    if "地图" in q and re.search(r"是什么|什么意思|代表什么|如何看|怎么看", q):
        return False
    if not q or not has_operation_intent(q):
        return False
    explicit_context = any(w in q for w in _CONTEXT_WORDS)
    new_query = any(w in q for w in (
        "查询", "统计", "多少", "哪条", "哪天", "几点", "2012", "2015",
        "2024", "2025", "事故", "天气", "预测", "异常", "堵不堵"))
    # 2026-12-21 T12/T13：会改变"结果对象"的最高级词必须走新查询，不能复用上一份。
    # 「最堵一天标出来」若复用上一份"最不堵"(order=desc)的结果，就会静默把
    # 最不堵的日期标成"最堵"——用户质疑"怎么会完全一致"。这类句子带
    # 最堵/最不堵/最畅通 + 一天/那天，是要重新排名，不是对已有结果做标图。
    # 注意不误伤「把第二名标出来」——那是榜单内名次选择，没有"最X一天"。
    if explicit_day_order(question) or PROFILE.search(question):
        return False
    # 2026-12-19：带指代的操作追问（这天标出来/现在标出来）虽含"这天/现在"，
    # 但 explicit_context 已覆盖，不该被 new_query 误伤。上面 explicit_context 为真时放行。
    if new_query and not explicit_context:
        return False
    return True


def _rule_plan(question, context):
    q = _q(question)
    rid = context.get("result_id")
    tool = context.get("tool") or ""
    candidates = []
    if any(w in q for w in _MAP_WORDS):
        candidates.append(("open_map", {"result_id": rid}))
    if card_download(q):
        fmt = "csv" if "csv" in q else "json"
        candidates.append(("export_result", {"result_id": rid, "format": fmt}))
    if "数据视图" in q or ("切到" in q and "数据" in q):
        candidates.append(("switch_view", {"target": "data"}))
    elif "问答视图" in q or "问答" in q:
        candidates.append(("switch_view", {"target": "agent"}))
    if any(w in q for w in _EXPLAIN_WORDS):
        candidates.append(("answer_from_context", {"result_id": rid}))
    if len(candidates) != 1:
        return None
    action, args = candidates[0]
    if action == "open_map" and tool not in MAP_CAPABLE_TOOLS:
        return {"action": "clarify", "arguments": {"reason": "当前结果不支持地图标注"},
                "confidence": 0.9, "via": "rule"}
    return {"action": action, "arguments": args, "confidence": 0.95, "via": "rule"}


def _system_prompt(context):
    return (
        "你是动作计划器，只输出一个 JSON 对象，不回答用户、不计算任何数字。\n"
        "允许的动作：open_map（把现有结果送到地图）、export_result（导出现有结果，"
        "参数 format=json|csv）、switch_view（参数 target=agent|data）、"
        "answer_from_context（只复述已存结果）、clarify（参数 reason）。\n"
        "若用户要操作上一份结果但缺少对象、动作冲突或现有结果不支持，"
        "输出 clarify；不要猜测，不要编造数字、记录或新条件。\n"
        "输出格式：{\"action\":\"...\",\"arguments\":{...},\"confidence\":0-1}。\n"
        "可信上下文：结果编号 %s；原问题 %s；来源工具 %s。" %
        (context.get("result_id") or "未提供",
         (context.get("question") or "未提供")[:120],
         context.get("tool") or "未提供")
    )


def plan_action(llm, question, context, error=None):
    """规则先判；规则不确定且有模型时，再让模型输出结构化动作。"""
    plan = _rule_plan(question, context)
    if plan is not None and error is None:
        return plan
    if llm is None:
        return plan or {"action": "clarify",
                        "arguments": {"reason": "无法确认要执行哪个操作"},
                        "confidence": 1.0, "via": "rule-clarify"}
    messages = [
        {"role": "system", "content": _system_prompt(context)},
        {"role": "user", "content": "用户这句：%s" % (question or "")},
    ]
    if error:
        messages.append({"role": "user", "content":
                         "上一次动作未通过校验。结构化错误：%s。"
                         "请只输出修正后的动作 JSON。" %
                         str(error).replace("{", "[").replace("}", "]")[:400]})
    try:
        out = llm.chat_json(messages, temperature=0.0, max_tokens=220,
                            timeout=20, retries=0)
        if not isinstance(out, dict):
            raise ValueError("action plan is not an object")
        return {"action": str(out.get("action") or ""),
                "arguments": out.get("arguments") if isinstance(out.get("arguments"), dict) else {},
                "confidence": out.get("confidence"),
                "via": "llm-retry" if error else "llm"}
    except Exception as exc:
        return {"action": "clarify",
                "arguments": {"reason": "动作解析失败：%s" % type(exc).__name__},
                "confidence": 1.0, "via": "llm-fallback"}


def validate_action(plan, context):
    """返回 (normalized, None) 或 (None, structured_error)。"""
    if not isinstance(plan, dict):
        return None, {"code": "invalid_plan", "message": "动作计划不是对象"}
    action = plan.get("action")
    args = plan.get("arguments")
    if action not in ACTIONS:
        return None, {"code": "unknown_action", "message": "未知动作 %r" % action,
                      "allowed_actions": sorted(ACTIONS)}
    if not isinstance(args, dict):
        return None, {"code": "invalid_arguments", "message": "参数必须是对象"}
    allowed_params = ACTIONS[action]["params"]
    unknown = [k for k in args if k not in allowed_params]
    if unknown:
        return None, {"code": "unsupported_field", "message": "不支持的参数 %s" % unknown,
                      "allowed_fields": list(allowed_params)}
    normalized = {"action": action, "arguments": dict(args),
                  "confidence": plan.get("confidence"),
                  "via": plan.get("via") or "unspecified"}
    rid = context.get("result_id") if context else None
    if ACTIONS[action]["requires_result"]:
        supplied = args.get("result_id")
        if not rid:
            return None, {"code": "missing_context", "message": "没有可用的上一份结果"}
        if supplied and str(supplied) != str(rid):
            return None, {"code": "context_mismatch", "message": "动作引用的结果不是当前结果"}
        normalized["arguments"]["result_id"] = rid
    if action == "open_map":
        if (context or {}).get("tool") not in MAP_CAPABLE_TOOLS:
            return None, {"code": "unsupported_action", "message": "当前结果不能驱动地图",
                          "supported_tools": list(MAP_CAPABLE_TOOLS)}
    if action == "export_result":
        fmt = args.get("format") or "json"
        if fmt not in ("json", "csv"):
            return None, {"code": "invalid_format", "message": "format 只能是 json 或 csv",
                          "candidates": ["json", "csv"]}
        normalized["arguments"]["format"] = fmt
    if action == "switch_view":
        target = args.get("target")
        if target not in ("agent", "data"):
            return None, {"code": "invalid_target", "message": "target 只能是 agent 或 data",
                          "candidates": ["agent", "data"]}
    return normalized, None


def infer_conflict(question):
    """一句话含多个互斥动作时，先澄清，不擅自挑一个。"""
    q = _q(question)
    groups = [any(w in q for w in _MAP_WORDS),
              any(w in q for w in _EXPORT_WORDS),
              any(w in q for w in _VIEW_WORDS)]
    return sum(groups) > 1
