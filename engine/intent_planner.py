# -*- coding: utf-8 -*-
"""模型优先的意图规划：所有数据类对话先由模型理解，再用完整工具清单匹配。

设计边界（2026-11-19 起）：
- 所有数据类对话（含明确问句、芝加哥、预测、异常、档案等）一律先过模型理解；
  代码按工具清单、参数字段、硬守门校验后，才允许执行。
- 仅四类仍走确定性回答，不重复规划：
  hard_refusal（越界请求不能发给模型，防止编造）、status / source / scope
  （元问题由代码实算，模型只会编）、generative（开放闲聊本就由模型生成）。
- 模型只输出结构化意图，不计算数字、不直接执行。
- 模型输出不合协议时降级到确定性路由，并如实标注；不假装理解成功。
"""

import re

INTENT_TYPES = ("scope_answer", "query_tool", "clarify",
                "refuse_out_of_scope", "chat")

# 模型可以提出的参数字段。数字只用于提取用户明确给出的日期/小时/道路，
# 不允许模型计算指标、记录数或年份范围。
TOOL_PARAMS = {
    "dashboard_stats": ("question", "metric", "date", "date_from", "date_to",
                        "pick", "window_days", "select_n", "sensor_id", "top_n"),
    "chicago_query": ("question",),
    "compare_periods": (),
    "analyze_time_slots": ("road_ids",),
    "detect_anomalies": ("road_id", "k"),
    "predict_traffic": ("road_id", "horizon_min", "model_version"),
    "retrieve_measures": ("problem_type", "known_evidence"),
    "query_traffic": ("road_id",),
    "simulate_options": (),
    "visualize_heatmap": ("window",),
    "visualize_map": ("hour", "focus"),
    "daily_profile": ("date", "road_id"),
    "general": (),
    "capability": ("question",),
    "road_dossier": ("road_id",),
    "composite": ("parts",),
}

# 这些问法规则层已经能稳判，不必再花模型时间。
_EXPLICIT_HINTS = (
    "2012", "2015", "2021", "2024", "2025", "2026", "2019", "2020", "2018",
    "多少条", "几条", "几次", "排名", "最多", "热力图", "标出", "预测",
    "异常", "曲线", "地图", "许可", "事故", "成因", "天气", "街道",
)

_AMBIGUOUS_PATTERNS = (
    r"(?:能|可以|支持|会|可).{0,10}(?:查|看|分析|了解|搞|提供).{0,12}"
    r"(?:啥|什么|哪些|哪类|哪些内容|啥内容|内容)",
    r"(?:都有啥|都有什么|都能查什么|都能看什么|能搞什么|可分析的内容)",
    r"(?:那个|这个|它|刚才|上面|前述|该结果).{0,10}"
    r"(?:呢|怎么|如何|能|可以|查|看|分析|处理|做)",
    r"(?:帮我|给我).{0,6}(?:看|查|分析|处理).{0,6}(?:一下|下)",
)


def _q(question):
    return re.sub(r"\s+", "", (question or "").lower())


def needs_model_first(question, sig, llm_enabled=True):
    """模型可用时，所有自然语言问句一律先由模型理解。

    2026-11-24 18:1x 用户要求「避免问到后不经模型思考就得出问题」：
    能力范围、系统记忆、自身措辞、数据出处、状态、硬越界等问句
    过去由前置确定性分支直接吐答案，现一律先过模型。只读事实由代码
    注入模型上下文；硬越界/因果/不支持条件仍由模型输出后的校验层兜住，
    不让模型编数据。无模型（CLI / 降级）时确定性守门照常工作。
    """
    if not llm_enabled or not question:
        return False
    q = _q(question)
    # 硬越界（外部地区 / 实时路况 / 越界年份）是安全约束，不是"固定业务答复"：
    # 它不回答业务问题，只阻止模型编造地区/实时数据，因此仍由代码前置拒绝，
    # 不发模型、也不让模型把它理解成能力介绍。
    if sig.get("hard_refusal"):
        return False
    if len(q) <= 2:
        return False
    return True


def _catalog_text(tool_catalog):
    lines = []
    for tool, desc in (tool_catalog or {}).items():
        fields = TOOL_PARAMS.get(tool, ())
        lines.append("- %s [%s]: %s" %
                     (tool, ",".join(fields) or "no params", desc))
    return "\n".join(lines)


def build_plan(llm, question, tool_catalog, data_profile="", error=None):
    """让模型输出一个 JSON 意图计划；失败由调用方降级，不在此执行工具。"""
    system = (
        "你是交通研判智能体的意图规划器，只输出一个 JSON 对象，不回答用户、"
        "不计算任何数字、不编造工具或字段。\n"
        "先理解用户这句的完整意思（含上文指代），再判断应做哪类事：\n"
        "- scope_answer：问系统能查/分析什么数据、能力范围、数据集介绍；不执行查询。\n"
        "- query_tool：明确要求算数/查询/画图/预测/档案，选下方唯一匹配工具。\n"
        "- clarify：意思不清、缺关键参数、多个动作冲突或两个工具都合理。\n"
        "- refuse_out_of_scope：要求实时、外部地区、范围外年份等。\n"
        "- chat：寒暄、感谢、开放闲聊；不查数据。\n"
        "关键规则：单纯询问系统能力时选 scope_answer；若已给出具体指标、日期或对象，"
        "即使用「能不能帮我查」等礼貌措辞，也选 query_tool；不支持的数据选 refuse_out_of_scope。\n"
        "已知数据边界：当前没有动态交通量/车流量连续时间序列；"
        "仅使用当前数据画像和工具清单。问全量指标时使用可用的 dashboard_stats；"
        "周度道路对比使用 compare_periods。不同覆盖范围不能混算。\n"
        "Understand English, Vietnamese and Chinese questions. A polite request such as Can you show me the average speed on a date? is a query, not a capability question. When a metric and date are clear, choose a tool directly; ask clarification only if missing information materially changes the calculation. Use ISO YYYY-MM-DD dates. Do not silently drop date, sensor, region, or time constraints. For network-wide date statistics choose dashboard_stats; for W0/W1 use compare_periods. Accident counts and causal claims are unsupported by METR-LA speed alone.\n"
        "工具清单（只能用这里列出的 id 和参数字段）：\n%s\n\n"
        "数据画像：%s\n\n"
        "输出字段：intent_type, tool, params, candidates, missing_fields, "
        "confidence, reason。reason 只用一句不超过 30 字的中文，不要展开解释；"
        "无法唯一匹配时 candidates 列候选并输出 clarify。\n"
        "JSON 示例：{\"intent_type\":\"scope_answer\",\"tool\":null,"
        "\"params\":{},\"candidates\":[],\"missing_fields\":[],"
        "\"confidence\":0.9,\"reason\":\"用户在问能力范围\"}" %
        (_catalog_text(tool_catalog), (data_profile or "")[:1200])
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "用户这句：%s" % (question or "")},
    ]
    if error:
        messages.append({"role": "user", "content":
                         "上一次计划未通过校验。结构化错误：%s。"
                         "请只输出修正后的 JSON，不要改用户意思。" %
                         str(error)[:500]})
    # max_tokens=420 时 DeepSeek-flash 常把 reason 写长导致 JSON 尾部被截断
    # （实测 6 次 4 次截断/1 次空）；提到 900 后 6/6 可解析。retries=1 兜住偶发空响应。
    out = llm.chat_json(messages, temperature=0.0, max_tokens=900,
                        timeout=25, retries=1)
    if not isinstance(out, dict):
        raise ValueError("intent plan is not an object")
    return {
        "intent_type": str(out.get("intent_type") or ""),
        "tool": out.get("tool"),
        "params": out.get("params") if isinstance(out.get("params"), dict) else {},
        "candidates": out.get("candidates") if isinstance(out.get("candidates"), list) else [],
        "missing_fields": out.get("missing_fields") if isinstance(out.get("missing_fields"), list) else [],
        "confidence": out.get("confidence"),
        "reason": str(out.get("reason") or "")[:200],
        "via": "llm-retry" if error else "llm-intent",
    }


def _dashboard_stat_question(q):
    """代码侧判定：这句是不是要查全量/全期看板统计（可查项，非能力介绍）。"""
    t = re.sub(r"\s+", "", (q or "").lower())
    if not t or any(k in t for k in ("芝加哥", "chicago", "事故", "许可", "施工")):
        return False
    if "能不能" in t or "能否查" in t:
        return False
    full = any(k in t for k in ("全量", "全期", "207路", "207个", "全库",
                                "analyticsdashboard", "看板", "dashboard"))
    kpi = any(k in t for k in ("有效观测", "可用率", "完整率", "平均速度",
                               "均速", "观测总数", "记录总数", "传感器总数"))
    day_rank = (bool(re.search(r"20\d{2}-\d{2}-\d{2}", t)) and
                any(k in t for k in ("低速", "最慢", "最低", "top10", "排名")))
    window = (("dashboard" in t or "看板" in t) and
              any(k in t for k in ("连续", "最堵", "拥堵情况", "一段时间", "任选")))
    return bool(full or day_rank or window or (kpi and "metr-la" in t))


def validate_plan(plan, tool_catalog, sig=None):
    """代码匹配完整工具清单并做硬校验。返回 (normalized, error)。"""
    if not isinstance(plan, dict):
        return None, {"code": "invalid_plan", "message": "意图计划不是对象"}
    intent = plan.get("intent_type")
    if intent not in INTENT_TYPES:
        return None, {"code": "unknown_intent", "message": "未知意图类型 %r" % intent,
                      "allowed_intents": list(INTENT_TYPES)}
    try:
        conf = float(plan.get("confidence"))
    except (TypeError, ValueError):
        conf = 0.0
    if conf < 0.75:
        return None, {"code": "low_confidence", "message": "模型置信不足，需要澄清"}
    params = plan.get("params") if isinstance(plan.get("params"), dict) else {}
    candidates = [str(x) for x in (plan.get("candidates") or []) if x]
    sig = sig or {}
    if sig.get("hard_refusal") and intent != "refuse_out_of_scope":
        return None, {"code": "hard_guard", "message": "用户要求越过数据边界"}
    if sig.get("capability_ask") and intent == "query_tool":
        return None, {"code": "capability_ask_conflict",
                      "message": "用户在问能力，不能直接执行查询"}
    # 数量问句不能被判成能力范围。实测「芝加哥的事围是多少」（"事故"笔误）
    # 被模型当成"问数据范围"而答成能力介绍；只要句子带明确数量疑问词，
    # 就要求模型给出 query_tool 或澄清，不能把查询需求降级为介绍。
    q_text = str(sig.get("question") or "")
    _count_ask = any(k in q_text for k in ("是多少", "多少条", "多少个", "多少起",
                                          "有几", "几条", "几起", "多少个", "多少"))
    if intent == "scope_answer" and _count_ask and not sig.get("capability_ask"):
        return None, {"code": "count_ask_not_scope",
                      "message": "句子在问具体数量，不能当作能力范围介绍",
                      "question": q_text[:80]}
    # 模型说「做不了」但句子里明明有可查字段 → 不接受拒答，回灌纠正。
    # 实测「下雨天的事故有多少」被真实模型判 refuse_out_of_scope，
    # 而 weather_condition=RAIN 是真实字段、事故数是真实可算的指标。
    q_text = str(sig.get("question") or "")
    _has_real_field = any(k in q_text for k in (
        "下雨", "雨天", "雨雪", "天气", "事故", "车祸", "许可", "施工",
        "街道", "成因", "碰撞", "追尾", "年份", "2021", "2024", "2025"))
    if (intent == "refuse_out_of_scope" and _has_real_field and
            not sig.get("hard_refusal") and not sig.get("unsupported_metric")):
        return None, {"code": "false_refusal",
                      "message": "用户问的是数据里真实存在的字段，不能判为做不了",
                      "question": q_text[:80]}
    # 明确执行请求被判成非查询 → 回灌纠正（实测同一句 4 次里 1 次判成 general）。
    # 「帮我标出来/统计/标出/查询」是动作词；句子若还带具体数据对象和年份，
    # 就不该落进能力介绍或闲聊，否则用户只得到一段话、没有结果卡和导出。
    _action_word = any(k in q_text for k in ("帮我标", "标出来", "标注", "统计",
                                             "查一下", "给我数据", "列出来"))
    _data_object = any(k in q_text for k in ("事故", "车祸", "许可", "施工", "街道"))
    _has_year = bool(re.search(r"(?:19|20)\d{2}\s*年", q_text))
    if (_action_word and _data_object and _has_year and
            intent in ("scope_answer", "chat", "clarify") and
            not sig.get("capability_ask") and not sig.get("hard_refusal")):
        return None, {"code": "action_lost",
                      "message": "用户明确要求执行标注/统计并给了年份，不能只答能力或澄清",
                      "question": q_text[:80]}
    # 全量看板统计是确定性可查项：模型判成能力介绍或「做不了」一律回灌纠正。
    # 实测公网「全量 METR-LA 的发布数据可用率是多少」被判 scope_answer，
    # 答成 12 路抽样范围；这类问句应回 dashboard_stats。
    if _dashboard_stat_question(q_text) and intent != "query_tool":
        return None, {"code": "dashboard_stat_not_scope",
                      "message": "全量看板统计可查，不能当成能力介绍或做不了",
                      "expected_tool": "dashboard_stats",
                      "question": q_text[:80]}
    if intent == "scope_answer":
        # 离线规则明确判过「不是范围问句」的，不许模型改判范围。
        # 实测「芝加哥有哪些评价」被模型判 scope_answer 答成能力介绍，
        # 而 _is_data_scope_question 已正确识别它不是范围问句。复用规则，不枚举新词。
        if q_text:
            try:
                from engine.agent import _is_data_scope_question
                if not _is_data_scope_question(q_text) and \
                        any(k in q_text for k in ("哪些", "什么", "多少", "有哪些",
                                                  "年份", "年度", "街道", "事故",
                                                  "成因", "天气", "许可", "数量")) and \
                        not sig.get("capability_ask"):
                    return None, {"code": "scope_rule_conflict",
                                  "message": "规则已判定不是能力范围问句，不能改判为范围介绍",
                                  "question": q_text[:80]}
            except Exception:
                pass
        return {"intent_type": intent, "tool": None, "params": {},
                "candidates": [], "missing_fields": [], "confidence": conf,
                "reason": plan.get("reason") or "", "via": plan.get("via")}, None
    if intent in ("clarify", "refuse_out_of_scope", "chat"):
        return {"intent_type": intent, "tool": None, "params": {},
                "candidates": candidates[:6],
                "missing_fields": [str(x) for x in plan.get("missing_fields") or []][:6],
                "confidence": conf, "reason": plan.get("reason") or "",
                "via": plan.get("via")}, None
    tool = str(plan.get("tool") or "")
    if tool not in tool_catalog:
        return None, {"code": "unknown_tool", "message": "工具 %r 不在清单中" % tool,
                      "allowed_tools": sorted(tool_catalog)}
    if tool in ("general", "capability", "composite"):
        return None, {"code": "wrong_intent", "message": "该类工具应由范围/澄清意图处理"}
    # 11-24：模型偶发把「2012-05-07 当天最堵」选成 daily_profile
    # （12 路抽样小时曲线），与全量 207 路看板口径混算。
    # 原句明确是「最堵/低速排名」而非小时曲线时回灌重选。
    if tool == "daily_profile":
        _oq = re.sub(r"\s+", "", str((sig or {}).get("question") or "").lower())
        if any(k in _oq for k in ("最堵", "最拥堵", "最慢", "低速排名", "最低")) and \
                not any(k in _oq for k in ("小时", "几点", "日内", "逐时", "曲线")):
            return None, {"code": "daily_profile_wrong_caliber",
                          "message": "单日『最堵』应查全量 207 路看板，"
                                     "不是 12 路抽样的小时曲线",
                          "candidates": ["dashboard_stats"],
                          "question": _oq[:80]}
    allowed = TOOL_PARAMS.get(tool, ())
    unknown = [k for k in params if k not in allowed]
    if unknown:
        return None, {"code": "unsupported_field", "message": "不支持的参数 %s" % unknown,
                      "allowed_fields": list(allowed)}
    if candidates and len(set(candidates)) > 1 and tool not in candidates:
        return None, {"code": "ambiguous_candidates", "message": "多个候选且未在候选中唯一选定",
                      "candidates": candidates[:6]}
    if "hour" in params:
        try:
            h = int(params["hour"])
            if not 0 <= h <= 23:
                raise ValueError
            params["hour"] = h
        except (TypeError, ValueError):
            return None, {"code": "invalid_hour", "message": "hour 必须是 0-23"}
    if "horizon_min" in params and str(params["horizon_min"]) not in ("15", "30", "60"):
        return None, {"code": "invalid_horizon", "message": "horizon_min 只能是 15/30/60",
                      "candidates": [15, 30, 60]}
    if tool == "dashboard_stats":
        # 模型只出结构化意图，参数取值必须过代码白名单；数字由确定性工具算。
        _METRICS = ("overview", "window", "day_rank", "daily", "hourly",
                    "top_lowest", "sensor")
        m = params.get("metric")
        if m and m not in _METRICS:
            return None, {"code": "invalid_dashboard_metric",
                          "message": "metric 只能是 %s" % (list(_METRICS),),
                          "candidates": list(_METRICS)}
        pk = params.get("pick")
        if pk and pk not in ("lowest",):
            return None, {"code": "invalid_dashboard_pick",
                          "message": "pick 只能是 lowest 或留空", "candidates": ["lowest"]}
        wd = params.get("window_days")
        if wd is not None:
            try:
                wd = int(wd)
                if not 1 <= wd <= 119:
                    raise ValueError
                params["window_days"] = wd
            except (TypeError, ValueError):
                return None, {"code": "invalid_window_days",
                              "message": "window_days 必须是 1~119 的整数",
                              "candidates": [7, 15, 30]}
        for dk in ("date", "date_from", "date_to"):
            dv = params.get(dk)
            if dv and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(dv)):
                return None, {"code": "invalid_dashboard_date",
                              "message": "%s 必须是 YYYY-MM-DD" % dk,
                              "candidates": ["2012-05-07"]}
        # 模型不许填数字型结论（观测数、均速等），只允许上面这些参数字段
        if any(k in params for k in ("n_valid", "mean", "total", "value")):
            return None, {"code": "model_must_not_compute",
                          "message": "模型不得给出统计数字，数字由工具计算"}
        # 统一约束校验：模型输出的参数必须逐项对照用户原句。
        # 「最拥堵三天」被填成 window_days=15 时，合法的 15 也必须拦下。
        from engine import day_constraints as _dc
        _orig = ((sig or {}).get("question") or params.get("question") or "")
        if _orig:
            _ok, _code, _msg = _dc.check_params(_orig, params)
            if not _ok:
                return None, {"code": _code, "message": _msg,
                              "candidates": [_dc.describe_requirements(_orig)],
                              "question": str(_orig)[:80]}
    return {"intent_type": intent, "tool": tool, "params": dict(params),
            "candidates": [], "missing_fields": [], "confidence": conf,
            "reason": plan.get("reason") or "", "via": plan.get("via")}, None
