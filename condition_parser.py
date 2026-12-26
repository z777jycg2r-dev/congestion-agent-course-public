# -*- coding: utf-8 -*-
"""统一的查询条件解析器（GPT 第三轮审阅要求：停止挤牙膏）。

单一事实来源：agent.py 与 map_query.py 都调用本模块，杜绝两边逻辑漂移。
职责：
  1. 从问句识别 Chicago 事故的「成因筛选/排除」条件——正向与否定用**通用句式**，
     不再写死"让行专用短语列表"（那正是"跟车太近在词表却未命中"的根因）。
  2. 真实成因枚举白名单来自 crashes.csv（40 个），中文标签与别名覆盖常见口语
     （跟随太近/跟车过近/疲劳驾驶…）。
  3. 有歧义或未识别时**不得静默退回全量**：返回 needs_clarify + 可点选候选。
  4. 可选 LLM 受约束解析：只能从白名单选，返回 evidence 原句片段；后端校验。
  5. 每个条件带 field/value/mode/evidence/label，供界面回显可见条件。

硬约束：不编造枚举值；碰撞类型(first_crash_type)与成因(contributory_cause)分开；
"因为X导致"=正向 include，"排除X/不是X导致"=排除 exclude；
"因为没有让行"里的"没有让行"是成因本身，不是否定。
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
_ENUMS_PATH = os.path.join(HERE, "data", "chicago_cause_enums.json")

# 中文显示标签 + 口语别名。别名用于识别；标签用于回显与候选。
# 未列出的枚举仍可被 LLM/英文枚举名命中，只是没有中文别名。
ALIASES = {
    "FAILING TO YIELD RIGHT-OF-WAY": ("未按规定让行", ["让行", "未让行", "不让行", "没有让行", "没让行", "未按规定让行", "不给让行"]),
    "DISREGARDING YIELD SIGN": ("无视让行标志", ["让行标志", "不遵守让行标志"]),
    "FOLLOWING TOO CLOSELY": ("跟车距离过近", ["跟车太近", "跟随太近", "跟车过近", "跟得太近", "车距过近", "未保持车距", "跟车距离"]),
    "FAILING TO REDUCE SPEED TO AVOID CRASH": ("未减速避让", ["超速", "未减速", "减速不及", "速度过快", "开太快"]),
    "IMPROPER OVERTAKING/PASSING": ("违规超车", ["超车", "违规超车", "强行超车", "别车"]),
    "IMPROPER BACKING": ("倒车不当", ["倒车", "倒车不当"]),
    "IMPROPER LANE USAGE": ("不规范变道/占道", ["变道", "乱变道", "不按规定车道", "占道"]),
    "IMPROPER TURNING/NO SIGNAL": ("转弯不当/未打灯", ["转弯", "未打转向灯", "不打灯", "转弯不当"]),
    "DRIVING SKILLS/KNOWLEDGE/EXPERIENCE": ("驾驶技能/经验不足", ["驾驶技能", "经验不足", "新手", "技术不熟"]),
    "WEATHER": ("天气因素(成因字段)", ["天气", "天气因素", "恶劣天气", "天气原因"]),
    "DISREGARDING TRAFFIC SIGNALS": ("无视交通信号", ["闯红灯", " signals", "无视信号", "不遵守信号"]),
    "DISREGARDING STOP SIGN": ("无视停车标志", ["停车标志", "不停牌"]),
    "OPERATING VEHICLE IN ERRATIC, RECKLESS, CARELESS, NEGLIGENT OR AGGRESSIVE MANNER": ("危险/激进驾驶", ["危险驾驶", "激进驾驶", "鲁莽驾驶", "开斗气车"]),
    "DISTRACTION - FROM INSIDE VEHICLE": ("车内分心", ["分心", "车内分心", "注意力不集中"]),
    "DISTRACTION - FROM OUTSIDE VEHICLE": ("车外分心", ["车外分心", "看路边"]),
    "CELL PHONE USE OTHER THAN TEXTING": ("使用手机", ["玩手机", "打电话", "用手机"]),
    "TEXTING": ("发短信", ["发短信", " texting", "看短信"]),
    "UNDER THE INFLUENCE OF ALCOHOL/DRUGS (USE WHEN ARREST IS EFFECTED)": ("酒驾/药驾", ["酒驾", "醉驾", "药驾", "饮酒"]),
    "HAD BEEN DRINKING (USE WHEN ARREST IS NOT MADE)": ("饮酒后驾驶(未逮捕)", ["饮酒", "喝酒"]),
    "PHYSICAL CONDITION OF DRIVER": ("驾驶员身体状态", ["疲劳驾驶", "疲劳", "身体不适", "生病驾驶"]),
    "VISION OBSCURED (SIGNS, TREE LIMBS, BUILDINGS, ETC.)": ("视线受阻", ["视线受阻", "遮挡视线", "看不清"]),
    "EQUIPMENT - VEHICLE CONDITION": ("车辆设备故障", ["车辆故障", "设备故障", "车况"]),
    "DRIVING ON WRONG SIDE/WRONG WAY": ("逆行", ["逆行", "逆向行驶", "走错方向"]),
    "EXCEEDING AUTHORIZED SPEED LIMIT": ("超过限速", ["超速", "超过限速"]),
    "EXCEEDING SAFE SPEED FOR CONDITIONS": ("路况下速度过快", ["速度过快", "未安全车速"]),
    "ROAD ENGINEERING/SURFACE/MARKING DEFECTS": ("道路设计/标线缺陷", ["路面缺陷", "标线不清", "道路缺陷"]),
    "ROAD CONSTRUCTION/MAINTENANCE": ("道路施工/养护", ["施工", "道路施工", "养护"]),
    "RELATED TO BUS STOP": ("与公交站相关", ["公交站", "公交车"]),
    "TURNING RIGHT ON RED": ("红灯右转", ["红灯右转"]),
    "ANIMAL": ("动物", ["动物"]),
}

# 事故「发生时天气状况」字段 weather_condition —— 与「成因字段 WEATHER」严格分开。
# 实测：prim/sec=WEATHER 有 1235 条，weather_condition=RAIN 有 4101 条，两者仅重叠 298 条。
# 把"下雨天"映射成 WEATHER 会答成另一批事故，故独立成维度。
WEATHER_CONDITION_ALIASES = {
    "RAIN": ("下雨", ["下雨", "雨天", "下雨天", "降雨"]),
    "SNOW": ("下雪", ["下雪", "雪天", "下雪天", "降雪"]),
    "FOG/SMOKE/HAZE": ("雾/霾", ["大雾", "雾天", "大雾天", "雾霾", "浓雾"]),
    "FREEZING RAIN/DRIZZLE": ("冻雨/毛毛雨", ["冻雨", "结冰", "路面结冰"]),
    "CLOUDY/OVERCAST": ("阴天/多云", ["阴天", "多云"]),
    "SLEET/HAIL": ("雨夹雪/冰雹", ["雨夹雪", "冰雹"]),
    "BLOWING SNOW": ("风吹雪", ["风吹雪", "暴风雪"]),
}
# "天气"本身是成因字段的口语；天气状况维度要求更具体的雨/雪/雾等词。
WEATHER_AMBIGUOUS = ["天气", "天气不好", "坏天气", "雨雪天气"]


# 碰撞类型（first_crash_type）——与成因严格分开
CRASH_TYPE_ALIASES = {
    "REAR END": ("追尾", ["追尾", "尾撞", "后车撞前车"]),
    "SIDESWIPE SAME DIRECTION": ("同向刮擦", ["侧擦", "刮擦"]),
    "PARKED MOTOR VEHICLE": ("撞停放车辆", ["撞停放车", "撞停着的车"]),
}

# 通用句式（不是短语穷举）：
# 排除：排除/剔除/不含/不包括/不是/非/去掉/除去 … 导致/相关/的事故
_EXCLUDE_PATTERNS = [
    r"排除|剔除|去掉|除去|不含|不包括|之外|非(?![常])",
    r"不是.{0,12}(导致|引起|造成|相关|的事故)",
    # "没有因为X出的事故"——"没有"否定事故存在=排除（与"因为没有X导致"相反）
    r"没有\s*因为|没\s*因为|没有因[^为]",
]
# 正向：因为/由于/因 …导致/引起/造成/发生/相关；或 …相关的事故
_INCLUDE_PATTERNS = [
    r"因为|由于|因(?![为])",
    r"(导致|引起|造成|发生|相关|起因于)",
]


def load_enums():
    with open(_ENUMS_PATH, encoding="utf-8") as f:
        return json.load(f)


def _labels_for(value):
    if value in ALIASES:
        return ALIASES[value]
    return (value.lower().replace("_", " ").title(), [])


# 否定前缀：口语里"没有减速/未减速/不让行/没让行"是同一成因的不同说法。
# 匹配前把前缀剥掉做归一化，避免为每种写法补别名（挤牙膏的根因之一）。
_NEG_PREFIXES = ("没有", "未按规定", "未能", "未及时", "未", "不让", "没", "不")


def _strip_neg(s):
    """剥掉开头/中间的否定前缀，返回规范词根；用于别名匹配，不用于意图判定。"""
    out = str(s or "")
    changed = True
    while changed:
        changed = False
        for p in _NEG_PREFIXES:
            if out.startswith(p) and len(out) > len(p):
                out = out[len(p):]
                changed = True
                break
    return out


def _find_enums(text, enums):
    """返回 [(enum, evidence_fragment, source)]，按别名/英文枚举名匹配。

    中文别名用"原句 + 去否定前缀的归一化句"两侧比对，
    这样"没有减速"与别名"未减速"归一后都是"减速"，自动命中。
    """
    hits = []
    low = text.lower()
    low_norm = _strip_neg(low)
    for value in enums:
        label, aliases = _labels_for(value)
        # 英文枚举名必须先试**完整枚举串**；只有完整串不匹配才用长单词，
        # 且单词要够长（>=7）——否则 "CRASH" 会误命中 FAILING...AVOID CRASH。
        if value.lower() in low:
            hits.append((value, value, "enum_full"))
            continue
        enum_words = [w for w in re.split(r"[\s/\-]+", value)
                      if len(w) >= 7 and w.lower() not in ("crash", "driving", "vehicle")]
        matched_word = None
        for w in enum_words:
            if w.lower() in low:
                matched_word = w
                break
        if matched_word:
            hits.append((value, matched_word, "enum_word"))
        else:
            for a in aliases:
                a = a.strip()
                if not a:
                    continue
                if a.lower() in low or _strip_neg(a.lower()) in low_norm:
                    hits.append((value, a, "alias"))
                    break
    # 口语"让行"通常泛指未让行与无视让行标志两类真实枚举——旧词表也是两类。
    # 命中主类且问句确实出现"让行"语义时，补上 DISREGARDING YIELD SIGN。
    vals = {h[0] for h in hits}
    if "FAILING TO YIELD RIGHT-OF-WAY" in vals and \
       any(a in low for a in ("让行", "未让行", "没让行", "不让行")):
        hits.append(("DISREGARDING YIELD SIGN", "让行", "generalized"))
    # 去重保序
    seen, out = set(), []
    for h in hits:
        if h[0] not in seen:
            seen.add(h[0]); out.append(h)
    return out


def _is_exclude(q):
    return any(re.search(p, q) for p in _EXCLUDE_PATTERNS)


def _is_include(q):
    return any(re.search(p, q) for p in _INCLUDE_PATTERNS)


def _candidates(enums, limit=6):
    """澄清候选：按样本量排序的真实枚举 + 中文标签，供用户点选。"""
    top = sorted(enums.items(), key=lambda x: -x[1])[:limit]
    return [{"value": v, "label": _labels_for(v)[0], "count": c} for v, c in top]


def llm_understand(question, llm_client):
    """受约束语义理解：只在确定性解析失败（needs_clarify）时调用。

    模型只能从 40 个真实枚举白名单里选，输出 JSON；后端逐项校验：
      - mode 只能是 include/exclude/none/crash_type
      - values 必须全部在白名单（不认识就丢弃，不发明）
      - evidence 必须是原句里真实出现的片段
    校验不过 → 返回 None（上层退回候选点选，绝不静默全量）。
    """
    if llm_client is None:
        return None
    enums = load_enums()
    label_list = "\n".join("- %s = %s" % (_labels_for(v)[0], v) for v in enums)
    ct_list = "\n".join("- %s = %s" % (lab, v)
                        for v, (lab, _) in CRASH_TYPE_ALIASES.items())
    prompt = (
        "你是事故数据筛选器，只做字段映射，不生成任何数字。\n"
        "真实事故成因枚举（中文标签 = 英文枚举值，只能从这些里选，不要发明）：\n%s\n"
        "碰撞类型枚举（first_crash_type）：\n%s\n\n"
        "用户问句：%s\n\n"
        "把问句里的事故筛选条件映射成 JSON，只输出 JSON：\n"
        '{"mode":"include或exclude或crash_type或none","values":["英文枚举"],'
        '"evidence":"原句中对应的片段","note":"一句话说明"}\n'
        "规则：\n"
        "1) '因为没有X导致'/'没X导致' → include（X缺失是成因本身，如没有减速、没有让行）；\n"
        "2) '没有因为X'/'排除X'/'不是X导致'/'不含X' → exclude（排除该因素）；\n"
        "3) 追尾/侧擦/撞停放车 → crash_type（碰撞形态，不是成因）；\n"
        "4) 只是问'多少事故/哪些街道'没有成因语义 → mode=none，values=[]；\n"
        "5) 拿不准或问句没有对应枚举 → mode=none，在 note 说明，绝不猜。"
        % (label_list, ct_list, question or "")
    )
    try:
        r = llm_client.chat_json([{"role": "user", "content": prompt}])
    except Exception:
        return None
    if not isinstance(r, dict):
        return None
    mode = r.get("mode")
    values = r.get("values") or []
    evidence = str(r.get("evidence") or "")
    if mode not in ("include", "exclude", "crash_type", "none"):
        return None
    if mode == "none":
        # 模型明确说没有成因条件——但这属于"可能没懂"，不静默放行全量，
        # 交给上层按 needs_clarify 处理（保留候选）。
        return None
    if not isinstance(values, list) or not values:
        return None
    whitelist = set(CRASH_TYPE_ALIASES.keys()) if mode == "crash_type" else set(enums)
    valid = [v for v in values if isinstance(v, str) and v in whitelist]
    if not valid:  # 模型给了白名单外的值 → 全部丢弃，不采信
        return None
    # evidence 必须能在原句里找到（去否定前缀后也算），否则视为模型臆测
    if evidence and evidence not in (question or "") and \
            _strip_neg(evidence.lower()) not in _strip_neg((question or "").lower()):
        evidence = ""  # 保留映射但去掉伪证据，上层回显时会注明
    conditions = [{
        "field": "first_crash_type" if mode == "crash_type" else "prim/sec_contributory_cause",
        "value": v, "mode": "include" if mode == "crash_type" else mode,
        "evidence": evidence, "label": _labels_for(v)[0], "source": "llm-constrained",
    } for v in valid]
    return {
        "status": "crash_type" if mode == "crash_type" else "ok",
        "mode": "include" if mode == "crash_type" else mode,
        "values": valid, "conditions": conditions, "candidates": [],
        "reason": "模型受约束理解（白名单校验通过）",
        "via_llm": True,
        "parse_audit": [{
            "step": "受约束语义理解", "source": "llm",
            "before": question[:120], "after": valid,
            "note": "只从真实枚举白名单选；evidence=" + evidence,
        }],
        "condition_ledger": [{
            "requirement": evidence or (question or "")[:24],
            "field": conditions[0]["field"], "parsed": valid,
            "status": "applied", "source": "llm",
            "note": "模型受约束映射，白名单校验通过",
        }],
    }


def parse_weather_condition(question):
    """识别「事故发生时的天气状况」weather_condition 字段。

    与「成因字段 WEATHER」严格分开（实测两者仅重叠 298 条）。
    返回 None=没提到天气；或 dict：
      status ok / needs_clarify，field=weather_condition，values=[真实枚举]
    """
    q = question or ""
    hits = []
    # "雨雪/雨夹雪"等同时含两类天气：不擅自并集/只取一个，直接澄清
    if re.search(r"雨雪|雨夹雪|又下雨又下雪", q):
        return {"status": "needs_clarify", "field": "weather_condition",
                "values": [], "candidates": [
                    {"value": "RAIN", "label": "事故时天气：下雨", "note": "weather_condition = RAIN"},
                    {"value": "SNOW", "label": "事故时天气：下雪", "note": "weather_condition = SNOW"},
                    {"value": "SLEET/HAIL", "label": "事故时天气：雨夹雪/冰雹",
                     "note": "weather_condition = SLEET/HAIL"},
                    {"value": "WEATHER", "label": "成因字段填报了天气因素",
                     "note": "prim/sec_contributory_cause = WEATHER"}],
                "reason": "「雨雪」同时涉及多种天气状况，weather_condition 是单值字段，"
                          "不能擅自合并或只取一个；请点选"}
    for value, (label, aliases) in WEATHER_CONDITION_ALIASES.items():
        for a in aliases:
            if a in q:
                hits.append((value, a, label))
                break
    if hits:
        # 一句里多个具体天气词 → 澄清，不擅自并集
        if len(hits) > 1:
            return {"status": "needs_clarify", "field": "weather_condition",
                    "values": [], "candidates": [
                        {"value": v, "label": lab, "note": "对应你说的「" + a + "」"}
                        for v, a, lab in hits],
                    "reason": "一句话提到多种天气状况，数据字段是单值，不能擅自合并；请点选一种"}
        v, a, lab = hits[0]
        return {"status": "ok", "field": "weather_condition", "values": [v],
                "conditions": [{"field": "weather_condition", "value": v,
                                "mode": "include", "evidence": a,
                                "label": lab, "source": "rule"}],
                "candidates": [], "reason": "识别为事故时天气状况字段（不是成因字段）"}
    # 只说"天气/天气不好"但没具体雨雪雾词：可能是成因 WEATHER，也可能是天气状况，
    # 且没有"因为…导致/成因"句式来定性 → 不猜，给候选。
    if any(w in q for w in WEATHER_AMBIGUOUS) and not \
            re.search(r"因为|由于|成因|导致|引起|造成|因素|原因", q):
        cands = [{"value": "WEATHER", "label": "成因字段填报了天气因素",
                  "note": "prim/sec_contributory_cause = WEATHER"}]
        for value, (label, _) in WEATHER_CONDITION_ALIASES.items():
            cands.append({"value": value, "label": "事故时天气状况：" + label,
                          "note": "weather_condition = " + value})
        return {"status": "needs_clarify", "field": "weather_condition",
                "values": [], "candidates": cands,
                "reason": "「天气」在 Chicago 数据里有两个不同字段（事故成因 vs 事发天气状况），"
                          "当前系统不能确定你指哪一个；请点选，不能默认按其中一个查"}
    return None


def parse_cause_condition(question, llm=None):
    """解析事故成因筛选条件。

    GPT 第四轮要求：每个用户原始条件都必须「被执行 / 被澄清 / 被明确说明不支持」，
    不允许静默删掉一个条件后执行缩水查询。返回统一结构：
      status: "ok" | "needs_clarify" | "none" | "crash_type"
      mode / values / conditions / candidates / reason（兼容旧调用方）
      condition_ledger: [{requirement, field, parsed, status, source, note}]
      parse_audit:      [{step, source, before, after, note}]  ← 每次解析与修订的来源
      unresolved:       未解决的关键条件（非空时调用方不得执行查询）
      llm_steps:         模型参与过的步骤（修掉单个 bool 漏报）
      via_llm:           由 parse_audit 派生，不再只保留最后一个布尔值
    """
    q = question or ""
    enums = load_enums()
    audit = []
    ledger = []

    def _audit(step, source, before, after, note=""):
        audit.append({"step": step, "source": source,
                      "before": str(before)[:160], "after": str(after)[:160],
                      "note": note})

    def _ledger(requirement, field, parsed, status, source, note=""):
        ledger.append({"requirement": requirement, "field": field,
                       "parsed": parsed, "status": status,
                       "source": source, "note": note})

    def _pack(status, mode=None, values=None, conditions=None, candidates=None,
              reason="", unresolved=None, extra=None):
        out = {
            "status": status, "mode": mode, "values": values or [],
            "conditions": conditions or [], "candidates": candidates or [],
            "reason": reason,
            "condition_ledger": ledger,
            "parse_audit": audit,
            "llm_steps": [a for a in audit if a["source"] == "llm"],
            "unresolved": unresolved or [],
        }
        out["via_llm"] = bool(out["llm_steps"])
        if extra:
            out.update(extra)
        return out

    # 0) 事故时天气状况（weather_condition）——先于成因字段处理。
    #    "下雨天/下雪天/大雾天" 指的是事发天气，不是"成因填报了天气"。
    #    模糊的"天气不好"无因果句式 → 明确澄清两个字段，不猜。
    _wc = parse_weather_condition(q)
    if _wc:
        _audit("天气状况维度", "rule", q[:40], _wc.get("values"),
               "weather_condition 字段")
        if _wc["status"] == "needs_clarify":
            for c in _wc["candidates"][:8]:
                _ledger(q[:24], "weather_condition", c["value"],
                        "needs_clarify", "rule", c.get("note", ""))
            return _pack("needs_clarify", candidates=_wc["candidates"],
                         reason=_wc["reason"], unresolved=["天气字段歧义"])
        for c in _wc["conditions"]:
            _ledger(c["evidence"], c["field"], c["value"], "applied", "rule",
                    "事故时天气状况，不是事故成因")
        # 2026-12-15：这里原来直接 return，句子里同时说「下雨天」和「追尾」时，
        # 碰撞类型被**静默丢掉**：实测「2025 年下雨天追尾的事故」回 314 条，
        # 与不带「追尾」一字不差，正文也不提追尾——用户以为筛了，其实没筛。
        # 天气状况与碰撞形态是两个不同字段，可以同时成立（AND），
        # 与下面「追尾且跟车过近」的跨字段组合同一处理原则，不丢任一条件。
        _ct_w = []
        if "成因" not in q:
            for _v, (_lab, _als) in CRASH_TYPE_ALIASES.items():
                for _a in _als:
                    if _a in q:
                        _ct_w.append((_v, _a, _lab))
                        break
        _conds_w = list(_wc["conditions"])
        # 2026-12-15：「排除追尾」被固定写成 include，等于把用户的排除当成包含执行
        # （条数、正文全反向）。碰撞类型的包含/排除与成因同口径：排除词优先。
        _ct_mode_w = "exclude" if _is_exclude(q) else "include"
        for _v, _a, _lab in _ct_w:
            _conds_w.append({"field": "first_crash_type", "value": _v,
                             "mode": _ct_mode_w, "evidence": _a,
                             "label": _lab, "source": "rule"})
            _ledger(_a, "first_crash_type", _v, "applied", "rule",
                    "碰撞形态，不是事故成因；与天气状况同时生效（"
                    + _ct_mode_w + "）")
        if _ct_w:
            _audit("天气+碰撞类型组合", "rule", q[:40],
                   [v for v, _, _ in _ct_w], "两个条件同时执行（AND）")
        # 同理，「下雨天跟车太近」里的成因也被同一个提前 return 丢掉了：
        # 实测只按雨筛，跟车太近完全没进筛选，数字与不提它时一致。
        # 成因与天气可以同时成立（AND），按与下面相同的 include/exclude 口径处理。
        _cause_w, _cause_mode_w = [], None
        _hits_w = _find_enums(q, enums)
        if _hits_w and "成因" in q:
            _hits_w = []  # 与下面同口径：句中直接说"成因"时不当枚举
        if _hits_w:
            _ev_w = {e for _, e, _ in _hits_w if e}
            if len(_ev_w) >= 2:
                # 多个独立成因要求：不并集、不交集、不只留一个 —— 澄清。
                _cands_w = [{"value": v, "label": _labels_for(v)[0],
                             "note": "对应你说的「" + e + "」"}
                            for v, e, _s in _hits_w]
                _audit("天气+多成因组合→澄清", "rule", sorted(_ev_w),
                       _cands_w, "不删条件，请点选")
                return _pack("needs_clarify", candidates=_cands_w,
                             reason="你同时提到了天气和多个成因（" +
                                    "、".join(sorted(_ev_w)) +
                                    "），当前分类不能精确表达；请点选要查哪一类",
                             unresolved=["天气+多成因组合"])
            _cause_mode_w = "exclude" if _is_exclude(q) else "include"
            for _v, _e, _src in _hits_w:
                _conds_w.append({"field": "prim/sec_contributory_cause",
                                 "value": _v, "mode": _cause_mode_w,
                                 "evidence": _e, "label": _labels_for(_v)[0],
                                 "source": _src})
                _ledger(_e, "prim/sec_contributory_cause", _v, "applied",
                        "rule", "与天气状况同时生效（" + _cause_mode_w + "）")
            _cause_w = [v for v, _, _ in _hits_w]
            _audit("天气+成因组合", "rule", q[:40], _cause_w,
                   "两个条件同时执行（AND），成因口径 " + _cause_mode_w)
        return _pack("ok", "include", _wc["values"], _conds_w,
                     reason="识别为事故时天气状况字段(weather_condition)，非成因字段"
                            + ("；同时按碰撞类型过滤" if _ct_w else "")
                            + ("；同时按成因过滤" if _cause_w else ""),
                     extra={"weather_condition": _wc["values"],
                            "crash_type_values": [v for v, _, _ in _ct_w],
                            "crash_type_mode": _ct_mode_w if _ct_w else None,
                            "cause_values": _cause_w,
                            "cause_mode": _cause_mode_w})

    # 1) 碰撞类型（追尾等）——与成因字段严格分开
    ct_hits = []
    for value, (label, aliases) in CRASH_TYPE_ALIASES.items():
        for a in aliases:
            if a in q:
                ct_hits.append((value, a, label))
                break
    if ct_hits:
        _audit("碰撞类型识别", "rule", q[:40], [v for v, _, _ in ct_hits],
               "first_crash_type 字段")
        for v, a, lab in ct_hits:
            _ledger(a, "first_crash_type", v, "applied", "rule",
                    "碰撞形态，不是事故成因")

    hits = _find_enums(q, enums)
    if hits:
        _audit("成因别名匹配", "rule", q[:40],
               [(v, e) for v, e, _ in hits], "40 枚举白名单内")
    exclude = _is_exclude(q)
    include = _is_include(q)
    _audit("意图判定", "rule", q[:40],
           {"exclude": exclude, "include": include},
           "通用句式，非写死短语表")

    # 跨字段组合（如「追尾且跟车过近」）：两个条件都保留执行，不丢任一个。
    # 2026-12-15：碰撞类型的 mode 原来写死 include，「排除追尾」会被当成「追尾」执行。
    _ct_mode = "exclude" if _is_exclude(q) else "include"
    if ct_hits and hits and "成因" not in q:
        conds = []
        for v, a, lab in ct_hits:
            conds.append({"field": "first_crash_type", "value": v,
                          "mode": _ct_mode, "evidence": a,
                          "label": lab, "source": "rule"})
        for v, e, src in hits:
            conds.append({"field": "prim/sec_contributory_cause", "value": v,
                          "mode": "include", "evidence": e,
                          "label": _labels_for(v)[0], "source": src})
        for v, e, src in hits:
            _ledger(e, "prim/sec_contributory_cause", v, "applied", "rule")
        _audit("跨字段组合", "rule", "碰撞类型+成因", conds,
               "两个条件都执行（AND），不丢弃任一个")
        return _pack("ok", "include", [c["value"] for c in conds
                                      if c["field"] == "prim/sec_contributory_cause"],
                     conds, reason="跨字段组合：碰撞类型与成因同时过滤（且）",
                     extra={"crash_type_values": [c["value"] for c in conds
                                                  if c["field"] == "first_crash_type"],
                            "crash_type_mode": _ct_mode})

    if ct_hits and "成因" not in q:
        conds = [{"field": "first_crash_type", "value": v, "mode": _ct_mode,
                  "evidence": a, "label": lab} for v, a, lab in ct_hits]
        return _pack("crash_type", _ct_mode, [v for v, _, _ in ct_hits],
                     conds, reason="识别为碰撞类型(first_crash_type)，非事故成因字段",
                     extra={"crash_type_values": [v for v, _, _ in ct_hits],
                            "crash_type_mode": _ct_mode})

    # 双重否定：即使模型给出选择，也只作为候选，不当作事实（GPT 第四轮）。
    _double_neg = bool(re.search(
        r"(不是|并非|非|没(?!有因为)|没有)\s*(因为)?\s*(没有|没|未|不|非)", q)) or \
        bool(re.search(r"(没有|没|未)\s*(不|没|未|非)(遵守|让行|减速|保持|按规定)", q))
    if hits and _double_neg:
        _ledger(q[:24], "prim/sec_contributory_cause", None, "needs_clarify",
                "rule", "双重否定歧义：缺少上下文，不能把模型选择当事实")
        suggestion = None
        if llm is not None:
            understood = llm_understand(q, llm)
            _audit("双重否定模型复核（结果仅作候选）", "llm",
                   "歧义", understood, "不采纳为事实")
            if understood and understood.get("values"):
                suggestion = understood
        cands = []
        if suggestion:
            for v in suggestion["values"]:
                cands.append({"value": v, "label": _labels_for(v)[0],
                              "note": "模型建议（未采纳，需你确认）"})
        cands.extend({"value": h[0], "label": _labels_for(h[0])[0],
                      "note": "规则命中：" + h[1]} for h in hits)
        _audit("双重否定→澄清", "rule", "模型建议/规则命中", len(cands),
               "仍有歧义，不执行查询")
        return _pack("needs_clarify", reason=
                     "双重否定句式缺少上下文，无法判定你指的是哪一类；"
                     "模型建议已列为候选但未采纳，请点选确认",
                     candidates=cands, unresolved=["双重否定语义"])

    intent = bool(hits) or bool(re.search(r"成因|因素|原因|导致|引起|造成|因.{0,8}事故", q))

    if not hits:
        # 纯统计问句 = 只问"多少/排名/哪些街道"，且不含任何可能的实质条件词。
        # 旧版只排除因果动词，"路面湿滑/夜间/高速公路"这类名词性条件就被
        # 当成纯统计跳过模型、静默返回全量（GPT/用户第六轮抓到）。
        _pure_stat = bool(re.search(r"多少|几条|排名|最多|哪些街道|分布|列表", q)) and not \
            bool(re.search(r"因为|由于|成因|因素|原因|导致|引起|造成|引发|出于|因[^为]|相关|排除|不是|没有|没|未|走神|疏忽|违规", q))
        # 名词性条件词（天气/路面/时段/道路类型等）：_pure_stat 判据看不出，
        # 但不该静默全量。标记 unparsed_condition，由 map_query 结合显式 ctx 决定。
        _noun_cond = bool(re.search(
            r"路面|湿滑|结冰|夜间|白天|高速|快速路|隧道|桥|路口|市区|郊区|"
            r"下雨|下雪|大雾|雾天|雨雪|驾驶员|司机|行人|自行车|摩托车|"
            r"货车|校车|公交|施工区|学校|弯道|坡道", q))
        if llm is not None and not _pure_stat:
            understood = llm_understand(q, llm)
            _audit("确定性未命中→模型受约束理解", "llm", "无命中",
                   understood if understood else "模型未给出白名单内映射")
            if understood:
                for c in understood["conditions"]:
                    _ledger(c.get("evidence") or q[:24], c["field"], c["value"],
                            "applied", "llm", understood["reason"])
                # 继承模型的审计链，保证 llm_steps 不丢
                for a in understood.get("parse_audit", []):
                    if a not in audit:
                        audit.append(a)
                return _pack(understood["status"], understood["mode"],
                             understood["values"], understood["conditions"],
                             reason=understood["reason"])
        if _noun_cond and not intent:
            _ledger(q[:24], "(未识别的名词性条件)", None, "unsupported", "rule",
                    "当前系统没有该筛选维度，不能默认查全量")
            return _pack("unparsed_condition", candidates=_candidates(enums),
                         reason="问句里含当前数据/筛选器不支持的条件，不能默认查全量；"
                                "请点选已有分类，或改问不涉及该条件的普通统计",
                         unresolved=["筛选维度不支持"])
        if intent:
            _ledger(q[:24], "prim/sec_contributory_cause", None, "needs_clarify",
                    "llm" if llm else "rule",
                    "未匹配到真实枚举，给候选，不默认查全量")
            return _pack("needs_clarify", candidates=_candidates(enums),
                         reason="问句含筛选语义但未匹配到真实成因枚举；请点选确认，不能默认查全量",
                         unresolved=["成因条件未识别"])
        _ledger(q[:24], "(无筛选条件)", None, "not_applicable", "rule",
                "普通统计，无需成因筛选")
        return _pack("none", reason="问句无成因筛选语义")

    # 2) 多成因组合：不能擅自并集/交集，也不能只保留一个（GPT 第四轮）。
    # 按「原句片段」分组：不同片段=用户给了多个独立要求。
    ev_groups = {}
    for v, e, src in hits:
        ev_groups.setdefault(e, []).append(v)
    distinct_ev = [e for e in ev_groups if e]
    if len(distinct_ev) >= 2:
        cands = []
        seen = set()
        for e, vals in ev_groups.items():
            for v in vals:
                if v in seen:
                    continue
                seen.add(v)
                cands.append({"value": v, "label": _labels_for(v)[0],
                              "note": "对应你说的「" + e + "」"})
        for e in distinct_ev:
            _ledger(e, "prim/sec_contributory_cause",
                    ev_groups[e], "needs_clarify", "rule",
                    "多个独立成因要求，数据分类不能精确表达组合语义")
        _audit("多成因→澄清（不删条件）", "rule",
               [(v, e) for v, e, _ in hits], cands,
               "并集会扩大、交集未必可表达，故不执行缩水查询")
        return _pack("needs_clarify", reason=
                     "你一句话里提到多个成因（" + "、".join(distinct_ev) +
                     "）。当前事故分类不能精确表达这个组合，也不能只取其中一个；"
                     "请点选要查哪一类，或改问不含组合的说法。",
                     candidates=cands, unresolved=["多成因组合无法精确表达"])

    # 同一片段映射到多个真实枚举（如「让行」→ 两类）：这是同一要求的枚举扩展，
    # 不是多个独立要求，允许全部执行（保持既有回归行为）。
    for e, vals in ev_groups.items():
        _ledger(e, "prim/sec_contributory_cause", vals, "applied", "rule",
                "同一要求映射到真实枚举")

    # 3) 否定范围消歧
    negated_cause_is_identity = False
    _because_then_neg = bool(re.search(r"(因为|由于|因)\s*(没有|没|未|未按规定)", q))
    _no_because_inverted = bool(re.search(r"没有\s*因为|没\s*因为|没有因[^为]", q))
    if _because_then_neg and not _no_because_inverted:
        for value, _, source in hits:
            if "未" in value or any(a in q for a in ("没有让行", "没让行", "未让行")):
                negated_cause_is_identity = True
    explicit_exclude = bool(re.search(r"排除|剔除|去掉|除去|不含|不包括|之外", q))
    if exclude and (explicit_exclude or not negated_cause_is_identity):
        mode = "exclude"
    elif include:
        mode = "include"
    elif negated_cause_is_identity:
        mode = "include"
    else:
        mode = "include"
    _audit("包含/排除定案", "rule", {"exclude": exclude, "include": include},
           mode, "明确排除词优先")

    conditions = []
    for value, evidence, source in hits:
        conditions.append({
            "field": "prim/sec_contributory_cause",
            "value": value, "mode": mode, "evidence": evidence,
            "label": _labels_for(value)[0], "source": source,
        })
    if any(c["value"] not in enums for c in conditions):
        return _pack("needs_clarify", candidates=_candidates(enums),
                     reason="校验失败：映射值不在真实枚举白名单",
                     unresolved=["白名单校验失败"])

    # 排除类语义边界：主/次因未填写 ≠ 证明事故不是该因素造成的。
    note = ""
    if mode == "exclude":
        note = ("注意：这是「剔除记录中填报了该因素的事故」，"
                "不等于证明剩余事故不是该因素造成的（可能是未填写或未知）。")
    return _pack("ok", mode, [c["value"] for c in conditions], conditions,
                 reason=("确定性解析成功" if not exclude else "识别为排除筛选") + note)


if __name__ == "__main__":
    for q in ["因为跟车太近导致的交通事故", "因为跟随太近导致的交通事故",
              "因为没有让行导致的事故", "排除没有让行导致的事故",
              "追尾事故", "因疲劳驾驶发生的事故", "芝加哥2024年事故有多少"]:
        r = parse_cause_condition(q)
        print(q, "->", r["status"], r["mode"], [c["value"] for c in r["conditions"]],
              "|", r["reason"][:40])
