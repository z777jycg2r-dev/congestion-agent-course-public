"""②层调度层：交通拥堵研判智能体。

职责：把用户的**自然语言问题**映射到 ①层确定性分析引擎的某件工具上，
执行后产出**带证据溯源的中文回答**。

设计纪律（与①层一致）：
- 大模型只做「路由 + 中文合成 + 开放式对话生成」，绝不替代确定性计算；任何数字都来自 engine.tools。
- 生成式对话带多轮记忆与实算事实上下文，模型自由组织语言，但不得编造上下文之外的数字。
- 异常阈值、拥堵分级一律标注「项目工作阈值 / 非官方等级」。
- 真实数据（METR-LA）的口径边界（速度代理、时区、仅抽样传感器）在回答中主动点出。
- API 不可达时**降级到确定性路由 + 规则化中文摘要 + 模板对话**，保证成品不崩且如实标注。
"""

import hashlib
import json
import os
import re
import threading
from contextlib import contextmanager
from functools import lru_cache
from datetime import datetime, timezone, timedelta

from engine.plan import split_subquestions
from engine import hourly_speed, knowledge, road_search, action_plan
from engine.speed_metrics import Metric, SpeedPlan
from engine.tools import (analyze_time_slots_tool, capability_tool, compare_periods,
                          daily_profile_tool, detect_anomalies_tool, predict_traffic,
                          query_traffic, retrieve_measures, road_dossier_tool,
                          simulate_options, visualize_heatmap_tool, visualize_map_tool)
# 芝加哥旁路：复用 map_query 已有的确定性 CSV 统计，不在 engine 里重写一套取数。
# 主 agent 挂的是 METR-LA 单一数据集；芝加哥事故/许可来自另一份真实 CSV，
# 只在识别到芝加哥意图时走这条工具链，绝不拿 LA 数据顶包、也不跨数据集混算。
try:
    import map_query as _map_query
except Exception:  # 地图旁路缺失时仍可启动，只是不支持芝加哥问答
    _map_query = None

# 统一条件解析器（agent 与 map_query 共用同一份逻辑，杜绝两边漂移）
try:
    import condition_parser as _condition_parser
except Exception:
    _condition_parser = None

try:
    from engine import intent_planner as _intent_planner
except Exception:
    _intent_planner = None

# 工具目录：路由提示词用，也用于兜底关键词匹配
def _dashboard_intent(question):
    """识别「全量/全期看板统计」问句 → (metric, date, sensor_id, top_n)。

    11-23：实测公网「用 Analytics Dashboard 的全量 METR-LA 原始数据回答：
    有效观测总数是多少？请注明统计范围」落 general 并推荐芝加哥问法。
    这类问句必须命中 dashboard_stats，且不得被 scope 元问题守卫吞掉。
    只认明确的「全量/全期/看板/207 路」措辞，避免抢走周对比与 Chicago。
    """
    q = re.sub(r"\s+", "", (question or "").lower())
    if not q:
        return None
    if any(k in q for k in ("芝加哥", "chicago", "事故", "许可", "施工")):
        return None
    full = any(k in q for k in ("全量", "全期", "207路", "207个", "207传感",
                                "analyticsdashboard", "看板", "dashboard统计",
                                "dashboard", "全库", "整份数据"))
    kpi = any(k in q for k in ("有效观测", "可用率", "完整率", "平均速度",
                               "均速", "观测总数", "记录总数", "传感器总数"))
    # 「某天低速 Top10」：带合法日期 + 低速/排名，走按日 × 传感器 的看板数据。
    # 2026-12-21 A45 值守补：M-D 写法（5-12）也纳入 _has_date，否则「全量207路
    # 5-12低速Top10」因 _has_date=False 进看板后 date 抽不到 → 退化全期（日期丢失）。
    # 严格边界 (?<![\d\-/])...(?<![\d\-/]) 防止吃掉 2012-05-12 / 5-12到5-15 的一段。
    _MD_DATE = r"(?<![\d\-/])(\d{1,2})-(\d{1,2})(?![\d\-/])"
    _has_date = bool(re.search(r"20\d{2}-\d{2}-\d{2}", q) or re.search(_MD_DATE, q))
    _rank_words = any(k in q for k in ("低速", "最慢", "最低", "top10", "top 10", "排名"))
    _day_rank = _has_date and _rank_words
    # 看板 + 具体日期（即便日期越界）也要交给看板工具，由它按 2012-03-01~06-27
    # 自己的范围拒绝，而不是落到主数据集 28 天窗口的 capability 提示。
    _dash_date = _has_date and any(k in q for k in
                                   ("dashboard", "看板", "全量", "全期", "207", "全库"))
    # 11-24 16:1x：天数/单日/区间语义本身就是看板查询，不能再要求
    # 「dashboard」字样；否则「最拥堵三天」会被旧 capability/daily_profile 抢走。
    from engine import day_constraints as _dc0
    _c0 = _dc0.extract_constraints(question)
    _day_semantics = (_c0["n_days"] is not None or
                      _c0["mode"] == "single" or
                      (_c0["date_from"] and _c0["date_to"] and
                       _c0["date_from"] != _c0["date_to"]))
    # 「某一天的变化 / 这一天的曲线」是日内曲线问句，走既有 daily_profile，
    # 不能被天数语义抢到看板（B-paraphrase 回归判据）。
    if any(k in q for k in ("小时", "日内", "几点", "曲线", "逐时", "变化")) and \
            _c0["n_days"] is None and _c0["mode"] in ("single", "overview"):
        _day_semantics = False
    if not (full or _day_rank or _dash_date or _day_semantics or
            (kpi and "metr-la" in q)):
        return None
    # 元问题「能查什么」不算执行请求
    if "能不能" in q or "能否查" in q:
        return None
    date = None
    dates = re.findall(r"(20\d{2}-\d{2}-\d{2})", q)
    if dates:
        date = dates[0]
    else:
        # A45：M-D（5-12）无年份时补数据集年份 2012，与 day_constraints 区间修复一致。
        # 月/日合法性校验，避免把 99-99 之类误当日期；完整日期优先，避免被截段。
        _md = re.search(_MD_DATE, q)
        if _md and 1 <= int(_md.group(1)) <= 12 and 1 <= int(_md.group(2)) <= 31:
            date = "2012-%02d-%02d" % (int(_md.group(1)), int(_md.group(2)))
    sid = None
    ms = re.search(r"(7\d{5})", q)
    if ms:
        sid = ms.group(1)
    if any(k in q for k in ("最低", "最慢", "top10", "top 10", "排名", "倒数")):
        metric = "top_lowest"
    elif sid and any(k in q for k in ("传感器", "该路", "这个")):
        metric = "sensor"
    elif any(k in q for k in ("日内", "小时分布", "各小时", "逐小时")):
        metric = "hourly"
    elif any(k in q for k in ("趋势", "按日", "每日", "每天")):
        metric = "daily"
    else:
        metric = "overview"
    # 「任选连续 N 天 / 一段时间看情况」：这是窗口汇总，不是全期概览。
    # 不给起止日期时由系统取数据末尾连续 N 天，回答里明确说明是系统选的，
    # 不假装成用户指定；同时给看板深链接让用户自己拖日期。
    date_from = date_to = None
    # 11-24 16:1x：天数/日期/查询形式统一由 day_constraints 解析，
    # 不再靠「连续 + 阿拉伯数字」的窄正则，也不再静默套默认 15 天。
    from engine import day_constraints as _dc
    _c = _dc.extract_constraints(question)
    n = _c["n_days"]
    pick = None
    window_days = None
    select_n = None
    if _c["date_from"] and _c["date_to"]:
        if _c["date_from"] == _c["date_to"] and _c["mode"] == "single":
            date, date_from, date_to = _c["date_from"], None, None
        else:
            # 显式区间必须清掉单个 date，否则数据层会按单日算
            date, date_from, date_to = None, _c["date_from"], _c["date_to"]
    elif date and _c["mode"] == "distinct":
        date = None
    mode = _c["mode"]
    if mode == "distinct" and n:
        metric = "day_rank"
        select_n = n
    elif mode == "consecutive" and n:
        metric = "window"
        pick, window_days = "lowest", n
    elif mode == "chosen" and n:
        # 「任选连续 15 天」：取数据末尾一段，不挑最低、不假装用户指定
        metric = "window"
        window_days = n
        try:
            from engine import dashboard_data as _ddw
            _ds = (_ddw.daily() or {}).get("days") or []
            if _ds:
                date_from, date_to = _ds[-n], _ds[-1]
        except Exception:
            date_from = date_to = None
    elif mode == "single" and date:
        metric = "top_lowest"
    elif not n and not date_from and any(
            k in q for k in ("任选", "一段时间", "日期范围", "看情况", "拥堵情况")):
        # 「任选连续 N 天」没给天数时仍取数据末尾 15 天，但回答里
        # 明确写「用户要求」与「实际计算范围」，不把执行参数写成用户原话。
        metric = "window"
        try:
            from engine import dashboard_data as _ddw
            _ds = (_ddw.daily() or {}).get("days") or []
            if _ds:
                date_from, date_to, window_days = _ds[-15], _ds[-1], 15
        except Exception:
            date_from = date_to = window_days = None
    if date_from and date_to and metric in ("overview", "daily"):
        metric = "window"
    return metric, date, sid, 10, date_from, date_to, pick, window_days, select_n


def _is_site_link_question(question):
    """「给我跳转链接 / 怎么看 / 打开看板」——站内页面本来就存在，
    不能再让生成层答「没有联网能力、给不出外部网址」。"""
    q = re.sub(r"\s+", "", (question or "").lower())
    if not q:
        return False
    # 数据出处/文献链接是另一类元问题，交给既有 source 守门
    if any(k in q for k in ("出处", "来源链接", "文献", "论文", "引用")):
        return False
    # 2026-12-14：删掉过宽的「给我看看」。5 轮会话里「能把中间任意挑一天
    # 给我看看拥堵情况的地图吗」靠这四个字被判成要站内链接，生成层随即
    # 编出「我就取 2012-05-01 来出图」——实际没执行任何工具。链接意图
    # 必须有明确的页面/入口词，不能见到「给我看看」就当成要网址。
    return any(k in q for k in ("跳转链接", "链接", "网址", "地址", "打开看板",
                               "怎么看", "在哪看", "进看板", "页面入口",
                               "看板页", "地图页", "给我看看看板", "给我看看页面",
                               "给我看看入口", "页面在哪", "入口在哪"))


def _false_promise_hit(text):
    """检出「本轮没调工具却声称已经/马上执行」的空头承诺片段。

    2026-12-14：5 轮真实会话第 2 轮与公网复现都出现过「我就取 2012-05-01 来出图」，
    而 query_executed=false。这类话不是数字错误，是**动作虚假**，用户会等一张永远
    不会出现的图。提示词已加硬约束，但模型不保证遵守，故保留一层可判定的兜底：
    命中就丢弃模型正文、改用代码实算的事实文本，并在 trace 记下命中片段。
    """
    t = text or ""
    if not t:
        return ""
    for p in (
        re.compile(r"已(?:经)?(?:为你|帮你|给您|替你)?(?:生成|绘制|渲染|出图|画出)"),
        re.compile(r"我(?:现在)?就(?:取|按|用)[^。；\n]{0,24}(?:出图|画出|生成|渲染)"),
        re.compile(r"由(?:工具|系统|程序)实际(?:绘制|生成|渲染)"),
        re.compile(r"马上(?:为|给)你(?:生成|出图|画|渲染)"),
        re.compile(r"(?:现在|此刻)就(?:给|为)你(?:出图|生成|画|渲染)"),
    ):
        m = p.search(t)
        if m:
            return m.group(0)
    return ""


def _answer_result_mismatch(answer, result):
    """检出「正文说模型没调通，结果类型却是正常回答」的自相矛盾。

    2026-12-14 留出集实测一次：`数据是谁提供的` 返回
    via=llm-intent / kind=dataset_scope / query_executed=False，
    正文却是 planner_unavailable 分支的
    「这一句没能调用到模型来理解：模型接口超时…」。
    两次定向验证都没复现（干净历史、手动注入该文案作上一轮历史都不复现），
    所以这里不做根因断言，只把这条矛盾文案挡在用户之外。
    返回命中的片段（供 trace 留证），无命中返回空串。
    """
    t = str(answer or "")
    if not t or "没能调用到模型" not in t:
        return ""
    kind = (result or {}).get("kind") if isinstance(result, dict) else None
    # 澄清卡（intent_clarify）说这句是正常的；其它 kind 用它就是自相矛盾。
    if kind == "intent_clarify":
        return ""
    return t[:120]


def _site_links_answer(question, last=None):
    """确定性给出站内相对路径；数字与日期只从上一份真实结果取，不编。"""
    ctx = last if isinstance(last, dict) else {}
    r = ctx.get("result") or {}
    df, dt = r.get("scope_from") or r.get("date_from"), r.get("scope_to") or r.get("date_to")
    sid = r.get("sensor_id")
    qp = ""
    if df and dt and (ctx.get("tool") == "dashboard_stats"):
        qp = "?date_from=%s&date_to=%s" % (df, dt)
    lines = [
        "有，这些都是**站内页面**（相对路径，接在当前网站域名后即可打开），"
        "不需要联网、也不是外部网址：",
        "· [打开 Analytics Dashboard 看板](/dashboard%s) —— KPI、按日趋势、日内曲线、低速 Top10、日期范围筛选" % qp,
        "· [打开 LA 传感器地图](/la-map%s) —— 207 个传感器真实经纬度与时段路况"
        % ("?sensor=%s&date=%s" % (sid, df) if sid and df else ""),
        "· [打开交互地图](/maps) · [数据说明](/data)",
    ]
    if df and dt and ctx.get("tool") == "dashboard_stats":
        lines.append("上一份结果的窗口是 **%s ~ %s**，上面看板链接已带上这个范围。" % (df, dt))
    else:
        lines.append("如果想指定日期范围，直接说「查看板 2012-05-07 到 2012-05-21」，或到看板页自己拖日期。")
    ans = "\n".join(lines)
    res = {"kind": "site_links", "links": ["/dashboard" + qp, "/la-map", "/maps",
                                           "/data"],
           "date_from": df, "date_to": dt, "sensor_id": sid,
           "_trace": {"tool": "site_links", "query_executed": False,
                      "note": "站内相对路径，确定性生成，未经模型"}}
    return ans, res


TOOL_CATALOG = {
    "dashboard_stats": ("Analytics Dashboard 全量 METR-LA 只读统计（2012-03-01~06-27、"
                        "全量 207 路、5min 原始槽）。参数语义：\n"
                        "· metric=overview 全期四 KPI（有效观测总数、平均观测速度、"
                        "发布数据可用率、传感器登记数）；问「全量/全期/有多少条」用它。\n"
                        "· metric=window 一段连续日期的汇总（KPI + 按日趋势 + 低速 Top10 + "
                        "看板深链接）；date_from/date_to 给显式起止；"
                        "用户说「连续 N 天 / 一段时间 / 任选」但没给起止时用 window_days=N，"
                        "系统取末尾连续 N 天并如实说明。\n"
                        "· metric=window + pick=lowest + window_days=N：只有用户说"
                        "「连续最堵 N 天 / 连续哪一段最严重」时才用，在 119 天里滑窗"
                        "找窗口内有效观测算术均值最低的一段。"
                        "注意看板只有观测速度、没有拥堵指数，「最堵」是速度代理，不是拥堵结论。\n"
                        "· metric=day_rank + select_n=N：用户说「最拥堵三天 / 哪三天最堵 / "
                        "最拥堵 3 天」（没有「连续」）时，按每日有效观测均速升序"
                        "挑 N 个**独立日期（可不相邻）**，返回每日期均速、有效观测数、覆盖率。"
                        "若原句给了起止日期，必须同时填 date_from/date_to，排名不得跑出该区间。\n"
                        "· 用户明确只问某一天（带日期 + 当天/那天）时，只用 date，"
                        "禁止带 window_days / select_n / pick / date_from / date_to。\n"
                        "· 天数中文数字（三天）与阿拉伯数字（3 天）等价；"
                        "原句有明确天数时必须如实填入，禁止套用默认 15 天。\n"
                        "· metric=top_lowest 低速 Top10（可配 date 单日、或 date_from/date_to 区间）；"
                        "· metric=daily 按日趋势；· metric=hourly 日内曲线；"
                        "· metric=sensor + sensor_id 单传感器全期统计。\n"
                        "所有数字由工具从预计算产物返回，模型只填参数、不算数、不改写答案。"
                        "数据是 2012 年静态历史观测，速度单位未核实；"
                        "与周对比的 12 路抽样口径不同，绝不混算。"),
    "chicago_query": ("芝加哥旁路（事故/施工许可/单日速度）：仅在问题明确指向芝加哥时使用，"
                      "复用地图页的确定性 CSV 统计，带 trace、不跨数据集混算。"
                      "可统计事故数、按街道/时段/年份分布、事故成因类型与高亮坐标；"
                      "许可只有起始日无日内小时；速度为 2023-06-13 单日切片、单位未核实。"
                      "绝不宣称事故成因即拥堵成因。"),
    "compare_periods": "周度恶化对比（W1对比W0）：输出逐路恶化幅度排名、绝对最堵Top3、排名稳定性。无需参数。",
    "analyze_time_slots": "时段画像：各道路峰值拥堵时段、持续拥堵时段块。可选指定道路。",
    "detect_anomalies": "异常/突变识别（如事故尖峰）：对某条道路检测显著突变点。需要road_id。",
    "predict_traffic": "短时预测（基线对照）：对某条道路给出15/30/60分钟预测误差。需要road_id。",
    "retrieve_measures": "条件化疏导措施建议：根据问题描述从措施库匹配可落地建议。需要problem_type。",
    "query_traffic": "单条道路原始观测数据查询：返回某道路的观测序列与覆盖率。需要road_id。",
    "simulate_options": "方案仿真（扩展项）：本期未实现，会说明需SUMO等仿真引擎。",
    "visualize_heatmap": ("道路 × 24 小时拥堵热力图：一张图显示全部道路全天各时段"
                          "哪里最堵，并给出最堵格子、逐路峰值小时、逐小时最堵道路。"
                          "用户说『可视化/一张图/热力图/哪里堵/全天哪条路最堵』时选它。"),
    "visualize_map": ("真实经纬度路况地图：把 207 个传感器按真实位置画成路网，"
                      "按小时给路段着路况色（绿→红），可拖动 0-23 点时间轴。"
                      "用户说『地图/路网/像高德/画出来/真实位置/路况图/经纬度』时选它。"
                      "可加参数 hour 指定小时（0-23，缺省 17）。"),
    "daily_profile": ("指定日期一天内的拥堵变化：给出该日 0-23 点逐小时曲线、"
                       "原始粒度序列、峰值/谷值，并与 W1 同小时周均对照。"
                       "口径是 12 路抽样的拥堵指数，不是全量 207 路观测速度。"
                       "只有用户问『某天各小时怎么变 / 日内曲线 / 几点最堵』时选它；"
                       "问『某天最堵的传感器 / 某天低速排名 / 最拥堵三天』"
                       "应选 dashboard_stats（全量 207 路），两者不可混算。"
                       "可加 date（YYYY-MM-DD 或 M-D）与 road_id。"),
    "general": "寒暄、能力说明、数据概况与数据出处介绍。",
    "capability": ("能力边界诊断：问题超出数据范围（如问没有的年份）或对不上工具时使用。"
                   "返回真实可查日期范围、能做的分析清单与可问方式，明确拒绝外推，"
                   "绝不拿不相关的结果冒充答案。"),
    "road_dossier": ("单路全景档案：用户要某条路『所有相关信息 / 全部情况 / 综合档案 / 全景』时使用。"
                     "把同一条路的观测概况、周度变化、时段画像、异常突变、短时预测基线、"
                     "逐小时曲线与真实经纬度汇总成一份有证据的档案，每节标明来源工具与参数，"
                     "并明确列出不包含的内容。需要 road_id；可从上文指代或恶化第一名解析。"),
    "composite": ("旧版诊断流程，统一规划器不直接调用。复合看板用 dashboard_stats 的 tasks，"
                  "支持全网日期排名、单日均速和低速测点，最多四步。"),
}

_ROAD_KEYWORDS = ("道路", "路", "传感器", "sensor", "路段")
_SPECIFIC_TOOLS = {"detect_anomalies", "predict_traffic", "query_traffic"}
_GENERAL_KEYWORDS = ("你好", "您好", "你能", "介绍", "帮助", "怎么用", "干嘛",
                     "功能", "你是谁", "能做什么", "会什么")

# 数据出处元问题：问「哪来的 / 什么数据集」不是要算某个数字，而是要知道
# 手上这份数据的身份与边界。以前这些句子既没对上分析工具，也不在寒暄词表里，
# 全被甩进 capability 能力清单，用户看到的是「问了不答」。这里单独收口，
# 由 _source_answer() 用实算画像正面回答，不写死数据集名 / 年份 / 记录数。
_SOURCE_ASK_WORDS = ("哪里的数据", "哪来的数据", "数据哪来", "数据是哪来",
                     "数据来源", "数据来自", "来自哪里", "哪来的", "从哪来",
                     "数据出处", "什么数据集", "哪个数据集",
                     "数据集是", "数据集来源", "用的数据", "基于什么数据",
                     "什么数据", "数据是哪里", "数据是什么", "真实数据吗",
                     "数据真实吗", "数据靠谱吗")

# 对话层：这些不是「分析任务」，是人在跟系统说话。以前它们全被塞进
# general 的一张能力清单 / capability 的拒绝卡，读起来像「连话都听不懂」。
# 有序：先判具体意图，避免「你能理解我吗」被「你能」抢成能力介绍。
# 判定仍受 _signals() 的硬越界 / 状态 / 分析信号约束，不会把真数据问题聊成闲天。
_CHAT_INTENTS = (
    ("understand", ("理解我", "听懂", "听得懂", "能理解", "懂我", "明白我",
                    "get 到", "我在说什么", "我说的话", "我说的", "看懂",
                    "读得懂", "理解这句话", "理解我现在", "知道我在问")),
    ("followup", ("为什么", "什么意思", "详细说", "详细讲", "展开说", "展开讲",
                  "再说说", "再说一下", "解释一下", "解释下", "怎么算", "凭什么",
                  "依据是什么", "可信吗", "真的吗", "刚才是", "上面那",
                  "接着说", "继续说", "那然后呢",
                  # 2026-12-20 值守补：复述上一轮的真实口语说法（探查 H 组）。
                  "刚才答的", "你刚才答", "答的是啥", "回答的是啥")),
    ("thanks", ("谢谢", "感谢", "多谢", "thx", "辛苦了", "麻烦了")),
    ("feedback", ("不错", "很好", "挺好", "厉害", "太棒", "好用", "牛啊", "牛逼",
                  "垃圾", "不行啊", "太差", "没用", "好笨", "真笨", "没听懂",
                  "不智能", "答非所问", "听不懂")),
    ("model", ("什么模型", "哪个模型", "用的模型", "模型是什么", "是 gpt",
              "是 chatgpt", "用 gpt", "算法是什么", "什么算法", "怎么实现的",
              "什么技术", "基于什么", "什么架构", "原理是什么", "有没有 llm",
              "用没用 llm", "生成式", "是深度学习模型", "神经网络模型", "用的什么",
              "背后是", "靠什么")),
    ("capability", ("你能干嘛", "能做什么", "会什么", "有什么功能", "哪些功能",
                    "你是干什么", "你能干什么", "能查哪些数据", "能查什么数据")),
    ("identity", ("你是谁", "你叫什么", "介绍下自己", "介绍一下自己", "自我介",
                  "怎么用", "帮助", "你是啥", "所有问题", "任何问题",
                  "什么问题都", "什么都能答", "万能", "回答所有")),
    ("greeting", ("你好", "您好", "嗨", "在吗", "早啊", "早上好", "下午好",
                  "晚上好", "hello", "hi ", "hi", "哈喽")),
)
# 明确是「想查数据」的句式：即使带了「为什么 / 详细说」也不进闲聊
_DATA_ASK_WORDS = ("哪条路", "哪天", "几点", "多少", "几条", "排名", "最堵",
                   "最通畅", "更堵", "查一下", "查询", "数据", "有没有", "画",
                   "标出", "预测", "异常", "热力图", "曲线", "恶化")
# 「给我」曾在这里，但「凭感觉给我一个百分比」「给我讲讲这个项目」根本不是查数，
# 会被误挡进能力卡。真正的查数问句还有日期 / 地图 / 图表 / 路名 / 分析词兜底，
# 不需要靠这个泛词。
# 概念性/元问题：提到「实时路况」是在做对比或解释，不是在索取当前路况数据。
# 只用于豁免 realtime 判定，绝不豁免地区、年份或真正的数据分析信号。
_META_ASK_WORDS = ("有什么区别", "有啥区别", "区别在哪", "有什么不同",
                   "不同在哪", "相比怎么样", "对比一下", "对比说明",
                   "是什么关系", "凭感觉", "不用查", "不用工具", "随便编",
                   "随口说")
# 开放闲聊：没有数据意图、没对上工具、也不是越界时，给一句人话而不是拒绝卡
_CHITCHAT_WORDS = ("聊", "天气", "笑话", "你是 ai", "是 ai 吗", "机器人",                   "几加几", "等于几", "随便", "无聊", "讲个", "陪我",
                   "你觉得", "喜欢", "名字", "谁做的", "谁开发",
                   "写首诗", "写段", "编个", "翻译", "推荐", "算一下",
                   "聊会", "聊会儿", "说点什么", "讲一下", "聊聊")

# 记忆 / 限度元问题：问「能记住多少」「记得我打过招呼吗」这类关于本系统自身
# 记忆与能力边界的问题。必须由代码实算正面回答，绝不交给生成层——实测
# 「怎么就有限制了」被模型编成「高职院校打了三次招呼」（对话里根本没这回事）。
_MEMORY_ASK_WORDS = (
    "历史记忆", "对话记忆", "记忆多少", "记住多少", "能记住", "记得多少",
    "记得我", "还记得", "你记得", "多少轮对话", "几轮对话", "多少轮",
    "记住几轮", "对话轮数", "记忆容量", "记住之前", "记得之前", "记得刚才",
    "记得刚才说", "之前说过什么", "刚才说过什么", "我打过招呼", "打过招呼",
    "有限制", "什么限制", "限制是什么", "有什么限制", "怎么就有限制",
    "上限是什么", "有什么上限", "能存多少",
    # 2026-12-19："你没有上下文吗/你听懂了吗"是质疑系统状态，不是数据查询。
    "没有上下文", "没上下文", "没有记忆", "你记得我", "你在听吗",
    "你记住了", "有上下文吗", "重复我的问题", "重复我说", "我刚才问",
    "有记忆吗", "你记得住吗", "记得住吗", "有记忆",

    "记得我刚才", "你说什么了", "你记得什么",
    # 2026-12-20 值守补："说说你记的"是追问系统记住的 scope，报真实内容（探查 H 组）。
    "说说你记", "你记的", "说说记得",
    # 2026-12-20 B 班补：否定式 meta（你是不是忘了/你不记得了吧）同属质疑系统记忆，
    # 必须与"没有记忆"一样报真实 scope，不能掉进 capability（探查 L2/L3）。
    "你是不是忘了", "你忘了", "你不记得",
    # 2026-12-20 B 班 09:33 补：更多口语质疑记忆变体（探查 B 组）。
    # "失忆/也不记得/记住了啥"只用于质疑系统记忆，不可能出现在交通数据查询里，无误伤风险。
    "失忆", "也不记得", "记住了啥",
    # 2026-12-20 B 班 11:33 补：误导式 meta（我没告诉你/我没说过）与索取记忆的新措辞
    # （把上下文念一遍/上下文是什么/刚才哪条路来着）。都是质疑或索取系统记住的内容，
    # 必须报真实 scope。子串不含日期与编号，不会误伤「你记错了，是5-13」这类更正场景。
    "没告诉你", "我没说过", "上下文念", "上下文是什么", "哪条路来着",
    # 2026-12-20 A 班 12:07 补：更多口语化质疑/索取系统记忆的变体（探查 A 组）。
    # "脑子里/复述一下/上一句/上下文里/你记着/都聊了啥/把记住的"都专指系统自身记忆，
    # 不会出现在交通数据查询里；子串不含日期与编号，不误伤更正场景。
    "脑子里", "复述一下", "上一句", "上下文里", "你记着", "都聊了啥", "把记住的",
    # 2026-12-20 A 班 13:06 补：更多索取系统记忆的口语变体（探查 A 组）。
    # "刚记住/现在记着/哪天来着/上下文说/你说的日期/之前那条是哪天"都专指系统自身记忆，
    # 不含日期数字与编号，不误伤"你记错了是5-13"这类更正场景与数据查询。
    "刚记住", "现在记着", "哪天来着", "上下文说", "你说的日期", "之前那条是哪天",
    # 2026-12-20 B 班 13:33 补：更多口语化质疑/索取系统记忆变体（探查 C 组）。
    # 全部用带宾语的专指子串，避免误伤"复盘一下这周路况/听到我说堵不堵"等数据查询。
    # 不含日期数字与编号，不误伤更正场景。
    "都记得啥", "记了些什么", "听到我说什么", "掌握的信息有",
    "复盘一下我们", "复盘一下刚才",
    # 2026-12-20 A 班 14:10 补：更多索取系统记忆的口语变体（探查 A 组）。
    # 全部带宾语的专指子串，不含日期数字与编号、不含"是哪"这类可接数据查询的裸疑问词：
    # "那天是哪天"只命中"你说的那天是哪天"这类问日期本身，"你说的那天最堵的是哪条路"
    # 这类用上文日期查数据的句子不含它，不误伤；更正场景由 _is_memory_ask_question 守卫排除。
    "先前记的", "还原一下我们", "刚才聊到", "那天是哪天",
    "刚才那句", "回忆一下我们", "刚说到几号", "你记得上次",
    # 2026-12-20 B 班 14:33 补：又一批索取系统记忆的口语变体（探查 A 组）。
    # 全部用带疑问终止词（来着/是哪天）的完整专指串，实测 20 条数据查询/更正/操作
    # guard 零误伤：数据查询会在疑问词后接名词（"之前聊的啥路最堵"），不含本批完整串。
    # A5"回忆下刚才"/A6"再说一遍我问的啥"/A7"问的是几号"因词尾可被数据查询复用
    # （天然歧义）放弃，见值守日志。
    "之前聊的啥来着", "先前记住的是哪天", "刚才说的是哪天",
    "之前那轮我提的日期", "刚记下的日期是哪天",
    # 2026-12-21 A 班值守第 53 轮补："您记得用的/您用的"礼貌主语变体（您记得用的是
    # 哪个工具吗）此前路由层只有"你记得"、无"您记得...工具"，unmatched 走 capability
    # 安全拒绝，与"你记得用的是哪个工具吗"进 meta 报真实 scope 行为不一致。补专指子串
    # （不含数据词、不含日期），回答层 _A53_TOOL_RE 整句锚定才是精度闸门。
    "您记得用的", "您用的什么工具",
)


# 「天气/事故造成拥堵」这类因果判断：数据里没有对应的因果字段，
# 事故填报成因 ≠ 拥堵成因。判定用「因果词 + 无统计动作」双条件，
# 只拦因果问句，不误伤「天气因素的事故有多少」这种可查的统计问句。
_CAUSAL_CLAIM_WORDS = ("造成拥堵", "导致拥堵", "引起拥堵", "拥堵的原因",
                       "为什么堵", "堵的原因", "因为天气造成", "导致变慢",
                       "造成变慢", "归因", "是不是因为")
_CAUSAL_STATS_WORDS = ("多少", "几条", "统计", "排名", "占比", "数量", "哪些", "列出")


def _classify_llm_fault(exc):
    """把异常映射成可判定的故障类别，不回显原始报文（可能含密钥）。"""
    s = str(exc)
    m = re.search(r"\[([a-z_0-9]+)\]", s)
    if m:
        return m.group(1)
    low = s.lower()
    if "timed out" in low or "timeout" in low:
        return "timeout"
    if "429" in s:
        return "rate_limited"
    if "json" in low or "parse" in low:
        return "parse_error"
    return type(exc).__name__


def _log_llm_fault(fault_type, question):
    """脱敏日志：只记类别、时间、问句短哈希；绝不记密钥/报文/问句原文。"""
    try:
        import os as _os
        path = _os.path.join(
            _os.path.dirname(_os.path.dirname(__file__)), "_llm_fault.log")
        qh = hashlib.md5((question or "").encode("utf-8")).hexdigest()[:12]
        with open(path, "a", encoding="utf-8") as f:
            f.write("%s fault=%s q=%s\n" % (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                fault_type, qh))
    except Exception:
        pass


def _is_causal_claim_question(question):
    q = re.sub(r"\s+", "", (question or "").lower())
    if not q:
        return False
    return (any(k in q for k in _CAUSAL_CLAIM_WORDS) and
            not any(k in q for k in _CAUSAL_STATS_WORDS))


def _is_memory_ask_question(question):
    """问系统自身能记住多少 / 是否记得某事 → 确定性实算，不许模型编剧情。"""
    q = re.sub(r"\s+", "", (question or "").lower())
    if not q:
        return False
    # 2026-12-20 A 班 13:xx 补：更正场景排除。
    # "你说的日期改成5-13/你刚记住的日期改成5-9"虽命中索取记忆子串，但带
    # "改成/改为/换成/换为"且给了阿拉伯数字新日期，是明确更正指令，必须让
    # 正常日期解析接管，不能被 meta 守卫吞掉报旧 scope。中文疑问词
    # "是几号/是几月几号/哪天"不含更正标记与阿拉伯数字，不受此排除影响。
    # 2026-12-21 A57 值守补：原守卫只认阿拉伯 \d{1,4}[-/.]\d{1,2}，
    # "你说的日期改成五月十三/改成5月13日"这类中文数字或"M月D日"更正句
    # 因无阿拉伯 M-D 未被排除 → 误判 meta 报旧 scope，更正静默失败（诚实 bug）。
    # 复用 _extract_date 现成的三种日期模式扩展排除，不另造正则；纯疑问
    # "你说的日期是五月十三吗"无更正动词，不受影响（预判 11 命中+12 零误伤）。
    if (any(k in q for k in ("改成", "改为", "换成", "换为"))
            and (re.search(r"\d{1,4}[-/.]\d{1,2}", q)
                 or re.search(r"\d{1,2}\s*月\s*\d{1,2}", q)
                 or re.search(r"[一二三四五六七八九十]{1,3}\s*月\s*[一二三四五六七八九十]{1,3}", q))):
        return False
    return any(k in q for k in _MEMORY_ASK_WORDS)


# 通用知识问句：不是问本项目数据，而是问外部世界的常识/概念/代码/写作。
# 用户 2026-11-21 要求「非数据库对话也能像普通 AI 一样回答」。
# 判定用「数据词优先」：只要命中任何本系统数据/能力语义，就不放行给通用对话，
# 仍走原有的工具、能力卡或越界守门——避免「什么是芝加哥事故字段」被当百科答。
_GENERAL_KNOWLEDGE_PATTERNS = (
    r"^什么是[^？?]{2,40}[？?]?$", r"^[^？?]{2,40}是什么[？?]?$",
    r"^(解释|讲讲|介绍一下|说明)[^？?]{2,40}[？?]?$",
    r"(给我|帮我)?(讲|写|编)(一)?(个|首|段)?(笑话|故事|诗|段子|对联)",
    r"(讲|写|编).{0,12}(笑话|故事|诗|段子|对联)",
    r"^(推荐|帮我推荐)[^？?]{1,30}$",
    r"(区别|不同|差异)[是什么]*[？?]?$",
    r"^(如何|怎么|怎样)(写|用|实现|做)[^？?]{2,40}[？?]?$",
    r"^\d+[\+\-\*/]\d+(等于几|\=[？?]?)?[？?]?$",
    r"^(翻译|帮我翻译|写段代码|帮我写段代码|写个函数|帮我写个函数)",
    r"^(what|why|how|explain|define)\s+",
    r"^(今天)?天气(怎么样|如何)[？?]?$",
)
# 命中这些词就不是通用知识：本项目数据、能力、自身口径、实时/越界。
_GENERAL_KNOWLEDGE_BLOCK = (
    "拥堵", "路况", "道路", "路段", "传感", "metr", "芝加哥", "事故",
    "许可", "车速", "速度", "流量", "天气因素", "成因", "街道", "热力图",
    "地图", "标出", "预测", "周", "时段", "数据", "数据集", "数据库",
    "模型", "llm", "生成式", "你", "本系统", "这个页面", "离线", "在线",
    "联网", "实时", "记忆", "记得", "多少轮", "限制",
)


def _is_general_knowledge_question(question):
    """纯通用知识/写作/闲聊问句，且不含任何本系统数据语义 → 交给生成层正常回答。"""
    q = re.sub(r"\s+", " ", (question or "").strip().lower())
    if not q or len(q) > 120:
        return False
    if any(k in q for k in _GENERAL_KNOWLEDGE_BLOCK):
        return False
    return any(re.search(p, q) for p in _GENERAL_KNOWLEDGE_PATTERNS)


# 地名信号：有限、闭合的地名表（等同于日期正则一类的结构化抽取，不是逐句补关键词）。
# 判定「是不是外部地区」不靠这张表本身，而是靠它是否出现在当前数据集的
# city / source / meta 里；换数据源自动跟着变，不会写死「只有 METR-LA」。
# 芝加哥已通过 chicago_query 旁路接入（真实 CSV），与未接入地区严格区分。
# 只有明确指向芝加哥的数据/地图问句才走旁路；纯寒暄不抢。
_CHICAGO_WORDS = ("芝加哥", "chicago", "库克县", "cook county")
# 只存在于芝加哥旁路表、METR-LA 里根本没有的字段。
# 2026-12-14：用于年份守门——句子里出现这些字段时，年份不能只按 METR-LA 的
# 2012 判越界（事故/许可表覆盖 2015–2026）。刻意不含「速度/地图/数据」这类
# 两套数据都有的词，否则会把洛杉矶的车速/地图问句也放过去。
_CHICAGO_ONLY_FIELDS = ("事故", "车祸", "撞车", "追尾", "碰撞", "许可",
                        "施工", "街道", "填报成因", "成因", "crash", "permit")
_CHICAGO_DATA_WORDS = (
    "事故", "车祸", "撞车", "成因", "许可", "施工", "街道", "路段", "地图",
    "标出", "标注", "高亮", "分布", "统计", "多少", "哪个", "哪些", "数量",
    "数据", "记录", "时段", "几点", "年份", "年", "查询", "查", "分析", "看看",
    "低速", "车速", "速度", "哪段慢", "最慢", "较慢",
    # 11-22：天气成因/拥堵程度类问句也要判成 Chicago 意图，否则会落到
    # METR-LA 的 2012 年份守门，回答「本数据集只覆盖 2012 年」张冠李戴。
    "天气", "拥堵", "最堵", "堵", "原因", "导致",
    "crash", "permit",
)
# 中文口语成因 → CSV 里真实存在的 prim_contributory_cause 枚举（精确值）。
# 只收"能在真实枚举里逐字找到"的映射；一个口语词可能对应多个枚举（如"让行"两个），
# 排除时全部剔除。找不到的口语词不做映射，回答里如实说明无法按该说法过滤。
_CHICAGO_CAUSE_MAP = {
    "让行": ("FAILING TO YIELD RIGHT-OF-WAY", "DISREGARDING YIELD SIGN"),
    "未让行": ("FAILING TO YIELD RIGHT-OF-WAY", "DISREGARDING YIELD SIGN"),
    "不让行": ("FAILING TO YIELD RIGHT-OF-WAY", "DISREGARDING YIELD SIGN"),
    "跟车太近": ("FOLLOWING TOO CLOSELY",),
    # "追尾"属于 first_crash_type(REAR END) 碰撞形态，不是成因字段；
    # 不得映射成 FOLLOWING TOO CLOSELY（那是"跟车过近"成因）。
    "超速": ("FAILING TO REDUCE SPEED TO AVOID CRASH",),
    "未减速": ("FAILING TO REDUCE SPEED TO AVOID CRASH",),
    "闯红灯": ("DISREGARDING TRAFFIC SIGNALS",),
    "信号": ("DISREGARDING TRAFFIC SIGNALS", "IMPROPER TURNING/NO SIGNAL"),
    "倒车": ("IMPROPER BACKING",),
    "变道": ("IMPROPER LANE USAGE",),
    "天气": ("WEATHER",),
    "酒驾": ("UNDER THE INFLUENCE OF ALCOHOL/DRUGS (USE WHEN ARREST IS EFFECTED)",),
}
# 碰撞形态映射（first_crash_type）——与成因字段严格分开，供"追尾/侧擦"等问法用。
_CHICAGO_CRASH_TYPE_MAP = {
    "追尾": ("REAR END",), "尾撞": ("REAR END",),
    "侧擦": ("SIDESWIPE SAME DIRECTION", "SIDESWIPE OPPOSITE DIRECTION"),
    "撞停放车": ("PARKED MOTOR VEHICLE",),
}
# 排除/否定语义标记：
# - 明确排除词（安全）：不是/排除/不含/除去/非/除/之外 → cause_exclude 真剔除
# - "没有"单独拎出：中文"因为没有让行导致的交通事故"里，"没有让行"是成因
#   本身（没让行 = failing to yield），是**正向**要找这类事故，不是排除。
#   只有"没有X的事故""没有因X导致的事故"（"没有"修饰事故存在）才算排除。
_CHICAGO_EXCLUDE_WORDS = ("不是", "排除", "不含", "除去", "非", "除", "之外")
_CHICAGO_NEGATION_WORDS = ("没有", "无", "没")
_REGION_WORDS = (
    "温州", "杭州", "宁波", "北京", "上海", "广州", "深圳", "天津", "重庆",
    "成都", "武汉", "南京", "苏州", "无锡", "常州", "西安", "厦门", "青岛",
    "大连", "沈阳", "长沙", "郑州", "济南", "合肥", "福州", "昆明", "南昌",
    "贵阳", "太原", "石家庄", "哈尔滨", "长春", "兰州", "海口", "佛山",
    "东莞", "珠海", "中山", "嘉兴", "绍兴", "金华", "台州", "洛杉矶", "湾区",
    "加州", "旧金山",
)
# 实时语义：必须同时出现「时间指向现在」+「在问路况状态」，且不带明确的历史分析意图。
# 「现在给我画一张热力图」只是话语标记，不该被误判成要实时数据。
_REALTIME_WORDS = ("今天", "今日", "现在", "此刻", "当前", "实时", "眼下", "刚刚")
# 「在问当前交通状态」不限于带「堵」字：截图那句「今天LA高速运行情况」不含
# 任何「堵」，却被 LLM 路由到热力图 / 单日曲线，拿 2012 年窗口冒充今天的运行报告。
# 这里用领域状态词而非穷举句式，覆盖「运行情况 / 高速 / 交通状况 / 通行」等泛问。
_STATE_WORDS = ("堵不堵", "路况", "最堵", "拥堵", "通不通", "畅通", "车流",
                "堵车", "挤不挤", "堵吗", "运行情况", "运行状况", "运行态势",
                "通行", "交通状况", "交通态势", "交通情况", "高速", "道路",
                "路面", "路上", "状况", "态势", "堵情")
_ANALYTIC_WORDS = ("地图", "路网", "热力图", "一张图", "曲线", "单日", "当天",
                   "这天", "这周", "上周", "周均", "恶化", "预测", "异常",
                   "措施", "疏导", "档案", "全景", "所有相关信息", "排名",
                   "标出", "标注", "查一下", "查询")
# 系统状态元问题：问「当前是离线还是在线 / 大模型开没开 / 这个页面能不能真对话」。
# 这类问题有确定答案，必须由实算状态正面回答，不能落到能力边界卡，也不能让 LLM 编。
_STATUS_WORDS = ("离线", "在线", "联网", "运行状态", "运行状态吗", "大模型",
                 "模型开", "服务起", "启动了吗", "跑起来", "这个页面",
                 "当前系统", "实时数据吗", "能不能对话", "能对话吗", "是静态")


def _is_unsupported_metric_question(question):
    """当前系统没有动态交通量/车流量时间序列，不能拿事故数或单日切片顶包。"""
    q = re.sub(r"\s+", "", (question or "").lower())
    if not q:
        return False
    exact = ("动态交通量", "交通量变化", "交通流量变化", "车流量变化",
             "动态车流", "逐时交通量", "小时交通量", "实时交通量")
    if any(k in q for k in exact):
        return True
    volume = any(k in q for k in ("交通量", "车流量", "流量"))
    temporal = any(k in q for k in ("变化", "动态", "逐时", "按小时", "时间序列"))
    return bool(volume and (temporal or re.search(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}", q)))


# An explicit instruction is scoped to this reply. Mentioning a language
# in a question (especially a complaint) is not itself an instruction.
_LANGUAGE_NAMES = {
    "zh": ("中文", "汉语", "chinese", "tiếng trung"),
    "en": ("英文", "英语", "english", "tiếng anh"),
    "vi": ("越南语", "越南文", "越语", "vietnamese", "tiếng việt"),
}
_LANGUAGE_CODES = {name: code for code, names in _LANGUAGE_NAMES.items() for name in names}
_REQUESTED_LANGUAGE = re.compile(
    r"(?:^|[,，。！？!?;；]\s*|请\s*|\bplease\s+)"
    r"(?:(?:这次|这回|本次|这条|现在)?(?:请你?|麻烦你?)?(?:只|直接|改)?(?:使用|用|切换到|换成|改成|翻译成|译成)"
    r"|(?:(?:can|could|would) you )?(?:answer|reply|respond|write|explain|say (?:that|it)|translate(?: it)?) (?:in|into)"
    r"|(?:hãy |vui lòng )?(?:trả lời bằng|viết bằng|dịch sang|dùng))"
    # A length modifier can sit between a reply instruction and its language.
    r"\s*(?:(?:[一二两三四五六七八九十]{1,3}|[0-9]{1,3})(?:句|行|段)(?:话)?(?:的)?\s*)?"
    r"(" + "|".join(_LANGUAGE_CODES) + r")", re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _latin_profiles():
    """Load only supported Latin-script languages for short, ambiguous prompts."""
    from langdetect.detector_factory import DetectorFactory, PROFILES_DIRECTORY
    from pathlib import Path
    factory = DetectorFactory()
    factory.load_json_profile([(Path(PROFILES_DIRECTORY) / lang).read_text(encoding="utf-8")
                               for lang in ("en", "vi")])
    factory.set_seed(0)
    return factory


def _answer_text_language(text):
    """Detect prose independently of the requested language. Unknown is reportable."""
    text = re.sub(r"\]\([^)]*\)|https?://\S+|\bmph\b", " ", str(text or ""), flags=re.I).strip()
    cjk = sum("\u4e00" <= c <= "\u9fff" for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    if cjk >= 2 and cjk * 2 >= latin:
        return "zh"
    if latin >= 4:
        try:
            from langdetect import DetectorFactory, detect_langs
            from langdetect.lang_detect_exception import LangDetectException
            DetectorFactory.seed = 0
            detected = detect_langs(text)
            if detected and detected[0].lang in ("en", "vi") and detected[0].prob >= 0.90:
                return detected[0].lang
        except (ImportError, LangDetectException):
            pass
    return None


_SWITCH_LANGUAGE = re.compile(
    r"(?:请(?:你)?|麻烦你)?(?:把(?:界面|语言|回答语言))?"
    r"(?:切换(?:到|为|成)?|换成|改成|(?:以后|接下来|从现在起)(?:都)?(?:请)?用"
    r"|(?:please )?switch to |(?:from now on,? )(?:(?:please )?(?:reply|answer) in )"
    r"|(?:hãy |vui lòng )?chuyển sang )"
    r"\s*(" + "|".join(_LANGUAGE_CODES) + r")(?:回答|回复|模式)?[。.!！]*", re.I,
)


def language_switch(question):
    """Only standalone switch commands change the browser's saved preference."""
    match = _SWITCH_LANGUAGE.fullmatch(str(question or "").strip())
    return _LANGUAGE_CODES[match[1].casefold()] if match else None


def _resolve_answer_lang(question, lang, lang_mode="auto"):
    """Explicit reply instruction > user-selected language > automatic detection."""
    ui = lang if lang in ("zh", "en", "vi") else "zh"
    question = str(question or "").strip()
    switch = language_switch(question)
    if switch:
        return switch, "explicit"
    requests = list(_REQUESTED_LANGUAGE.finditer(question))
    if requests:
        return _LANGUAGE_CODES[requests[-1][1].casefold()], "explicit"
    if lang_mode == "manual":
        return ui, "ui"
    detected = _answer_text_language(question)
    # General detection has many competing language profiles on short text.
    # Restrict only ambiguous multi-word questions, not the output audit.
    if (not detected and not re.search(r"[一-鿿]", question)
            and len(re.findall(r"[^\W\d_]{2,}", question)) >= 2):
        from langdetect.lang_detect_exception import LangDetectException
        try:
            detector = _latin_profiles().create()
            detector.append(question)
            choices = detector.get_probabilities()
            if choices and choices[0].prob >= .95:
                detected = choices[0].lang
        except (LangDetectException, OSError):
            pass
    return (detected, "question") if detected else (ui, "ui")


def _language_trace(text, ui_lang, lang_mode, lang, lang_source):
    detected = _answer_text_language(text)
    return {"ui_lang": ui_lang, "lang_mode": lang_mode, "lang_source": lang_source,
            "lang": lang, "answer_lang": lang, "detected_lang": detected,
            "lang_match": detected == lang if detected else None}


def _is_capability_ask_question(question):
    """「能给出/能否/能不能…吗」是在问能力，不是在下达查询命令。"""
    q = re.sub(r"\s+", "", (question or "").lower())
    if not q:
        return False
    # 礼貌祈使句「你能帮我查一下…吗」是在下达查询命令，不是问能力。
    # 判成 capability_ask 会屏蔽 scope_rule_conflict 纠错回灌：模型一旦
    # 误判 scope_answer 就直接答成能力介绍（真机复现 2026-11-20）。
    # 用完整动作词组，不误伤「能给出…吗」「能按街道统计事故吗」等真能力询问。
    imperative = ("帮我查", "帮我看", "帮我把", "帮我统计", "帮我标",
                  "帮我列", "帮我找", "帮我分析", "帮我算", "帮我画",
                  "帮我导", "帮我做")
    if any(k in q for k in imperative):
        return False
    asks = ("能给出", "能否", "能不能", "可不可以", "可以提供",
            "能查", "能看", "可以查", "支持查", "有没有", "是否能",
            "能不能给", "能生成", "能画")
    ask_tail = bool(re.search(r"(吗|么|呢|\?|？)$", q))
    # 2026-12-14 R13：真实用户经常省略问号——留出集实测「你们这套系统手上
    # 有哪些料」稳定被模型判 scope_answer(0.95)，却在校验层被
    # scope_rule_conflict 否掉（那句否决靠「含哪些 + 词表没命中」，而词表
    # 没命中只说明"没认出来"，不等于"判定这是查询"），最后甩给用户一张
    # 澄清卡。这里补一条：主语明确指向系统自身 + 带疑问词，就算能力询问。
    # 同时排除带道路/传感器 ID 或明确日期的句子——那种是真的查询，不能放行。
    _system_self = None
    if not re.search(r"(7\d{5}|metr-\d+|20\d{2}-\d{2}-\d{2})", q):
        # 触发词只留「有哪些/有什么/什么/哪些」这类"问系统有什么"的疑问词，
        # 刻意不含「能/可以/支持」——否则「系统能看每小时多少车」这类本该
        # 由确定性边界说明直接拒掉的句子会被带进模型路径（另两个调用点
        # 正是用 capability_ask 决定"保留模型理解路径"，不能放宽到那里）。
        _system_self = re.search(
            r"(?:你(?:们)?|这套|这个|该|贵)?(?:系统|平台|工具|站点|网站|助手)"
            r"[^，。？?]{0,12}(?:有哪些|有什么|什么|哪些)", q)
    # 2026-12-14：「你有什么功能」——直接问"你"，句子里没有任何
    # 「系统/平台/工具」名词，也常常不带问号，上面两条判据全不命中。
    # 线上实测：模型判 scope_answer、置信 0.95、
    # 理由「用户在问系统能力范围」，判得完全对；却因 capability_ask=False
    # 在 intent_planner 的 scope_rule_conflict 处被否，重规划后同一结论再被否，
    # 最后甩一张「我还没可靠地判断你要做哪一项操作」的澄清卡。
    # 只补「你/您 + 功能/能力/本事」这类自指能力词，且排除带编号/日期的真查询。
    _self_fn = None
    if not re.search(r"(7\d{5}|metr-\d+|20\d{2}-\d{2}-\d{2})", q):
        _self_fn = re.search(
            r"(?:你|您|系统|平台|助手|站点|网站)[^，。？?]{0,10}"
            r"(?:功能|能力|本事|会什么|能做什么|干什么|干嘛)", q)
    if _self_fn:
        return True
    # 2026-12-14：覆盖范围问句「支持哪些城市 / 覆盖哪些地区」同属能力询问。
    # 线上实测（cce85）：这句连跑 3 次全部落澄清卡——low_confidence 0.62、
    # low_confidence 0.72、wrong_intent 0.78。模型三次都判「这是要一段说明」，
    # 规则层三次都不认，因为三处判据只认「数据 / 数据集」，不认「城市」。
    _coverage = re.search(
        r"(?:支持|覆盖|接入|能看|能查|包含)[^，。？?]{0,8}"
        r"(?:哪些|什么|几个|哪几个)(?:城市|地区|地方|数据源)", q)
    if _coverage:
        return True
    if not (ask_tail or _system_self):
        return False
    if any(k in q for k in asks):
        return True
    # 2026-12-21 T11：礼貌请求句「那可以给我最堵一天的情况吗」里的"可以+吗"
    # 命中下方兜底被判 capability_ask，模型明明已正确规划 dashboard_stats 却在
    # intent_planner 被 capability_ask_conflict 打回——典型的"词表命中≠这是能力问句"。
    # 句子含明确数据对象 + 请求动词时，是在下达查询命令，不是问系统能力。
    _data_object = ("最堵", "最不堵", "最畅通", "排名", "第", "名", "曲线",
                    "均速", "拥堵", "低速", "传感器", "哪天", "那天", "一天",
                    "上午", "下午", "小时", "点", "对比", "比较", "异常", "档案")
    _request_verb = ("给我", "看看", "标出", "标", "画", "查", "比较", "对比",
                     "分析", "列出", "告诉", "看一下", "显示")
    if any(k in q for k in _data_object) and any(k in q for k in _request_verb):
        return False
    # 省略问号的系统自指问法（_system_self 命中）同属能力询问；
    # 「能/可以/支持」仍作最后的宽松兜底。
    return bool(_system_self) or any(k in q for k in ("能", "可以", "支持"))


def _is_about_our_own_wording(question):
    """用户在质疑/追问系统自己的说法，不是在问数据范围或要查数。

    实测「为什么都是历史数据了你还要说预测」被 `_is_data_scope_question`
    的词表命中「预测」，答成一张能力介绍，答非所问。这里识别
    「为什么/凭什么/怎么还说 + 你还说/你说/你说过」这类指向系统措辞的追问。
    """
    q = re.sub(r"\s+", "", (question or "").lower())
    if not q:
        return False
    challenge = ("为什么", "为啥", "凭什么", "怎么还", "为何")
    # 「你还要说」「你还说」「你怎么还说」都要认；用正则容忍中间的副词。
    points_at_us = re.search(
        r"(?:你[^，。？?]{0,8}说|刚才(?:你)?说|前面(?:你)?说|你说的是)", q)
    return (any(k in q for k in challenge) and bool(points_at_us))


def _is_data_scope_question(question):
    """问「系统接入/能查什么」是元问题，不是让 Chicago 工具统计全量。

    只接受明确的范围、纠正和确认句式；带统计/绘图动作的问句仍交给真实工具。
    不能用「芝加哥 + 数据」这种裸共现判查询，否则「不是还有芝加哥的数据吗」
    会被误执行成五万条事故总览。
    """
    q = re.sub(r"\s+", "", (question or "").lower())
    if not q:
        return False
    actions = ("多少条", "几条", "多少次", "事故记录有", "施工许可有",
               "标出", "标注", "高亮", "统计", "排名", "最多", "分布",
               "曲线", "热力图", "预测", "事故", "车祸", "许可", "施工",
               "成因", "街道", "车速", "天气")
    if any(k in q for k in actions):
        return False
    exact = (
        "能查哪些数据", "能查什么数据", "可以查哪些数据", "可以查什么数据",
        "有哪些数据", "有什么数据", "哪些数据可以分析", "什么数据可以分析",
        "支持哪些数据", "支持什么数据", "接入了哪些数据", "接入哪些数据",
        "有哪些数据集", "几个数据集", "数据范围是什么", "可查数据范围",
        "除了洛杉矶还能看什么", "除了洛杉矶还能查什么", "除了洛杉矶还有什么",
        "除了metr-la还能查什么", "除了metr-la还能看什么",
        # 2026-12-14：「能计算什么数据」这类把「计算」当动词的能力问句
        # 原先不在词表里，模型判 capability 却因低置信被甩澄清卡（5 轮会话第 3 轮）。
        "能计算什么数据", "能算什么数据", "可以计算什么", "可以算什么",
        "能计算哪些", "能进行什么计算", "能做什么计算", "什么数据能算",
        "这些数据能算什么", "能用数据算什么",
    )
    if any(k in q for k in exact):
        return True
    # 能力范围句式：不只认固定短语。凡是「能/可以/支持 查/看/分析 …
    # 什么/哪些 … 数据」，都是元问题；具体数据问句已被上面的 actions 排除。
    ability_patterns = (
        r"(?:你|系统)?(?:能|可以|支持|会)(?:够)?(?:查|查到|查询|看|分析|提供)"
        r"(?:到)?[^？?]{0,12}(?:什么|哪些|哪类|哪种)(?:数据|信息|内容)?",
        r"(?:能查|可以查|可查|能看|可以看|支持查询|支持)[^？?]{0,10}"
        r"(?:什么|哪些|哪类|哪种)(?:数据|信息|内容)?$",
        r"(?:芝加哥|chicago|洛杉矶|metr-la)(?:的)?"
        r"(?:数据|信息|内容)?(?:都有什么|有什么|有哪些)"
        r"(?:数据|信息|内容)?$",
        # 「用这套数据能算什么 / 能进行什么计算」：只认计算/运算这类元问法，
        # 不碰「算一下 2012-05-01 的均速」这种带具体对象+动作的查询。
        r"(?:能|可以|支持)(?:够)?(?:用|拿|基于|用这些|用这套)?[^？?]{0,16}"
        r"(?:进行|做|完成)?(?:什么|哪些|哪类)(?:计算|运算)",
        # 「你能算什么数」——口语把「数据」省成「数」，上面的 pattern 要求
        # 动词后接 计算/运算，落空；exact 词表只收了「能算什么数据」。
        # 线上实测（cce85）三次：needs_user 0.62 ×2 + parse_error，
        # 其中一次还反问用户「想了解哪类数据或指标」，等于用澄清代替回答。
        r"(?:你|系统|这套)?(?:能|可以|会)(?:够)?(?:算|查|看|做|分析)"
        r"(?:什么|哪些|哪类|啥)(?:数|数据|东西|指标|内容)?",
    )
    if any(re.search(p, q) for p in ability_patterns):
        return True
    corrections = (
        "不是还有芝加哥", "芝加哥的数据也能查", "芝加哥数据也能查",
        "芝加哥的数据也可以查", "芝加哥数据也可以查", "芝加哥也能看吧",
        "刚才怎么没说芝加哥", "刚才怎么没提芝加哥", "刚才为何没说芝加哥",
        "你刚才没说芝加哥", "你刚才没提芝加哥", "刚才不是说有芝加哥",
    )
    if any(k in q for k in corrections):
        return True
    return q in ("芝加哥呢", "那芝加哥呢", "芝加哥的数据呢", "芝加哥数据呢",
                 "芝加哥的呢", "芝加哥也可以吧", "芝加哥也能查吧")


def _composite_ok(sig):
    """最堵日+地图链的安全前置：不越界、非 Chicago、无硬拒。"""
    return bool(sig) and not sig.get("hard_refusal") and not sig.get("chicago")


class TrafficAgent:
    def __init__(self, dataset, llm=None):
        self.ds = dataset
        self.tool_catalog = TOOL_CATALOG.copy()
        self.tool_catalog.pop("simulate_options", None)
        if not self._chicago_scope_facts().get("available"):
            self.tool_catalog.pop("chicago_query")
        if dataset.source != "METR-LA":
            self.tool_catalog.pop("dashboard_stats")
            if dataset.meta.get("geo_network"):
                self.tool_catalog["visualize_map"] = "展示当前城市道路观测点及逐小时平均拥堵指数，可按 hour 指定时段。"
            else:
                self.tool_catalog.pop("visualize_map")
        self.llm = llm  # SJTUClient 实例；为 None 时全程走确定性兜底
        # 并发安全：ThreadingHTTPServer 多个请求共用同一 agent，
        # fast 模式标志与 on_exec 回调必须按线程隔离，否则并发时会串
        # （实测：三问并发有一问 result_id 丢失）。
        self._local = threading.local()
        self._roads = self._list_roads()
        self._cmp_cache = None  # compare_periods 结果缓存（用于道路解析）
        self._ctx_focus = {}    # session_id -> 上一轮结论关注的传感器 [(id, label), ...]
        _ds = sorted({str(r.timestamp)[:10] for r in dataset.records})
        self._date_range = (_ds[0], _ds[-1], len(_ds)) if _ds else (None, None, 0)
        self._years = sorted({d[:4] for d in _ds})
        # 静态历史数据：最新观测早于今天 → 任何「今天/实时」路况都不可答
        self._historical = bool(
            self._date_range[1] and
            self._date_range[1][:10] < datetime.now().date().isoformat())
        # 可由外壳注入「确实能问、且确实有预录结果」的例句，避免建议了一句却答不上来
        self.suggestions = None
        # 由外壳注入真实运行状态（交互版 / 离线样张 / 大模型是否启用），
        # 供「现在是离线还是在线」这类元问题实算回答，不许大模型自由编造
        self.runtime = None
        # 上一轮真实回答（追问「为什么 / 详细说说」时接得上，不假装记得没算过的东西）
        # 按会话隔离：不同设备 / 标签页的「上一轮」不再互相串台。
        self._last = {}
        # 生成式对话的多轮记忆（只存对话文本，不存任何交通数字结论）。
        # ThreadingHTTPServer 是多线程的，读写必须加锁。
        self._chat_history = {}   # session_id -> [{"role","content"}, ...]
        self._chat_lock = threading.Lock()
        self._DEFAULT_SESSION = "default"
        # 2026-12-15 GPT 架构评审：会话状态落盘（标准库 sqlite3，零新依赖）。
        # 默认从环境变量 SESSION_DB 取路径；未设则不启用，老测试行为逐字不变。
        from engine.session_store import SessionStore
        self._session_store = SessionStore()
        self._restored_sessions = set()

    # ---------- 会话持久化 ----------
    def _persist_session(self, sid=None):
        """把某会话的 last/focus/history 落盘。DB 未启用时 no-op。"""
        store = getattr(self, "_session_store", None)
        if not store or not store.enabled or getattr(self._local, "in_turn", False):
            return
        sid = sid or self._sid()
        try:
            store.save(sid,
                       self._last.get(sid),
                       self._ctx_focus.get(sid),
                       self._chat_history.get(sid))
        except Exception:
            pass

    def _restore_session(self, sid):
        """首次切到某会话时从 DB 恢复其状态（进程重启后仍接得上）。"""
        store = getattr(self, "_session_store", None)
        if not store or not store.enabled or not sid or sid in self._restored_sessions:
            return
        self._restored_sessions.add(sid)
        try:
            data = store.load(sid)
        except Exception:
            data = None
        if not data:
            return
        with self._chat_lock:
            if data.get("last") and sid not in self._last:
                self._last[sid] = data["last"]
            if data.get("history") and sid not in self._chat_history:
                self._chat_history[sid] = data["history"]
            if data.get("focus") and sid not in self._ctx_focus:
                self._ctx_focus[sid] = data["focus"]

    # ---------- 会话隔离访问器 ----------
    # 会话 ID 由 Web 外壳注入到线程本地；命令行/测试不注入则用 default，
    # 保证既有测试与老客户端行为逐字不变。所有共享状态的读写都走这里。
    def _sid(self):
        return getattr(self._local, "session_id", None) or self._DEFAULT_SESSION

    def _set_session(self, session_id):
        self._local.session_id = (str(session_id).strip() or self._DEFAULT_SESSION
                                  if session_id is not None else self._DEFAULT_SESSION)
        self._restore_session(self._local.session_id)

    def _history(self):
        sid = self._sid()
        with self._chat_lock:
            return list(self._chat_history.get(sid) or [])

    def _push_chat(self, question, reply, presentation=None):
        sid = self._sid()
        with self._chat_lock:
            h = self._chat_history.setdefault(sid, [])
            # One commit per completed turn, including repeated corrections.
            h.append({"role": "user", "content": question})
            h.append({"role": "assistant", "content": reply, "presentation": presentation or {}})
            if len(h) > self._CHAT_HISTORY_MAX:
                del h[:-self._CHAT_HISTORY_MAX]
        self._persist_session(sid)

    def _last_get(self):
        return self._last.get(self._sid()) or {}

    def _last_set(self, value):
        sid = self._sid()
        self._last[sid] = value
        self._persist_session(sid)

    def _focus_get(self):
        return self._ctx_focus.get(self._sid()) or []

    def _focus_set(self, items):
        sid = self._sid()
        self._ctx_focus[sid] = items
        self._persist_session(sid)

    # ---------- 生成式对话层 ----------
    # 最多保留 6 轮（12 条消息），防止提示词无限增长吃掉免费额度。
    _CHAT_HISTORY_MAX = 12

    def _llm_enabled(self):
        """是否真的可以调模型：客户端存在，且外壳没明确声明 llm=False。"""
        rt = self.runtime or {}
        if rt.get("llm") is False:
            return False
        return self.llm is not None

    def _chat_context(self):
        """交给模型的**实算事实上下文**：只放引擎真算出来的东西，不放话术模板。

        模型可以自由组织语言、解释、类比、追问，但任何数字只能出自这段上下文，
        这样既不是固定回答，也不会编数据。
        """
        start, end, n_days = self._date_range
        last = self._last_get()
        lines = [
            self.describe_data(),
            "可查日期范围：%s ~ %s，共 %s 个有观测的日期；只有这些年份：%s。" %
            (start, end, n_days, "/".join(self._years)),
            "可用分析工具（用户真要查数时由调度层调用，不由你计算）：" +
            "、".join(sorted(self.tool_catalog)),
            # 不把模型名/运行形态喂给生成式对话：实测 deepseek-chat 会把它复述进
            # 用户可见正文（"deepseek-chat 当轮字数…"），属于内部信息外泄。
            # 模型身份由 test_cases 的专门问题从 /api/info 实算回答，不靠这里。
            "数据边界：静态历史观测，没有实时路况、不联网取数；"
            "拥堵指数是项目自定义速度代理/工作阈值，非官方等级；结论只对抽样传感器成立。",
            # 站内页面是只读事实：模型被问「跳转链接/在哪看」时据此作答，
            # 不许说「没有联网能力所以没有网址」，也不许编外部链接。
            "站内页面：/data 当前数据说明。地图需要对应坐标，看板需要同源统计。",
        ]
        chi = self._chicago_scope_facts()
        if chi.get("available"):
            lines.extend([
                "另一套已接入数据：美国芝加哥事故、施工许可与单日速度切片；"
                "事故可按年份、时段、街道、天气、填报成因或碰撞类型筛选、统计和地图标注。",
                "芝加哥边界：事故为本地 50000 条导出切片，非全量、非随机样本；"
                "许可没有可靠日内小时；速度切片日期为 2023-06-13；"
                "事故填报成因不等于拥堵成因。",
                "洛杉矶和芝加哥之外的城市未接入，不能拿这两地数据顶包。",
            ])
        if last.get("tool"):
            lines.append("上一轮真实工具结论（可引用、不得改写其中的数字）：%s；摘要：%s" %
                         (last.get("tool"), (last.get("answer_head") or "")[:160]))
        return "\n".join(lines)

    def _generative_reply(self, question, intent, lang, max_tokens=640):
        """真生成式一轮对话：messages 列表 + 多轮记忆 + 实算事实上下文。

        返回 (text, meta)；任何失败都抛异常，由 _chat_answer 降级到确定性模板，
        并把 generated_by 如实标成 fallback，绝不假装是模型生成的。
        """
        lang_name = {"en": "English", "vi": "Tiếng Việt"}.get(lang, "中文")
        lang_force = {
            "en": "You MUST reply ENTIRELY in English. Never use Chinese characters.",
            "vi": "Bạn PHẢI trả lời HOÀN TOÀN bằng Tiếng Việt. Tuyệt đối không dùng tiếng Trung.",
        }.get(lang, "")
        system = (
            "你是「拥堵研判与疏导决策智能体」，同时也是一个能正常聊天的 AI 助手。\n"
            "用 %s 自然回话：普通问题（常识、概念、写作、闲聊、代码、翻译）就当一个"
            "正常的 AI 助手回答，该详细就详细，不要硬收成几句，也不要硬把话题拐回"
            "交通数据。下面列出的系统事实只在问题涉及本系统的数据、能力或自身口径时"
            "才用得上，不要主动往回答里塞。\n"
            "下面是系统**实算**出来的事实（涉及本系统时才依据它们回答）：\n"
            "---\n%s\n---\n"
            "硬约束（必须遵守，但不要在回答里提到这些约束）：\n"
            "1) 一旦涉及本系统的数据，只能引用上面事实里明确出现的数字、日期、"
            "道路编号；绝不自己编造任何交通数值、排名、百分比或路段名。"
            "用户要具体数字时，直说这需要调用分析工具，别替它算。"
            "普通世界知识（如牛顿定律、Python 语法）不受此条限制，正常回答即可。\n"
            "2) 关于本系统，不声称有实时路况、联网取数或事实中未列出的城市数据；"
            "不夸大预测能力。\n"
            "3) 被问到模型身份时，只说「对话由交大大模型生成，数据分析由确定性工具"
            "完成」；其他身份/能力问题照实回答，不要每句都自称交通助手。\n"
            "4) 记得前文：用户追问或指代上一句时，按对话上下文接住，不要当成第一句。"
            "但只能接住下面 messages 历史里真实出现过的内容；"
            "绝不编造历史里没有的交互、人物、机构或事件"
            "（例如用户没打过招呼，就不能说「你打过三次招呼」）。"
            "被问「你记得我之前说过 X 吗」而历史里没有 X，直说这段对话里没有，不许顺着编。\n"
            "5) 不要输出 Markdown 标题、编号列表或 JSON；就是几句正常的话。\n"
            # 2026-12-14：能力/范围类问句（dataset_scope / capability_overview）的正文
            # 由本方法生成，原先没有「不得承诺执行」的约束。实测出现过「可以演示…
            # 由工具实际绘制」这类空头承诺——本轮根本没调工具，用户等着图却什么也没有。
            # 生成路径里没有工具结果，因此任何「现在/马上/已/我来」+ 计算、查询、出图
            # 的表述都是假的，一律禁止；只能说明能力存在与怎么问。
            "6) 说明本系统能做什么时，只描述「能做什么、怎么问」，不得声称已经或马上"
            "替你查询、计算、出图、生成（例如「我就取某天出图」「已为你生成」"
            "「由工具实际绘制」）；这类动作只有在真的有工具结果时才能说。"
        ) % (lang_name, self._chat_context())
        # 目标语言强指令：system 末尾 + 用户消息末尾双保险，deepseek 对末尾指令遵循更好。
        if lang_force:
            system = system.rstrip() + "\n\n" + lang_force
        from engine.reply_state import history_messages
        history = history_messages(self._history())
        user_content = question + (("\n\n[" + lang_force + "]") if lang_force else "")
        messages = [{"role": "system", "content": system}] + history + [
            {"role": "user", "content": user_content}]
        text = self.llm.chat(messages, temperature=0.75, max_tokens=max_tokens,
                             timeout=45, retries=1)
        finish_reason = getattr(self.llm, "last_finish_reason", None)
        if not isinstance(finish_reason, str):
            finish_reason = None
        text = (text or "").strip()
        if not text:
            raise ValueError("模型返回空文本")
        if finish_reason == "length":
            raise ValueError("模型正文达到 token 上限而被截断 (finish_reason=length)")
        # 语言校验：目标非中文时，若返回仍含大量中文（CJK 占比高），视为未遵循语言，
        # 抛异常让 _chat_answer 降级到确定性译本，确保越语/英语界面永不出现中文回答。
        if (lang or "zh") != "zh":
            cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
            if len(text) and cjk / len(text) > 0.1:
                raise ValueError("reply not in target language (lang=%s)" % (lang or "zh"))
        return text, {"model": getattr(self.llm, "model", "unknown"),
                      "history_turns": len(history) // 2,
                      "lang": lang or "zh", "intent": intent,
                      "finish_reason": finish_reason, "max_tokens": max_tokens}

    # ---------- 基础信息 ----------
    def _list_roads(self):
        seen, roads = set(), []
        for r in self.ds.records:
            if r.road_id not in seen:
                seen.add(r.road_id)
                roads.append((r.road_id, r.road_name))
        return roads

    def describe_data(self):
        m = self.ds.meta or {}
        lines = [
            f"城市/数据集：{self.ds.city}",
            f"数据来源：{self.ds.source}（版本 {self.ds.version}）",
            f"记录数：{len(self.ds.records)} 条；时间槽粒度：{self.ds.slot_minutes}min",
            f"道路/传感器数：{len(self._roads)} 条",
        ]
        ws = (m.get("window_scan") or {}).get("chosen")
        if ws:
            lines.append(f"分析窗口：W0 起于 {ws.get('W0_start', '')[:10]}，"
                         f"W1 止于 {ws.get('W1_end', '')[:10]}"
                         f"（按数据完整性选取，完整度 {ws.get('completeness')}，"
                         f"候选窗口排名第 {ws.get('rank')}）")
        ip = m.get("index_proxy")
        if ip:
            lines.append(f"口径提示：拥堵指数={ip.get('mode')}速度代理"
                         f"（{ip.get('formula')}），自由流/拥堵速度 "
                         f"{ip.get('v_free')}/{ip.get('v_jam')}，非官方等级。")
        tz = m.get("timezone_note")
        if tz:
            lines.append(tz)
        ss = m.get("sensor_selection")
        if ss:
            lines.append(f"抽样：从 {ss.get('n_total')} 个传感器固定抽 {ss.get('n_used')} 个"
                         f"（{ss.get('method')}），结论仅代表该抽样。")
        miss = m.get("missing")
        if miss:
            lines.append(f"缺失处理：{miss.get('note')}")
        # 全量模型优先后，这份画像决定模型会不会把已接入的芝加哥数据误判为越界。
        # 必须如实写明第二份数据存在及其真实边界，否则模型只看 METR-LA 会拒答。
        if "chicago_query" in self.tool_catalog:
            lines.extend([
                "另已接入芝加哥旁路数据（真实 CSV，与主数据集并列，不是越界）："
                "事故记录、施工许可，可按年份/时段/街道/填报成因/碰撞类型统计并地图标注；"
                "另有 2023-06-13 单日速度切片，只可做低速排名。",
                "芝加哥事故切片是本地保存的 5 万条导出采样，年份分布不均，不代表全市全量；"
                "事故填报成因不等于拥堵成因。",
                "当前没有动态交通量/车流量连续时间序列，这类请求应判定为无法提供。",
            ])
        return "\n".join(lines)

    # ---------- 路由 ----------
    def _router_prompt(self, question):
        roads_str = "、".join(f"{i}:{n}" for i, (i, n) in enumerate(self._roads[:30]))
        catalog = "\n".join(f"- {k}：{v}" for k, v in self.tool_catalog.items())
        return [
            {"role": "system", "content":
             "你是交通拥堵研判系统的意图分类器。根据用户问题，从下列工具中选一个最贴切的，"
             "并抽取参数。\n" + catalog +
             f"\n\n当前数据集可用道路（id — 名称）：\n{roads_str}\n\n"
             "输出严格 JSON：{\"tool\": 工具名, \"params\": {...}, "
             "\"road_hint\": \"若选了需要road_id的工具但用户未指明道路，填'TOP'(最恶化)或"
             "'FIRST'(第一条)，否则null\", \"rationale\": \"一句话理由\"}。"
             "params 示例：detect_anomalies/predict_traffic/query_traffic 需 "
             "{\"road_id\": \"<id或TOP/FIRST>\"}, predict_traffic 可加 {\"horizon_min\":15}; "
             "retrieve_measures 需 {\"problem_type\": \"<中文问题描述>\"}；"
             "visualize_map 可加 hour（0-23，缺省 17）。\n"
             "硬约束（违反即为错误分类）：当前只有静态历史数据，没有实时路况。"
             "若用户问「今天 / 今日 / 现在 / 此刻 / 实时」的交通状况、运行情况、"
             "某条高速或道路怎么样，或问未接入的城市、数据范围外的年份/日期，"
             "必须选 capability 并在 rationale 说明原因，"
             "绝对不许挑任何一个分析或可视化工具来凑答案。"
             "问系统自身状态（离线还是在线、大模型是否启用）选 general。"
             "问系统能做什么、接入了哪些数据，或追问「不是还有芝加哥的数据吗」，"
             "也选 general；这些是能力/范围元问题，绝不执行未筛选的事故统计。"
             "不确定时对不上工具也选 capability，不要猜。\n"
             "不要输出任何解释，只输出 JSON。"},
            {"role": "user", "content": question},
        ]

    # 优先级：具体意图（仿真/预测/异常/措施）必须排在宽泛意图（对比/时段）之前，
    # 否则「对恶化最严重的路做预测」会被「恶化」误判为对比、「高峰...措施」被「高峰」误判为时段。
    _FALLBACK_KEYWORDS = [
        ("visualize_map", ("地图", "路网", "高德", "经纬度", "画出来", "路况图",
                           "真实路网", "真实位置", "地理位置", "像地图", "路网图")),
        ("daily_profile", ("特定日期", "某一天", "一天的变化", "一天内", "单日",
                           "日变化", "当天", "那一天", "哪一天", "指定日期",
                           "几月几", "某天", "一整天", "日内变化", "日曲线")),
        ("visualize_heatmap", ("可视化", "一张图", "热力图", "热力", "画一张",
                               "画个图", "图表", "哪里堵", "路段时间", "全天",
                               "时段分布", "拥堵分布", "哪条路哪个时段")),
        ("simulate_options", ("仿真", "模拟", "假如", "如果改")),
        ("predict_traffic", ("预测", "预报", "未来", "短时", "明天", "随后")),
        ("detect_anomalies", ("异常", "事故", "尖峰", "突变", "突发", "突然")),
        ("retrieve_measures", ("措施", "疏导", "建议", "治理", "怎么治", "对策", "缓解")),
        ("query_traffic", ("查询", "观测", "原始", "数值", "查一下", "看一下数据")),
        ("analyze_time_slots", ("时段", "高峰", "峰值", "几点", "持续", "早晚", "什么时候堵")),
        ("compare_periods", ("恶化", "对比", "周", "变化", "排名", "趋势",
                             "加重", "更堵", "哪个更")),
    ]

    @staticmethod
    def _extract_hour(question):
        """从问题里抽小时（确定性兜底用）；没写就默认晚高峰 17 点。"""
        q = question or ""
        if "早高峰" in q:
            return 8
        if "晚高峰" in q:
            return 17
        m = re.search(r"(?:下午|晚上|傍晚|夜间)\s*(\d{1,2})\s*[点:时]", q)
        if m:
            h = int(m.group(1))
            return h + 12 if h < 12 else h
        m = (re.search(r"(\d{1,2})\s*[点:时]", q) or
             re.search(r"(\d{1,2})\s*[:：]\s*00", q))
        if m:
            h = int(m.group(1))
            if 0 <= h <= 23:
                return h
        return 17

    def _extract_road(self, question):
        """从问题文本里抽取命中的 road_id（确定性兜底用）。"""
        for rid, rn in self._roads:
            if rid in question or rn in question:
                return rid
        return None

    # ---------- 研判结果 → 地图联动（追问不再给一张无关全图） ----------
    _MAP_SHOW_WORDS = ("显示", "标出", "标注", "定位", "高亮", "圈出", "指出来",
                       "刚才", "我说", "这些", "那条", "上面", "在地图上", "落到",
                       "再看", "还看", "同一批", "这几条")
    _MAP_TOP_WORDS = ("恶化最", "最恶化", "最堵", "最严重", "前几", "排名")

    @staticmethod
    def _extract_date(question):
        # 抽 YYYY-MM-DD / M月D日 / M-D / 中文数字月日；抽不到返回 None（引擎选观测最完整的一天）
        q = question or ""
        # 2026-12-21 A37 值守补：年份放宽到任意 4 位。原 (?:19|20)\d{2} 只认
        # 19xx/20xx，遇到 2500/3000 这类超范围年份时匹配不到、退去匹配「5月12日」
        # 再套默认 2012 顶包并谎称「提问指定」（违反超范围如实说明红线）。
        # 带 [-/年][月][日] 结构约束，纯数字（1152条/0.9888/31086）不会被误当日期。
        m = re.search(r"((?<!\d)\d{4})[-/年](\d{1,2})[-/月](\d{1,2})", q)
        if m:
            return "%04d-%02d-%02d" % (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        # 中文数字日期（五月十三日 / 2012年五月十三日）：复用 day_constraints 现成映射，
        # 不另造一套。此前中文数字月日不被识别 → 静默顶包成默认 5-07（2026-12-20 实测 bug）。
        try:
            from engine import day_constraints as _dcn
            _cn = dict(_dcn._CN_NUM)
            _cn.setdefault("三十一", 31)
            _cnchar = r"[一二三四五六七八九十]{1,3}"
            m = re.search(r"((?:19|20)\d{2})\s*年\s*(" + _cnchar +
                          r")\s*月\s*(" + _cnchar + r")\s*[日号]", q)
            if m and m.group(2) in _cn and m.group(3) in _cn:
                return "%04d-%02d-%02d" % (int(m.group(1)), _cn[m.group(2)], _cn[m.group(3)])
            m = re.search(r"(" + _cnchar + r")\s*月\s*(" + _cnchar + r")\s*[日号]", q)
            if m and m.group(1) in _cn and m.group(2) in _cn:
                return "%d-%d" % (_cn[m.group(1)], _cn[m.group(2)])
            # 口语省略式中文数字日期（五月十三 / 五月九，无「日/号」后缀）。
            # 用现成 _cn 的键构造按长度降序的 alternation，使 group 必为合法键，
            # 从根上避免 {1,3} 贪婪匹配「十三一」这类跨词吞字后无法回溯的问题
            # （如「五月十三一天」中「一」属「一天」）。
            _cn_alt = "|".join(sorted((k for k in _cn if k), key=len, reverse=True))
            m = re.search(r"(" + _cn_alt + r")\s*月\s*(" + _cn_alt + r")(?![\d日号])", q)
            if m:
                return "%d-%d" % (_cn[m.group(1)], _cn[m.group(2)])
        except Exception:
            pass
        m = re.search(r"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]", q)
        if m:
            return "%d-%d" % (int(m.group(1)), int(m.group(2)))
        # 口语省略式阿拉伯数字日期（5月13 / 5月9，无「日/号」后缀）。
        # 负向前瞻防止把「5月130」这类超长数字截成 5-13；月日均限 1-2 位。
        m = re.search(r"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})(?![\d日号])", q)
        if m:
            return "%d-%d" % (int(m.group(1)), int(m.group(2)))
        m = re.search(r"(?<!\d)(\d{1,2})-(\d{1,2})(?!\d)", q)
        if m:
            return "%s-%s" % (m.group(1), m.group(2))
        return None

    # ---------- 结构化信号（路由不再靠穷举短语） ----------
    # 「问一句改一下」的根因：每换一种问法就往关键词表补一条。改成先抽信号，
    # 再由信号决定工具；新增问法只要信号不变就自动命中。
    _DAY_WORDS = ("一天", "单日", "当天", "日变化", "日内", "逐小时", "某天",
                  "那一天", "哪一天", "某一天", "那天", "一整天", "整天", "日曲线",
                  "曲线", "特定日期", "指定日期", "几月几", "特定年份", "小时变化")
    _MAP_WORDS = ("地图", "路网", "高德", "经纬度", "路况图", "标出", "标注")
    _CHART_WORDS = ("热力图", "一张图", "画个图", "图表", "时段分布", "路段时间")
    # 「把所有相关信息一次给我」是聚合意图，不是寒暄；单独抽成结构化信号，
    # 避免「你能回答关于这条路的所有相关信息吗」被「你能」二字误判成系统介绍。
    _DOSSIER_WORDS = ("所有相关信息", "全部信息", "所有信息", "一切信息", "综合",
                      "全面", "档案", "全景", "一览", "整体情况", "总体情况",
                      "全部情况", "所有情况")
    _ROAD_REF_WORDS = ("这条路", "那条路", "该路", "这条", "那条", "这路", "传感器")

    def _coerce_road(self, raw):
        """把纯数字地理 id / 带前缀 id 统一成数据集里的 road_id；认不出返回 None。"""
        if raw is None:
            return None
        s = str(raw)
        ids = {rid for rid, _ in self._roads}
        if s in ids:
            return s
        for rid in ids:
            if rid.endswith("-" + s) or rid.replace("-", "") == s.replace("-", ""):
                return rid
        return None

    def _daymap_chain(self, question, sig, execute=False):
        """判定并执行『最堵日 + 地图』确定性串联；不满足返回 None。"""
        q = re.sub(r"\s+", "", (question or "").lower())
        from engine import day_constraints as dc
        order = dc.explicit_day_order(question)
        if (self.ds.source != "METR-LA" or not order or not dc.requests_map(question)
                or dc.parse_day_count(question) not in (None, 1)
                or road_search._DATE_IN_QUERY.search(q) or road_search.query_choices(q)
                or not _composite_ok(sig)):
            return None
        if not execute:
            return True
        return self._ranked_day_map(question, {"order": order})

    def _ranked_day_map(self, question, params):
        day_res = self.execute("dashboard_stats", {
            "question": question, "metric": "day_rank", "select_n": 1,
            "order": params["order"], "date_from": params.get("date_from"),
            "date_to": params.get("date_to"), "weekdays": params.get("weekdays", ())})
        if not isinstance(day_res, dict) or day_res.get("error"):
            return None
        ranked = day_res.get("ranked_days") or []
        if not ranked or ranked[0].get("mean") is None:
            return None
        top = ranked[0]
        day = str(top.get("date") or "")
        mean = top.get("mean")
        from datetime import date as calendar_date
        if ((params.get("date_from") and day < params["date_from"])
                or (params.get("date_to") and day > params["date_to"])
                or (params.get("weekdays") and calendar_date.fromisoformat(day).weekday() not in params["weekdays"])):
            return None
        out = self._observed_map(question, day, getattr(self._local, "answer_lang", "zh"),
                                 ranked_days=ranked)
        out["result"]["order"] = params["order"]
        out["result"]["ranking_days"] = day_res["ranking_days"]
        out["result"]["ranking_range"] = [day_res["date_from"], day_res["date_to"]]
        out["result"]["weekdays"] = params.get("weekdays", ())
        out["trace"]["ranking"] = day_res.get("_trace")
        out["trace"]["sub_tools"] = ["dashboard_stats", "daily_slowest_sensor"]
        out["trace"]["rank_order"] = params["order"]
        lang = getattr(self._local, "answer_lang", "zh")
        coverage, days, sensors = {
            "vi": ("độ phủ", "ngày", "cảm biến"),
            "zh": ("覆盖率", "天", "个测点"),
        }.get(lang, ("coverage", "days", "sensors"))
        out["answer"] = (f"{day} · {mean} mph · {coverage} {top['coverage']:.2%} "
                         f"({day_res['ranking_days']} {days}, 207 {sensors})\n\n" + out["answer"])
        return out

    def _signals(self, question):
        q = question or ""
        stripped = re.sub(r"20\d{2}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}\s*日?", " ", q)
        my = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", stripped)
        # 2026-12-21 A37 值守补：裸年份「2500年曲线」这类无月日问法，原守门只认
        # 19xx/20xx，2500/3000 漏守门顶包成默认日。补一条「任意4位年份+年字」分支，
        # 必须紧跟「年」字才命中——纯数字（1152条/0.9888/31086）不会被误当年份。
        if not my:
            my = re.search(r"(?<!\d)(\d{4})\s*年", stripped)
        bare_year = my.group(1) if my else None
        date = self._extract_date(q)
        # 完整日期里带的年份同样要守门：「看 2019-05-09 的曲线」不能被当成普通单日查询
        date_year = (date[:4] if date and len(date) >= 4 and date[:4].isdigit()
                     else None)
        years = self._years
        out_year = (bare_year if bare_year and years and bare_year not in years
                    else (date_year if date_year and years and date_year not in years
                          else None))
        road = self._extract_road(q)
        day = any(k in q for k in self._DAY_WORDS)
        meta_ask = any(k in q for k in _META_ASK_WORDS)
        mp = any(k in q for k in self._MAP_WORDS)
        # 「和高德实时路况有什么区别」是在比较概念，不是要画地图：_MAP_WORDS 里的
        # 「高德」本意是接住「像高德那样画出来」，不该把对比问句也判成地图请求。
        # 概念性问句若没有真正的作图动词或「地图」二字，就不算地图请求。
        if meta_ask and not any(k in q for k in
                                ("画", "显示", "标出", "标注", "地图", "路况图")):
            mp = False
        chart = any(k in q for k in self._CHART_WORDS)
        dossier = (any(k in q for k in self._DOSSIER_WORDS) and
                   (road is not None or
                    any(k in q for k in self._ROAD_REF_WORDS) or
                    bool(self._focus_get())))
        # 外部地区：地名出现在问句里，但当前数据集没有「声明」它属于自己。
        # 只认显式覆盖字段（city / source / meta.region 等），不全文匹配 meta：
        # 时区说明里写「绝对钟点不可作上海当地时钟解读」，不能因此把上海当成已接入。
        # 温州 / 杭州（老师给的两个参考）未接入，问它们绝不能拿洛杉矶的结果顶包。
        m = self.ds.meta or {}
        declared = " ".join(str(x) for x in (
            self.ds.city, self.ds.source, m.get("region"), m.get("city"),
            m.get("coverage"), m.get("area")) if x)
        region_out = next((w for w in _REGION_WORDS
                           if w in q and w not in declared), None)
        # 芝加哥旁路意图：地区词 + 数据/地图语义。它已接入（另一份真实 CSV），
        # 因此不进 region_out、不算硬越界；但必须由 chicago_query 确定性回答，
        # 不能落到只懂 METR-LA 的生成式对话层自由发挥"未接入"。
        ql0 = q.lower()
        # 质疑系统自身措辞的追问不是能力范围问句（实测「为什么都是历史数据了
        # 你还要说预测」曾被词表里的「预测」命中而答成能力介绍）。
        own_wording = _is_about_our_own_wording(q)
        scope = False if own_wording else _is_data_scope_question(q)
        # 「除了洛杉矶还能看什么」是在问系统范围，不是在请求洛杉矶路况；
        # 不能因为句中出现已接入地名就把它误报成外部地区。
        if scope and region_out == "洛杉矶":
            region_out = None
        chicago_word = next((w for w in _CHICAGO_WORDS
                             if (w.lower() in ql0 if w.isascii() else w in q)), None)
        chicago = bool(not scope and chicago_word and (
            any(k in q for k in _CHICAGO_DATA_WORDS) or
            any(k in ql0 for k in ("crash", "permit"))))
        # 芝加哥旁路有自己年份覆盖（事故 2015–2026、速度 2023-06-13），
        # 不能被主数据集 METR-LA 的 2012 年份守门误伤。chicago 意图成立时，
        # 用芝加哥年份集合重判 out_year；交给下游 map_query 按数据集口径回答
        # （不覆盖的年份它自己会明确说"数据不覆盖"）。
        if chicago and out_year:
            _chi_years = set(range(2015, 2027)) | {2023}
            # bare_year 是字符串（'2025'），年份集合是整数——必须转 int 再比；
            # 之前直接 `bare_year in _chi_years` 类型不匹配，导致 2025 被误判越界。
            def _yr_int(v):
                try:
                    return int(v)
                except (TypeError, ValueError):
                    return None
            if _yr_int(bare_year) in _chi_years or _yr_int(date_year) in _chi_years:
                out_year = None
        # 2026-12-14：「事故/许可/街道/填报成因」这些字段**只存在于芝加哥旁路表**，
        # 主数据集 METR-LA 根本没有。可整句没写城市名时，原逻辑只拿 METR-LA 的
        # 2012 判越界，于是「帮我统计 2025 年下雨天的事故有多少」被前置硬守门
        # 回了「本数据集仅覆盖 2012-04-16 至 2012-05-13，没有 2025 年的任何观测」
        # ——而芝加哥事故表正好覆盖 2015–2026，weather_condition 还是真实字段。
        # 这里只做一件事：把这种句子的年份判定交还给模型（build_plan 的提示里
        # 已经写明事故覆盖 2015–2026）。不在这里替模型选工具；模型若仍判越界，
        # refuse 分支照常兜住。点名洛杉矶/METR-LA 的句子不在此列，照旧拒。
        if (out_year and "chicago_query" in self.tool_catalog and
                any(k in q for k in _CHICAGO_ONLY_FIELDS) and
                not any(k in q for k in ("洛杉矶", "los angeles", "metr"))):
            _y = None
            try:
                _y = int(bare_year or date_year)
            except (TypeError, ValueError):
                _y = None
            if _y is not None and 2015 <= _y <= 2026:
                out_year = None
        # 「现在给我画一张热力图」里的「现在」只是话语标记，不是要实时数据。
        analytic = (mp or chart or day or bool(date) or dossier or
                    any(k in q for k in _ANALYTIC_WORDS))
        # 系统状态元问题优先于实时路况判定：「现在是离线还是在线」里的「现在」
        # 不是要实时交通数据，别把它误判成 realtime_unavailable。
        status = (any(k in q for k in _STATUS_WORDS) and not analytic)
        realtime = (any(k in q for k in _REALTIME_WORDS) and
                    any(k in q for k in _STATE_WORDS) and
                    self._historical and not analytic and not status and
                    not meta_ask)
        # 对话意图：硬越界 / 系统状态 / 明确要查数据一律优先，别把真问题聊成闲天。
        # 「你能理解我现在说的话吗」既无路况状态词也无分析词，落 understand。
        chat = None
        ql = q.lower()
        # 「这个是哪里的数据」含「数据」会被判成 data_ask，进不了对话层；
        # 但它问的是数据身份而非某个数字，单独收一个 source 信号。
        # 地区 / 实时 / 越界年份仍由 hard_refusal 优先，绝不借机换工具编数据。
        source = ((any(k in q for k in _SOURCE_ASK_WORDS) or
                   ("介绍" in q and "数据" in q)) and
                  not (out_year or region_out or realtime))
        data_ask = (bool(date) or day or mp or chart or bool(road) or
                    any(k in q for k in _ANALYTIC_WORDS) or
                    any(k in q for k in _DATA_ASK_WORDS))
        if not (out_year or region_out or realtime or status or dossier):
            if own_wording:
                # 质疑措辞不是索取数据，别被词表里的"数据/预测"挡住；
                # 由确定性对话层解释，不让模型自由发挥系统口径。
                data_ask = False
                chat = "followup"
            elif self._llm_enabled() and _is_general_knowledge_question(question):
                # 纯通用知识/写作问句：不让下面的词表把它误判成 model / feedback /
                # capability 的模板回答（实测「什么是深度学习」命中"是深度学习"、
                # 「牛第三定律」命中单字"牛"）。交给生成层当普通 AI 正常答。
                # 规则版（llm 不可用）保持 chitchat 模板，不假装能通用聊天。
                chat = "open"
                data_ask = False
            elif not data_ask:
                def _chat_hit(word, text):
                    # 2026-12-13 R2：英文短寒暄词（hi/hey/bye）用词边界匹配，
                    # 避免 "hi" 命中 "Which"/"this" 把英文查询误判成寒暄。
                    if re.fullmatch(r"[a-zA-Z][a-zA-Z ]*", word):
                        return bool(re.search(r"\b" + re.escape(word) + r"\b", text, re.I))
                    return word in text
                for _kind, _words in _CHAT_INTENTS:
                    if any(_chat_hit(k, ql) for k in _words):
                        chat = _kind
                        break
                if chat is None and any(_chat_hit(k, ql) for k in _CHITCHAT_WORDS):
                    chat = "chitchat"
        # 未支持条件信号（2026-11-19）：condition_parser 明确报 unparsed_condition
        # 且问题里没有任何显式筛选时，这句话包含一个数据里不存在的条件。
        # 实测「路面湿滑的路段有哪些」「夜间的拥堵情况」曾被判成闲聊，
        # 模型只口头说"我可以帮你查"却不调用工具——比瞎答更隐蔽。
        # 这类句子必须离开闲聊层，走意图规划/澄清，不许生成式空头承诺。
        unsupported_condition = False
        if not (out_year or region_out or realtime) and (
                _condition_parser is not None and q.strip()):
            try:
                _cp_sig = _condition_parser.parse_cause_condition(road_search.residual_conditions(q), llm=None)
                unsupported_condition = (
                    _cp_sig.get("status") == "unparsed_condition" and
                    any("筛选维度不支持" in str(x) for x in
                        (_cp_sig.get("unresolved") or [])))
            except Exception:
                unsupported_condition = False
        # 生成式对话信号：模型可用 + 不是越界/状态/档案/查数 + 不是「什么模型」
        # （模型身份必须实算，不许模型自由编）。命中后直接跳过工具路由，
        # 省掉一次 JSON 路由调用，也让开放式闲聊真的由模型逐字生成。
        generative = bool(self._llm_enabled() and not chicago and not scope and
                          not own_wording and
                          not (out_year or region_out or realtime or status or
                               dossier or data_ask or source) and
                          not unsupported_condition and
                          chat not in ("model", "capability"))
        return {
            "scope": scope,
            "capability_ask": _is_capability_ask_question(question),
            "memory_ask": (_is_memory_ask_question(question) and
                           not (out_year or region_out or realtime or dossier)),
            "unsupported_metric": _is_unsupported_metric_question(question),
            "chicago": chicago,
            "chicago_word": chicago_word,
            "date": date,
            "bare_year": bare_year or date_year,
            "year_out": bool(out_year),
            "day": day,
            "map": mp,
            "chart": chart,
            "road": road,
            "dossier": dossier,
            "region_out": region_out,
            "realtime": realtime,
            "status": status,
            "chat": chat,
            "source": bool(source),
            "data_ask": data_ask,
            "unsupported_condition": unsupported_condition,
            "own_wording": own_wording,
            "generative": generative,
            # 三类硬越界统一守门：无论大模型怎么路由，都不许换个工具编数据
            "hard_refusal": bool(out_year or region_out or realtime),
        }

    @staticmethod
    def _extract_ids(question):
        # 抽问题里所有 6 位传感器 id（保序去重），供地图标注
        seen, out = set(), []
        for m in re.finditer(r"(?<!\d)\d{6}(?!\d)", question or ""):
            sid = m.group(0)
            if sid not in seen:
                seen.add(sid); out.append(sid)
        return out

    def _resolve_focus(self, question):
        # 显式 id > 上一轮结论 > 恶化排名 Top3 > 不标注
        q = question or ""
        ids = self._extract_ids(q)
        if ids:
            return [{"id": i, "label": "提问指定"} for i in ids]
        if any(k in q for k in self._MAP_SHOW_WORDS) and self._focus_get():
            return [{"id": i, "label": lab} for i, lab in self._focus_get()]
        if any(k in q for k in self._MAP_TOP_WORDS):
            if self._cmp_cache is None:
                self._cmp_cache = compare_periods(self.ds)
            rk = self._cmp_cache.get("ranking") or []
            return [{"id": x["road_id"],
                     "label": "ΔC %+.3f" % float(x.get("delta_c") or 0)}
                    for x in rk[:3]]
        return []

    def _remember_focus(self, tool, res):
        # 记下本轮结论涉及哪些路；visualize_map 不清空，便于连续追问换小时
        if not isinstance(res, dict) or tool == "visualize_map":
            return
        items = []
        if tool == "compare_periods":
            items = [(x.get("road_id"), "ΔC %+.3f" % float(x.get("delta_c") or 0))
                     for x in (res.get("ranking") or [])[:3] if x.get("road_id")]
        elif tool in ("detect_anomalies", "query_traffic", "predict_traffic",
                     "road_dossier"):
            rid = res.get("road_id") or res.get("road")
            if rid:
                items = [(str(rid), "本轮分析对象")]
        elif tool == "analyze_time_slots":
            items = [(str(k), "时段画像")
                     for k in list((res.get("per_road") or {}).keys())[:3]]
        elif tool == "visualize_heatmap":
            seen = set()
            for c in (res.get("top_cells") or [])[:6]:
                rid = str(c.get("road_id") or "")
                if rid and rid not in seen:
                    seen.add(rid)
                    items.append((rid, "热力图峰值 %s:00" % c.get("hour")))
                if len(items) >= 3:
                    break
        if items:
            self._focus_set(items)

    def _route_fallback(self, question):
        q = question or ""
        sig = self._signals(q)

        def _r(tool, params=None, rationale=""):
            return {"tool": tool, "params": params or {}, "road_hint": None,
                    "rationale": rationale}

        # 2026-12-13：高峰+几点/哪个时段 → analyze_time_slots（确定性，防路由抖动）。
        # 实测「早高峰一般是几点最堵？」6 次有 2 次误走 dashboard_stats。
        if (any(k in q for k in ("高峰", "几点最堵", "哪个时段", "什么时段",
                                 "peak hour", "rush hour")) and
                any(k in q for k in ("几点", "哪个", "什么", "时段", "hour", "when"))):
            return _r("analyze_time_slots", {"question": q},
                      "确定性规则：高峰时段问句 → analyze_time_slots")
        # -2) 全量看板统计：优先于 scope 元问题与 Chicago 旁路。
        #     数字来自 engine.dashboard_data 的预计算产物，不重算、不混 12 路抽样。
        _di = _dashboard_intent(q)
        if _di:
            _metric, _date, _sid, _top, _df, _dt, _pick, _wd, _sn = _di
            return _r("dashboard_stats",
                      {"question": q, "metric": _metric, "date": _date,
                       "date_from": _df, "date_to": _dt, "pick": _pick,
                       "window_days": _wd, "select_n": _sn,
                       "sensor_id": _sid, "top_n": _top},
                      "信号兜底：全量/全期 Analytics Dashboard 统计")
        # -1) 数据范围/能力元问题：先回答「能查什么」，不执行任何统计。
        if sig.get("scope") or sig.get("chat") == "capability":
            return _r("general", {"scope": True},
                      "信号兜底：双数据集能力与范围说明，不执行查询")
        # 0) 芝加哥旁路优先：它是已接入的另一份真实数据，不是硬越界；
        #    必须由确定性工具回答，绝不落到只懂 METR-LA 的 LA 工具或生成式对话层。
        if sig.get("chicago") and "chicago_query" in self.tool_catalog:
            # 11-22：问「每小时过了多少车」属于动态交通量，事故/许可 CSV
            # 没有这个量。不拦会被路由成 chicago_query，拿 13 条事故记录
            # 顶包车流量（回归 AA-options 实测）。只在这里拦，不影响
            # 「能力询问由模型理解」的既有路径。
            _vq = re.sub(r"\s+", "", (q or "").lower())
            _by_hour = any(k in _vq for k in ("每小时", "逐时", "按小时", "小时车"))
            _vehicles = any(k in _vq for k in
                            ("多少车", "车数", "过了多少", "几辆车", "多少辆车"))
            if _by_hour and _vehicles:
                return _r("capability", {"question": q},
                          "信号兜底：动态交通量未接入，不用事故记录顶包")
            return _r("chicago_query", {"question": q},
                      "信号兜底：芝加哥旁路（事故/许可/单日速度，真实 CSV）")

        # 0) 硬越界优先于任何其他意图：外部地区 / 实时路况 / 越界年份。
        #    旧版把「温州今天堵不堵」落进「堵不堵 → 周度对比」，等于拿
        #    2012 年洛杉矶的结果冒充别处今天的路况，是最不能接受的假答。
        if sig["hard_refusal"]:
            if sig["region_out"]:
                why = "外部地区 %s 未接入本系统" % sig["region_out"]
            elif sig["realtime"]:
                why = "要求实时路况，但本数据集是静态历史观测"
            else:
                why = "提问年份 %s 超出数据范围 %s" % (
                    sig["bare_year"], "/".join(self._years))
            return _r("capability", {"question": q}, "信号兜底：" + why)

        # 1) 单路全景档案：必须排在寒暄之前。
        #    「你能回答关于这条路的所有相关信息吗」含「你能」，若先走 general
        #    就只会得到一段能力介绍，答非所问；这里按结构化信号优先处理。
        if sig["dossier"]:
            explicit = sig["road"]
            ctx_focus = self._focus_get()
            ctx = ctx_focus[0][0] if ctx_focus else None
            coerced = self._coerce_road(explicit or ctx)
            params = {"road_id": coerced} if coerced else {}
            if coerced and not explicit:
                params["road_from_context"] = True
            return _r("road_dossier", params, "信号兜底：单路全景档案意图")

        # 1.5) 系统状态元问题 → general（由实算运行状态正面回答，不是能力边界卡）
        if sig["status"]:
            return _r("general", {"status": True},
                      "信号兜底：询问当前是离线样张还是在线交互版 / 大模型是否启用")

        # 1.6) 对话意图 → general 的对话层。以前这些话全掉进能力清单 / 拒绝卡，
        #      用户问「你能理解我说话吗」却收到「我不能回答所有问题」，不像对话。
        if sig["chat"]:
            return _r("general", {"chat": sig["chat"]},
                      "信号兜底：对话意图 %s" % sig["chat"])

        # 1.7) 数据出处元问题 → general 的实算数据画像（正面回答，不甩能力清单）
        if sig["source"]:
            return _r("general", {"source": True},
                      "信号兜底：询问数据来源 / 数据集身份")

        # 2) 寒暄 / 能力说明 → general
        if any(k in q for k in _GENERAL_KEYWORDS):
            return _r("general", rationale="确定性信号兜底：寒暄/能力说明")

        # 3) 日期 / 单日意图 → daily_profile
        #    抓到日期或「一天/曲线/日内」这类语义即可，不再逐个补「某一天」「那一天」。
        if (sig["date"] or sig["day"]) and not sig["map"] and not sig["chart"]:
            params = {}
            if sig["date"]:
                params["date"] = sig["date"]
            else:
                # 2026-12-21 GPT P0-3：裸「那天/某天的曲线」无日期时，先从会话
                # 继承上一轮已确认的日期；继承不到才追问，绝不默认 5-07 顶包。
                _last = self._last_get() or {}
                _inh = (_last.get("date") or _last.get("scope_from") or
                        ((_last.get("result") or {}).get("date")))
                if _inh and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(_inh)):
                    params["date"] = str(_inh)
                else:
                    params["need_date"] = True
            if sig["road"]:
                params["road_id"] = sig["road"]
            return _r("daily_profile", params, "信号兜底：单日/日期意图")

        # 4) 关键词表（具体意图优先于宽泛意图）
        for tool, kws in self._FALLBACK_KEYWORDS:
            if any(k in q for k in kws):
                params = {}
                if tool == "visualize_map":
                    params["hour"] = self._extract_hour(q)
                if tool == "retrieve_measures":
                    params["problem_type"] = q
                if tool == "daily_profile":
                    d = self._extract_date(q)
                    if d:
                        params["date"] = d
                if tool in _SPECIFIC_TOOLS or tool == "daily_profile":
                    r = self._extract_road(q)
                    if r:
                        params["road_id"] = r
                    elif tool in _SPECIFIC_TOOLS:
                        # 2026-12-21 A41 值守修：单路查询后「它/那条路」做异常/预测/查询，
                        # 文本抽不到路名时会落到 _resolve_road(None)→TOP(恶化第一) 串线到
                        # 别的路。focus 已由 _remember_focus 正确记住本轮分析对象，这里在
                        # 含裸路指代时显式继承，与 dossier 路径一致。无 focus 时保持既有 TOP 默认。
                        _rdref = ("它", "那条路", "这条路", "该路", "这条", "那条",
                                  "这路", "这个", "刚才那个")
                        if any(w in q for w in _rdref):
                            _focus = self._focus_get()
                            if _focus and _focus[0] and _focus[0][0]:
                                params["road_id"] = self._coerce_road(_focus[0][0]) or _focus[0][0]
                                params["road_from_context"] = True
                return _r(tool, params, "确定性关键词兜底")

        # 5) 明确查询词或抽到具体路名 → 查询该路
        qwords = ("查询", "观测", "原始", "数值", "查一下", "看一下数据", "数据是多少")
        if any(k in q for k in qwords) or sig["road"]:
            r = sig["road"]
            return _r("query_traffic", ({"road_id": r} if r else {}),
                      "含查询词或具体路名")

        # 6) 通用拥堵研判/排名意图（「哪条路绝对最堵」「路况怎么样」）→ 周度对比
        #    这类问法不点名任何工具，属于题目里的核心场景，不该掉进「不会」。
        if any(k in q for k in ("最堵", "哪条路", "哪几条", "排名", "最严重",
                               "最差", "路况怎么样", "拥堵情况", "堵不堵")):
            return _r("compare_periods", rationale="信号兜底：通用拥堵研判/排名意图")

        # 7) 不会就说不会：交给能力边界工具给出真实范围与可问方式，绝不冒充周度对比
        return _r("capability", {"question": q}, "信号兜底：未匹配到任何分析工具")

    def route(self, question):
        # fast 模式跳过 LLM 路由（实测 route 中位 4.3s、偶发 23s），
        # 用确定性信号兜底——工具选择由 _route_fallback 完成，数字不变。
        if getattr(self._local, "fast_mode", False):
            r = self._route_fallback(question)
            r["via"] = "deterministic-fast"
            r.setdefault("rationale", "结果先出：确定性路由")
            return r
        if self.llm is not None:
            try:
                j = self.llm.chat_json(self._router_prompt(question),
                                       temperature=0.0, max_tokens=400, timeout=20,
                                       retries=1)
                tool = j.get("tool")
                if tool not in self.tool_catalog:
                    raise ValueError("未知工具")
                params = j.get("params", {}) or {}
                if tool == "visualize_map" and "hour" not in params:
                    params["hour"] = self._extract_hour(question)
                return {"tool": tool, "params": params,
                        "road_hint": j.get("road_hint"),
                        "rationale": j.get("rationale", ""),
                        "via": "llm"}
            except Exception as e:
                # 降级
                fb = self._route_fallback(question)
                fb["via"] = f"fallback({type(e).__name__})"
                return fb
        fb = self._route_fallback(question)
        fb["via"] = "fallback(no-llm)"
        return fb

    # ---------- 道路解析 ----------
    def _resolve_road(self, raw):
        if raw and raw not in ("TOP", "FIRST", "None", "null"):
            # 直接给的 id 或名称，尝试匹配
            for rid, rn in self._roads:
                if raw == rid or raw == rn or raw in rn:
                    return rid
            return raw  # 透传，执行时若报错会兜底
        if raw == "FIRST":
            return self._roads[0][0] if self._roads else None
        if raw in ("TOP", None):
            if self._cmp_cache is None:
                self._cmp_cache = compare_periods(self.ds)
            rk = self._cmp_cache.get("ranking") or []
            return rk[0]["road_id"] if rk else (self._roads[0][0] if self._roads else None)
        return None

    # ---------- 芝加哥旁路 ----------
    def _chicago_context(self, question):
        """从问句构造 map_query 上下文：只做关键词抽取，数字一律留给下游真算。"""
        q = question or ""
        ctx = {"dataset_id": "chicago_crashes"}
        # 许可 / 施工许可 → permits；速度 → speed（单日切片、未开放数值查询）
        if any(k in q for k in ("许可", "施工许可", "permit")) and not any(
                k in q for k in ("事故", "车祸", "crash")):
            ctx["dataset_id"] = "chicago_permits"
        elif any(k in q for k in ("车速", "速度", "限速", "mph", "km/h",
                                  "低速", "哪段慢", "哪条路慢", "最慢", "较慢")):
            # 低速语义优先归到速度切片（事故数据没有速度字段）。
            ctx["dataset_id"] = "chicago_speed"
        # 街道：Chicago 数据的 street_name 是英文（WESTERN AVE 等），只有问题里
        # 明确给出英文街道名才作为过滤条件。绝不能把"哪些街道/什么路"这种
        # 疑问词当成街道名去过滤（会把"芝加哥哪些街道事故最多"错抽成
        # street=芝加哥哪些 → 0 条假结果）。
        m = re.search(r"\b([A-Za-z][A-Za-z .'\-]{1,38}?)\s+(?:ave|avenue|st|street|rd|road|blvd|boulevard|dr|drive)\b", q, re.I)
        if m:
            cand = m.group(1).strip()
            # 排除疑问/指代类词被当成街道名
            if cand.lower() not in ("which", "what", "the", "a", "top", "most", "some", "any"):
                ctx["street"] = cand
        # 日期/时段：与 map_query 共用 parse_time_scope（唯一实现）。
        # 2026-12-15：这里原来另有一套旧正则 —— 月份单位可选，于是「2025 年 7 月」
        # 被读成 2025-07-01 单日、「7 点到 9 点」被压成 7~7；而下游
        # _enrich_ctx_from_question 只在字段为空时才补，agent 已填的错值永远
        # 纠正不过来（线上 e73a3bb7bc9c：「2025 年 7 月下雨天的事故」回 0 条）。
        # 现在两边同调一份，解析结果直接覆盖（问句是事实来源，不是可保留的默认值）。
        try:
            _ts = _map_query.parse_time_scope(q) if _map_query is not None else {}
        except Exception:
            _ts = {}
        for _k in ("date_from", "date_to", "hour_from", "hour_to"):
            if _ts.get(_k) not in (None, ""):
                ctx[_k] = _ts[_k]
        # 成因筛选：统一交给 condition_parser（单一事实来源）。
        # 旧实现用"让行专用短语列表"判正向意图，"跟车太近虽在词表却判 False"
        # 导致静默全量——这是 GPT 第三轮指出的根因。新解析器用通用句式 + 40 枚举白名单。
        # 注意：agent 侧只做确定性解析（llm=None），不做模型理解。
        # 受约束 LLM 理解统一在 map_query 真正执行查询前做一次，避免同一次
        # 问答调两次模型、也避免 fast 首屏被模型拖慢。这里的结果仅用于 ctx。
        cp = (_condition_parser.parse_cause_condition(road_search.residual_conditions(q), llm=None) if _condition_parser else
              {"status": "none", "mode": None, "values": [], "conditions": [],
               "candidates": [], "reason": "解析器不可用"})
        ctx["condition_parse"] = cp
        if cp["status"] == "ok":
            # 2026-12-15：天气分支的 cp["values"] 是天气枚举（RAIN），原来被直接
            # 写进 cause_include —— 那是"拿天气当成因"的错口径（下游 map_query 会
            # 清掉，但不能靠下游兜）。成因只认 cause_values；天气只进 weather_condition。
            _cv = cp.get("cause_values")
            if _cv is None:
                _cv = [] if cp.get("weather_condition") else cp["values"]
            _cm = cp.get("cause_mode") or (
                "exclude" if cp["mode"] == "exclude" else "include")
            _clabel = "、".join(
                c["label"] for c in cp["conditions"]
                if c["field"] == "prim/sec_contributory_cause") or \
                "、".join(c["label"] for c in cp["conditions"])
            if _cv and _cm == "include":
                ctx["cause_include"] = _cv
                ctx["cause_include_label"] = _clabel
            elif _cv:
                ctx["cause_exclude"] = _cv
                ctx["cause_exclude_label"] = _clabel
            ctx["cause_evidence"] = [c["evidence"] for c in cp["conditions"]]
        elif cp["status"] == "crash_type":
            # 2026-12-15：排除类（「排除追尾」）不能写进包含字段，否则反向。
            if (cp.get("crash_type_mode") or "include") == "exclude":
                ctx["crash_type_exclude"] = cp["values"]
                ctx["crash_type_exclude_label"] = "、".join(
                    c["label"] for c in cp["conditions"])
            else:
                ctx["crash_type"] = cp["values"]
                ctx["crash_type_label"] = "、".join(
                    c["label"] for c in cp["conditions"])
        elif cp["status"] == "needs_clarify":
            ctx["needs_clarify"] = True
            ctx["clarify_candidates"] = cp["candidates"]
            ctx["clarify_reason"] = cp["reason"]
        return ctx

    # ---------- 执行 ----------
    def execute(self, tool, params):
        if tool == "dashboard_stats" and tool not in self.tool_catalog:
            return {"error": "该数据源尚无对应的看板统计或传感器坐标，请提供同源统计和道路坐标。", "_trace": {"tool": tool, "data_version": self.ds.version}}
        if tool == "dashboard_stats":
            # 数字全部来自共用数据层的预计算产物；模型只组织语言，不碰数据。
            # question 用用户原句（事实，不是模型可复述的参数）。
            from engine import dashboard_data as _dd
            from engine import day_constraints as _dc
            # 执行前对照用户原句：模型路由与规则兜底共用同一套校验。
            # 天数、日期范围、查询形式冲突时拒绝执行，不静默套默认 15 天。
            _q0 = params.get("question") or ""
            _ok, _code, _msg = _dc.check_params(_q0, params)
            if not _ok:
                return {"error": "参数与原句约束冲突，需要用户确认",
                        "kind": "constraint_conflict", "code": _code,
                        "message": _msg,
                        "user_requirements": _dc.describe_requirements(_q0),
                        "received_params": {k: v for k, v in params.items()
                                            if k != "question"},
                        "_trace": {"tool": "dashboard_stats",
                                   "constraint_check": _code}}
            # 2026-12-13：day_rank 排序方向由原句确定性判定（不靠模型传参），
            # 修"最堵/最不堵返回同一批日期"。asc=最堵，desc=最不堵。
            _order = params.get("order")
            if not _order:
                _neg = any(k in (_q0 or "") for k in (
                    "最不堵", "最不拥堵", "最畅通", "最通畅", "最低速排名",
                    "least congested", "most free", "slowest first none",
                    "不那么堵", "最不挤"))
                _order = "desc" if _neg else "asc"
            return _dd.query(
                question=params.get("question") or "",
                metric=params.get("metric") or "overview",
                date=params.get("date"),
                date_from=params.get("date_from"),
                date_to=params.get("date_to"),
                sensor_id=params.get("sensor_id"),
                top_n=params.get("top_n") or 10,
                pick=params.get("pick"),
                window_days=params.get("window_days"),
                select_n=params.get("select_n"),
                order=_order, weekdays=params.get("weekdays", ()))
        if tool == "chicago_query":
            if "chicago_query" not in self.tool_catalog:
                return {"error": "地图旁路不可用：无法查询芝加哥数据"}
            ctx = self._chicago_context(params.get("question") or "")
            out = _map_query.query(params.get("question") or "", context=ctx)
            # 带 _trace：把 map_query 的 trace 合并进 engine 约定字段，前端与导出都能回指。
            res = dict(out)
            res["_trace"] = out.get("trace")
            res["kind"] = out.get("status")
            return res
        if tool == "compare_periods":
            if self._cmp_cache is None:
                self._cmp_cache = compare_periods(self.ds)
            return self._cmp_cache
        if tool == "analyze_time_slots":
            rids = params.get("road_ids")
            return analyze_time_slots_tool(self.ds, road_ids=rids)
        if tool == "detect_anomalies":
            rid = self._resolve_road(params.get("road_id") or params.get("road_hint"))
            return detect_anomalies_tool(self.ds, rid, k=float(params.get("k", 3.5)))
        if tool == "predict_traffic":
            rid = self._resolve_road(params.get("road_id") or params.get("road_hint"))
            h = int(params.get("horizon_min", 15))
            mv = params.get("model_version", "persistent")
            return predict_traffic(self.ds, rid, horizon_min=h, model_version=mv)
        if tool == "retrieve_measures":
            pt = params.get("problem_type") or params.get("query") or ""
            ke = params.get("known_evidence")
            return retrieve_measures(pt, known_evidence=ke)
        if tool == "query_traffic":
            rid = self._resolve_road(params.get("road_id") or params.get("road_hint"))
            return query_traffic(self.ds, rid)
        if tool == "simulate_options":
            return simulate_options()
        if tool == "daily_profile":
            # 2026-12-21 GPT P0-3：裸日指代继承不到日期时如实追问，不默认 5-07。
            if params.get("need_date") and not params.get("date"):
                return {"kind": "intent_clarify", "needs_user": True,
                        "error": {"code": "need_date",
                                  "message": "你说的'那天'我这边没有可继承的日期，请给出具体日期（如 2012-05-13），我不拿默认日期顶包。"},
                        "supported_instead": ["METR-LA · 2012-03-01 – 2012-06-27"]}
            return daily_profile_tool(self.ds, date=params.get("date"),
                                      road_id=params.get("road_id"))
        if tool == "visualize_heatmap":
            w = (params.get("window") or "W1").upper()
            # 2026-12-14 P0-1：模型可能把用户给的日期区间当成 window 传进来
            # （实测「给我 2012-05-07 至 2012-05-13 的热力图」→ 500）。
            # 这里先做形状校验，非法值给结构化拒绝，不把异常抛给外壳。
            if w not in ("W1", "W0"):
                return {"supported": False,
                        "error": "热力图窗口只支持 W1 / W0，收到 %r（看起来是日期区间）" % (params.get("window"),),
                        "kind": "invalid_window",
                        "requested_window": params.get("window"),
                        "supported_windows": ["W1", "W0"],
                        "hint": "想按任意日期看图请用看板；问答页热力图只有 W1/W0 两个固定窗口。",
                        "_trace": {"tool": "visualize_heatmap",
                                   "rejected": True, "reason": "invalid_window",
                                   "requested_window": params.get("window")}}
            return visualize_heatmap_tool(self.ds, window=w)
        if tool == "visualize_map":
            return visualize_map_tool(self.ds, hour=int(params.get("hour", 17)),
                                      focus=params.get("focus"))
        if tool == "capability":
            q = params.get("question") or ""
            s = self._signals(q)
            # 11-22：把「实测能跑」的相近问句注入 capability_tool，
            # 覆盖它写死的 LA 通用例句；同时保留 nearby_options 结构给前端。
            _opt_text, _opt = self._nearby_options(q)
            return capability_tool(
                self.ds, q,
                samples=[o["q"] for o in _opt] or self.suggestions,
                scope={"region_out": s["region_out"],
                       "realtime": s["realtime"],
                       "offline": (self.runtime or {}).get("mode") == "offline-demo",
                       "latest": self._date_range[1]})
        if tool == "road_dossier":
            raw = params.get("road_id")
            how = ("承接上一轮结论" if params.get("road_from_context")
                   else "提问指定")
            rid = self._coerce_road(raw) if raw else None
            focus = self._focus_get()
            if not rid and focus:
                rid = self._coerce_road(focus[0][0])
                how = "承接上一轮结论"
            if not rid:
                rid = self._resolve_road("TOP")
                how = "未指定道路，取恶化排名第一"
            if not rid and self._roads:
                rid = self._roads[0][0]
                how = "未指定道路，取数据集第一条路"
            res = road_dossier_tool(self.ds, rid)
            if isinstance(res, dict):
                res["road_resolved_by"] = how
            return res
        return {"error": f"未实现的工具 {tool}"}

    # ---------- 结果压缩（喂给 LLM 前） ----------
    def _trim(self, tool, res):
        if tool == "dashboard_stats":
            # 前端结果卡/导出/追问都靠这些字段；daily/hourly 的大数组不重复塞进卡片。
            out = {k: res.get(k) for k in
                   ("kind", "metric", "scope_label", "date_from", "date_to",
                    "scope_from", "scope_to",
                    # 统一结果定位（GPT 架构评审一节）：单一权威来源，下游只读这里
                    "selection", "result_type", "available_actions", "order", "unit",
                    "n_days", "links", "window_pick", "caliber_note",
                    "ranked_days", "ranking_days", "weekdays", "select_n", "ranked_by", "coverage_note",
                    "provenance", "kpi", "top10", "top_n", "sensor_id", "sensor",
                    "n_buckets", "n_days", "eligible",
                    "excluded_below_threshold", "coverage_threshold",
                    "available_from", "available_to", "asked_date", "dataset",
                    "not_this", "example", "example2", "source_md5",
                    "hourly", "hourly_scope", "hourly_caliber", "daily",
                    "error")
                   if k in res}
            # 2026-12-15 GPT 评审：原版只留 n_buckets 把小时桶明细裁掉，
            # 合成层看不到 hourly 就只能说"无法指认最慢时段"。现在连同口径
            # 标签一起透传——若 hourly_scope=all_period，合成层要明说这是全期
            # 均值、拒绝当成某日；若是 daily_profile 的明细则可据以作答。
            out["trace"] = res.get("_trace")
            return out
        if tool == "chicago_query":
            # 保留 tool/via/status/context_echo/result/trace，前端 trace 面板与导出可逐项核对。
            return {k: res.get(k) for k in
                    ("answer", "tool", "via", "status", "context_echo", "result", "trace")
                    if k in res}
        if tool == "capability":
            return {"kind": res.get("kind"), "reason": res.get("reason"),
                    "asked_year": res.get("asked_year"),
                    "asked_date": res.get("asked_date"),
                    "asked_region": res.get("asked_region"),
                    "realtime_asked": res.get("realtime_asked"),
                    "latest_observation": res.get("latest_observation"),
                    "data_range": res.get("data_range"),
                    "capabilities": res.get("capabilities"),
                    "suggestions": res.get("suggestions"),
                    "samples": res.get("samples"),
                    "note": res.get("note"), "trace": res.get("_trace")}
        if tool == "road_dossier":
            return {"road_id": res.get("road_id"),
                    "road_name": res.get("road_name"),
                    "road_resolved_by": res.get("road_resolved_by"),
                    "n_sections": res.get("n_sections"),
                    "sections": res.get("sections"),
                    "sources": res.get("sources"),
                    "not_included": res.get("not_included"),
                    "note": res.get("note"),
                    "error": res.get("error"),
                    "trace": res.get("_trace")}
        if tool == "compare_periods":
            # 保留已计算的完整周排名，支持后续按名次查阅。
            # 没有全局计数时 LLM 会把「前 6 条全为正」错误推广成「全部为正」。
            _pr = res.get("per_road", {})
            _vals = [v for v in _pr.values()
                     if v.get("passes_cov") and v.get("delta_c") is not None]
            _summary = {
                "n_ranked": len(_vals),
                "n_worse_w1": sum(1 for v in _vals if v["delta_c"] > 0),
                "n_better_w1": sum(1 for v in _vals if v["delta_c"] < 0),
                "mean_c_w1": round(sum(v["mean_c_w1"] for v in _vals) / len(_vals), 3)
                             if _vals else None,
                "mean_c_w0": round(sum(v["mean_c_w0"] for v in _vals) / len(_vals), 3)
                             if _vals else None,
            }
            return {
                "windows": res.get("windows"),
                "summary(_from_all_roads)": _summary,
                "ranking_top": res.get("ranking", []),
                "absolute_top": res.get("absolute_top"),
                "stability": res.get("stability"),
                "n_ranked": len(res.get("ranking", [])),
                "excluded": [{"road": v["road_name"], "coverage": v["coverage"]}
                             for v in _pr.values()
                             if not v.get("passes_cov")],
                "trace": res.get("_trace"),
                "hint": ("summary(_from_all_roads) 是全部参与排名道路的实算统计；"
                         "不要从前几行推断全体符号，"
                         "谈「整体/全部/所有路」必须引用 summary。"),
            }
        if tool == "analyze_time_slots":
            out = {}
            for rid, v in list(res.get("per_road", {}).items())[:8]:
                out[rid] = {"name": v.get("road_name"),
                            "overall_mean": v.get("overall_mean"),
                            "peak_hours": v.get("peak_hours"),
                            "sustained_block": v.get("sustained_block")}
            return {"granularity": res.get("granularity"), "per_road": out,
                    "trace": res.get("_trace")}
        if tool == "detect_anomalies":
            return {"road": res.get("road_id") or res.get("road_name"),
                    "n_w1": res.get("n_w1_records"),
                    "n_anom": res.get("n_anomalies"),
                    "rate": res.get("anomaly_rate"), "k": res.get("k"),
                    "examples": res.get("examples", [])[:5],
                    "note": res.get("note"), "trace": res.get("_trace")}
        if tool == "predict_traffic":
            return {"road": res.get("road_id"), "supported": res.get("supported"),
                    "horizon_min": res.get("horizon_min"),
                    "model_version": res.get("model_version"),
                    "test_error": res.get("test_error"),
                    "split": res.get("split"), "rejection": res.get("rejection"),
                    "trace": res.get("_trace")}
        if tool == "retrieve_measures":
            return {"matches": res.get("matches"), "note": res.get("note")}
        if tool == "query_traffic":
            # records 是 CongestionRecord dataclass；转成纯 dict 才能 JSON 序列化给前端表格
            pv = []
            for r in (res.get("records", []) or [])[:5]:
                if isinstance(r, dict):
                    pv.append({k: (v.isoformat() if hasattr(v, "isoformat") else v)
                               for k, v in r.items()})
                else:
                    pv.append({"timestamp": r.timestamp.isoformat(),
                               "congestion_index": r.congestion_index,
                               "speed": r.speed})
            return {"road": res.get("road_id"), "n": res.get("n_records"),
                    "preview": pv, "trace": res.get("_trace")}
        if tool == "visualize_heatmap":
            # 前端要画完整矩阵，这里不压缩（约 12×24 格，纯数值，量可控）
            return {"window": res.get("window"), "hours": res.get("hours"),
                    "matrix": res.get("matrix"),
                    "value_min": res.get("value_min"), "value_max": res.get("value_max"),
                    "top_cells": res.get("top_cells"),
                    "road_peak": res.get("road_peak"),
                    "hour_worst": res.get("hour_worst"),
                    "n_cells": res.get("n_cells"),
                    "n_missing_cells": res.get("n_missing_cells"),
                    "note": res.get("note"), "trace": res.get("_trace")}
        if tool == "daily_profile":
            return {"date": res.get("date"), "date_chosen_by": res.get("date_chosen_by"),
                    "available_range": res.get("available_range"),
                    "n_available_dates": res.get("n_available_dates"),
                    "hourly": res.get("hourly"), "series": res.get("series"),
                    "slot_minutes": res.get("slot_minutes"),
                    "peak": res.get("peak"), "trough": res.get("trough"),
                    "day_mean": res.get("day_mean"),
                    "n_records": res.get("n_records"),
                    "n_observed_hours": res.get("n_observed_hours"),
                    "note": res.get("note"), "error": res.get("error"),
                    "trace": res.get("_trace")}
        if tool == "visualize_map":
            if not res.get("supported", True):
                return {"supported": False, "rejection": res.get("rejection"),
                        "note": res.get("note"), "trace": res.get("_trace")}
            # 前端要画完整路网（207 点 / 496 边），这里不压缩；LLM 载荷由 _for_llm 收窄
            m = res.get("meta") or {}
            return {"hour": res.get("hour"), "window": res.get("window"),
                    "focus": res.get("focus") or [],
                    "bbox": res.get("bbox"), "nodes": res.get("nodes"),
                    "edges": res.get("edges"), "hour_stats": res.get("hour_stats"),
                    "hour_series": res.get("hour_series"),
                    "top_nodes": res.get("top_nodes"),
                    "n_analysis_roads": res.get("n_analysis_roads"),
                    "meta": {"title": m.get("title"), "caliber": m.get("caliber"),
                             "index_bands": m.get("index_bands"),
                             "edges_note": m.get("edges_note"),
                             "compliance": m.get("compliance"),
                             "timezone_note": m.get("timezone_note"),
                             "n_nodes": m.get("n_nodes"), "n_edges": m.get("n_edges"),
                             "n_sampled": m.get("n_sampled"),
                             "value_min": m.get("value_min"),
                             "value_max": m.get("value_max"),
                             "params": m.get("params")},
                    "note": res.get("note"), "trace": res.get("_trace")}
        if tool == "simulate_options":
            return res
        return res

    # ---------- 中文合成 ----------
    @staticmethod
    def _synth_numbers_ok(zh, translated, key_numbers=None):
        """生成正文里的关键数字不得改、不得漏。

        基准优先取显式传入的 key_numbers（从结构化结果抽出的核心数值），
        其次才退回确定性正文。元数据（MD5/版本/Top10 每行）不算核心，
        模型少写不算错；写错或漏写核心数字才拒绝。
        """
        def key(s):
            return [n for n in re.findall(r"\d[\d,]*\.?\d*", s or "")
                    if len(n.replace(",", "").replace(".", "")) >= 3 or "." in n]
        cov = []
        if isinstance(key_numbers, tuple):
            key_numbers, cov = key_numbers
        base = key_numbers if key_numbers is not None else key(zh)
        out = re.findall(r"\d[\d,]*\.?\d*", translated or "")
        # 日期归一化：2012-06-01 / 06-01 / 6月1日 视为同一个日期。
        def _hit(n, text):
            # 数字写法归一：去空格（含不换行/窄空格）与千分位逗号。
            def norm(s):
                return re.sub(r"[\s\u00a0\u202f]", "", s or "").replace(",", "")
            nt, no = norm(text), [norm(o) for o in out]
            nn = norm(n)
            if nn in nt or nn in no:
                return True
            m = re.match(r"(\d{4})-(\d{2})-(\d{2})$", n)
            if m:
                y, mo, d = m.groups()
                mi, di = int(mo), int(d)
                months = ("January", "February", "March", "April", "May", "June",
                          "July", "August", "September", "October", "November", "December")
                en_month = months[mi - 1] if 1 <= mi <= 12 else ""
                en_short = en_month[:3]
                candidates = (
                    "%s-%s-%s" % (y, mo, d), "%s-%d-%d" % (y, mi, di),
                    "%d月%d日" % (mi, di), "%s/%s/%s" % (y, mo, d),
                    "%s/%d/%d" % (y, mi, di), "%s.%s.%s" % (y, mo, d),
                    "%s.%d.%d" % (y, mi, di),
                    "%s %s %s" % (en_month, di, y),
                    "%s %d, %s" % (en_month, di, y),
                    "%s %d %s" % (en_short, di, y),
                    "%d %s %s" % (di, en_month, y),
                    "%d %s %s" % (di, en_short, y),
                )
                low = norm(text).lower()
                return any(norm(c).lower() in low for c in candidates if c)
            # 更精确表达：59.2 命中 59.22；反之不允许。
            try:
                return any(abs(float(o) - float(n)) < 0.05 and len(o) <= len(nn) + 1
                           for o in no if re.fullmatch(r"-?\d+\.?\d*", o))
            except ValueError:
                return False
        missing = [n for n in base if not _hit(n, translated or "")]
        # 覆盖率只是提示差：明显写错（56.6→76.6）才算；
        # 更精确表达（99.31% 对 99.3）与省略都不算错。
        wrong_cov = []
        for n in cov:
            try:
                wrong_cov.extend(o for o in out
                                 if o[:2] == n[:2] and
                                 abs(float(o) - float(n)) > 1.0)
            except ValueError:
                pass
        return not missing and not wrong_cov

    @staticmethod
    def _dashboard_key_numbers(res):
        """从 Dashboard 结构化结果抽核心数值：日期、均速、有效观测、覆盖率。"""
        vals = []
        # 排名日期是用户要的核心答案；全期边界不算核心，模型可省略。
        for x in (res.get("ranked_days") or []):
            # 只校验日期与均速：有效观测数/覆盖率允许模型省略（结果卡里有）。
            if x.get("date"):
                vals.append(str(x["date"]))
            if x.get("mean") is not None:
                vals.append(str(x["mean"]))
        _only_date = (res.get("metric") == "hourly" or
                      res.get("date_from") == res.get("date_to"))
        if _only_date and res.get("date_from"):
            vals.append(str(res["date_from"]))
        k = res.get("kpi") or {}
        for key_name in ("total_valid_observations", "average_observed_speed"):
            if k.get(key_name) is not None:
                vals.append(str(k[key_name]))
        wp = res.get("window_pick") or {}
        if wp.get("window_mean") is not None:
            vals.append(str(wp["window_mean"]))
        # 覆盖率单独返回（模型写 56.65% 也算命中 56.6 的更精确表达）
        cov = ["%.1f" % (round(float(x["coverage"]) * 100, 1))
               for x in (res.get("ranked_days") or [])
               if x.get("coverage") is not None]
        return list(dict.fromkeys(vals)), cov

    def _synth_prompt(self, question, tool, trimmed, lang="zh"):
        data_desc = self.describe_data()
        return [
            {"role": "system", "content":
             ("你是「交通拥堵研判智能体」的回答合成器。基于给定的工具结构化结果，"
              "用简洁、准确的 %s 回答用户问题。纪律：\n" %
              {"en": "English (no Chinese characters)",
               "vi": "Tiếng Việt (không dùng tiếng Trung)"}.get(lang, "中文")) +
             "① 所有数字必须来自下方结果，不得编造；\n"
             "② 异常阈值、拥堵分级须标注为「项目工作阈值，非官方等级」；\n"
             "③ 若数据口径有边界（如拥堵指数=速度代理、仅代表抽样传感器、"
             "时间戳为原始时区），必须主动点出；\n"
             "④ 不夸大结论、不给出未实现的预测；\n"
             "⑤ 超过 100 字时分段分点，关键数字加粗。\n"
             + ("⑥ 这是全量 207 路 Dashboard 统计：必须说清用户要求与实际计算范围；"
                "独立日期排名要说明「按每日有效观测均速升序、日期可不相邻」；"
                "**必须逐字列出结果里每个日期及其均速、有效观测数、覆盖率**，"
                "不得只讲口径而省略具体数值；低覆盖日期要主动提醒可能受缺测影响；"
                "若写统计区间与天数，必须原样取结果里的 date_from/date_to/n_days 三件套，"
                "**严禁用排名日期推算区间或自行计算天数**（曾出现'05-24至06-15共119天'的错误）；"
                "看板链接由程序另附，**你不要输出任何 URL**。\n"
                if tool == "dashboard_stats" else "") +
             "输出纯目标语言回答，不要 JSON，不要重复系统说明。"},
            {"role": "user", "content":
             f"【数据画像】\n{data_desc}\n\n"
             f"【用户问题】{question}\n\n"
             f"【工具 {tool} 的结构化结果（已压缩）】\n"
             f"{json.dumps(trimmed, ensure_ascii=False, default=str)}"},
        ]

    def _format_basic(self, question, tool, res):
        """无 LLM 时的规则化中文摘要（保证成品离线可用）。"""
        if tool == "dashboard_stats":
            # 与 synthesize 同一份确定性文本，fast 模式也不缩水。
            return self._dashboard_answer(question, res)
        if tool == "capability":
            dr = res.get("data_range") or {}
            return "\n".join([
                res.get("reason", ""),
                "本数据集可查范围：%s ~ %s（共 %s 天有观测，%s 年）。" %
                (dr.get("start"), dr.get("end"), dr.get("n_days"),
                 "/".join(dr.get("years") or [])),
                "当前真正能做的：" + "；".join(
                    "%d.%s" % (i + 1, x)
                    for i, x in enumerate(res.get("capabilities") or [])) + "。",
                "可以这样问：" + "；".join(
                    "「%s」" % x for x in (res.get("suggestions") or [])[:4]) + "。",
                res.get("note", ""),
            ])
        if tool == "road_dossier":
            if res.get("error"):
                return ("单路全景档案：%s。本数据集共 %s 个传感器，"
                        "前 20 个为 %s。" % (res["error"],
                                          res.get("n_available_roads"),
                                          "、".join(res.get("available_roads") or [])))
            by = {s["source_tool"]: s["data"] for s in (res.get("sections") or [])}
            q = by.get("query_traffic") or {}
            c = by.get("compare_periods") or {}
            t = by.get("analyze_time_slots") or {}
            a = by.get("detect_anomalies") or {}
            f = by.get("predict_traffic") or {}
            h = by.get("visualize_heatmap") or {}
            g = by.get("geo.load_network") or {}
            peaks = "、".join("%d:00 %s" % (x[0], x[1])
                             for x in (t.get("peak_hours") or [])[:3] if len(x) >= 2)
            err = f.get("test_error") or {}
            loc = g.get("location") or {}
            lines = [
                "%s（%s）单路全景档案：共 %s 个可查维度，道路由「%s」确定。" %
                (res.get("road_name"), res.get("road_id"),
                 res.get("n_sections"), res.get("road_resolved_by")),
                "观测概况：%s 条记录；W1 覆盖率 %s，%s 80%% 门槛。" %
                (q.get("n_records"), c.get("coverage"),
                 "通过" if c.get("passes_cov") else "未通过"),
                "周度变化：ΔC %+0.4f（恶化排名第 %s），W0 均值 %s → W1 均值 %s（%s）。" %
                (float(c.get("delta_c") or 0), c.get("rank_deterioration"),
                 c.get("mean_c_w0"), c.get("mean_c_w1"), c.get("band_w1")),
                "时段画像：全天均值 %s，峰值 %s；持续拥堵段 %s。" %
                (t.get("overall_mean"), peaks or "无", t.get("sustained_block")),
                "异常 / 突变：%s 个（异常率 %s），阈值 k=%s 为项目工作阈值。" %
                (a.get("n_anomalies"), a.get("anomaly_rate"),
                 next((s["params"].get("k") for s in (res.get("sections") or [])
                       if s["source_tool"] == "detect_anomalies"), None)),
                "短时预测基线（30 分钟）：MAE %s / RMSE %s（%s 条测试样本）；"
                "基线不能推断改变配时等干预效果。" %
                (err.get("MAE"), err.get("RMSE"), err.get("n")),
                "逐小时曲线：W1 窗口 %s 个小时均有聚合值（缺测留空、不插值）。" %
                h.get("n_hours"),
                "地理位置：%s。" % (("纬度 %s / 经度 %s（公开包真实经纬度）" %
                                  (loc.get("lat"), loc.get("lon")))
                                 if loc else "本数据集未提供真实经纬度，不借用其他城市的坐标"),
                res.get("note", ""),
            ]
            lines.append("不包含：" + "；".join(res.get("not_included") or []) + "。")
            return "\n".join(lines)
        if tool == "compare_periods":
            win = res.get("windows", {})
            w1 = win.get("W1"); w0 = win.get("W0")
            def _wd(t):
                if isinstance(t, (tuple, list)):
                    return " ~ ".join(str(x)[:10] for x in t)
                return (str(t)[:10] if t else t)
            rk = res.get("ranking", [])[:5]
            q0 = question or ""
            # 「W0 和 W1 哪个更堵」问的是两个窗口的整体水平对比：
            # 逐路均值聚合 + 逐路胜负计数，全部从 per_road 实算，不编结论。
            if "更堵" in q0 and "W0" in q0 and "W1" in q0:
                pr = res.get("per_road", {})
                vals = [v for v in pr.values()
                        if v.get("passes_cov") and
                        v.get("mean_c_w0") is not None and
                        v.get("mean_c_w1") is not None]
                if vals:
                    m0 = sum(v["mean_c_w0"] for v in vals) / len(vals)
                    m1 = sum(v["mean_c_w1"] for v in vals) / len(vals)
                    n_w1 = sum(1 for v in vals if v["mean_c_w1"] > v["mean_c_w0"])
                    if m1 > m0:
                        worse = "W1（近一周）"
                    elif m0 > m1:
                        worse = "W0（前一周）"
                    else:
                        worse = "两个窗口持平"
                    ls = [
                        "整体更堵的是 " + worse + "：",
                        "  · 窗口均值：W1 %.2f vs W0 %.2f"
                        "（%d 条路同口径聚合，指数越高越堵）" % (m1, m0, len(vals)),
                        "  · 逐路看：%d/%d 条路 W1 比 W0 更堵，%d 条持平或好转"
                        % (n_w1, len(vals), len(vals) - n_w1),
                        "注意：这是窗口整体对比；逐路恶化幅度排名见下方结果卡，"
                        "个别路可能逆势好转。",
                    ]
                    return "\n".join(ls)
            # 「哪条路绝对最堵」问的是绝对水平，不是相对变化；别拿 ΔC 排名糊弄
            if (("最堵" in q0 or "最严重" in q0 or
                 ("更堵" in q0 and "W0" not in q0)) and
                    "恶化" not in q0 and res.get("absolute_top")):
                ab = res["absolute_top"]
                ls = [f"绝对最堵 Top{len(ab)}（W1 {_wd(w1)}，按 W1 均值排序）："]
                for v in ab:
                    ls.append(f"  · {v['road_name']}：W1 均值 {v['mean_c_w1']}（{v['band']}）")
                ls.append("注意：这与「恶化幅度 ΔC 排名」是两回事——前者看绝对水平，"
                          "后者看 W1 相对 W0 的变化；下方结果卡两者都给了。")
                ls.append("分级为项目工作阈值，非官方等级。")
                return "\n".join(ls)
            lines = [f"周度恶化对比（W1 {_wd(w1)} vs W0 {_wd(w0)}）："]
            for v in rk:
                lines.append(f"  · {v['road_name']}：ΔC={v['delta_c']:+.3f}（W1均值"
                             f"{v['mean_c_w1']}，覆盖{v['coverage']:.0%}）")
            st = res.get("stability", {})
            s70 = (st.get("keep_70") or {}).get("spearman_vs_full")
            s90 = (st.get("keep_90") or {}).get("spearman_vs_full")
            lines.append(f"排名稳定性(70%/90%保留)：Spearman {s70}/{s90}"
                         f"（项目工作阈值，非官方等级）")
            ex = [v['road_name'] for v in res.get('per_road', {}).values()
                  if not v.get('passes_cov')]
            if ex:
                lines.append(f"注：{', '.join(ex)} 因覆盖率不足已被排除，不排名。")
            return "\n".join(lines)
        if tool == "detect_anomalies":
            rid = res.get('road_id') or res.get('road_name') or '该道路'
            return (f"{rid}：W1 记录 {res.get('n_w1_records')} 条，"
                    f"检出异常 {res.get('n_anomalies')} 条（异常率 {res.get('anomaly_rate')}，"
                    f"k={res.get('k')}）。阈值均为项目工作阈值，非官方等级。")
        if tool == "predict_traffic":
            if not res.get("supported"):
                return f"预测：{res.get('rejection')}"
            te = res.get("test_error", {})
            return (f"{res.get('road_id')} {res.get('horizon_min')}min 基线预测误差："
                    f"MAE={te.get('MAE')}，RMSE={te.get('RMSE')}（{res.get('split')}）。")
        if tool == "analyze_time_slots":
            lines = ["时段画像："]
            for rid, v in list(res.get("per_road", {}).items())[:5]:
                pk = ", ".join(f"{h}:00" for h, _ in (v.get("peak_hours") or []))
                sb = v.get("sustained_block")
                s = f"{sb[0]}:00–{sb[1]}:00 持续{sb[2]}h" if sb else "无显著持续段"
                lines.append(f"  · {v.get('road_name')}：峰值 {pk}；持续 {s}")
            return "\n".join(lines)
        if tool == "retrieve_measures":
            lines = ["条件化疏导建议："]
            for m in res.get("matches", []):
                lines.append(f"  · [{m['id']}] {m['suggestion']}"
                             f"{'' if m['actionable'] else '（缺数据: '+str(m.get('missing_data'))+'）'}")
            return "\n".join(lines)
        if tool == "query_traffic":
            recs = res.get("records", [])[:3]
            s = f"{res.get('road_id')} 共 {res.get('n_records')} 条观测，预览："
            s += "；".join(f"{r.timestamp.strftime('%m-%d %H:%M')} 指数{r.congestion_index}"
                          for r in recs)
            return s
        if tool == "visualize_heatmap":
            w = res.get("window") or {}
            lines = [f"道路 × 24 小时拥堵热力图（{w.get('label','W1')} "
                     f"{str(w.get('start',''))[:10]} ~ {str(w.get('end',''))[:10]}）：",
                     f"指数范围 {res.get('value_min')} ~ {res.get('value_max')}，"
                     f"{len(res.get('matrix') or [])} 条路 × 24 小时，"
                     f"缺测格子 {res.get('n_missing_cells')} 个（留空，不插值）。",
                     "最堵的时段—道路组合："]
            for c in (res.get("top_cells") or [])[:5]:
                lines.append(f"  · {c['road_name']} {c['hour']}:00，指数 "
                             f"{c['mean']}（{c['band']}）")
            lines.append("逐路峰值小时见下方热力图；颜色越红越堵。"
                         "分级为项目工作阈值，非官方等级。")
            return "\n".join(lines)
        if tool == "daily_profile":
            if res.get("error"):
                return (f"单日变化：{res['error']}。可查范围 "
                        f"{(res.get('available_range') or {}).get('start','')} ~ "
                        f"{(res.get('available_range') or {}).get('end','')}"
                        f"（共 {res.get('n_available_dates')} 天有观测）。")
            pk, tr = res.get("peak") or {}, res.get("trough") or {}
            return "\n".join([
                f"{res.get('date')} 一天内的拥堵变化（{res.get('date_chosen_by')}）："
                f"日均值 {res.get('day_mean')}，共 {res.get('n_records')} 条观测、"
                f"{res.get('n_observed_hours')}/24 小时有效。",
                f"峰值 {pk.get('hour')}:00 指数 {pk.get('mean')}（{pk.get('band')}）；"
                f"谷值 {tr.get('hour')}:00 指数 {tr.get('mean')}。",
                "下方曲线实线为当日逐小时均值，虚线为 W1 窗口同小时跨 7 天均值；缺测小时留空、不插值。",
                f"数据可查范围 {(res.get('available_range') or {}).get('start','')} ~ "
                f"{(res.get('available_range') or {}).get('end','')}。",
                res.get("note", ""),
            ])
        if tool == "visualize_map":
            if not res.get("supported", True):
                return f"路况地图：{res.get('rejection')}"
            st = res.get("hour_stats") or {}
            m = res.get("meta") or {}
            w = res.get("window") or {}
            if not st.get("n_valid"):
                return f"{res['hour']:02d}:00 没有有效观测。可拖动地图时间轴查看其他小时。"
            lines = [f"真实经纬度路况地图（{res.get('hour'):02d}:00，"
                     f"{str(w.get('start', ''))[:10]} ~ {str(w.get('end', ''))[:10]}）："
                     f"全量 {m.get('n_nodes')} 个传感器、{m.get('n_edges')} 条路网近邻连线，"
                     f"全网均值 {st.get('mean')}，严重拥堵 {st.get('n_severe')} 个。最堵 3 处："]
            for n in (res.get("top_nodes") or [])[:3]:
                lines.append(f"  · 传感器 {n['id']}：指数 {n['v']}（{n['band']}）")
            lines.extend([m.get("caliber", ""), m.get("edges_note", "")])
            focus = res.get("focus") or []
            if focus:
                lines.insert(1, "已在上图标注 " + str(len(focus)) + " 处研判结果：" +
                             "、".join("%s（%s）" % (x["id"], x["label"])
                                      for x in focus[:6]) + "。")
            return "\n".join(lines)
        if tool == "simulate_options":
            return f"方案仿真：{res.get('rejection')}"
        # GPT 第四轮实测：chicago_query 等工具没有专用摘要分支，旧实现把整个
        # 结果字典 json.dumps 后截前 500 字符当"回答"，用户/导出的顶层 answer
        # 因此停在半句话，且显示的是 JSON 而非中文。工具自己已算好的完整中文
        # 在 res["answer"]，优先直接使用，绝不截断。
        if isinstance(res.get("answer"), str) and res["answer"].strip():
            return res["answer"]
        # 确实没有中文回答的工具：保留结构预览，但显式标注这是预览而非完整回答。
        return ("[结构预览，非完整回答] " +
                json.dumps(res, ensure_ascii=False, default=str)[:480])

    def _for_llm(self, tool, trimmed):
        """喂给 LLM 的载荷：热力图只给摘要，完整矩阵留给前端画图。"""
        if tool == "road_dossier":
            return {"road_name": trimmed.get("road_name"),
                    "road_resolved_by": trimmed.get("road_resolved_by"),
                    "sections": trimmed.get("sections"),
                    "not_included": trimmed.get("not_included"),
                    "hint": "严格照 sections 里各节的真实数值回答，不得补写未观测路段、"
                            "范围外日期或干预效果；必须说明档案不包含什么。"}
        if tool == "capability":
            return {"reason": trimmed.get("reason"),
                    "kind": trimmed.get("kind"),
                    "asked_region": trimmed.get("asked_region"),
                    "realtime_asked": trimmed.get("realtime_asked"),
                    "data_range": trimmed.get("data_range"),
                    "capabilities": trimmed.get("capabilities"),
                    "suggestions": trimmed.get("suggestions"),
                    "hint": "严格照 reason 与 data_range 回答；不得编造范围外年份或日期的数据，"
                            "不得改用其他工具的结论来凑答案。若 reason 说明该地区未接入或"
                            "缺实时数据，必须照实说明，绝不能把历史分析结果说成当地/当前的路况。"}
        if tool == "visualize_map":
            m = trimmed.get("meta") or {}
            return {"hour": trimmed.get("hour"), "window": trimmed.get("window"),
                    "hour_stats": trimmed.get("hour_stats"),
                    "top_nodes": trimmed.get("top_nodes"),
                    "meta": {"n_nodes": m.get("n_nodes"), "n_edges": m.get("n_edges"),
                             "n_sampled": m.get("n_sampled"),
                             "edges_note": m.get("edges_note"),
                             "compliance": m.get("compliance")},
                    "n_analysis_roads": trimmed.get("n_analysis_roads"),
                    "note": trimmed.get("note"),
                    "hint": "完整路网地图已在前端渲染，正文只需点出该小时整体状况与最堵位置，并说明全量/抽样口径差异。"}
        if tool == "visualize_heatmap":
            return {"window": trimmed.get("window"),
                    "value_min": trimmed.get("value_min"),
                    "value_max": trimmed.get("value_max"),
                    "top_cells": trimmed.get("top_cells"),
                    "road_peak": trimmed.get("road_peak")[:6],
                    "hour_worst": [x for x in (trimmed.get("hour_worst") or [])
                                   if x.get("hour") in (7, 8, 9, 12, 17, 18, 19)],
                    "n_missing_cells": trimmed.get("n_missing_cells"),
                    "note": trimmed.get("note"),
                    "hint": "完整道路×时段矩阵已在前端渲染为热力图，正文只需点出最堵位置与时段规律。"}
        return trimmed

    def _dashboard_answer(self, question, res):
        """看板统计的确定性回答：数字只从 res 取，附版本/范围/口径。"""
        if res.get("error"):
            if res.get("kind") == "dashboard_date_out_of_range":
                # 按数据集提示：这是全量 207 路看板，不是问答页 12 路抽样的 28 天窗口。
                # 不拿主数据集范围顶包，不推荐 Chicago 问法。
                return ("这句问的是 **Analytics Dashboard（全量 207 路 METR-LA）**，"
                        "但你给的 %s 不在看板数据范围内。\n\n"
                        "**看板可查范围：%s ~ %s（共 %s 天）**；数据版本 %s（MD5 %s）。\n"
                        "口径提醒：%s，两者不能混用；问答页那 28 天窗口不适用于这里。\n\n"
                        "可以改问范围内的日期，例如：\n"
                        "· 「%s」\n· 「%s」\n· 「全量 METR-LA 有多少条有效观测」（全期，不需指定日期）") % (
                    res.get("asked_date") or "该日期",
                    res.get("available_from"), res.get("available_to"), res.get("n_days"),
                    "data/METR-LA.h5", str(res.get("source_md5") or "")[:12],
                    res.get("not_this") or "",
                    res.get("example") or "", res.get("example2") or "")
            extra = ""
            if res.get("available_from"):
                extra = "（可用范围 %s ~ %s）" % (res["available_from"], res["available_to"])
            return "看板统计无法完成：%s%s。当前支持全期指标、按日趋势、日内曲线、全期或指定日期的低速 Top10、单传感器全期统计。" % (res["error"], extra)
        p = res.get("provenance") or {}
        head = ("【统计范围】%s，%s ~ %s；%s；有效值规则：%s。速度%s。"
                "数据版本 %s（MD5 %s）。与问答周对比的 12 路抽样口径不同，不可混算。") % (
            res.get("scope_label") or "全期",
            res.get("date_from"), res.get("date_to"),
            p.get("sensor_scope") or "全量 207 路",
            p.get("valid_rule") or "finite 且 v>0",
            p.get("speed_unit") or "单位未核实",
            res.get("source_file") or "data/METR-LA.h5",
            p.get("md5_short") or "")
        m = res.get("metric")
        if m == "day_rank" and res.get("weekdays"):
            # n_days counts the calendar span, not the candidates after filtering.
            label = "、".join("周" + "一二三四五六日"[i] for i in res["weekdays"])
            direction = "从高到低" if res["order"] == "desc" else "从低到高"
            lines = [f"{res['date_from']} 至 {res['date_to']}，仅比较{label}，"
                     f"共 {res['ranking_days']} 天。按全网 207 个传感器的每日有效观测均速{direction}排名。"]
            for row in res["ranked_days"]:
                lines.append(f"{row['date']} · {row['mean']} mph · {row['n_valid']:,} 条有效观测")
            if res.get("links",{}).get("dashboard"):
                lines.append(f"[查看看板]({res['links']['dashboard']})")
            return "\n\n".join(lines)
        # 11-24 16:1x：答复固定分两栏，绝不拿执行参数拼「你问…」。
        from engine import day_constraints as _dcv
        _req = _dcv.describe_requirements(question)
        if m == "day_rank":
            _actual = "、".join(x["date"] for x in (res.get("ranked_days") or []))
        elif m == "top_lowest" and (res.get("date_from") == res.get("date_to")):
            _actual = "%s 当天" % res.get("date_from")
        else:
            _actual = "%s ~ %s（%s 天）" % (
                res.get("date_from"), res.get("date_to"), res.get("n_days"))
        _scope_block = ("\n\n**用户要求**：%s。\n**实际计算范围**：%s。\n"
                        "（两栏若不一致，说明参数没对齐，请勿直接采信本回答。）") % (
            _req, _actual)
        if m == "day_rank":
            rk = res.get("ranked_days") or []
            lines = ["%d. **%s** — 日均有观测均速 %s（单位未核实），"
                     "有效观测 %s 条，覆盖率 %s%%" % (
                i + 1, x["date"], x["mean"], f"{int(x['n_valid']):,}",
                round(float(x["coverage"]) * 100, 1) if x["coverage"] is not None else "未取得")
                for i, x in enumerate(rk)]
            db = (res.get("links") or {}).get("dashboard") or "/dashboard"
            return (head + _scope_block + "\n\n"
                    "%s：\n%s\n\n"
                    "**%s**。%s\n"
                    "**口径边界**：%s\n\n"
                    "图上会高亮这几个日期：[打开看板查看高亮](%s)。") % (
                res.get("ranked_by") or "按每日有效观测均速升序", "\n".join(lines),
                "覆盖率说明", res.get("coverage_note") or "",
                res.get("caliber_note") or "", db)
        if m == "window":
            # 「任选连续 N 天看情况」：按窗口实算，不用全期 KPI 顶包。
            # 不假装窗口是用户选的，明确说明系统取的是数据末尾一段。
            k = res.get("kpi") or {}
            t = res.get("top10") or []
            lines = ["%d. %s — 均速 %s，有效 %s 槽，覆盖率 %s%%" % (
                i + 1, x["sensor_id"], x["mean"], f"{int(x['n_valid']):,}",
                round(float(x["coverage"]) * 100, 1)) for i, x in enumerate(t)]
            db = (res.get("links") or {}).get("dashboard") or "/dashboard"
            _chosen = any(w in (question or "") for w in ("任选", "随便", "任意"))
            _wp = res.get("window_pick") or {}
            _lowest = _wp.get("mode") == "lowest"
            if _lowest:
                note = ("这里是在 119 天里滑窗，挑出**窗口内有效观测算术均值最低**"
                        "的一段（%s ~ %s，均值 %s）。\n"
                        "**口径边界**：%s") % (
                    res.get("date_from"), res.get("date_to"),
                    _wp.get("window_mean"), res.get("caliber_note") or "")
                lead = "下面是按上述口径挑出的窗口，不是全期数字。\n"
            elif _chosen:
                note = ("问句没有指定起止日期，这里取的是**数据末尾连续 %d 天**"
                        "（%s ~ %s），不是你指定的窗口；可在看板里改日期范围。") % (
                    res.get("n_days"), res.get("date_from"), res.get("date_to"))
                lead = "你没指定起止日期时，系统按上面这个窗口算，不拿全期数字顶包。\n"
            else:
                note = "这个窗口按你给的起止日期计算；要改范围可直接在看板页拖日期。"
                lead = "下面是这个窗口的统计，不是全期口径。\n"
            return (head + _scope_block + "\n\n" + lead + "\n"
                    "**窗口内有效观测 %s 条**，平均观测速度 %s，发布数据可用率 %s%%"
                    "（有效槽 / 预期槽 %s）。\n"
                    "按日趋势 %s 个日桶；窗口内低速 Top %d（入榜门槛覆盖率 ≥25%%）：\n%s\n\n"
                    "%s\n\n要自己选窗口：[打开 Analytics Dashboard 看板](%s)，"
                    "或直接说「查看板 2012-05-07 到 2012-05-21」。") % (
                f"{int(k.get('total_valid_observations') or 0):,}",
                k.get("average_observed_speed"),
                round(float(k.get("data_completeness") or 0) * 100, 2),
                f"{int(k.get('expected_slots') or 0):,}",
                res.get("n_buckets") or 0, len(t), "\n".join(lines),
                note, db)
        if m == "overview":
            k = res.get("kpi") or {}
            # 按用户实际问的指标突出对应数值，不把所有问法都答成「有效观测总数」。
            _q = re.sub(r"\s+", "", (question or "").lower())
            if any(x in _q for x in ("平均速度", "平均观测速度", "均速是多少", "平均车速")):
                return (head + "\n\n全量 METR-LA **平均观测速度 = %s**（有效观测算术均值；速度单位未核实）。"
                        "有效观测 %s 条；传感器登记数 %s；发布数据可用率 %s%%。") % (
                    k.get("average_observed_speed"),
                    f"{int(k.get('total_valid_observations') or 0):,}",
                    k.get("total_sensors"),
                    round(float(k.get("data_completeness") or 0) * 100, 2))
            if any(x in _q for x in ("可用率", "完整率", "覆盖率是多少")):
                return (head + "\n\n全量 METR-LA **发布数据可用率 = %s%%**（有效槽 %s / 预期槽 %s）。"
                        "这是发布数据可用率，不是现场设备原始采集完整率；原始文件无掩码列。") % (
                    round(float(k.get("data_completeness") or 0) * 100, 2),
                    f"{int(k.get('total_valid_observations') or 0):,}",
                    f"{int(k.get('expected_slots') or 0):,}")
            if any(x in _q for x in ("传感器总数", "多少个传感器", "传感器数量")):
                return (head + "\n\n全量 METR-LA **登记传感器 = %s 个**（固定登记数，不随日期窗口变化）。") % (
                    k.get("total_sensors"))
            return (head + "\n\n全量 METR-LA **有效观测总数 = %s 条**。"
                    "平均观测速度 %s；传感器登记数 %s（固定登记数，不随日期窗口变化）；"
                    "**发布数据可用率 %s%%**（有效槽/预期槽 %s，原始文件无掩码列，"
                    "不是现场设备原始采集完整率）。") % (
                f"{int(k.get('total_valid_observations') or 0):,}",
                k.get("average_observed_speed"), k.get("total_sensors"),
                round(float(k.get("data_completeness") or 0) * 100, 2),
                f"{int(k.get('expected_slots') or 0):,}")
        if m == "top_lowest":
            t = (res.get("top10") or [])
            lines = ["%d. %s — 均速 %s，有效 %s 槽，覆盖率 %s%%" % (
                i + 1, x["sensor_id"], x["mean"],
                f"{int(x['n_valid']):,}", round(float(x["coverage"]) * 100, 1))
                for i, x in enumerate(t)]
            note = ""
            if res.get("coverage_threshold") is not None:
                note = "（入榜门槛覆盖率 ≥%s%%；已排除 %s 个样本不足的传感器）" % (
                    round(float(res["coverage_threshold"]) * 100),
                    res.get("excluded_below_threshold"))
            top = t[0] if t else None
            return (head + _scope_block + "\n\n%s低速排名 Top %d%s：\n%s" % (
                res.get("scope_label") or "全期", len(t), note, "\n".join(lines))
                + ("\n\n第一名传感器 ID：**%s**。可在地图上按这个 ID 定位。" % top["sensor_id"]
                   if top else ""))
        if m == "sensor":
            s = res.get("sensor") or {}
            return (head + "\n\n传感器 %s 全期统计：均速 %s，有效观测 %s 条。"
                    "可在地图上按这个 ID 定位。") % (
                res.get("sensor_id"), s.get("mean"),
                f"{int(s.get('n_valid') or 0):,}")
        if m == "daily":
            return head + "\n\n按日趋势共 %s 个有效日桶；每桶为该日全部有效观测的算术均值，空桶留空不补数。" % (
                res.get("n_buckets"))
        if m == "hourly":
            return head + "\n\n日内曲线共 %s 个小时桶，按所选范围内各钟点的有效观测计算。" % (
                res.get("n_buckets"))
        return head + _scope_block + "\n\n已返回看板统计结果。"

    def synthesize(self, question, tool, res, lang="zh"):
        trimmed = self._trim(tool, res)
        # 2026-12-15 GPT 评审建议 2：工具输出契约校验（可选依赖，缺 pydantic 自动跳过）。
        # 只在"明细被裁掉"这类结构缺陷时留证到 trace，绝不改工具算出的数字。
        try:
            from engine.tool_contract import check as _contract_check
            _ok, _why = _contract_check(tool, res)
            if not _ok:
                if isinstance(trimmed, dict):
                    _tr = trimmed.get("trace") if isinstance(trimmed.get("trace"), dict) else {}
                    _tr["contract_violation"] = _why
                    trimmed["trace"] = _tr
                try:
                    self._contract_last_violation = (tool, _why)
                except Exception:
                    pass
        except Exception:
            pass
        # 2026-12-21 GPT 一节：统一结果定位模型。任何工具结果先归一化成
        # ResultLocation（selection.date 为唯一权威锚点），下游地图/曲线/导出
        # 只读 selection，不再各自解析散落字段。挂在 synthesize 入口，
        # 只附加字段、不重算不改数字；结构错误显式抛，不静默降级。
        try:
            from engine.result_model import attach as _attach_location
            res = _attach_location(tool, res)
        except Exception as _e:
            # 结构非法：留证到 trace，降级为诚实说明，不静默放行
            if isinstance(trimmed, dict):
                _tr = trimmed.get("trace") if isinstance(trimmed.get("trace"), dict) else {}
                _tr["result_location_error"] = str(_e)
                trimmed["trace"] = _tr
        if getattr(self._local, "fast_mode", False):
            # 结果先出：数字/图表/来源已由工具算好，用确定性摘要立即返回，
            # 不调 LLM（实测合成中位 21s，工具仅 45ms）。标记 synth_via
            # 供前端区分"先出的结果"与"后补的解释"。
            return self._format_basic(question, tool, res), trimmed, "deterministic-fast"
        if tool == "dashboard_stats":
            # 2026-11-24 22:1x：正文也由模型基于同一份结构化结果生成，
            # 数字/日期/链接仍由程序提供。模型只组织语言，不改数。
            # 关键数字逐项校验；失败回退确定性正文并如实标注未生成。
            _zh = self._dashboard_answer(question, res)
            if self.llm is None or res.get("error") or (res.get("weekdays") and lang == "zh"):
                return _zh, trimmed, "deterministic"
        elif tool == "chicago_query":
            # 芝加哥旁路：答案由 map_query 从真实 CSV 当场算出，一字不改直接用，
            # 绝不交给 LLM 改写（避免数字被润色错）。
            _zh = str(res.get("answer") or "未能从芝加哥数据得到答案。")
            if lang == "zh" or self.llm is None:
                return _zh, trimmed, "deterministic"
        else:
            _zh = None
        if self.llm is not None:
            try:
                # 非中文界面：基于同一份结构化结果生成对应语言正文；
                # 关键数字由代码校验，不一致则回退中文并如实标注。
                _synth_msgs = self._synth_prompt(
                    question, tool, self._for_llm(tool, trimmed), lang)
                _kn = self._dashboard_key_numbers(res) if tool == "dashboard_stats" else None
                ans = ""
                for _synth_try in range(2):
                    ans = (self.llm.chat(_synth_msgs, temperature=0.3,
                                         max_tokens=900, timeout=45) or "").strip()
                    if ans and self._synth_numbers_ok(_zh, ans, _kn):
                        break
                    if _synth_try == 0 and tool == "dashboard_stats":
                        # 首轮空返回或漏数字：追加一次明确指令重试，不换数据。
                        _synth_msgs = list(_synth_msgs) + [
                            {"role": "user", "content":
                             "请重答：必须逐字列出结果里的每个日期、均速、"
                             "有效观测数和覆盖率，数字不得改动或省略。"}]
                if ans and self._synth_numbers_ok(_zh, ans, _kn):
                    # 约束披露与看板链接由程序附，不让模型改写或漏写。
                    if tool == "dashboard_stats" and not res.get("error"):
                        from engine import day_constraints as _dcs
                        rkd = res.get("ranked_days") or []
                        _actual = ("、".join(x["date"] for x in rkd) if rkd else
                                   "%s ~ %s" % (res.get("date_from"), res.get("date_to")))
                        if lang == "zh":
                            ans += ("\n\n**用户要求**：%s。\n**实际计算范围**：%s。\n"
                                    "（两栏由程序按原句与实际结果生成，未交由模型改写。）") % (
                                _dcs.describe_requirements(question), _actual)
                        elif rkd or (res.get("date_from") and res.get("date_to")):
                            label = "Phạm vi tính" if lang == "vi" else "Calculated scope"
                            ans += f"\n\n**{label}**: " + _actual.replace("、", ", ")
                        db = (res.get("links") or {}).get("dashboard")
                        if db:
                            label = {"vi": "Mở bảng điều khiển", "en": "Open dashboard"}.get(lang, "打开看板查看")
                            ans += f"\n\n[{label}]({db})"
                    return ans, trimmed, "llm"
                return (_zh or self._format_basic(question, tool, res)), trimmed, "fallback(number-check)"
            except Exception as e:
                return self._format_basic(question, tool, res), trimmed, f"fallback({type(e).__name__})"
        return self._format_basic(question, tool, res), trimmed, "fallback(no-llm)"

    # ---------- 复合问句：一次规划多件工具 ----------
    def _answer_composite(self, question, parts):
        steps, evidence = [], []
        # 2026-11-22 修复：拆解判据用 _route_fallback（对「它们的峰值时段是什么」
        # 判 analyze_time_slots），但递归执行用 _signals，该句因含代词且
        # data_ask=False 落进 llm-chat/general 被跳过 → 只剩 1 步就回退成单工具。
        # 确定性兜底：若递归落 general/capability 而拆解阶段给它分配了真实
        # 分析工具，按同一工具重跑一次（默认参数，不编数字、不改问句语义），
        # 保证「判定两件工具、执行也是两件」。不改用户看到的子句文本。
        # 2026-12-13 R4/4.5 分组并行：独立子任务（排名/时段/单路等）并行执行，
        # 依赖型子任务（措施/疏导/建议，需拼前序 evidence）等独立的跑完再串行执行。
        # 避免「措施」子任务全并行时退化成空泛模板（它依赖前序诊断结论）。
        _DEP_WORDS = ("措施", "疏导", "建议", "治理", "对策")
        dep = [(i, p) for i, p in enumerate(parts) if any(k in p for k in _DEP_WORDS)]
        indep = [(i, p) for i, p in enumerate(parts) if not any(k in p for k in _DEP_WORDS)]
        results = [None] * len(parts)

        def _run(sub_q):
            # 判定与执行统一：拆解阶段分配了真实工具但递归落 general 时重跑一次。
            s = self.answer(sub_q, _composite=False)
            if s.get("tool") in ("general", "capability"):
                expected = self._route_fallback(sub_q)["tool"]
                if expected not in ("general", "capability"):
                    s = self.answer(sub_q + "（按前序同一数据集工具：" + expected + "）",
                                    _composite=False)
            return s

        # 独立子任务并行（最多 3 个，单步 8s 软超时由外层 60s 硬超时兜底）。
        if indep:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(3, len(indep))) as pool:
                futs = {pool.submit(_run, p): i for i, p in indep}
                for fut, i in futs.items():
                    try:
                        results[i] = fut.result(timeout=25)
                    except Exception:
                        results[i] = None
        # 先收集独立子任务的 evidence，再串行执行依赖型子任务。
        def _collect(s, p):
            if not s or s.get("tool") in ("capability", "general", None):
                return
            t, res = s["tool"], s.get("result") or {}
            if t == "analyze_time_slots" and (res.get("per_road") or {}):
                evidence.append("高峰低速反复出现")
            if t == "compare_periods" and (res.get("ranking_top") or []):
                evidence.append("绕行需求")
            if t == "detect_anomalies" and res.get("n_anom"):
                evidence.append("事故处置")
        for i, p in indep:
            _collect(results[i], p)
        for i, p in dep:
            aq = p + ("（前序诊断结论：" + "；".join(evidence) + "）" if evidence else "")
            s = _run(aq)
            results[i] = s
            _collect(s, p)
        # 按原顺序组装 steps（不并行乱序）
        for i, p in enumerate(parts):
            sub = results[i]
            if not sub or sub.get("tool") in ("capability", "general"):
                continue
            steps.append({
                "q": p, "tool": sub["tool"], "params": sub.get("params") or {},
                "answer": sub["answer"], "result": sub.get("result"),
                "trace": sub.get("trace"), "via": sub.get("via"),
                "synth_via": sub.get("synth_via"),
            })
        if len(steps) < 2:
            return self.answer(question, _composite=False)

        lines = ["这句包含 %d 个独立子问题，我按顺序调用了 %d 件工具，"
                 "每个数字都来自对应的确定性分析：" % (len(parts), len(steps)), ""]
        for i, s in enumerate(steps, 1):
            lines.append("【第 %d 步 · %s】%s" % (i, s["tool"], s["q"]))
            lines.append(s["answer"])
            lines.append("")
        lines.append("以上 %d 步共用同一份数据集（%s，版本 %s），每步的工具参数、"
                     "样本量与计算时间见下方「工具调用过程」面板，可逐条回指。"
                     % (len(steps), self.ds.source, self.ds.version))
        return {
            "tool": "composite", "params": {"sub_questions": parts},
            "answer": "\n".join(lines),
            "result": {"question": question, "n_tools": len(steps), "steps": steps},
            "trace": {"tool": "composite", "n_steps": len(steps),
                      "sub_tools": [s["tool"] for s in steps],
                      "data_version": self.ds.version,
                      "computed_at": datetime.now(timezone.utc).isoformat()},
            "via": "composite-plan", "synth_via": "deterministic",
        }

    def _status_answer(self):
        """实算运行状态：分清「页面 / 大模型 / 数据」三种「在线」，不让 LLM 编。

        离线静态样张与交互版共用这套逻辑，只是外壳注入的 runtime 不同，
        所以两边说的是各自真实的状态，不会互相冒充。
        """
        rt = self.runtime or {}
        mode = rt.get("mode") or "interactive"
        offline = mode == "offline-demo"
        # 是否公网可达由外壳注入 / WSGI 请求动态判定，不能在引擎里写死「只监听本机」。
        # 本地 http.server 与离线样张仍是 False；部署到 PythonAnywhere 等公网环境为 True。
        public = bool(rt.get("public"))
        llm_on = bool(rt.get("llm"))
        model = rt.get("model") or ("确定性兜底（未调用大模型）" if not llm_on else "—")
        endpoint = rt.get("endpoint")
        start, end, n_days = self._date_range
        meta = self.ds.meta or {}
        if offline:
            page_mode = {
                "zh": "离线静态样张（只回放预录问答，不连后端）",
                "en": "Offline static demo (replays recorded Q&A only, no backend)",
                "vi": "Bản demo tĩnh ngoại tuyến (chỉ phát lại câu hỏi đã ghi, không có backend)",
            }
        elif public:
            page_mode = {
                "zh": "公网交互版（HTTP 服务已发布，可问任意范围内问题）",
                "en": "Public interactive deployment (web service published; ask any in-scope question)",
                "vi": "Phiên bản tương tác công khai (dịch vụ web đã xuất bản; hỏi mọi câu trong phạm vi)",
            }
        else:
            page_mode = {
                "zh": "本机交互版（HTTP 服务在线，可问任意范围内问题）",
                "en": "Local interactive service (HTTP server online; ask any in-scope question)",
                "vi": "Dịch vụ tương tác cục bộ (máy chủ HTTP trực tuyến; hỏi mọi câu trong phạm vi)",
            }
        # 公网版已经是可访问链接，此时「不包含」应改成「不联网取实时数据」；
        # 本机版才写「没有公网链接」。两种口径都由实算的 public 决定，不能写死。
        no_public_feed = (
            {"zh": "公网实时数据接入（本服务只读随源码部署的 HDF5，不联网取数）",
             "en": "Live traffic feeds from the internet (the service only reads the bundled HDF5 file)",
             "vi": "Dữ liệu giao thông trực tuyến (dịch vụ chỉ đọc tệp HDF5 đi kèm)"}
            if public else
            {"zh": "公网可访问链接（本服务只监听本机 / 局域网）",
             "en": "A public URL (this instance listens on localhost / LAN only)",
             "vi": "Đường dẫn công khai (phiên bản này chỉ nghe trên máy cục bộ / mạng LAN)"}
        )
        not_included_i18n = {
            "zh": [no_public_feed["zh"], "实时路况（数据是静态历史观测）",
                   "老师给的温州 / 杭州数据（未接入）"],
            "en": [no_public_feed["en"],
                   "Real-time traffic conditions (data are static historical observations)",
                   "The Wenzhou / Hangzhou datasets supplied by the instructor (not connected)"],
            "vi": [no_public_feed["vi"],
                   "Tình trạng giao thông thời gian thực (dữ liệu là quan sát lịch sử tĩnh)",
                   "Bộ dữ liệu Ôn Châu / Hàng Châu do giảng viên cung cấp (chưa kết nối)"],
        }
        how_to_chat_i18n = (
            {"zh": "双击 start.bat（或运行 python agent_web.py）启动交互版，"
                   "再用浏览器打开它给出的地址，就能输入任意问题。",
             "en": "Double-click start.bat (or run python agent_web.py) to launch the "
                   "interactive service, then open the address it prints.",
             "vi": "Nhấp đúp start.bat (hoặc chạy python agent_web.py) để khởi động "
                   "dịch vụ tương tác, rồi mở địa chỉ được in ra."}
            if offline else
            {"zh": "当前页面直接输入即可。",
             "en": "Just type in the current page.",
             "vi": "Chỉ cần nhập ngay trên trang hiện tại."}
        )
        res = {
            "kind": "runtime_status",
            "page_mode": mode,
            "page_mode_zh": page_mode["zh"],
            "page_mode_i18n": page_mode,
            "public": public,
            "llm": llm_on,
            "model": model,
            "endpoint": endpoint,
            "dataset": {
                "source": self.ds.source, "version": self.ds.version,
                "records": len(self.ds.records), "roads": len(self._roads),
                "start": start, "end": end, "n_days": n_days,
                "years": self._years, "slot_minutes": self.ds.slot_minutes,
                "region": meta.get("region") or self.ds.city,
            },
            "realtime_available": False,
            "how_to_chat": how_to_chat_i18n["zh"],
            "how_to_chat_i18n": how_to_chat_i18n,
            "not_included": not_included_i18n["zh"],
            "not_included_i18n": not_included_i18n,
            "_trace": {
                "tool": "general", "kind": "runtime_status",
                "data_version": self.ds.version,
                "computed_at": datetime.now(timezone.utc).isoformat(),
            },
        }
        lines = [
            "先分清三件事，别被「在线」这个词绕进去：",
            "1) 页面：%s。%s" % (res["page_mode_zh"], endpoint or ""),
            ("2) 大模型：%s（模型 %s）；%s" %
             ("已启用" if llm_on else "未启用，走确定性规则调度", model,
              "数字仍全部来自确定性引擎，大模型负责路由、中文合成与开放式对话的逐句生成。" if llm_on else
              "路由与回答均由规则生成，不调用任何外部接口，数字全部来自确定性引擎。")),
            ("3) 数据：%s 静态历史观测，%s ~ %s，共 %d 天 / %d 条记录 / %d 条路；"
             "没有实时路况，也不连公网实时数据。" %
             (self.ds.source, start, end, n_days, len(self.ds.records), len(self._roads))),
            "",
            "所以：%s" % (
                "你现在看到的这一页只是离线回放样张，输入任意新句子只会得到能力边界卡，"
                "它本身不是对话服务。" if offline else
                "你现在用的就是可对话的交互版：任何问题都会走「路由 → 工具 → 带证据的回答」，"
                "超出数据范围的问题会明确拒绝，不会拿不相关结果凑答案。"),
            "要真对话：%s" % res["how_to_chat"],
        ]
        return "\n".join(lines), res

    def _chicago_scope_facts(self):
        """读取当前 Chicago 数据目录，只用于能力说明，不触发事故/许可统计。

        2026-12-15 用户拍板：演示只用 LA，Chicago 数据留在本机但不再上线。
        线上包默认 LA-only —— PROD_LA_ONLY 缺省为 1，直接屏蔽 Chicago；
        本机要保留 Chicago 能力时，须同时显式设 PROD_LA_ONLY=0 与
        ENABLE_CHICAGO_QUERY=1。这样即便服务器误留 ENABLE_CHICAGO_QUERY=1，
        线上包也不会暴露 Chicago 的数据、工具与说法。
        这是产品口径开关，不涉及任何密钥/脱敏逻辑（那些注释原样保留）。
        """
        if self.ds.source == "uploaded_csv":
            return {"available": False}
        if os.environ.get("PROD_LA_ONLY", "1").strip().lower() not in ("0", "false", "no", "off"):
            return {"available": False}
        if _map_query is None or os.environ.get("ENABLE_CHICAGO_QUERY") != "1":
            return {"available": False}
        try:
            datasets = _map_query._catalog().get("datasets") or {}
            crashes = datasets.get("chicago_crashes") or {}
            permits = datasets.get("chicago_permits") or {}
            speed = datasets.get("chicago_speed") or {}
            return {
                "available": bool(crashes),
                "crashes_rows": crashes.get("raw_rows"),
                "crashes_range": ((crashes.get("trusted_date_range") or
                                   crashes.get("date_range") or {})),
                "permits_rows": permits.get("raw_rows"),
                "speed_date": ((speed.get("trusted_date_range") or
                                speed.get("date_range") or {}).get("from")),
                "speed_rows": speed.get("raw_rows"),
                "static_historical": True,
                "realtime_available": False,
            }
        except Exception:
            return {"available": False}

    def _capability_overview_answer(self, question, scope_followup=False):
        """双数据集能力/范围说明；这类元问题绝不调用 Chicago 统计工具。"""
        start, end, n_days = self._date_range
        chi = self._chicago_scope_facts()
        if not chi.get("available"):
            kind = "dataset_scope" if scope_followup else "capability_overview"
            facts = {"id": self.ds.source, "city": self.ds.city, "records": len(self.ds.records),
                     "start": start, "end": end, "roads": len(self._roads)}
            return (f"当前使用 {self.ds.city} 的 {self.ds.source} 数据，覆盖 {start} 至 {end}，"
                    f"共 {facts['roads']} 条道路、{facts['records']} 条记录。可比较道路变化、"
                    "查看时段曲线和预测基线。"), {
                        "kind": kind, "datasets": [facts], "query_executed": False,
                        "_trace": {"tool": "general", "kind": kind, "query_executed": False}}
        q = re.sub(r"\s+", "", question or "")
        corrective = scope_followup and any(
            k in q for k in ("刚才", "不是还有", "也能查", "也能看", "也可以查"))
        if "除了" in q:
            lead = "除了洛杉矶，还可以查芝加哥。"
        elif corrective:
            lead = "对，芝加哥数据也能查，刚才的能力说明应当把它一起列出来。"
        else:
            lead = "我可以查洛杉矶和芝加哥两类数据，都是静态历史数据："
        # 两个口径必须分开讲清楚，否则用户会觉得「能力介绍 28 天、数据出处 119 天」矛盾。
        # 主分析用 12 路切片（本 ds 的记录），跨日重复分析另有 119 天完整台账。
        _ledger_days = ""
        try:
            import json as _json
            import os as _os
            _lp = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)),
                                "recurrence_ledger.json")
            with open(_lp, encoding="utf-8") as _f:
                _lt = (_json.load(_f).get("time") or {})
            if _lt.get("n_days"):
                _ledger_days = ("跨日重复低速分析另用完整台账 %s ~ %s（%d 天，原始 5min 粒度），"
                                "与上面的 12 路切片不是同一范围。" %
                                (_lt.get("first_day"), _lt.get("last_day"),
                                 _lt["n_days"]))
        except Exception:
            _ledger_days = ""
        la = ("洛杉矶 METR-LA：%s ~ %s 的传感器观测（%d 条记录 / %d 条抽样道路），"
              "可做周度对比、时段画像、异常识别、短时预测基线、单日曲线，"
              "并在地图上查看。%s" %
              (start, end, len(self.ds.records), len(self._roads), _ledger_days))
        chicago = ("芝加哥：事故与施工许可记录可按年份、时段、街道、天气、"
                   "事故填报成因或碰撞类型筛选、统计并在地图标注；"
                   "另有 %s 单日速度切片，可查看低速排名。" %
                   (chi.get("speed_date") or "2023-06-13"))
        bounds = ("边界：都不是实时路况。洛杉矶结论仅代表固定抽样；"
                  "芝加哥事故为本地 %s 条导出切片，非全量、非随机样本，"
                  "事故填报成因不等于拥堵成因；施工许可没有可靠日内小时，"
                  "也不等于实际正在施工。" % (chi.get("crashes_rows") or "—"))
        datasets = [
            {"id": "metr_la", "city": "洛杉矶", "source": self.ds.source,
             "start": start, "end": end, "n_days": n_days,
             "records": len(self.ds.records), "roads": len(self._roads)},
            {"id": "chicago", "city": "芝加哥",
             "crashes_rows": chi.get("crashes_rows"),
             "permits_rows": chi.get("permits_rows"),
             "speed_date": chi.get("speed_date")},
        ]
        lines = [lead]
        lines.extend([chicago, la] if scope_followup else [la, chicago])
        lines.append(bounds)
        kind = "dataset_scope" if scope_followup else "capability_overview"
        res = {
            "kind": kind,
            "datasets": datasets,
            "static_historical": True,
            "realtime_available": False,
            "query_executed": False,
            "_trace": {"tool": "general", "kind": kind,
                       "query_executed": False,
                       "data_version": self.ds.version,
                       "computed_at": datetime.now(timezone.utc).isoformat()},
        }
        return "\n".join(lines), res

    # 数据边界拒绝时给出的「相近可查选项」。每条都实测能跑出真实数据
    # （2026-11-22 逐条用 chicago_query / compare_periods 验证），不写死
    # 「能查什么」的抽象能力名，让用户可以直接复制或点选继续。
    _NEARBY_OPTIONS = (
        {"q": "芝加哥2025年填报成因为天气因素的事故有多少",
         "why": "事故记录中填报了天气因素的记录数（非拥堵结论）"},
        {"q": "芝加哥2025年天气因素的事故在哪些街道最多",
         "why": "同上条件按街道分布，可看高亮坐标"},
        {"q": "芝加哥2025年施工许可按类型统计",
         "why": "许可记录按类型/状态统计（许可≠实际施工）"},
        {"q": "芝加哥2023-06-13各路段低速排名",
         "why": "单日速度切片的低速排名，不是拥堵排名"},
        {"q": "芝加哥2021年追尾事故有多少",
         "why": "碰撞类型维度统计（与事故成因分开）"},
        {"q": "W1 比 W0 哪条路恶化最严重？",
         "why": "当前道路观测的跨周恶化对比"},
    )

    def _nearby_options(self, question, limit=4):
        """按问句内容挑最贴近的可查选项，返回 (文案行, 结构化列表)。

        只做词面贴近度排序，不改工具、不执行查询、不编数字。
        """
        q = (question or "").lower()
        key_words = ("天气", "事故", "成因", "许可", "施工", "低速", "速度",
                     "街道", "拥堵", "最堵", "2025", "2023", "2021", "标出")
        scored = []
        for i, o in enumerate(self._NEARBY_OPTIONS):
            if "芝加哥" in o["q"] and "chicago_query" not in self.tool_catalog:
                continue
            score = sum(1 for w in key_words if w in q and w in o["q"])
            scored.append((score, -i, o))
        scored.sort(reverse=True)
        picked = [x[2] for x in scored[:limit]]
        lines = ["", "相近且当前数据能查的问法（可直接复制）："]
        for i, o in enumerate(picked, 1):
            lines.append("  %d. %s —— %s" % (i, o["q"], o["why"]))
        return "\n".join(lines), picked

    def _causal_claim_answer(self, question):
        """因果判断没有对应数据字段：确定性说明数据范围，先于模型调用。

        不删 Chicago，也不否认天气字段存在；只说清「填报成因 ≠ 拥堵成因」
        以及「没有天气→拥堵的因果/时间序列证据」，并给出可查的替代问法。
        """
        opts_text, opts = self._nearby_options(question)
        ans = (
            "这个问的是**因果**，当前数据回答不了，我不会拿相近字段凑一个结论。\n"
            "数据范围：洛杉矶是 2012 年 METR-LA 传感器速度代理的拥堵指数"
            "（静态历史，无天气字段）；芝加哥是事故记录、施工许可，以及"
            " 2023-06-13 单日速度切片——事故里有「天气因素」等**填报成因**，"
            "但那是事故记录的填报字段，**不等于拥堵成因**，也没有"
            "「天气→拥堵」的连续观测或对照证据。\n"
            "所以「某年因为天气造成拥堵的情况」既没有 2025 年芝加哥的"
            "拥堵时间序列，也没有可归因的因果数据，我不能给出判断或数字。" +
            opts_text
        )
        res = {
            "kind": "out_of_range", "causal_claim": True,
            "available": False, "needs_user": False, "query_executed": False,
            "question": question,
            "reason": "没有天气造成拥堵的因果数据；事故填报成因不等于拥堵成因",
            "supported_instead": [
                "芝加哥按年份/时段/街道/填报成因（含天气因素）统计事故记录数",
                "芝加哥 2023-06-13 单日速度切片的低速排名",
                "洛杉矶拥堵指数曲线与跨日重复低速",
            ],
            "nearby_options": opts,
            "_trace": {"tool": "capability", "kind": "causal_claim",
                       "generated_by": "deterministic",
                       "query_executed": False,
                       "model_called": False,
                       "data_version": self.ds.version,
                       "computed_at": datetime.now(timezone.utc).isoformat()},
        }
        if "chicago_query" not in self.tool_catalog:
            ans = "洛杉矶 METR-LA 只提供历史速度观测，缺少天气和因果对照数据，无法判断拥堵成因。" + opts_text
            res["supported_instead"] = ["洛杉矶拥堵指数曲线与跨日重复低速"]
        return ans, res

    def _chicago_scope_answer(self, question):
        """Chicago 问句落到能力边界时：如实说清可查范围 + 相近可点问法。

        不把「事故填报成因」说成拥堵成因，不给出「最堵」排名（速度切片只有
        2023-06-13 单日，单位/时区未核实，均速低 ≠ 最堵）。
        """
        opts_text, opts = self._nearby_options(question)
        ans = (
            "这句我没法按你说的口径直接给结论，先把 Chicago 数据的边界说清楚：\n"
            "· 事故记录：2015–2026 年的本地 50000 条导出切片（非全量、年份分布不均），"
            "可按年份/时段/街道/填报成因/碰撞类型统计并在地图上标出坐标；"
            "其中「天气因素」是**事故填报成因**，不等于拥堵成因。\n"
            "· 施工许可：2015 年至今的 50000 条切片，含脏日期，且许可 ≠ 实际施工。\n"
            "· 速度：只有 2023-06-13 单日切片（42.2% 缺测，单位/时区未核实），"
            "只能做低速排名，不能回答「哪年最堵」或别的日期。\n"
            "所以没有「某年因天气最堵」这类结论；下面这些是当前数据真能查的：" +
            opts_text)
        res = {"kind": "out_of_range", "chicago_scope": True,
               "available": False, "needs_user": False, "query_executed": False,
               "question": question,
               "reason": "Chicago 无拥堵成因/跨年最堵数据；只有事故、许可与单日速度切片",
               "nearby_options": opts,
               "_trace": {"tool": "capability", "kind": "chicago_scope",
                          "generated_by": "deterministic",
                          "query_executed": False, "model_called": False,
                          "data_version": self.ds.version,
                          "computed_at": datetime.now(timezone.utc).isoformat()}}
        return ans, res

    def _chat_download(self, question, lang):
        _, res = self._meta_export_answer(question)
        labels = {
            "zh": "浏览器将下载当前对话的诊断 JSON，包含此前各轮问答、工具记录和附件预览。分享前请检查隐私信息。若未开始下载，请点结果卡的「证据溯源 → 导出诊断」。",
            "en": "Your browser will download this chat’s diagnostic JSON with prior turns, tool records and attachment previews. Review it before sharing. If needed, select Export diagnostics on a result card.",
            "vi": "Trình duyệt sẽ tải JSON chẩn đoán gồm các lượt trước, công cụ và bản xem trước tệp. Hãy kiểm tra trước khi chia sẻ. Nếu cần, chọn Xuất chẩn đoán trên thẻ kết quả.",
        }
        return {"tool": "general", "params": {}, "answer": labels.get(lang, labels["zh"]),
                "result": res, "trace": res["_trace"], "via": "meta-export",
                "route": {"tool": "general", "params": {}, "via": "meta-export"},
                "synth_via": "deterministic"}

    def _meta_export_answer(self, question):
        """2026-12-13：导出「对话历史/本次会话」是前端能力，不是数据查询。

        用户反复问「导出本次历史对话的 json」，此前被 refuse 兜底答成
        「做不了动态交通量」，属答非所问。这里如实说明：导出是按需的，
        点结果卡「导出诊断」或本句触发时才下载。 """
        ans = (
            "你要导出的是**本次对话历史**，这不是数据查询，而是界面功能：\n"
            "现在导出是按需的——点任意结果卡的「导出诊断」按钮，或直接说这句，"
            "此刻才会下载一份 `diagnose-N轮次-时间戳.json`，"
            "里面含整段对话、每轮的意图/工具/结果/溯源、附件与页面错误。"
            "把这份发给我即可让我分析。\n"
            "若只要某一张结果卡的数据，可点该卡片的「导出 JSON / 下载研判报告」。"
        )
        res = {
            "kind": "meta_export", "available": True, "needs_user": False,
            "query_executed": False, "question": question,
            "reason": "对话历史导出由前端自动完成，无需服务端查询",
            "supported_instead": ["按需导出当前对话诊断 JSON", "单张结果卡导出 JSON/CSV/报告"],
            "_trace": {"tool": "meta-export", "query_executed": False,
                       "data_version": self.ds.version,
                       "computed_at": datetime.now(timezone.utc).isoformat()},
        }
        return ans, res

    def _unsupported_metric_answer(self, question):
        """明确做不了：没有动态交通量时间序列，不用事故记录顶包。"""
        opts_text, opts = self._nearby_options(question)
        ans = (
            "做不了。你要的是指定日期的**动态交通量/车流量随时间变化**，"
            "当前系统没有这类连续时间序列，我不会拿事故条数或别的日期的数据代替。\n"
            "芝加哥现在只有事故与施工许可记录，以及 2023-06-13 单日速度切片；"
            "这个切片能看低速排名，不能回答其他日期的交通量变化。"
            "洛杉矶是 2012 年传感器速度代理的拥堵指数，也不是原始交通量。" +
            opts_text
        )
        res = {
            "kind": "out_of_range", "unsupported_metric": True,
            "available": False, "needs_user": False, "query_executed": False,
            "question": question,
            "reason": "没有动态交通量或车流量时间序列数据",
            "supported_instead": [
                "芝加哥事故与施工许可按年份/时段/街道/成因统计",
                "芝加哥 2023-06-13 单日速度切片的低速排名",
                "洛杉矶拥堵指数曲线与跨日重复低速",
            ],
            "nearby_options": opts,
            "_trace": {"tool": "capability", "kind": "unsupported_metric",
                       "query_executed": False,
                       "data_version": self.ds.version,
                       "computed_at": datetime.now(timezone.utc).isoformat()},
        }
        if "chicago_query" not in self.tool_catalog:
            ans = "洛杉矶 METR-LA 记录的是历史速度，没有车流量时间序列，无法计算交通量变化。" + opts_text
            res["supported_instead"] = ["洛杉矶拥堵指数曲线与跨日重复低速"]
        return ans, res

    def _realtime_unavailable_answer(self, question):
        """明确回答「没有实时数据」，不套动态交通量模板。

        2026-12-14（Doubao 报告 §4.1 M05；本地两次稳定复现）：模型把
        「有没有实时数据」判成 refuse_out_of_scope、confidence 0.95、
        理由「无实时数据，仅静态历史观测」——判得对；但 refuse 分支的兜底
        只有 _unsupported_metric_answer，正文于是变成「你要的是动态交通量/
        车流量随时间变化……芝加哥只有事故与施工许可」，把"要实时"错答成
        "要交通量"，还拿芝加哥记录顶包。实时类拒绝有自己的一句实话。
        """
        start, end, n_days = self._date_range
        chi = self._chicago_scope_facts()
        opts_text, opts = self._nearby_options(question)
        slot = getattr(self.ds, "slot_minutes", None) or 5
        if chi.get("available"):
            chi_line = ("芝加哥侧只有事故与施工许可记录，另有 %s 单日速度切片，"
                        "同样不是实时路况。" % (chi.get("speed_date") or "2023-06-13"))
        else:
            chi_line = ""
        ans = ("没有实时数据。这套系统用的是静态历史观测：洛杉矶 METR-LA 为 %s 至 %s"
               "（%d 天，原始 %d 分钟粒度，按固定抽样传感器入库），%s"
               "不联网取数，也没有路侧实时检测数据，所以「现在堵不堵 / 今天的路况」"
               "这类问题我答不了，也不会拿别的日期顶包。"
               "能替代的是历史同口径：指定某个历史日期或时段，我按当时的观测算。"
               % (start, end, n_days, slot, chi_line)) + opts_text
        res = {
            "kind": "realtime_unavailable", "available": False,
            "needs_user": False, "query_executed": False,
            "question": question,
            "reason": "数据集是静态历史观测，没有实时路况",
            "data_range": {"start": start, "end": end, "n_days": n_days},
            "supported_instead": [
                "按历史日期查当天 0-23 点拥堵曲线",
                "历史同期对比（周度恶化 / 时段画像）",
                "道路 × 24 小时热力图与真实经纬度路况地图（历史小时回放）",
            ],
            "nearby_options": opts,
            "_trace": {"tool": "capability", "kind": "realtime_unavailable",
                       "query_executed": False,
                       "data_version": self.ds.version,
                       "computed_at": datetime.now(timezone.utc).isoformat()},
        }
        return ans, res

    def _memory_answer(self, question):
        """系统自身「记得多少 / 是否记得某事」元问题的实算回答。

        只报代码里真实存在的容量与边界，并主动否认对话里没出现过的交互——
        实测模型会把「怎么就有限制了」编成「高职院校打了三次招呼」，
        这是生成层幻觉，必须由这里的确定性文本接管。
        """
        q = re.sub(r"\s+", "", question or "")
        hist = self._history()
        turns_now = len(hist) // 2
        # 2026-12-19：质问"有没有上下文"时，如实报出当前会话真记住的东西；
        # 只从代码里的 _last/_focus 读，绝不编。让"我有上下文"变成可验证的事实。
        _mem_ask = any(k in q for k in ("没有上下文", "没上下文", "没有记忆",
                                        "你记得我", "你在听吗", "你记住了",
                                        "记得我说", "有上下文吗", "重复我的问题",
                                        "重复我说", "我刚才问", "记得我刚才",
                                        "你说什么了", "你记得什么",
                                        "说说你记", "你记的", "说说记得",
                                        "你是不是忘了", "你忘了", "你不记得",
                                        "失忆", "也不记得", "记住了啥",
                                        "没告诉你", "我没说过", "上下文念",
                                        "上下文是什么", "哪条路来着",
                                        "脑子里", "复述一下", "上一句", "上下文里",
                                        "你记着", "都聊了啥", "把记住的",
                                        # 2026-12-20 B 班 12:33 补：索取记忆日期的口语变体
                                        # （你记得几号/我刚才问的是哪天/你记着日期吗）。
                                        # 这些措辞专指系统自身记忆，不会出现在交通数据查询里；
                                        # 回答层词表只在已判为 meta 后生效，不影响路由、不误伤数据查询。
                                        "你记得几号", "问的是哪天", "你记着日期", "记得几号",
                                        # 2026-12-20 A 班 13:06 补：与路由层 _MEMORY_ASK_WORDS 同步
                                        # （探查 A 组索取记忆变体），只报真实 scope，不误伤数据查询。
                                        "刚记住", "现在记着", "哪天来着", "上下文说",
                                        "你说的日期", "之前那条是哪天",
                                        # 2026-12-20 B 班 13:33 补：与路由层同步（探查 C 组）
                                        "都记得啥", "记了些什么", "听到我说什么",
                                        "掌握的信息有", "复盘一下我们", "复盘一下刚才",
                                        # 2026-12-20 A 班 14:10 补：与路由层 _MEMORY_ASK_WORDS 同步
                                        "先前记的", "还原一下我们", "刚才聊到", "那天是哪天",
                                        "刚才那句", "回忆一下我们", "刚说到几号", "你记得上次",
                                        # 2026-12-20 B 班 14:33 补：与路由层 _MEMORY_ASK_WORDS 同步
                                        "之前聊的啥来着", "先前记住的是哪天", "刚才说的是哪天",
                                        "之前那轮我提的日期", "刚记下的日期是哪天",
                        # 2026-12-20 B 班 22:36 补：质疑系统记忆状态类 meta
                        # （你有记忆吗/有记忆吗/你有记忆么/你能记住事吗）路由层 _MEMORY_ASK_WORDS
                        # 已命中（含"有记忆吗"/"有记忆"/"能记住"），但回答层词表只认
                        # "有上下文吗"/"没有记忆"，导致这些句子落回容量说明分支、不报真实
                        # scope，与同类"你有上下文吗/你没有记忆吗/你有没有记忆"行为不一致。
                        # 补这 3 个专指子串，不含数据词、不影响路由、不误伤容量问句
                        # （"你能记住多少轮对话/记忆容量是多少/有限制吗"仍走容量说明）。
                        "有记忆吗", "有记忆么", "能记住事",
                        # 2026-12-20 A 班 23:02 补：质疑能否记住上文的口语变体
                        # （你能记住我之前说的吗/能记住刚才的吗/你记住之前问的吗/
                        # 记住之前那条了吗/你记住之前说的日期吗...）此前路由层
                        # _MEMORY_ASK_WORDS 命中"能记住/记住之前"进本函数，但回答层
                        # 词表与 B18/A19/A25/A27/B28/B30 正则均不覆盖"能记住/记住
                        # + 宾语(我之前/刚才/之前) + 疑问焦点"结构，落容量说明分支、
                        # 不报真实 scope。补带宾语/语气结尾的专指子串，不含容量词/
                        # 日期数字，误伤实测 27/27 零命中（含容量问句/数据查询
                        # "你能记住刚才哪条路最堵吗"/更正/claims_event，
                        # 见 _pred_a33_20261220.py）。
                        "能记住我之前", "能记住我刚才", "能记住我说的",
                        "能记住刚才的", "能记住刚才我说的",
                        "记住之前问的", "记住之前那条", "记住之前说的"))
        # 2026-12-20 A 班 17 轮补：裸疑问式索取记忆日期（你记得哪天/你还记得哪天/
        # 你记得是哪天/你记得日期吗/你记得当时的日期）此前掉 claims_event 否认分支答"没打过招呼"，
        # 不报真实 scope。用整句精确匹配（去掉尾部标点/语气词）而非子串，避免误伤
        # "你记得哪天最堵/你记得哪天的数据/你记得哪条路最堵"等数据查询（这些词尾会接名词）。
        if not _mem_ask:
            _bare = q.rstrip("？?。.！!~～ ")
            # 2026-12-20 B 班 15:36：A17 的 5 个硬编码整句治标不治本——同类裸疑问式
            # 变体（你还记得日期吗/你记得那天吗/你记得哪一天/你记得哪条路...）仍掉
            # claims_event 否认分支。改为正则整句锚定：主语(你)(还) + 记得 + (是) +
            # 时间修饰(当时/刚才/那时/上次) + 的 + 疑问焦点(哪天/哪一天/哪条路/日期/
            # 那天/几号) + 语气词(吗/呢/呀/吧/啊/么/啦)。疑问焦点后必须到句尾，
            # 故"你记得哪天最堵/你记得哪天的数据/你记得哪条路最堵"等数据查询零误伤
            # （预判 19/19 零误伤，见 _pred_b18_20261220.py）。不含主语的"记得哪天"
            # 仍走 unmatched 安全拒绝（无主语裸词，补词有误伤风险，记录观察不改）。
            # 2026-12-20 B 班 19:36 补：裸焦点"哪条/哪个"（你记得哪条/你记得哪个）
            # 此前有 scope 却掉 claims_event 否认分支答"没有打过招呼"，不报真实记忆。
            # 焦点集合末尾追加"哪条|哪个"，整句锚定不变：焦点后须到句尾(可带语气词)，
            # 故"你记得哪条路最堵/你记得哪个传感器的数据"因焦点后接名词零误伤
            # （预判 7/7 命中、9/9 数据查询零误伤，见值守日志 B24）。
            _BARE_MEMORY_RE = re.compile(
                r"^(你)?(还)?记得(是)?(当时|刚才|那时|上次)?的?"
                r"(哪天|哪一天|哪条路|哪个路段|哪条传感器|哪个传感器|几号传感器|几点钟|几点|日期|那天|几号|哪条|哪个)"
                r"(吗|呢|呀|吧|啊|么|啦|来着)?$")
            if _BARE_MEMORY_RE.match(_bare):
                _mem_ask = True
            # 2026-12-20 A 班 21 轮补：疑问焦点扩到"几点/哪个传感器/哪条传感器/哪个路段/
            # 几点钟"，语气词补"来着"——"你记得几点吗/你记得是哪个传感器吗/你记得当时几点/
            # 你还记得哪个路段/你记得几点来着"此前有 scope 却掉 claims_event 否认分支答
            # "没有打过招呼"。整句锚定不变：疑问焦点后须到句尾(可带语气词)，故
            # "你记得几点最堵/你记得哪个传感器的数据/你记得哪个路段最堵的路"因焦点后接名词
            # 零误伤(预判 9/9 命中、8/8 旧变体保留、11/11 数据查询零误伤，见 _pred_a21)。
            # 2026-12-20 A 班 19 轮补：带具体日期的裸疑问式 meta（你记得的是5-12吗/
            # 你记得5-12吗/你记得日期是5-12吗/你记得的是5月12号吗...）此前 _mem_ask
            # 为 False，落到 claims_event 分支因"你记得"命中而答"没有打过招呼"，
            # 不报真实 scope。B18 正则只覆盖"哪天/日期/几号"疑问焦点结尾，不覆盖
            # 具体数字日期。整句锚定：你记得 + (的|当时|刚才|上次)? + (是)? +
            # (日期|那天)? + 具体日期 + 语气词，日期后到句尾才命中，故
            # "你记得5-12的数据吗/你记得5-12那天最堵的路"因日期后接名词零误伤
            # （预判 11/11 命中、16/16 零误伤，见 _pred_a19_20261220.py）。
            _BARE_DATE_MEM_RE = re.compile(
                r"^(你)?(还)?记得(的|当时|刚才|那时|上次)?(是)?(日期|那天)?(是)?"
                r"(?:(?:19|20)\d{2}[-/.年])?\d{1,2}[-/.月]\d{1,2}[日号]?"
                r"(吗|呢|呀|吧|啊|么|啦|对吧|对不对)?$")
            if _BARE_DATE_MEM_RE.match(_bare):
                _mem_ask = True
            # 2026-12-20 A 班 25 轮补：质疑式空白记忆追问（你还记得吗/还记得吗/
            # 你记得之前问的什么吗/你记得刚才问的什么吗/你记得之前吗/你还记得刚才吗/
            # 你记得刚才吗/记得之前/你记得之前说过什么/还记得之前问的吗/
            # 你记得刚才说的日期吗）此前路由层 _MEMORY_ASK_WORDS 命中"还记得/
            # 记得之前/记得刚才"进本函数，但回答层 _mem_ask 词表与 B18/A19 正则均
            # 不覆盖"记得+时间修饰+疑问尾巴"结构，落 claims_event 否认分支答
            # "没有打过招呼"、不报真实 scope。整句锚定：记得后须接时间修饰(之前/
            # 刚才/当时/那时/上次)或疑问尾巴(问的什么/说的日期/语气词)到句尾，
            # "你记得之前哪条路最堵/你记得之前的数据吗/你记得几点最堵"等数据查询
            # 因尾巴后接名词或焦点为数据词零误伤（预判 11/11 命中、21/21 零误伤，
            # 见 _pred_a25_20261220.py）。
            _REMEMBER_WHAT_RE = re.compile(
                r"^(你)?(还)?记得"
                r"(?:"
                r"(之前|刚才|当时|那时|上次)(?:问的什么|说的什么|说过什么|问的吗|说的日期|问的日期)?"
                r"|(问的什么|说的什么|说过什么|问的吗|说的日期|问的日期)"
                r"|(吗|呢|呀|吧|啊|么|啦|来着)"
                r")"
                r"(吗|呢|呀|吧|啊|么|啦|来着)?$")
            if _REMEMBER_WHAT_RE.match(_bare):
                _mem_ask = True
            # 2026-12-20 A 班 27 轮补："记得住/记得牢/记得全/记得准"系列质疑式 meta
            # （你记得住吗/你还记得住吗/你记得牢吗/你记得住之前问的吗/你记得住日期吗/
            # 你记得住刚才那条路吗...）此前路由层 _MEMORY_ASK_WORDS 命中"你记得/
            # 还记得"进本函数，但回答层词表与 B18/A19/A25 正则均不覆盖"记得+住/牢/
            # 全/准"结构，落 claims_event 否认分支答"没有打过招呼"、不报真实 scope。
            # 整句锚定：须以(你)(还)记得(住|牢|全|准)开头、并以语气词结尾，且尾巴
            # 不含数字/数据/曲线/最堵/哪条路/哪个传感器等数据查询词——故
            # "你记得住哪条路最堵/你记得住5-12的数据吗/你记得住哪个传感器的数据/
            # 你记得住日期改成5-13"等数据查询与更正零误伤（预判 12/12 命中、
            # 15/15 零误伤，见 _pred_a27_20261220.py）。
            _m = re.match(
                r"^(你)?(还)?记得(住|牢|全|准)(.*)(吗|呢|呀|吧|啊|么|啦|来着)$", _bare)
            if _m and not re.search(
                    r"\d|数据|曲线|最堵|堵不堵|哪条路|哪个传感器|哪天最", _m.group(4) or ""):
                _mem_ask = True
            # 2026-12-20 B 班 28 轮补："记得 + 回忆短语 + 疑问焦点"系列 meta
            # （你记得刚才问的是哪一天/你还记得之前那条是什么时候/你记得之前问的日期是什么/
            # 你记得自己刚说的日期吗/你还记得刚才那条路是哪个/你记得当时的日期是几号来着/
            # 你记得刚才我提的是哪天/你还记得之前问的那条路是哪个传感器/
            # 你记得刚刚问的日期是哪一天/你记得先前提到的日期是什么时候/
            # 你还记得我们看过哪天吗）此前路由层 _MEMORY_ASK_WORDS 命中"你记得/还记得"进本函数，
            # 但回答层词表与 B18/A25/A27 正则均不覆盖"记得 + 回忆短语(问的是/那条是/
            # 自己刚说的/当时 的/先前提到的) + 疑问焦点(哪一天/什么时候/是什么/哪个/哪天)"结构，
            # 落 claims_event 否认分支答"没有打过招呼"、不报真实 scope。
            # 整句锚定：疑问焦点须到句尾(可带语气词)，故"你记得之前问的日期是哪天的曲线/
            # 你记得我们刚才看的是几号最堵/你记得之前问的那条路的数据"等因焦点后接名词
            # 零误伤（预判 11/11 命中、25/25 误伤句零命中，见 _pred_b28_20261220.py）。
            _B28_RECALL_RE = re.compile(
                r"^(您|你)?(还)?记得.{1,18}?"
                r"(哪一天|什么时候|是什么时候|是什么|哪个传感器|哪条传感器|哪个路段|哪个|哪条|几号|哪天|日期|几点钟|几点)"
                r"(吗|呢|呀|吧|啊|么|啦|来着)?$")
            if _B28_RECALL_RE.match(_bare):
                _mem_ask = True
            # 2026-12-20 A 班 31 轮补："您 + 记得我 + 非刚才时间修饰(上次/之前/
            # 先前/上一条) + 疑问焦点到句尾"结构（您记得我上次问的日期吗/
            # 您还记得我上次问的是哪一天/您记得我上次问的那条路是哪个/
            # 您记得我上次问的是几点...）此前有 scope 却掉 claims_event 否认分支
            # 答"没有打过招呼"、不报真实 scope。根因：B28 正则主语只认"你"、
            # B30 正则动词后不接受宾语"我"，故"您记得我<修饰><焦点>"两条都不命中。
            # 最小修复：B28 正则主语扩为(您|你)?、焦点集补"几点钟|几点"——
            # 复用其 .{1,18}?+焦点到句尾的整句锚定语义，焦点后接名词的数据查询
            # ("您记得我上次问的日期是哪天的曲线/几点最堵/日期改成5-13")零误伤
            # （预判 12/12 命中、38/38 误伤句零命中，见 _pred_a31_20261220.py）。
            # 2026-12-20 B 班 30 轮补："您"礼貌主语 + "记不记得/记得住"正反问 meta
            # （您还记得之前那条路吗/您还记得住吗/你记不记得刚才问的日期/
            # 记不记得之前那条路/您还记得日期吗/您记不记得是哪天...）此前路由层
            # _MEMORY_ASK_WORDS 命中"还记得/记得之前/记得刚才/记得住"进本函数，
            # 但回答层词表与 B18/A19/A25/A27/B28 正则均不覆盖"您"(主语)与
            # "记不记得"(正反问)结构，落 claims_event 否认分支答"没有打过招呼"、
            # 不报真实 scope。整句锚定：疑问焦点须到句尾(可带语气词)，故
            # "您还记得几点最堵/您记得是什么路最堵/你记不记得5-12的数据/
            # 您还记得那天是哪天最堵的路吗"等焦点后接名词的数据查询零误伤
            # （预判 9/9 命中、33/33 误伤句零命中，见 _pred_b30_20261220.py）。
            # 2026-12-21 A 班值守第 35 轮补："记得 + 宾语我 + 语气词"结构
            # （您记得我吗/您还记得我吗/记不记得我/你记不记得我/您记不记得我/
            # 还记得我不/您记得我呀）此前有 scope 却掉 claims_event 否认分支答
            # "没有打过招呼"、不报真实记忆。根因：路由层 _MEMORY_ASK_WORDS
            # 含裸"记得我"能进本函数，但回答层词表只有"你记得我"(带主语你)，
            # B28/B30 正则动词后不接受宾语"我"，故"您/记不记得 + 我 + 语气词"
            # 全不命中。最小修复：B30 正则动词后加可选宾语(我)、句末语气词补"不"；
            # 焦点后须到句尾，"你记得我说的5-12最堵的路吗/你记得我刚才问的曲线吗/
            # 你记得我吗改成5-13"等数据查询与更正零误伤（预判 13/13 命中、
            # 21/21 零误伤，见 _pred_a35_20261221.py）。
            _B30_RECALL_RE = re.compile(
                r"^(您|你)?(还)?(记不记得|记得住|记得牢|记得全|记得准|记得)"
                r"(我)?"
                r"(之前|刚才|当时|那时|上次)?"
                r"(问的|说的|提的|是)?"
                r"(哪一天|什么时候|是什么时候|是什么|哪个传感器|哪条传感器|哪个路段|"
                r"哪个|哪条|几号|哪天|日期|那条路|那条|路|什么|几点钟|几点|吗|呢|呀|吧|啊|么|啦|来着|不)?"
                r"(吗|呢|呀|吧|啊|么|啦|来着|不)?$")
            if _B30_RECALL_RE.match(_bare):
                _mem_ask = True
            # 2026-12-21 B 班值守第 44 轮补：裸代词焦点 meta（你记得它吗/还记得那个吗/
            # 你记得刚才那个吗/你记得这条吗/你记得上面那个吗/您记得它吗...）此前路由层
            # _MEMORY_ASK_WORDS 命中"你记得/还记得/记得"进本函数，但回答层词表与
            # B18/A19/A21/A25/A27/B28/B30/A31/A35 正则均不覆盖"记得 + 裸代词焦点(它/
            # 那个/这条/这路/那路/这个/那条)"结构，落 claims_event 否认分支答"没有
            # 打过招呼"、不报真实 scope——与行为层矛盾：A41 已让"预测它/查询那条路"
            # 正确继承 METR-773062，meta 却谎报"没记住"，属诚实性 bug。
            # 整句锚定：裸代词焦点后必须到句尾(可带语气词/来着)，故"你记得它的数据吗/
            # 你记得它最堵吗/你记得它的曲线吗/你记得那个传感器的数据/你记得它吗改成5-13"
            # 等数据查询与更正因焦点后接名词零误伤（预判 16/16 命中、28/28 零误伤，
            # 见 _pred_b44_20261221.py）。无 scope 时走 3519 分支如实说"还没有可引用"。
            _B44_PRONOUN_RE = re.compile(
                r"^(您|你)?(还)?记得(刚才|之前|先前|上面|前面|上次)?"
                r"(它|那个|这条|这路|那路|这个|那条)"
                r"(吗|呢|呀|吧|啊|么|啦|来着)?$")
            if _B44_PRONOUN_RE.match(_bare):
                _mem_ask = True
            # 2026-12-21 A 班值守第 53 轮补："记得 + 用的/调用的 + 工具/模型 + 语气词"
            # 结构（你记得用的是哪个工具吗/你记得用的什么工具/你还记得用的工具吗/
            # 你记得调用的工具吗/您记得用的是哪个工具吗...）此前路由层
            # _MEMORY_ASK_WORDS 命中"你记得/还记得"进本函数，但回答层词表与
            # B18/A19/A21/A25/A27/B28/B30/A31/A35/B44 正则均不覆盖"记得+用的+
            # 工具"结构，落 claims_event 否认分支答"没有打过招呼"、不报真实 scope
            # ——与同结构"你记得用的工具是什么"(命中 B28 报 scope)自相矛盾，属诚实
            # 性 bug。整句锚定：(哪个|什么)? + 工具|模型 + 语气词到句尾，故
            # "你记得用的工具数据吗/你记得用的是哪个工具查一下/你记得用什么工具
            # 最堵/你记得用的是哪个工具吗改成5-13"等后接名词的数据查询与更正零误伤
            # （预判 9/9 命中、14/14 误伤零命中，见 _pred_a53_20261221.py）。
            # 注：系统记忆只存 date/road scope，不存工具名，本修复只保证如实报出
            # 已记住的 scope，不虚构"上一轮用的是 X 工具"。
            _A53_TOOL_RE = re.compile(
                r"^(您|你)?(还)?记得(我)?(刚才|之前|先前|上次|当时|那时)?"
                r"(用的是|用的|调用的是|调用的|使用的|查询的|查的)?"
                r"(哪个|什么|这|那)?"
                r"(工具|模型)"
                r"(是哪个|是什么|吗|呢|呀|吧|啊|么|啦|来着)?$")
            if _A53_TOOL_RE.match(_bare):
                _mem_ask = True
        if _mem_ask:
            last = self._last_get() or {}
            focus = self._focus_get() or []
            remembered = []
            if last.get("date"):
                remembered.append("日期 " + str(last["date"]))
            if last.get("date_from") and last.get("date_to"):
                remembered.append("窗口 " + str(last["date_from"]) + "~" + str(last["date_to"]))
            if last.get("road") or last.get("focus"):
                remembered.append("道路 " + str(last.get("road") or last.get("focus")))
            if focus and isinstance(focus, list):
                labels = [str(x[1]) for x in focus if isinstance(x, (list, tuple)) and len(x) > 1]
                if labels:
                    remembered.append("关注点 " + "/".join(labels[:3]))
            if remembered:
                body = ("有上下文。这一轮会话里我确实记着：" + "；".join(remembered) +
                        "。你说「这天」「那个」「标出来」，我会接着这份往下算，不会当第一句。")
            else:
                body = ("这一段会话目前还没有可引用的查询结果或选路，所以我手上没有具体的"
                        "日期/道路上下文可以继承。等你问过一次具体数据，我就能接住"
                        "「这天」「把它标出来」这类追问。")
            ans = body
            res = {
                "kind": "memory_facts",
                "question": question,
                "context_scope": remembered,
                "turns_in_current_session": turns_now,
                "available": bool(remembered),
                "_trace": {"tool": "memory", "kind": "memory_facts",
                           "query_executed": False, "via": "deterministic-guard"},
            }
            return ans, res
        claims_event = any(k in q for k in ("打过招呼", "记得我", "你记得",
                                            "还记得", "记得之前", "记得刚才",
                                            "说过什么", "我刚才问", "记得我刚才",
                                            "你说什么了", "你记得什么"))
        persisted = bool(getattr(self._session_store, "enabled", False))
        if claims_event:
            body = (
                "没有。这段对话里没有「打过招呼」或你说的那类交互记录，"
                "我不会把没发生过的事当成记得的事。"
                "如果你刚才是看到了类似说法，那是生成层临时编出来的，"
                "不是系统保存的历史。你要是想让我记住某件事，"
                "这个版本做不到跨会话长期记忆，只能在这段问答里承接上下文。"
            )
        else:
            body = (
                "当前会话最多可参考最近 %d 轮（%d 条消息），现在有 %d 轮可供参考。"
                % (self._CHAT_HISTORY_MAX // 2, self._CHAT_HISTORY_MAX, turns_now)
            )
        ans = body + ("当前已启用会话数据库，服务重启后可以恢复同一会话的上下文。"
                      if persisted else "当前没有启用会话数据库，服务重启后会丢失上下文。")
        res = {
            "kind": "memory_facts",
            "question": question,
            "memory_turns_max": self._CHAT_HISTORY_MAX // 2,
            "memory_messages_max": self._CHAT_HISTORY_MAX,
            "turns_in_current_session": turns_now,
            "per_session": True,
            "persisted_to_disk": persisted,
            "result_ttl_minutes": 15,
            "claimed_event_denied": bool(claims_event),
            "answer": ans,
            "_trace": {"tool": "general", "kind": "memory_facts",
                       "generated_by": "deterministic",
                       "query_executed": False,
                       "session_isolated": True,
                       "data_version": self.ds.version,
                       "computed_at": datetime.now(timezone.utc).isoformat()},
        }
        return ans, res

    def _invalid_road_id_answer(self, question, lang=None):
        """2026-12-13 R4/4.2：字面 METR-编号白名单前置校验。

        不存在的编号（含 123456/999999 等占位符）统一回"编号不存在 + 可查列表"，
        不再跑到 refuse 套"动态交通量"模板。TOP/FIRST 等指代不含 METR 前缀，
        不在此拦截，交给后续指代解析。
        """
        # 提取完整 "METR-xxxxxx" 与白名单（同样是完整串）比较。
        # 2026-12-13 回归修复：曾只提取数字部分与带前缀白名单比，导致合法 ID 全被判无效。
        ids = re.findall(r"METR-\d{6}", question or "", re.I)
        if not ids:
            return None
        valid = {rid.upper() for rid, _ in self._roads}
        bad = [x for x in ids if x.upper() not in valid]
        if not bad:
            return None
        sample = [rid for rid, _ in self._roads[:12]]
        if lang == "en":
            body = ("Sensor **%s** does not exist in the current dataset. "
                    "Available IDs (sample): %s." % (bad[0], ", ".join(sample)))
        elif lang == "vi":
            body = ("Cảm biến **%s** không tồn tại trong bộ dữ liệu hiện tại. "
                    "Mã có thể tra cứu (mẫu): %s." % (bad[0], ", ".join(sample)))
        else:
            body = ("**%s** 这个编号在当前数据集中不存在。可查的编号（前 %d 个）：%s。"
                    % (bad[0], len(sample), "、".join(sample)))
        res = {"kind": "invalid_road_id", "requested": bad, "available_sample": sample,
               "query_executed": False,
               "_trace": {"tool": "road-id-guard", "query_executed": False,
                          "data_version": self.ds.version,
                          "computed_at": datetime.now(timezone.utc).isoformat()}}
        return {"tool": "general", "params": {"requested": bad}, "answer": body,
                "result": res, "trace": res["_trace"],
                "via": "road-id-guard", "synth_via": "deterministic"}

    def _date_existence_answer(self, question, lang=None):
        """2026-12-13 R2/2.3 + G01：日期存在性是确定性事实，不进模型。

        识别「有没有 <ISO日期> 这一天的数据 / is there data for <date>」，
        直接查看板 days 列表回答"有/没有 + 天数"。同时修 G01：
        模型偶发超时/解析失败时，这类问句也不该变成"取不到数"。
        不适用返回 None。
        """
        q = question or ""
        m = re.search(r"(\d{4}-\d{2}-\d{2})", q)
        if not m:
            return None
        date = m.group(1)
        # 只处理"数据存在性"问法，不抢"那天的均速/曲线"等查询请求。
        if not re.search(r"有没有|是否有|存在.*(吗|\?)|有数据|is there|any data|exist",
                         q, re.I):
            return None
        if re.search(r"均速|速度|曲线|排名|最堵|多少|曲线|走势|speed|curve|rank", q, re.I):
            return None
        from engine import dashboard_data as _dd
        try:
            _daily = _dd.daily()
            days = (_daily.get("days") or []) if _daily else []
        except Exception:
            return None
        hit = date in days
        if lang == "en":
            body = ("**%s**: %s in the dashboard coverage (%s ~ %s, %d days)."
                    % (date, "present" if hit else "not present",
                       days[0] if days else "—", days[-1] if days else "—", len(days)))
        elif lang == "vi":
            body = ("**%s**: %s trong phạm vi bảng điều khiển (%s ~ %s, %d ngày)."
                    % (date, "có" if hit else "không có",
                       days[0] if days else "—", days[-1] if days else "—", len(days)))
        else:
            body = ("**%s**：在看板覆盖范围内%s（覆盖 %s ~ %s，共 %d 天有观测）。"
                    % (date, "有数据" if hit else "没有数据",
                       days[0] if days else "—", days[-1] if days else "—", len(days)))
        res = {"kind": "date_existence", "date": date, "exists": hit,
               "coverage_from": days[0] if days else None,
               "coverage_to": days[-1] if days else None, "n_days": len(days),
               "query_executed": False,
               "_trace": {"tool": "date-existence", "query_executed": False,
                          "data_version": self.ds.version,
                          "computed_at": datetime.now(timezone.utc).isoformat()}}
        return {"tool": "general", "params": {"date": date}, "answer": body,
                "result": res, "trace": res["_trace"],
                "via": "date-existence", "synth_via": "deterministic"}

    def _answer_example_week(self, question, lang=None):
        """2026-12-13：模糊的「任意/最近一周」缺具体日期时，不甩空澄清卡，
        用一个**确定性示例周**（数据覆盖范围内最后一个完整周，周一~周日）
        直接执行 dashboard_stats(window)，并在正文注明这是示例周、可指定别的。
        不是随机：同一问句始终给同一个示例周，可复现、可回指溯源。
        不适用（非周请求 / 已给日期 / 非 METR-LA）时返回 None。"""
        q = re.sub(r"\s+", "", (question or "").lower())
        # 只拦「任意/某个/随便哪一周」这种无界表述；「最近一周」有明确语义，
        # 交给模型正常算 compare_periods，不抢它的活。
        if not re.search(r"任意.{0,4}周|某个?周|随便.{0,4}周|anyweek|randomweek", q, re.I):
            return None
        if re.search(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}", q):  # 已给具体日期，交给正常流程
            return None
        if self.ds.source != "METR-LA" or "dashboard_stats" not in self.tool_catalog:
            return None
        start, end, _ = self._date_range
        if not (start and end):
            return None
        try:
            last = datetime.fromisoformat(end).date()
            monday = last - timedelta(days=last.weekday())
            # 若最后一天不足一整周（周一~周日），往前退一周取完整周。
            if monday + timedelta(days=6) > last:
                monday = monday - timedelta(days=7)
            sun = monday + timedelta(days=6)
            df, dt = monday.isoformat(), sun.isoformat()
        except Exception:
            return None
        params = {"question": question, "metric": "window", "date_from": df, "date_to": dt}
        res = self.execute("dashboard_stats", params)
        if not isinstance(res, dict) or res.get("error"):
            return None
        self._fire_exec(res, "dashboard_stats", question)
        ans, trimmed, synth_via = self.synthesize(question, "dashboard_stats", res, lang or "zh")
        lead = {
            "zh": ("你没有指定具体哪一周，我用数据覆盖范围内最后一个完整周 **%s ~ %s** 作为示例算出来了。"
                   "这是可复现的示例周，不是随机选的；想查别的周请给出起止日期。\n\n") % (df, dt),
            "en": ("You did not name a specific week, so I used the last complete week in the data "
                   "coverage (**%s ~ %s**) as a reproducible example. Specify start/end dates for another week.\n\n") % (df, dt),
            "vi": ("Bạn chưa nêu cụ thể tuần nào, nên tôi dùng tuần đầy đủ cuối cùng trong phạm vi dữ liệu "
                   "(**%s ~ %s**) làm ví dụ có thể lặp lại. Hãy nêu ngày bắt đầu/kết thúc cho tuần khác.\n\n") % (df, dt),
        }.get(lang or "zh")
        ans = (lead or "") + ans
        trace = res.get("_trace") if isinstance(res, dict) else None
        if isinstance(trace, dict):
            trace["example_week"] = {"date_from": df, "date_to": dt, "deterministic": True}
        route = {"tool": "dashboard_stats", "params": params,
                 "rationale": "模糊周请求→确定性示例周", "via": "example-week"}
        return {"tool": "dashboard_stats", "params": params, "answer": ans,
                "result": trimmed, "trace": trace, "route": route,
                "via": "example-week", "synth_via": synth_via}

    def _answer_day_rank_desc(self, question, lang=None, di=None):
        """2026-12-13 第三批：day_rank 反向排序（最不堵/最畅通）确定性执行。

        公网实测「最不拥堵的三天是哪三天？」被模型判 clarify，并在正文里
        声称「日排名工具仅支持按均速升序取最堵」——这是错的，代码已支持
        order=desc。此类原句含义明确、参数可由规则完整确定，直接执行，
        不让生成层假拒答。只拦“天/日排名 + 反向词”，不抢“哪条路最不堵”。
        """
        q = re.sub(r"\s+", "", (question or "").lower())
        _neg = any(k in q for k in (
            "最不堵", "最不拥堵", "最畅通", "最通畅", "最不挤", "不那么堵",
            "最低速排名", "least congested", "most free", "least traffic"))
        if not _neg:
            return None
        if self.ds.source != "METR-LA" or "dashboard_stats" not in self.tool_catalog:
            return None
        _d = di or _dashboard_intent(question)
        if not _d or _d[0] != "day_rank" or not _d[8]:
            return None
        params = {"question": question, "metric": "day_rank",
                  "select_n": _d[8], "order": "desc"}
        res = self.execute("dashboard_stats", params)
        if not isinstance(res, dict) or res.get("error"):
            return None
        self._fire_exec(res, "dashboard_stats", question)
        ans, trimmed, synth_via = self.synthesize(
            question, "dashboard_stats", res, lang or "zh")
        lead = {
            "zh": "按均速降序取最不拥堵的天数（均速越高越畅通；速度代理量，非官方拥堵等级）。\n\n",
            "en": "Ranked by descending mean speed: the least congested days "
                  "(higher speed means freer flow; speed proxy, not an official congestion grade).\n\n",
            "vi": "Xếp theo tốc độ trung bình giảm dần: những ngày ít ùn tắc nhất "
                  "(tốc độ càng cao càng thông thoáng; chỉ là chỉ số thay thế, không phải cấp độ ùn tắc chính thức).\n\n",
        }.get(lang or "zh")
        ans = (lead or "") + ans
        trace = res.get("_trace") if isinstance(res, dict) else None
        if isinstance(trace, dict):
            trace["rank_direction"] = {"order": "desc", "deterministic": True}
        route = {"tool": "dashboard_stats", "params": params,
                 "rationale": "确定性规则：day_rank 反向排序 → order=desc",
                 "via": "rule-day-rank-desc"}
        return {"tool": "dashboard_stats", "params": params, "answer": ans,
                "result": trimmed, "trace": trace, "route": route,
                "via": "rule-day-rank-desc", "synth_via": synth_via}

    def _map_date_params(self, question):
        """One date, all observed sensors. Preserve more specific road constraints."""
        if self.ds.source != "METR-LA" or not re.search(r"地图|\bmap\b|bản đồ", question, re.I):
            return None
        sig = self._signals(question)
        if any(sig.get(k) for k in ("hard_refusal","chicago_word","unsupported_metric","unsupported_condition")):
            return None
        if any(name.casefold() in question.casefold() for name in hourly_speed.road_groups() if not name.isdigit()):
            return None
        if road_search._NUMBER_101.search(question.casefold()) or re.search(r"早高峰|晚高峰|上午|下午|晚上|\d+:([1-5]\d|0[1-9])",question):
            return None
        if road_search.query_choices(question) or re.search(r"附近|热力|预测|实时|\d{6}|高速|freeway|highway",question,re.I):
            return None
        dates = list(road_search._DATE_IN_QUERY.finditer(question))
        if len(dates) != 1:
            return None
        if re.search(r"早上|中午|凌晨|傍晚|工作日|周末|对比|比较|日期排名|哪一天|哪天", question):
            return None
        day = road_search._date_string(dates[0], self.ds.meta["raw_time_range"])
        hours = re.findall(r"(?<!\d)(\d{1,2})\s*(?:点|时|:00)", question)
        if len(hours) > 1:
            return None
        return day, int(hours[0]) if hours else None

    def _answer_map_date_scope(self, question, lang=None):
        parsed = self._map_date_params(question)
        if parsed:
            day, hour = parsed
            return self._observed_map(question, day, lang, hour)

    def _observed_map(self, question, day, lang, hour=None, *, ranked_days=None):
        out = SpeedPlan(Metric.SLOWEST, day, hour=hour).run(self.ds, lang)
        if ranked_days:
            out["result"]["ranked_days"] = ranked_days
        out["via"] = "day-map"
        if out["result"]["available"]:
            out["result"].update(kind="daily_speed_map", unit="mph", hours=24)
            out["trace"].update(via="day-map", map_date=day, map_hours=24)
            out["answer"] += "\n\n" + {
                "zh":"地图按该日 0–23 时回放观测速度（mph），非拥堵指数。灰点表示该小时缺测。",
                "en":"Replay 00–23 h for this date. Values are observed speeds in mph, not a congestion index. Gray indicates missing data.",
                "vi":"Phát lại 0–23 giờ trong ngày. Giá trị là tốc độ quan sát (mph), không phải chỉ số ùn tắc. Màu xám là thiếu dữ liệu."
            }.get(lang or "zh", "Observed speed (mph).")
        self._fire_exec(out["result"], out["tool"], question)
        return out

    def _answer_heatmap_request(self, question, lang=None):
        """2026-12-14：明确的可视化请求直接执行，不让「你能…吗」被读成能力咨询。

        实测同一句热力图请求：`看看热力图` / `给我看热力图` / `给我一张热力图`
        都执行 visualize_heatmap；换成「你能给我演示热力图吗」就被判成
        capability/澄清卡，甚至遇到规划器 parse_error 直接拒答。热力图工具
        只依赖 window（默认 W1），参数可由规则完整确定，因此请求式问法
        直接执行，不经过模型规划。
        """
        q = re.sub(r"\s+", "", (question or "").lower())
        if not ("热力" in q or "heatmap" in q):
            return None
        # 「热力图是什么/怎么画/用什么口径」是解释类，不是让我现在就画。
        if any(k in q for k in ("什么是", "是什么", "怎么画", "如何画", "怎么生成",
                                "用什么口径", "什么口径", "原理", "怎么读")):
            return None
        if not any(k in q for k in ("看看", "看一下", "看下", "给我", "要一张",
                                    "给我一张", "给我来", "演示", "画一", "画个",
                                    "画张", "显示", "展示", "生成", "出一张",
                                    "来一张")):
            return None
        if "visualize_heatmap" not in self.tool_catalog:
            return None
        # 2026-12-14 P0-1：用户明确给了日期，就不能拿默认 W1 顶替。
        # 线上 T10 原现象：问「2012-05-13 至 2012-05-19」，这里直接执行
        # window=W1（05-07~05-13），先渲染一张别的窗口的图，再在正文里
        # 声明「不匹配」——图已经给出去了，声明只是补丁。用户拿到的是一张
        # 看似有据、实际不对的图。
        # 现在：能落到某个窗口就按窗口渲染；落不进任何窗口就明确说做不到，
        # 不先出图、不静默换窗口；确实没给日期才用默认 W1（并在正文声明）。
        from engine import day_constraints as _dc
        from engine.time_utils import get_windows as _get_windows
        _ask = _dc.extract_constraints(question)
        _ask_from = _ask.get("date_from") or ""
        _ask_to = _ask.get("date_to") or _ask_from
        _win, _win_why = "W1", "default"
        try:
            _wins = _get_windows(self.ds.cutoff)
        except Exception:
            _wins = None
        if _ask_from and _wins:
            _hit = None
            for _k in ("W1", "W0"):
                _lo, _hi = _wins[_k]
                if str(_lo.date()) <= _ask_from and _ask_to <= str(_hi.date()):
                    _hit = _k
                    break
            if not _hit:
                _w1a, _w1b = _wins["W1"][0].date(), _wins["W1"][1].date()
                _w0a, _w0b = _wins["W0"][0].date(), _wins["W0"][1].date()
                res = {"kind": "out_of_range",
                       "requested_from": _ask_from, "requested_to": _ask_to,
                       "supported_windows": {"W1": [str(_w1a), str(_w1b)],
                                             "W0": [str(_w0a), str(_w0b)]},
                       "rendered": False,
                       "note": "请求区间不落在可渲染窗口内：未出图，未改用默认窗口"}
                if lang == "en":
                    _msg = ("The heatmap can only be rendered on two fixed windows: "
                            "W1 = %s to %s, W0 = %s to %s. Your range %s to %s is "
                            "not inside either one, so nothing was drawn this round — "
                            "drawing W1 and calling it your range would give you a "
                            "chart that looks sourced but answers a different question. "
                            "Ask for one of those two windows, or drag any date range "
                            "yourself on the dashboard." %
                            (_w1a, _w1b, _w0a, _w0b, _ask_from, _ask_to))
                else:
                    _msg = ("热力图只能按两个固定窗口渲染：W1 = %s 至 %s，W0 = %s 至 %s。"
                            "你要的 %s 至 %s 不在其中，所以本轮没有出图 —— "
                            "拿 W1 的图充当你要的区间，会得到一张看着有据、实际答的是"
                            "另一个问题的图。可以改问这两个窗口之一，或用看板自己拖任意日期。"
                            % (_w1a, _w1b, _w0a, _w0b, _ask_from, _ask_to))
                return {"tool": "visualize_heatmap",
                        "params": {"question": question, "window": None},
                        "answer": _msg, "result": res,
                        "trace": {"tool": "visualize_heatmap",
                                  "query_executed": False, "rendered": False,
                                  "rule": "explicit_visual_request",
                                  "window": None, "window_reason": "out_of_range",
                                  "requested_from": _ask_from,
                                  "requested_to": _ask_to,
                                  "lang": lang or "zh",
                                  "lang_note": ("deterministic-zh-only"
                                                if lang == "vi" else None)},
                        "route": {"tool": "visualize_heatmap",
                                  "params": {"question": question, "window": None},
                                  "road_hint": None,
                                  "rationale": "请求区间不在可渲染窗口内 → 明确说明做不到，不出图",
                                  "via": "rule-visual-request"},
                        "via": "rule-visual-request", "synth_via": "rule-text"}
            _win, _win_why = _hit, "asked"
        params = {"question": question, "window": _win}
        res = self.execute("visualize_heatmap", params)
        if not isinstance(res, dict) or res.get("error"):
            return None
        self._fire_exec(res, "visualize_heatmap", question)
        ans, trimmed, synth_via = self.synthesize(
            question, "visualize_heatmap", res, lang or "zh")
        trace = res.get("_trace") if isinstance(res, dict) else None
        if isinstance(trace, dict):
            trace["rule"] = "explicit_visual_request"
            # 本轮实际用的窗口与它为什么是它（用户指定 / 默认），可追溯
            trace["window"] = _win
            trace["window_reason"] = _win_why
            if _ask_from:
                trace["requested_from"] = _ask_from
                trace["requested_to"] = _ask_to
        route = {"tool": "visualize_heatmap", "params": params,
                 "road_hint": None,
                 "rationale": "确定性规则：请求式热力图问句直接执行",
                 "via": "rule-visual-request"}
        return {"tool": "visualize_heatmap", "params": params, "answer": ans,
                "result": trimmed, "trace": trace, "route": route,
                "via": "rule-visual-request", "synth_via": synth_via}

    def _intent_clarify_answer(self, question, error, plan=None):
        """模型理解失败/歧义时，明确说没把握，不退回容易误执行的关键词路由。"""
        error = error or {"code": "unresolved_intent"}
        # 服务层故障：不是用户没说清楚，不要求改问法，也不回显含密钥的原始异常。
        if error.get("code") == "planner_unavailable":
            fault = error.get("fault_type") or "unknown"
            fault_hint = {
                "insufficient_balance": "模型账户余额不足或达到额度上限",
                "rate_limited": "模型接口触发限流（请求过快或配额窗口用尽）",
                "auth_failed": "模型接口鉴权失败（密钥配置问题）",
                "timeout": "模型接口超时",
                "server_error": "模型服务端返回错误",
                "parse_error": "模型返回内容无法解析",
            }.get(fault, "模型接口暂时不可用（%s）" % fault)
            ans = ("这一句没能调用到模型来理解：%s。"
                   "不是你的问句不清楚，稍后重试同一句即可；"
                   "本轮不执行任何查询、也不会编数字来凑答案。"
                   "后台已按类别记录（不含密钥），可据此区分限流、余额、鉴权与超时。" %
                   fault_hint)
            res = {"kind": "intent_clarify", "needs_user": False,
                   "error": {"code": "planner_unavailable",
                             "message": "模型理解服务暂时不可用，请稍后重试同一句",
                             "fault_type": error.get("fault_type") or "unknown"},
                   "question": question, "plan": plan,
                   "service_unavailable": True,
                   "nearby_options": [],
                   "_trace": {"tool": "intent_planner", "kind": "intent_clarify",
                              "query_executed": False,
                              "service_unavailable": True,
                              "data_version": self.ds.version,
                              "computed_at": datetime.now(timezone.utc).isoformat()}}
            return ans, res
        # 2026-12-06：内部回灌信号不进用户正文（静默回退由上层处理）。
        # 2026-12-14：error.message 是校验器写给开发者的诊断话术（例如
        # 「该类工具应由范围/澄清意图处理」「用户在问能力，不能直接执行查询」），
        # 原先被原样拼进用户正文。公网实测 `能计算什么数据` 时，正文出现
        # 「该类工具应由范围/澄清意图处理」——用户读不懂，还暴露了内部概念。
        # 改为：只有明确写给用户看的 code 才透传 message（unsupported_condition
        # 与 missing_* 的 message 本身就是人话/已本地化），其余一律用中性措辞；
        # 原始 message 仍保留在 result.error 里供导出与排障，不再进 answer。
        _code = str(error.get("code") or "")
        _passthrough = (_code == "unsupported_condition" or
                        _code.startswith("missing_"))
        if error.get("silent_fallback"):
            why = "我还没可靠地判断你要做哪一项操作"
        elif _passthrough and error.get("message"):
            why = error.get("message")
        else:
            why = {
                "low_confidence": "我还没可靠地判断你要做哪一项操作",
                "ambiguous_candidates": "这句可能对应好几种操作",
                "wrong_intent": "这句更像另一类问题，我没法可靠对上具体操作",
                "hard_guard": "这句超出这套交通数据能回答的范围",
                "false_refusal": "我不该把它当成做不到，但也没能确定要执行哪一项操作",
                "unsupported_field": "这句里的条件不在可用范围内",
                "invalid_hour": "小时数不在可用范围内",
                "invalid_horizon": "预测时长不在可用范围内",
                "invalid_dashboard_metric": "统计指标不在可用范围内",
                "invalid_dashboard_pick": "排序方向不在可用范围内",
                "invalid_dashboard_date": "日期不在可用范围内",
                "invalid_window_days": "统计天数不在可用范围内",
                "model_must_not_compute": "数字只能由工具计算，我没能确定该调用哪一项",
            }.get(_code, "我还没可靠地判断你要做哪一项操作")
        # 2026-12-13：并入 7ff353f 的候选兜底（规划器 candidates 也能作为可选方向）。
        candidates = error.get("candidates") or (plan or {}).get("candidates") or []
        extra = ""
        if candidates:
            # 2026-12-14：澄清卡原先直接打印内部 tool_id（capability /
            # visualize_heatmap），用户看不懂。改用 /api/info 里同一套中文 label。
            _CLARIFY_LABEL = {
                "capability": "能力说明", "visualize_heatmap": "拥堵热力图",
                "visualize_map": "路况地图", "daily_profile": "单日曲线",
                "detect_anomalies": "异常识别", "analyze_time_slots": "时段画像",
                "predict_traffic": "短时预测", "compare_periods": "周度恶化对比",
                "query_traffic": "观测查询", "dashboard_stats": "看板统计",
                "retrieve_measures": "疏导建议", "road_dossier": "单路档案",
                "chicago_query": "芝加哥数据", "simulate_options": "方案仿真",
                "road_search": "道路检索", "general": "通用问答",
                # 2026-12-14 R12：candidates 里混的并不只有 tool_id，校验器还会塞
                # intent_type 枚举。留出集实测「上次你给我的那个结论靠谱吗」的
                # 澄清卡正文直接打印「可选方向是：scope_answer、query_tool」——
                # 第五批只补了 tool_id 的 label，没管这一半。补上意图级中文名。
                "scope_answer": "能力与数据范围说明", "query_tool": "查数 / 算数 / 画图",
                "clarify": "补充条件后再问", "refuse_out_of_scope": "范围外说明",
                "chat": "普通对话",
            }
            # 白名单之外的内部字符串（未来新增的 tool_id、内部枚举）一律不进正文，
            # 只在 result.candidates 里留给导出与排障 —— 与 why 的白名单化同一原则：
            # 用户正文只允许出现这里登记过的中文名。
            _shown_c = [_CLARIFY_LABEL[str(x)] for x in candidates[:6]
                        if str(x) in _CLARIFY_LABEL]
            if _shown_c:
                extra = "可选方向是：" + "、".join(_shown_c) + "。"
        missing = (plan or {}).get("missing_fields") or []
        if missing:
            # 2026-12-06：不把规划器内部字段名（hour / day_rank / select_n）原样给用户。
            _FIELD_HINT = {
                "hour": "要看当天的哪个小时（0—23）",
                "date": "具体日期", "date_from": "起始日期", "date_to": "结束日期",
                "road_id": "道路或传感器编号", "sensor_id": "道路或传感器编号",
                "day_rank": "最堵日的判定口径", "select_n": "需要几天",
                "window_days": "统计天数", "metric": "统计指标",
                "parts": "要拆开的几个子问题",
            }
            _shown = []
            # 2026-12-14 R15：编号类缺失要分清三种情况，不能一律说「还缺编号」：
            #   ① 用户已经给了合法编号  → 不再是缺失，别报（留出集实测会误报）；
            #   ② 用户给的编号不在可查清单 → 说"这个编号查不到"并给可用编号，
            #      否则用户以为是自己没说，同一句重试永远失败；
            #   ③ 用户真没给 → 照常提示。
            # 只影响展示层，不改执行逻辑；清单来自数据里的真实道路。
            _given_road, _unknown_ids, _road_ids = False, [], []
            try:
                _ids = set(str(_rid).lower() for _rid, _ in self._list_roads())
                _road_ids = sorted(_ids)
                # 先把 metr- 前缀抹掉再抽数字，否则 (?<![\d-]) 会把
                # 「METR-717462」里的编号当成"前面跟着连字符"而漏掉。
                _qn = re.sub(r"metr-", "", (question or "").lower())
                for _tok in re.findall(r"(?<![\d-])(\d{5,6})(?![\d-])", _qn):
                    if ("metr-%s" % _tok) in _ids or _tok in _ids:
                        _given_road = True
                    else:
                        _unknown_ids.append(_tok)
            except Exception:
                _given_road, _unknown_ids = False, []
            if _unknown_ids:
                _sample = "、".join(x.replace("metr-", "") for x in _road_ids[:4])
                extra += ("（编号 %s 不在可查的 %d 条道路里；可用的是 %s 等。"
                          "你在看板 /dashboard 可以看到全部 %d 条。）" %
                          (", ".join(_unknown_ids[:2]), len(_road_ids),
                           _sample, len(_road_ids)))
            if _unknown_ids and not _given_road:
                # 编号这件事已经解释清楚，再说「还缺编号」就是自相矛盾。
                _given_road = True
            for _m in missing[:4]:
                _k = str(_m).strip(); _low = _k.lower()
                if _given_road and _low in ("road_id", "sensor_id"):
                    continue
                if _low in _FIELD_HINT:
                    _shown.append(_FIELD_HINT[_low])
                elif any(_t in _k for _t in ("口径", "时刻", "时段", "范围", "确认")):
                    _shown.append(_k)
            if _shown:
                extra += "还缺：" + "、".join(_shown[:2]) + "。"
        # 2026-11-24：规划失败只报本轮状态，不附带任何预录的「相近问法」
        # 业务推荐。那些 Chicago 例句是固定话术，会把因果/链接问句引向
        # 不相干的事故统计，属于用户要求删净的固定答复。
        # 2026-12-14 R9：尾句按场景分写。原先一律「请把对象或动作说具体一点，
        # 或原句重试一次」——三种情况都被塞同一句话，问题有三处：
        #   ① hard_guard（硬越界）说「重试一次」是错话：同一句重试结果不变；
        #   ② invalid_*（参数越界）也一样，该说的是「换成范围内的值」；
        #   ③ 真有候选时该说「直接说其中一个方向」，比「说具体一点」可操作。
        # 只改尾句，不改 why / extra / 结果结构，判据（禁用词、候选 label）不受影响。
        if _code == "hard_guard":
            # why 已经说了「超出这套交通数据能回答的范围」，尾句不再重复同一句，
            # 只把"重试没用"和"什么样的问法会真执行"说清楚。
            _next = ("原句重试结果一样；换成道路、时段、拥堵对比这类问法，"
                     "才会真的执行查询。")
        elif _code.startswith("invalid_"):
            _next = ("把条件换成范围内的值再说一次就行——"
                     "原句原样重试不会得到不同结果。")
        elif missing:
            _next = "补上缺的条件，我就能直接算。"
        elif candidates:
            _next = "直接说其中一个方向，或者把对象（道路/日期/时段）说具体一点。"
        else:
            _next = ("把想看的对象（城市、道路或日期）和指标分开说清楚就行，"
                     "比如「2012-05-01 的均速」或「哪条路最堵」。")
        ans = ("我读到你问的是「%s」，但目前还不能可靠确定该怎么执行：%s。%s"
               "为避免拿错数据，本轮不执行任何查询、也不给出业务答案。%s" %
               (question or "", why, extra, _next))
        res = {"kind": "intent_clarify", "needs_user": True,
               "error": error,
               "question": question, "plan": plan,
               "nearby_options": [],
               "_trace": {"tool": "intent_planner", "kind": "intent_clarify",
                          "query_executed": False,
                          "data_version": self.ds.version,
                          "computed_at": datetime.now(timezone.utc).isoformat()}}
        return ans, res

    def _query_clarification(self, question, lang, missing_field):
        prompts = {
            "date": ("你说的是哪一天？请补上日期，例如 YYYY-MM-DD。",
                     "Which date do you mean? Please give a date, for example YYYY-MM-DD.",
                     "Bạn muốn xem ngày nào? Hãy nhập ngày theo dạng YYYY-MM-DD."),
            "road": ("你想查哪条路？请补上道路名称或传感器编号。",
                     "Which road do you mean? Please provide a road name or sensor ID.",
                     "Bạn muốn xem đường nào? Hãy cho biết tên đường hoặc mã cảm biến."),
            "metric": ("你想看哪些路最堵、几点最堵，还是看一张拥堵热力图？要查某条路或某一天，也可以直接补上路名或日期。",
                       "Would you like to see the most congested roads, peak hours, or a heatmap? You can also give a road name or date.",
                       "Bạn muốn xem đường ùn tắc nhất, giờ cao điểm hay bản đồ nhiệt? Bạn cũng có thể nhập tên đường hoặc ngày."),
        }
        answer = prompts[missing_field][{"en": 1, "vi": 2}.get(lang, 0)]
        _, result = self._intent_clarify_answer(
            question, {"code": "missing_" + missing_field, "message": answer})
        if missing_field == "metric":
            result["suggestions"] = ["哪条路绝对最堵？", "早高峰一般是几点最堵？",
                                     "给我一张图显示哪条路哪个时段最堵"]
        return {"tool": "general", "params": {}, "answer": answer, "result": result,
                "trace": result["_trace"], "via": "deterministic-guard",
                "synth_via": "deterministic"}

    def _source_answer(self):
        """数据出处元问题：正面说明「数据是哪来的」，全部字段实算、带 _trace。

        复用 describe_data() 的实算画像，不写死数据集名 / 年份 / 记录数，
        换数据源自动跟着变。以前这类问句被兜底成能力清单，等于没回答。
        """
        start, end, n_days = self._date_range
        meta = self.ds.meta or {}
        desc = self.describe_data()
        chi = self._chicago_scope_facts()
        res = {
            "kind": "dataset_source",
            "source": self.ds.source,
            "version": self.ds.version,
            "city": self.ds.city,
            "region": meta.get("region") or self.ds.city,
            "records": len(self.ds.records),
            "roads": len(self._roads),
            "start": start, "end": end, "n_days": n_days,
            "years": self._years,
            "slot_minutes": self.ds.slot_minutes,
            "static_historical": bool(self._historical),
            "realtime_available": False,
            "description": desc,
            "additional_datasets": ({"chicago": chi} if chi.get("available") else {}),
            "not_included": ["持续实时更新"],
            "_trace": {"tool": "general", "kind": "dataset_source",
                       "data_version": self.ds.version,
                       "data_source": self.ds.source,
                       "computed_at": datetime.now(timezone.utc).isoformat()},
        }
        lines = [
            "你问的是数据出处，正面答：当前加载的是 %s（版本 %s），"
            "%s ~ %s 的静态历史观测，共 %d 天 / %d 条记录 / %d 条道路（传感器），"
            "时间槽 %d 分钟。" %
            (self.ds.source, self.ds.version, start, end, n_days,
             len(self.ds.records), len(self._roads), self.ds.slot_minutes),
            "",
            "下面是这份数据的实算画像（口径、时区、抽样、缺失处理都写清楚，不是我编的）：",
            desc,
            "",
            ("另外还接入芝加哥数据：事故与施工许可可按条件统计、筛选和地图标注，"
             "另有 %s 单日速度切片。事故是本地 %s 条导出切片，非全量、非随机样本；"
             "事故填报成因不等于拥堵成因，许可也不等于实际正在施工。" %
             (chi.get("speed_date") or "2023-06-13", chi.get("crashes_rows") or "—"))
            if chi.get("available") else "",
            "",
            "结论限于上述观测时段和道路范围。",
            "想看具体数字，直接问「W1 比 W0 哪条路恶化最严重」，或点页面上的示例问题。",
        ]
        return "\n".join(lines), res

    # ---------- 对外入口 ----------
    # ---------- 对话层：先接住人话，再谈边界 ----------
    def _chat_answer(self, question, kind, route, lang="zh", pregenerated=None):
        """把「寒暄 / 理解确认 / 自我介绍 / 感谢 / 反馈 / 追问 / 闲聊」当对话处理。

        之前这些话全被塞进一张「我不能回答所有问题」的能力清单，用户看到的是
        「它连我说话都听不懂」；再后来改成确定性模板，仍是固定回答。
        现在是两条如实标注的生成路径：
          - 模型可用：messages 列表（system 实算事实 + 多轮记忆 + 本轮问句）
            交给交大大模型自由生成，不是套模板、不是检索答案库；
          - 规则调度版（--no-llm）或调用失败：确定性模板 / fallback，如实标注。
        模型只组织语言，不接触原始数据、不计算、不编上下文之外的数字。
        模型身份问句（kind=model）永远走实算，不许模型自己编。
        返回结构化 result，带三语字段与 _trace；前端不重复渲染主回复。
        """
        q = (question or "").strip()
        start, end, _ = self._date_range
        scope = "%s ~ %s" % (start, end)
        source = self.ds.source
        rt = self.runtime or {}
        llm_usable = self._llm_enabled()
        last = self._last_get()

        R = {
            "understand": {
                "zh": "能。我读到的是「%s」——你是在确认我有没有听懂，不是要查路况。\n"
                      "听懂了：这类话我可以直接回，不用先甩一张能力清单。要算数据，给我一个 %s 范围内的问题就行。\n"
                      "有一点说清楚：这个页面按写好的规则回话、没有启用生成式模型，我只按已加载的数据答，不自由发挥、也不编实时数据。" % (q, scope),
                "en": "Yes. I read \"%s\" — you're checking whether I follow you, not asking for traffic figures.\n"
                      "I do. I can answer this kind of message directly instead of throwing a capability list at you. For numbers, give me a question inside %s.\n"
                      "One caveat: this page replies by written rules with no generative model enabled, so I stick to the loaded data." % (q, scope),
                "vi": "Có. Tôi đọc được \"%s\" — bạn đang kiểm tra tôi có hiểu bạn không, chứ không hỏi số liệu.\n"
                      "Tôi hiểu và có thể trả lời trực tiếp thay vì ném danh sách năng lực. Muốn có số liệu, hãy hỏi trong phạm vi %s.\n"
                      "Lưu ý: trang này trả lời theo quy tắc, không bật mô hình sinh, nên tôi chỉ dùng dữ liệu đã nạp." % (q, scope),
            },
            "greeting": {
                "zh": "你好，我在。想聊两句还是查路况都行——查数据的话给我一个具体问题，比如「W1 比 W0 哪条路恶化最严重？」",
                "en": "Hi, I'm here. We can just talk, or you can ask for an analysis — e.g. \"Which road deteriorated most from W0 to W1?\"",
                "vi": "Xin chào, tôi ở đây. Có thể trò chuyện hoặc hỏi phân tích — ví dụ \"Tuyến nào xấu đi nhiều nhất từ W0 đến W1?\"",
            },
            "identity": {
                "zh": "我是这个课程项目里的拥堵研判助手，带的是一份 %s 静态历史数据（%s）。\n"
                      "分析类问题我会调工具算，每个数字都能回指到工具参数和样本量；闲聊和追问我也能接，但不会编数据。\n"
                      "这个页面按写好的规则回话，没有启用生成式模型。" % (source, scope),
                "en": "I'm the congestion-analysis assistant built for this course project, working on one static historical dataset (%s, %s).\n"
                      "Analysis questions go through real tools, and every number can be traced back to tool parameters and sample sizes. I can also chat, but I won't invent data.\n"
                      "This page replies by written rules; no generative model is enabled." % (source, scope),
                "vi": "Tôi là trợ lý phân tích ùn tắc của đồ án này, dùng một bộ dữ liệu lịch sử tĩnh (%s, %s).\n"
                      "Câu hỏi phân tích được chạy qua công cụ thật, mọi con số đều truy vết được. Tôi cũng có thể trò chuyện, nhưng không bịa số liệu.\n"
                      "Trang này trả lời theo quy tắc, không bật mô hình sinh." % (source, scope),
            },
            "model": {  # 默认值；下面按 runtime 实算覆盖，绝不让模型自己编
                "zh": "模型状态见下方实算结果。",
                "en": "See the measured model status below.",
                "vi": "Xem trạng thái mô hình được đo trực tiếp ở dưới.",
            },
            "thanks": {
                "zh": "不客气。还想看哪段路况，直接说。",
                "en": "You're welcome. Ask whenever you want to look at another road or time window.",
                "vi": "Không có gì. Cần xem thêm tuyến hay khung giờ nào, cứ hỏi tiếp.",
            },
            "feedback": {
                "zh": "收到。之前那样「问一句话甩一张能力清单」确实不像对话，我把兜底改了：现在能接住闲聊、确认和追问，查不了的数据仍会明说，不会拿不相关结果凑答案。\n你可以再问我一句试试。",
                "en": "Noted. Replying to a simple question with a capability dump wasn't much of a conversation — I've changed the fallback: small talk, confirmation and follow-ups now get a real reply, while out-of-scope data requests are still refused honestly.\nTry me again.",
                "vi": "Đã ghi nhận. Việc trả lời một câu hỏi đơn giản bằng cả danh sách năng lực quả thực không giống hội thoại — tôi đã đổi: chào hỏi, xác nhận và câu hỏi tiếp theo đều được trả lời tự nhiên, còn yêu cầu ngoài dữ liệu vẫn bị từ chối rõ ràng.\nBạn thử hỏi lại nhé.",
            },
            "followup": {
                "zh": "接着上一条说。",
                "en": "Picking up from the previous answer.",
                "vi": "Tiếp nối câu trả lời trước.",
            },
            "chitchat": {
                "zh": "这句我没有对应的数据或工具，就不硬编了。\n不过对话我能接：想聊这个项目的口径、能查什么，或者直接问一句路况都行。",
                "en": "I don't have data or a tool for that one, so I won't make something up.\nBut we can still talk — about how this project defines its metrics, what it can look up, or a concrete traffic question.",
                "vi": "Câu này không có dữ liệu hay công cụ tương ứng, nên tôi không bịa.\nNhưng vẫn có thể trò chuyện: về cách dự án định nghĩa chỉ số, phạm vi tra cứu, hoặc một câu hỏi giao thông cụ thể.",
            },
        }
        replies = dict(R.get(kind) or R["chitchat"])

        # 「你现在是什么模型」必须由 runtime 实算正面回答：不能让 LLM 自由编，
        # 也不能含糊带过。三种运行形态各说各的真实状态。
        if kind == "model":
            mode = rt.get("mode")
            mdl = rt.get("model") or "—"
            if mode == "offline-demo":
                replies = {
                    "zh": "你现在看的这一页是离线静态样张，只是回放之前跑出来的真实结果；这一页没有运行任何模型，也不会现场回答问题。\n"
                          "能真对话的是你自己电脑上双击 start.bat 打开的那个页面，两个不是一回事。",
                    "en": "This page is an offline static sample: it replays recorded real results, runs no model at all and cannot reply live. "
                          "The version you open with start.bat on your own computer is a different thing.",
                    "vi": "Trang bạn đang xem là bản mẫu tĩnh ngoại tuyến: chỉ phát lại kết quả thật đã ghi, không chạy mô hình nào và không trả lời trực tiếp. "
                          "Bản mở bằng start.bat trên máy bạn là một bản khác hẳn.",
                }
            elif rt.get("llm"):
                pub = bool(rt.get("public"))
                replies = {
                    "zh": (("是。你现在打开的这个网页，闲聊和追问由 %s 现场一句一句写出来，"
                            "同一句换个说法也会得到不一样的回答；它不参与计算，"
                            "查数据的数字仍由程序按真实观测当场算出来。\n"
                            "容易混的一点：你自己电脑上双击 start.bat 打开的是另一个独立运行的版本，"
                            "两边状态不互通；这个网页能自由聊天，是因为网站后台放了钥匙。" % mdl)
                           if pub else
                           ("是。你现在用的这份，闲聊和追问由 %s 现场一句一句写出来，"
                            "同一句换个说法也会得到不一样的回答；它不参与计算，"
                            "查数据的数字仍由程序按真实观测当场算出来。\n"
                            "这份跑在你自己电脑上，钥匙来自本机的配置文件；"
                            "放到公网上的那个网页是另一个独立运行的地方，要单独放钥匙才会这样。" % mdl)),
                    "en": ("Yes. On this page, chat and follow-ups are written live by %s, one turn at a time, "
                           "so rephrasing a question gives a different reply. It does not take part in the computation: "
                           "traffic figures are still computed from the observations by the program.\n"
                           "The website and the version on your own computer run separately and each reads its own key, "
                           "so switching one does not change the other." % mdl),
                    "vi": ("Có. Trang này do %s viết từng lượt, nên đổi cách hỏi sẽ nhận được câu trả lời khác; "
                           "mô hình không tham gia tính toán, số liệu giao thông vẫn do chương trình tính trực tiếp từ quan sát.\n"
                           "Trang web và bản chạy trên máy của bạn hoạt động riêng, mỗi bên đọc khóa riêng, "
                           "bật bên này không làm đổi bên kia." % mdl),
                }
            else:
                pub = bool(rt.get("public"))
                if pub:
                    tail_zh = ("容易混的是你自己电脑上双击 start.bat 打开的那个版本——那是另一个独立运行的地方，"
                               "那份会自由聊天；这个网页放在免费空间上，默认没放校内模型的钥匙。\n"
                               "想让这个网页也能自由聊天，把钥匙文件放进网站目录再刷新一次就会自动切换；"
                               "想退回现在这样，删掉那个文件或在网站后台加个关闭标记就行，步骤写在部署卡里。")
                else:
                    tail_zh = ("你现在用的这份跑在自己电脑上，没带那把钥匙，所以是现在这样；"
                               "想开就在启动时别加那个「不用大模型」的参数，钥匙用本机配置文件。\n"
                               "放到公网上的那个网页是另一个独立运行的地方，要单独放钥匙才会自由聊天，"
                               "步骤写在部署卡里。")
                replies = {
                    "zh": ("你现在打开的这个页面不是生成式的：聊天回复按写好的规则给，同一句话问两次基本是同一段话。\n"
                           "不过查数据是另一回事：拥堵排名、曲线、异常这些数字，都是程序按真实观测当场计算出来的，"
                           "没有预先存好的答案，这个页面也没有启用生成式模型。\n" + tail_zh),
                    "en": ("The page you have open right now is not generative: chat replies follow written rules, "
                           "so asking the same thing twice gives much the same wording.\n"
                           "Looking up traffic data is a separate matter: rankings, curves and anomalies are computed "
                           "on the spot from the real observations — there is no stored answer bank, and no generative "
                           "model is enabled on this page.\n"
                           "The website and the version on your own computer run separately and each reads its own key. "
                           "Put the key file beside the site and reload to switch; set the off marker (or remove the file) "
                           "to go back. Steps are in the deployment card."),
                    "vi": ("Trang bạn đang mở không phải bản sinh: câu trả lời trò chuyện theo quy tắc có sẵn, "
                           "hỏi lại cùng một câu thì gần như nhận lại cùng một đoạn.\n"
                           "Tra số liệu thì khác: xếp hạng, đường cong, bất thường đều được tính trực tiếp từ quan sát thật, "
                           "không có kho câu trả lời lưu sẵn, và trang này không bật mô hình sinh.\n"
                           "Trang web và bản trên máy bạn chạy riêng, mỗi bên đọc khóa riêng. Đặt tệp khóa cạnh trang web "
                           "rồi tải lại để chuyển; xoá tệp hoặc đặt dấu tắt để quay lại (xem thẻ triển khai)."),
                }

        # 追问类要接得上上一轮的真实结论；没有上下文就如实说没有，不编「我记得」
        if kind == "followup":
            # 质疑系统为什么把历史数据说成「预测」：如实承认措辞问题，讲清边界。
            # 用确定性文本，不让模型自由发挥本系统的口径（会编）。
            if "预测" in (question or "") and any(
                    k in (question or "") for k in ("历史", "为什么", "为啥", "凭什么")):
                replies["zh"] = (
                    "你说得对，这里我措辞不严谨。系统是静态历史观测，没有实时路况；"
                    "「预测」只指一个基线对照——拿历史同一时段的值当参照往后估一步，"
                    "不是真的预报未来路况，也不会联网取新数据。"
                    "你要是想看某条路在历史窗口里的变化趋势，我按历史数据给你算，措辞上我会说「历史对照」而不是「预测」。")
                replies["en"] = (
                    "You're right — my wording was loose. The system holds static historical observations, "
                    "not live traffic. What I called a 'forecast' is only a baseline comparison: "
                    "using the same historical time slot as a reference. It is not a real prediction "
                    "and fetches no live data. I'll call it a historical comparison from now on.")
                replies["vi"] = (
                    "Bạn đúng, cách tôi diễn đạt chưa chặt. Hệ thống chỉ có dữ liệu lịch sử tĩnh, "
                    "không có路况 thời gian thực. Cái tôi gọi là 'dự báo' chỉ là đường cơ sở so sánh "
                    "với cùng khung giờ lịch sử, không phải dự báo thật và không lấy dữ liệu mới.")
            elif last:
                lt = last.get("tool")
                expl = {
                    "compare_periods": "上一条的 ΔC 是 W1 与 W0 同一时段拥堵指数均值的差，量的是「比上周变坏多少」，不是绝对拥堵等级；覆盖率不足 80% 的路会被剔除。",
                    "daily_profile": "那条曲线是指定日期 0–23 点的逐小时均值，并与 W1 同小时周均对照；缺测留空、不插值。",
                    "analyze_time_slots": "时段画像是按「星期—时段」配对聚合的，去的是趋势、留的是反复出现的低速时段。",
                    "detect_anomalies": "异常刻度由 W0 的 MAD 定，中心由 W1 同时段中位数定，阈值是项目工作阈值、不是官方等级。",
                    "visualize_map": "地图用 207 个传感器的真实经纬度自绘，连线是路网距离近邻、不是真实道路几何；颜色是该小时的指数均值。",
                }.get(lt, "上一条的每个数字都能在「工具调用过程摘要」里回指到工具参数、样本量和计算时间。")
                head = last.get("answer_head") or ""
                lead = "上一轮跑的是 %s，结论是：%s\n" % (lt, head[:90])
                replies["zh"] = lead + expl + "\n想让我展开哪一步，直接指出来。"
                replies["en"] = ("The previous step was %s: %s\nFigures come from deterministic tools; "
                                 "tool parameters, sample size and compute time are in the process panel. "
                                 "Tell me which step to expand." % (lt, head[:90]))
                replies["vi"] = ("Bước trước là %s: %s\nCác con số đều từ công cụ xác định; tham số, cỡ mẫu và thời gian tính "
                                 "nằm trong bảng quá trình. Bạn muốn triển khai bước nào?" % (lt, head[:90]))
            else:
                replies["zh"] = "我这边还没有上一轮的结论（可能刚打开页面）。你想让我解释哪一条？先问一个具体问题，我再接着展开。"
                replies["en"] = "I don't have a previous answer in this session yet (the page may have just loaded). Ask a concrete question first and I'll expand on it."
                replies["vi"] = "Phiên này chưa có câu trả lời trước (có thể trang vừa tải). Hãy hỏi một câu cụ thể rồi tôi triển khai tiếp."

        # 真生成式：交给模型逐字生成，不套模板、不检索答案库。
        # 旧版这里把 prompt 当字符串传给 chat()（它只收 messages 列表），
        # 一旦启用大模型就必抛 TypeError；同时只允许 6 种固定意图，等于还是固定回答。
        # 现在：全部对话意图（开放式 open / chitchat / 追问 / 寒暄 …）都走模型，
        # 只有「什么模型」这种身份问句保留实算，避免模型自己编身份。
        gen = "deterministic"
        meta = {}
        # 质疑系统自身措辞（如「为什么都是历史数据了你还要说预测」）必须用上面的
        # 确定性解释：本系统的口径由代码说了算，不能让模型自由发挥后覆盖掉。
        _own_wording_q = _is_about_our_own_wording(q)
        if llm_usable and kind != "model" and not _own_wording_q:
            if pregenerated and str(pregenerated).strip():
                # The planner already understood this turn and wrote its chat
                # reply in the same model call. Do not pay for a second generation.
                text = str(pregenerated).strip()
                meta = {"model": getattr(self.llm, "model", None),
                        "history_turns": len(self._history() or []) // 2,
                        "lang": lang or "zh", "intent": kind,
                        "finish_reason": getattr(self.llm, "last_finish_reason", None),
                        "max_tokens": 900, "single_pass_planner_response": True}
                if (lang or "zh") == "zh":
                    replies["zh"] = text
                if (lang or "zh") in ("en", "vi"):
                    replies[lang] = text
                gen = "llm"
            else:
                try:
                    text, meta = self._generative_reply(q, kind, lang or "zh")
                    # 中文正文始终用中文；越语/英语正文用目标语言（已在 _generative_reply 内校验），
                    # 其余语种留第 1500 行的确定性兜底译文，绝不把越语/英语界面的中文塞进 replies[lang]。
                    if (lang or "zh") == "zh":
                        replies["zh"] = text
                    if (lang or "zh") in ("en", "vi"):
                        replies[lang] = text
                    gen = "llm"
                except Exception as e:
                    gen = "fallback"
                    meta = {"error": type(e).__name__}
                    # 只记可判定的故障类别，不记可能含密钥的原始报文。
                    _es = str(e)
                    meta["fault_hint"] = (
                        "429" if "429" in _es else
                        "timeout" if ("timeout" in _es.lower() or "timed out" in _es.lower()) else
                        "json" if ("json" in _es.lower() or "parse" in _es.lower()) else
                        "unknown")
        can_do = {
            "zh": ["查周度恶化、时段画像、异常尖峰与短时预测基线",
                   "画道路 × 24 小时热力图、真实经纬度路况地图",
                   "查指定日期曲线、单路全景档案，或接着上一轮追问"],
            "en": ["Weekly deterioration, time-slot profiling, anomaly spikes and forecast baselines",
                   "Road × 24-hour heatmap and a real-coordinate road-network map",
                   "A single-day curve, a full single-road dossier, or a follow-up on the last answer"],
            "vi": ["Suy giảm theo tuần, khung giờ, bất thường và dự báo baseline",
                   "Bản đồ nhiệt tuyến × 24 giờ và bản đồ mạng lưới tọa độ thật",
                   "Đường cong một ngày, hồ sơ một tuyến, hoặc hỏi tiếp câu trả lời trước"],
        }
        sug = (self.suggestions or [])[:4] or ["W1 比 W0 哪条路恶化最严重？"]
        mdl_name = meta.get("model") or (rt.get("model") or "交大大模型")
        note = {
            "zh": ("这段由 %s 当场逐字生成，带 %d 轮对话记忆；只组织语言，"
                   "不含上下文之外的数据结论，数字仍由确定性工具计算。" %
                   (mdl_name, meta.get("history_turns", 0))
                   if gen == "llm" else
                   "大模型调用失败，本轮如实降级为规则回应（不是生成式回答）。"
                   if gen == "fallback" else
                   "这个页面按写好的规则回话，没有启用生成式模型；查数据的数字仍由程序当场计算。"),
            "en": ("Generated turn by turn by %s with %d turns of chat memory; it only shapes the wording, "
                   "no data claims beyond the supplied facts, and all figures come from deterministic tools." %
                   (mdl_name, meta.get("history_turns", 0))
                   if gen == "llm" else
                   "The LLM call failed, so this turn honestly fell back to a rule-based reply."
                   if gen == "fallback" else
                   "This page replies by written rules with no generative model enabled; traffic figures are still computed on the spot."),
            "vi": ("%s sinh từng lượt với %d lượt nhớ hội thoại; chỉ tạo cách diễn đạt, "
                   "không có kết luận số liệu ngoài dữ kiện đã cho, mọi con số do công cụ xác định." %
                   (mdl_name, meta.get("history_turns", 0))
                   if gen == "llm" else
                   "Gọi LLM thất bại, lượt này chuyển sang trả lời theo quy tắc (không phải câu sinh)."
                   if gen == "fallback" else
                   "Trang này trả lời theo quy tắc, không bật mô hình sinh; số liệu vẫn được tính trực tiếp."),
        }
        res = {
            "kind": "conversation",
            "intent": kind,
            "heard": q,
            "reply": replies["zh"],
            "reply_i18n": replies,
            "title_i18n": {"zh": "对话", "en": "Conversation", "vi": "Hội thoại"},
            "understood_i18n": {
                "zh": "我读到的是：" + q, "en": "I read: " + q, "vi": "Tôi đọc được: " + q},
            "can_do": can_do["zh"],
            "can_do_i18n": can_do,
            "suggestions": sug,
            "last": ({"tool": last.get("tool"),
                      "answer_head": (last.get("answer_head") or "")[:90]}
                     if last else None),
            "generated_by": gen,
            "generative": gen == "llm",
            "llm": meta,
            "lang": lang or "zh",
            "note_i18n": note,
            "_trace": {
                "tool": "general", "kind": "conversation", "intent": kind,
                "generated_by": gen, "has_context": bool(last),
                "llm_model": meta.get("model"),
                "history_turns": meta.get("history_turns", 0),
                "lang": lang or "zh",
                "data_version": self.ds.version,
                "computed_at": datetime.now(timezone.utc).isoformat(),
            },
        }
        # 2026-12-13 R1：展示按 lang 出文；memory 固定中文（上方 _push_chat / reply
        # 仍用 replies["zh"]），避免跨语言会话历史混合、污染指代解析。
        _display = replies.get(lang) or replies.get("en") or replies["zh"]
        return _display, res

    def _fire_exec(self, res, tool, question):
        cb = getattr(self._local, "on_exec", None)
        if cb:
            try:
                cb(res, tool, question)
            except Exception:
                pass  # 存储失败不能拖垮回答本身

    def answer(self, question, _composite=True, lang=None, fast=False, on_exec=None,
               session_id=None, road_context=None, action_context=None, action_executor=None,
               lang_mode="auto"):
        args = (question, _composite, lang, fast, on_exec, session_id, road_context,
                action_context, action_executor, lang_mode)
        with self.session_turn(session_id):
            return self._answer_locked(*args)

    @contextmanager
    def session_turn(self, session_id):
        """One owner for web context, query, result ID assignment and commit."""
        if not hasattr(self, "_session_store") or getattr(self._local, "in_turn", False):
            yield
            return
        sid = str(session_id or "").strip() or self._DEFAULT_SESSION
        store = self._session_store
        with store.turn(sid):
            if store.enabled:
                data = store.load(sid)
                if data:
                    with self._chat_lock:
                        for field, cache in (("last", self._last), ("focus", self._ctx_focus),
                                             ("history", self._chat_history)):
                            if data.get(field) is None:
                                cache.pop(sid, None)
                            else:
                                cache[sid] = data[field]
                    self._restored_sessions.add(sid)
            self._local.in_turn = True
            try:
                yield
            finally:
                self._local.in_turn = False
            self._persist_session(sid)

    def _answer_locked(self, question, _composite=True, lang=None, fast=False, on_exec=None,
               session_id=None, road_context=None, action_context=None, action_executor=None,
               lang_mode="auto"):
        """对外入口：跑完一次回答后记下真实结论，供下一轮追问接得上。

        session_id：Web 外壳传来的会话标识（浏览器标签/设备级）。
        不传则用 default，保证命令行、回归测试与老客户端行为逐字不变。
        复合任务内部用 _composite=False 递归，不会污染上下文。
        lang 为界面语言。lang_mode 为 manual 时，用户手动选择的语言优先于自动检测。
        fast=True：跳过生成式合成，用确定性摘要立即返回（工具数字已算好）。
        实测（2026-11-17）：工具执行中位数 45ms，回答合成中位数 21.4s，
        故 fast 模式能让用户先看到数字/图表/来源，解释再异步补上。
        """
        # 会话 ID 写入线程本地：本线程这一轮所有访问器都按它隔离。
        # 用 try/finally 恢复，避免嵌套递归调用污染外层会话。
        _prev_sid = getattr(self._local, "session_id", None)
        self._set_session(session_id)
        self._local.action_context = action_context
        self._local.action_executor = action_executor
        # Pasted queries can include a quotation pair around the whole utterance.
        routing_question = question.strip()
        for opening, closing in (("“", "”"), ("「", "」"), ("‘", "’"), ('"', '"')):
            if (len(routing_question) >= 2 and routing_question.startswith(opening)
                    and routing_question.endswith(closing)
                    and closing not in routing_question[1:-1]):
                routing_question = routing_question[1:-1].strip()
                break
        ui_lang = lang if lang in ("zh", "en", "vi") else "zh"
        lang_mode = "manual" if lang_mode == "manual" else "auto"
        lang, lang_source = _resolve_answer_lang(routing_question, ui_lang, lang_mode)
        language_context = {"ui_lang": ui_lang, "lang_mode": lang_mode,
                            "lang_source": lang_source, "answer_lang": lang}
        prior_language = {k: getattr(self._local, k, None) for k in language_context}
        for key, value in language_context.items():
            setattr(self._local, key, value)
        try:
            missing_required = (self.ds.source == "METR-LA" and not self._llm_enabled()
                                and os.getenv("REQUIRE_MODEL") == "1")
            # Keep established offline clarification and knowledge flows. Route
            # memory and constrained time requests through guarded recovery.
            guarded_offline = False
            if missing_required and _composite:
                from engine import day_constraints, query_scope
                bounds = query_scope.extract(routing_question)
                guarded_offline = bool(self._signals(routing_question).get("memory_ask")
                                       or bounds.relative or bounds.hours or bounds.weekdays
                                       or bounds.start != bounds.end
                                       or day_constraints.explicit_day_order(routing_question))
            use_unified = (_composite and (self._llm_enabled() or guarded_offline) and
                           os.environ.get("UNIFIED_GRAPH", "1").strip() != "0")
            if use_unified:
                self._local.on_exec = on_exec
                try:
                    from engine.unified_graph import run_unified
                    out = run_unified(self, routing_question, lang, road_context)
                finally:
                    self._local.on_exec = None
            else:
                out = self._answer_once(routing_question, _composite, lang, fast, on_exec, road_context)
            if isinstance(out, dict):
                _trj = out.get("trace")
                if not isinstance(_trj, dict): _trj = {}; out["trace"] = _trj
                _trj.setdefault("model_judged", False)
            # 2026-12-13 第三批：前置守门的提前 return 绕过了 _answer_once
            # 末尾的三阶段状态归一化，诊断包里 trace.lang 会是 null。
            # 只对缺失字段补写，不覆盖正常路径已算好的值。
            if isinstance(out, dict):
                _tr = out.get("trace")
                if not isinstance(_tr, dict):
                    _tr = {}
                    out["trace"] = _tr
                out.setdefault("planner_status", "fallback")
                out.setdefault(
                    "tool_status",
                    "not_run" if out.get("tool") in ("general", "capability")
                    else "ok" if out.get("result") else "failed")
                out.setdefault("synthesis_status",
                               "ok" if out.get("synth_via") == "llm" else "deterministic")
                # 2026-12-14 R14：输出层一致性兜底。现象：规划成功
                # （via=llm-intent / kind=dataset_scope / query_executed=False）
                # 却输出 planner_unavailable 分支的「这一句没能调用到模型来理解：
                # 模型接口超时…」。两次定向验证（直接调 agent 用干净历史、
                # 手动把该文案注入上一轮 assistant 历史）都没复现，
                # 所以不声称已定位根因；只保证这条自相矛盾的正文不会出现在
                # 用户眼前，命中时改写进 trace 留证。
                _hit_mm = _answer_result_mismatch(out.get("answer"), out.get("result"))
                if _hit_mm:
                    try:
                        _fa, _fr = self._capability_overview_answer(question, True)
                    except Exception:
                        _fa = None
                    out["answer"] = _fa or (
                        "这一轮没能生成解释（模型侧没有返回可用内容）。"
                        "本轮没有执行任何查询，也没有给出任何数字。")
                    _tmm = out.get("trace")
                    if not isinstance(_tmm, dict):
                        _tmm = {}
                        out["trace"] = _tmm
                    _tmm["answer_mismatch_replaced"] = {
                        "orig_head": str(_hit_mm)[:80],
                        "result_kind": (out.get("result") or {}).get("kind"),
                        "note": "正文与结果类型自相矛盾，已换成实算文本；根因未定位"}
                # Diagnose actual final text, including fallbacks, rather than the UI or plan.
                from engine.i18n_answer import localize_boundary
                localized = localize_boundary(out, lang, question, self._history, self._last_get)
                if localized:
                    out["answer"] = localized
                    if "answer" in (out.get("result") or {}):
                        out["result"]["answer"] = localized
                language = _language_trace(out.get("answer"), ui_lang, lang_mode, lang, lang_source)
                if language_switch(question) == lang and not _tr.get("fault_type"):
                    language["switch_lang"] = lang
                _tr.update(language)
                nested = (out.get("result") or {}).get("_trace")
                if isinstance(nested, dict):
                    nested.update(language)
            # Tool and boundary text is final. A second free-form generation can erase facts.
            self._remember_turn(question, out, _composite)
            return out
        finally:
            self._local.on_exec = None
            self._local.action_context = None
            self._local.action_executor = None
            self._local.session_id = _prev_sid
            for key, value in prior_language.items():
                if value is None:
                    delattr(self._local, key)
                else:
                    setattr(self._local, key, value)

    def _remember_turn(self, question, out, _composite=True):
        """2026-12-14 P0-2：轮次上下文（_last / 对话历史）的唯一落点。

        线上 12 轮 T10→T11 的现象：用户明确给了 05-13~05-19，热力图请求由
        前置规则直接 return（当时还硬编码 W1），于是 `_last` 停在更早的 T4；
        下一轮追问读到的链接与传感器是 T4 的，看似有据、其实过期。
        根因不是「结果没存」（result store 里有 T10 的 result_id），而是
        「写上下文的代码在函数末尾，六条前置规则在中段就 return 了」。

        因此写入上移到外层包装 _answer_once：前置规则、模型路径、复合路径
        全部经过这里。语义与原实现保持一致：
        - 只有 tool 不在 (general, capability) 时才覆盖「最近一次数据结果」；
        - 对话历史照记（原实现也是对所有 tool 记）。
        """
        if not isinstance(out, dict) or not _composite:
            return
        _tool = out.get("tool")
        result = out.get("result") or {}
        prior=self._last_get()
        snapshots=out.pop("_snapshots",prior.get("snapshots",[]))
        if result.get("kind") == "road_clarify" and prior.get("tool") == "weekly_diagnosis":
            self._last_set(dict(prior, road_unresolved=True))
        if "_pending_scope" in out:
            self._last_set(dict(prior,pending_scope=out.pop("_pending_scope"),pending_reason=out.pop("_pending_reason",None)))
        elif out.get("via")=="structured-turn" and _tool=="general":
            # A comparison may start from an earlier snapshot. Its displayed
            # handle is a read-only reference, not a change to the active query.
            self._last_set(dict(prior, snapshots=snapshots, pending_scope=None, pending_reason=None,
                                displayed_result_id=out.get("result_id"),
                                projection=result if result.get("compared_scopes") else None,
                                linked_pair=result["parents"] if result.get("compared_scopes") else prior.get("linked_pair")))
        if _tool in ("general", "capability") and out.get("via") != "conversation":
            previous = self._last_get()
            if (result.get("kind") == "result_analysis" and result.get("view")
                    and previous.get("result_id") == result.get("source_result_id")):
                previous = dict(previous, last_read={k:result[k] for k in ("view","op","positions")})
                previous.pop("hour_focus",None)
                if result["view"]=="hours" and result["op"] in ("pick","min","max") and len(result.get("items") or [])==1:
                    item = result["items"][0]
                    hour = int(item["label"].split(":")[0])
                    previous["hour_focus"] = dict(hour=hour,mean_mph=item["value"],n_valid=item["n_valid"])
                self._last_set(previous)
            if result.get("kind") == "knowledge":
                previous = dict(previous, knowledge_sources=result.get("sources", []))
                self._last_set(previous)
            if result.get("kind") == "realtime_unavailable":
                previous = dict(previous, realtime_unavailable=True)
                self._last_set(previous)
            if result.get("speed_draft") or previous.get("speed_draft"):
                previous = dict(previous, speed_draft=result.get("speed_draft"))
                self._last_set(previous)
            draft = result.get("road_search")
            pending_day = result.get("pending_day")
            pending_map = result.get("pending_map") or (previous.get("pending_map") if result.get("kind")=="knowledge" else False)
            if pending_map or previous.get("pending_map") or draft or pending_day or previous.get("road_search") or previous.get("pending_day"):
                self._last_set(dict(previous, road_search=draft, pending_day=pending_day, pending_map=bool(pending_map)))
        if (_tool == "weekly_diagnosis" and result.get("preview")
                and prior.get("tool") == "weekly_diagnosis" and not result.get("needs_user")):
            # The UI displays the temporary card. Keep the active card and its
            # filters, answer, and source handle together across repeated previews.
            active = prior.get("active_result_id") or prior.get("result_id")
            self._last_set(dict(
                prior, result_id=active, active_result_id=active,
                displayed_result_id=out.get("result_id"),
                displayed_effective_params=self._effective_params(out),
            ))
        elif _tool not in ("general", "capability") and not result.get("needs_user"):
            ans = " ".join((out.get("answer") or "").split())
            _res_scope = out.get("result") or {}
            _rec = {"tool": _tool, "answer_head": ans[:160], "snapshots":snapshots,
                    "linked_pair": prior.get("linked_pair") if snapshots else None,
                    "result": _res_scope,
                    "effective_params": self._effective_params(out)}
            # 2026-12-19：把 scope 提到顶层，供"你有没有上下文"元问题实算报出。
            # 只从本轮真实结果取，缺的留空，绝不编。
            for _k in ("date", "date_from", "date_to", "road", "sensor_id", "hour", "kind"):
                if _res_scope.get(_k) is not None:
                    _rec[_k] = _res_scope[_k]
            if _res_scope.get("kind") == "observed_speed":
                last = self._last_get() or {}
                prior = last.get("result") or {}
                if prior.get("kind")=="observed_speed" and not last.get("realtime_unavailable"):
                    _rec["prior_mean"] = {k:prior.get(k) for k in ("date","scope_label","mean_mph","n_valid")}
                    _rec["prior_mean"]["result_id"] = last.get("result_id")
                    focus = last.get("hour_focus")
                    if focus and list(_res_scope.get("hours_filter") or [])==[focus["hour"],focus["hour"]+1]:
                        label = prior["scope_label"].split(" · ")[0] + f" · {focus['hour']:02d}:00"
                        _rec["prior_mean"].update(focus,scope_label=label)
            if _res_scope.get("analysis"):
                _rec["last_read"] = {k:_res_scope["analysis"][k] for k in ("view","op","positions")}
            _rid = out.get("result_id")
            if _rid:
                _rec["result_id"] = _rid
                if _tool == "weekly_diagnosis":
                    _rec["active_result_id"] = _rid
            self._last_set(_rec)
        if self._llm_enabled() and not result.get("needs_user"):
            from engine.reply_state import MAX_TEXT, descriptor
            answer = str(out.get("answer") or "").strip()
            if answer:
                self._push_chat(question, answer[:MAX_TEXT], descriptor(out))

    def _unified_trace(self, out, validated, execution="model-plan"):
        """Attach one planning record without hiding the actual execution path."""
        if not isinstance(out, dict):
            return out
        trace = out.get("trace")
        if not isinstance(trace, dict):
            trace = {}
            out["trace"] = trace
        result = out.get("result")
        trace.update({"intent_plan": validated, "model_judged": True,
                      "planner_status": "ok", "unified_execution": execution})
        if isinstance(result, dict):
            result["_trace"] = dict(trace)
        route = out.get("route")
        if isinstance(route, dict):
            route["intent_plan"] = validated
        out["planner_status"] = "ok"
        return out

    def _unified_dispatch(self, state):
        """Single dispatch target called by LangGraph's execute node."""
        question = state["question"]
        lang = state.get("lang") or "zh"
        sig = state.get("signals") or {}
        error = state.get("error") or {}
        plan = state.get("plan")
        if error.get("code") == "planner_unavailable":
            fault = error.get("fault_type") or "model_error"
            # This is a post-failure fallback, never a pre-model semantic route.
            # The trace keeps model_judged=false and the precise fault category.
            from engine import action_plan, direct_queries
            fallback = (self._chat_download(question, lang)
                        if knowledge.explicit_chat_export(question) else None)
            if knowledge.export_help(question):
                fallback = self._unified_dispatch(dict(state, error=None, validated={"intent_type":"export_help"}))
            if fallback is None and "incident" in knowledge.search(question):
                try:
                    fallback = knowledge.answer(question, lang=lang,
                                                last=self._last_get(), llm=self.llm)
                except Exception:
                    fallback = None
            executor = getattr(self._local, "action_executor", None)
            context = getattr(self._local, "action_context", None)
            # Stored-result operations are not new queries. They must be tried
            # before direct_queries, whose map fallback would otherwise create
            # a fresh W1 map and overwrite the very result being referenced.
            if fallback is None and executor and context and state["scope"].can_replay() and action_plan.should_handle(question, context):
                try:
                    fallback = executor(question, context)
                except Exception:
                    fallback = None
            if fallback is None and sig.get("memory_ask"):
                try:
                    ans, res = self._memory_answer(question)
                    fallback = {"tool": "general", "answer": ans, "result": res,
                                "trace": res["_trace"], "via": "memory-fallback",
                                "synth_via": "deterministic"}
                except Exception:
                    fallback = None
            # LA-only region availability is a hard fact, not a generic missing
            # observation. Keep it on post-failure fallback too, with the model
            # failure still disclosed in the trace.
            if fallback is None and self.ds.source == "METR-LA" and (
                    sig.get("region_out") or
                    (sig.get("chicago_word") and "chicago_query" not in self.tool_catalog)):
                labels = {"zh": "当前站点只接入洛杉矶历史路况，所问地区暂无数据。",
                          "en": "Only historical Los Angeles data is available for this site.",
                          "vi": "Trang này chỉ có dữ liệu lịch sử của Los Angeles."}
                fallback = {
                    "tool": "capability", "answer": labels.get(lang, labels["zh"]),
                    "result": {"kind": "region_unavailable", "query_executed": False},
                    "trace": {"query_executed": False, "scope": "METR-LA"},
                    "via": "scope-guard-fallback", "synth_via": "deterministic"}
            # Only bounded state transitions and scope guards are safe after a failed
            # model request. Never start a fresh default-window ranking or curve.
            from engine import day_constraints
            if fallback is None:
                scope = state["scope"]
                guarded = bool(day_constraints.explicit_day_order(question) or scope.hours
                               or scope.problem({"tool": None}))
                try:
                    fallback = direct_queries.resolve(self, question, sig, lang,
                                                      state.get("road_context"), safe_only=True,
                                                      boundary_only=guarded)
                except Exception:
                    fallback = None
            if fallback:
                fallback.setdefault("trace", {})["model_judged"] = False
                fallback["trace"]["model_unavailable_fallback"] = fault
                fallback["trace"]["fault_type"] = fault
                fallback["planner_status"] = "failed"
                result = fallback.get("result")
                if isinstance(result, dict) and isinstance(result.get("_trace"), dict):
                    result["_trace"].update(fallback["trace"])
                return fallback
            message = {"zh": "模型暂时无法完成问题理解，请稍后重试同一句。",
                       "en": "The language model is temporarily unavailable. Please retry the same question.",
                       "vi": "Mô hình tạm thởi không khả dụng. Vui lòng thử lại câu hỏi."}
            return {"tool": "general", "answer": message.get(lang, message["zh"]),
                    "via": "model_unavailable", "result": {"kind": "model_unavailable"},
                    "trace": {"model_judged": False, "fault_type": fault,
                              "query_executed": False},
                    "planner_status": "failed", "tool_status": "not_run",
                    "synthesis_status": "not_run"}
        validated = state.get("validated")
        if error or not validated:
            ans, res = self._intent_clarify_answer(question, error or {
                "code": "invalid_plan", "message": "模型没有返回可执行的结构化计划"}, plan)
            res["_trace"]["planner_status"] = "failed"
            return {"tool": "general", "params": {}, "answer": ans, "result": res,
                    "trace": res["_trace"], "via": "intent-guard",
                    "route": {"tool": "general", "params": {}, "via": "intent-guard"},
                    "synth_via": "deterministic", "planner_status": "failed"}
        intent = validated.get("intent_type")
        # Region availability is a hard fact check after model planning. Apply
        # it even when the planner misclassifies a Chicago request as a normal
        # query; otherwise direct_queries would relabel it missing_observations.
        if self.ds.source == "METR-LA" and (sig.get("region_out") or
                (sig.get("chicago_word") and "chicago_query" not in self.tool_catalog)):
            labels = {"zh": "当前站点只接入洛杉矶历史路况，所问地区暂无数据。",
                      "en": "Only historical Los Angeles data is available for this site.",
                      "vi": "Trang này chỉ có dữ liệu lịch sử của Los Angeles."}
            out = {"tool": "capability", "via": "scope-guard",
                   "answer": labels.get(lang, labels["zh"]),
                   "result": {"kind": "region_unavailable", "query_executed": False},
                   "trace": {"query_executed": False, "scope": "METR-LA"},
                   "synth_via": "deterministic"}
            return self._unified_trace(out, validated, "typed-region-boundary")
        if self.ds.source == "METR-LA" and "chicago_query" not in self.tool_catalog:
            if re.search(r"天气.*(?:造成|导致|有关|影响)|拥堵.*天气", question):
                missing = self._missing_data_answer(question, sig)
                if missing:
                    missing["result"]["kind"] = "missing_observations"
                    return self._unified_trace(missing, validated, "weather-evidence")
            if (state.get("last") or {}).get("realtime_unavailable") and re.fullmatch(
                    r"(?:你)?(?:刚才|上轮)?(?:用(?:了|的是)哪些数据|为什么(?:你)?(?:认为|觉得)这里拥堵)[？?。]?", question):
                out = {"tool": "capability", "via": "scope-guard", "synth_via": "deterministic",
                       "answer": "刚才没有查询实时数据，也没有判定这里拥堵或发生车祸。"
                                 "本站只有 METR-LA 历史速度观测，无法据此确认当前路况或事故。",
                       "result": {"kind": "realtime_unavailable", "query_executed": False},
                       "trace": {"query_executed": False}}
                return self._unified_trace(out, validated, "realtime-evidence")
        if intent == "missing_speed_slot":
            from engine.dialogue import ask_for_slot
            return self._unified_trace(ask_for_slot(state["scope"], lang), validated, "slot-clarify")
        if intent == "query_tool":
            # Typed road/date flows execute only after model understanding. They no
            # longer decide whether the question may reach the model.
            from engine import direct_queries
            from engine import query_scope
            scope = state["scope"]
            issue = scope.problem(validated)
            if issue and not any(sig.get(k) for k in ("region_out","realtime","unsupported_metric","year_out")):
                return self._unified_trace(query_scope.clarification(issue, lang), validated, "constraint-clarify")
            if not any(sig.get(k) for k in ("hard_refusal", "unsupported_metric",
                                              "unsupported_condition", "realtime", "year_out")):
                profile = scope.profile(self, question, lang)
                if profile:
                    return self._unified_trace(profile, validated, "scoped-observations")
            if scope.weekdays:
                validated = dict(validated, params=dict(validated["params"], weekdays=scope.weekdays))
            if (validated.get("params") or {}).get("metric") == "day_rank" and scope.start:
                return self._unified_execute_query(question, validated, sig, lang)
            out = direct_queries.resolve(self, question, sig, lang,
                                         state.get("road_context"), safe_only=True)
            if out:
                return self._unified_trace(out, validated, "typed-deterministic")
            if scope.mean and (scope.roads or sig.get("unsupported_condition")):
                return self._unified_trace(query_scope.clarification("subject", lang), validated, "constraint-clarify")
            return self._unified_execute_query(question, validated, sig, lang,
                                               None if scope.start else state.get("ordinal_date"))
        if intent == "export_help":
            text = {"zh":"打开回答下方的「证据溯源」，点「导出诊断」保存当前对话，或点「导出 JSON」只保存这张卡。",
                    "en":"Open the source panel and choose Export diagnostics for this chat or Export JSON for one card.",
                    "vi":"Mở mục nguồn và chọn Xuất chẩn đoán cho cuộc trò chuyện hoặc Xuất JSON cho một kết quả."}
            return self._unified_trace(dict(answer=text[lang], tool="general", via="export-help",
                    result={"kind":"export_help"}, trace={"query_executed":False},
                    synth_via="deterministic"), validated, "export-help")
        if intent == "map_ranked_date":
            out = self._observed_map(question, validated["date"], lang)
            out["trace"]["source_result_id"] = state["last"].get("result_id")
            return self._unified_trace(out, validated, "date-from-ranked-result")
        if intent == "meta_export":
            out = self._chat_download(question, lang)
            return self._unified_trace(out, validated, "frontend-export-facts")
        if intent == "result_action":
            executor = getattr(self._local, "action_executor", None)
            context = getattr(self._local, "action_context", None)
            if not state.get("confirmed_action") and not state["scope"].can_replay():
                from engine import query_scope
                return self._unified_trace(query_scope.clarification("filter", lang), validated, "constraint-clarify")
            if executor and context:
                out = executor(question, context, (state.get("plan") or {}).get("command"))
                return self._unified_trace(out, validated, "stored-result-action")
            ans, res = self._intent_clarify_answer(question, {
                "code": "missing_context", "message": "没有可操作的上一份真实结果"}, validated)
            out = {"tool": "general", "params": {}, "answer": ans, "result": res,
                   "trace": res["_trace"], "via": "llm-intent",
                   "route": {"tool": "general", "params": {}, "via": "llm-intent"},
                   "synth_via": "deterministic"}
            return self._unified_trace(out, validated, "stored-result-missing")
        if intent == "memory":
            ans, res = self._memory_answer(question)
            out = {"tool": "general", "params": {"memory_ask": True}, "answer": ans,
                   "result": res, "trace": res["_trace"], "via": "llm-intent",
                   "route": {"tool": "general", "params": {"memory_ask": True},
                             "via": "llm-intent"}, "synth_via": "deterministic"}
            return self._unified_trace(out, validated, "session-checkpoint-facts")
        if intent in ("scope_answer", "system_meta", "chat", "revise_reply"):
            if intent == "scope_answer":
                from engine import direct_queries
                boundary = direct_queries.resolve(self, question, sig, lang, state.get("road_context"),
                                                  safe_only=True, boundary_only=True)
                if boundary:
                    return self._unified_trace(boundary, validated, "typed-scope-facts")
            from engine.conversation import respond
            return respond(state, validated)
        if intent == "knowledge":
            note = knowledge.answer(question, lang=lang, last=self._last_get(), llm=self.llm, contextual=True)
            if not note and "incident" in knowledge.search(question):
                record = knowledge.NOTES["incident"]
                note = dict(tool="general", via="knowledge-search", synth_via="verified-facts",
                            answer=knowledge._text(record,lang)[1],
                            result=dict(kind="knowledge", sources=["incident"], citations=[
                                dict(id="incident", href=record["href"])]),
                            trace=dict(query_executed=False, matched=["incident"]))
            if note:
                return self._unified_trace(note, validated, "source-grounded-retrieval")
            ans = ("当前知识库没有找到能支持这条问题的可核验来源，我不编造交通结论。"
                   "可以到[知识库](/knowledge)查看已收录的指标口径、拥堵成因边界与预测误差说明。")
            res = {"kind": "knowledge", "sources": [], "citations": [],
                   "_trace": {"tool": "knowledge-search", "query_executed": False}}
            out = {"tool": "general", "answer": ans, "result": res,
                   "trace": res["_trace"], "via": "llm-intent",
                   "route": {"tool": "general", "params": {}, "via": "llm-intent"},
                   "synth_via": "deterministic"}
            return self._unified_trace(out, validated, "knowledge-no-source")
        if intent == "clarify" and (state["scope"].hours or state["scope"].relative
                                    or state["scope"].weekdays or state["scope"].issue):
            from engine import query_scope
            reason = state["scope"].problem(validated) or "filter"
            return self._unified_trace(query_scope.clarification(reason, lang), validated, "constraint-clarify")
        if intent == "clarify":
            # Some clarifications are typed flows with frontend state (for
            # example pending_map). Preserve those fields after model planning.
            from engine import direct_queries
            out = direct_queries.resolve(self, question, sig, lang,
                                         state.get("road_context"), safe_only=True)
            if out:
                return self._unified_trace(out, validated, "typed-clarification")
            ans, res = self._intent_clarify_answer(question, {
                "code": "needs_user", "message": validated.get("reason") or "意思还不够明确"}, validated)
            out = {"tool": "general", "params": {}, "answer": ans, "result": res,
                   "trace": res["_trace"], "via": "llm-intent",
                   "route": {"tool": "general", "params": {}, "via": "llm-intent"},
                   "synth_via": "deterministic"}
            return self._unified_trace(out, validated, "model-clarify")
        if intent == "refuse_out_of_scope":
            # Preserve the precise, user-facing boundary kinds (forecast,
            # missing observations, region, realtime) after model planning.
            from engine import direct_queries
            out = direct_queries.resolve(self, question, sig, lang,
                                         state.get("road_context"), safe_only=True)
            if out:
                return self._unified_trace(out, validated, "typed-boundary-facts")
            if sig.get("year_out"):
                # The model already classified this as out-of-scope; a dated
                # boundary must state the real coverage, never the unrelated
                # traffic-volume template.
                start, end = [v[:10] for v in self.ds.meta.get("raw_time_range", self._date_range[:2])]
                year = sig.get("bare_year") or "所问年份"
                ans = ("没有 %s 年的数据。本站只接入洛杉矶 METR-LA 历史观测，"
                       "覆盖 %s 至 %s（%s 年）；超出该范围不做外推。"
                       % (year, start, end, "/".join(self._years)))
                res = {"kind": "out_of_range", "year_out": True,
                       "requested_year": year, "available": False,
                       "query_executed": False, "question": question,
                       "coverage_from": start, "coverage_to": end,
                       "_trace": {"tool": "capability", "kind": "out_of_range",
                                  "query_executed": False,
                                  "data_version": self.ds.version}}
            elif sig.get("realtime"):
                ans, res = self._realtime_unavailable_answer(question)
            elif _is_causal_claim_question(question):
                ans, res = self._causal_claim_answer(question)
            elif sig.get("chicago"):
                ans, res = self._chicago_scope_answer(question)
            else:
                ans, res = self._unsupported_metric_answer(question)
            out = {"tool": "capability", "params": {"question": question}, "answer": ans,
                   "result": res, "trace": res["_trace"], "via": "llm-intent",
                   "route": {"tool": "capability", "params": {"question": question},
                             "via": "llm-intent"}, "synth_via": "deterministic"}
            return self._unified_trace(out, validated, "validated-refusal")
        ans, res = self._intent_clarify_answer(question, {
            "code": "unknown_intent", "message": "模型意图无法安全执行"}, validated)
        return {"tool": "general", "answer": ans, "result": res, "trace": res["_trace"],
                "via": "intent-guard", "synth_via": "deterministic"}

    def _unified_execute_query(self, question, validated, sig, lang, ordinal_date=None):
        tool = validated["tool"]
        params = dict(validated.get("params") or {})
        if tool == "dashboard_stats" and params.get("output") == "map":
            mapped = self._ranked_day_map(question, params)
            if mapped:
                return self._unified_trace(mapped, validated, "rank-then-observed-map")
            return self._unified_trace({
                "tool": "dashboard_stats", "result": {"available": False},
                "answer": "该范围没有可用于排名的有效日期。",
                "trace": {"via": "rank-map-empty", "query_executed": True},
                "via": "llm-intent", "synth_via": "deterministic"}, validated, "rank-map-empty")
        if ordinal_date and params.get("date") != ordinal_date:
            params["model_original_date"] = params.pop("date", None)
            params["date"] = ordinal_date
            params["date_from_ordinal"] = True
        qnorm = re.sub(r"\s+", "", (question or "").lower())
        if (ordinal_date and any(k in qnorm for k in ("几点", "小时", "逐时", "每小时", "日内"))
                and "2012-03-01" <= ordinal_date <= "2012-06-27"):
            tool = "dashboard_stats"
            params = {"question": question, "metric": "hourly", "date": ordinal_date,
                      "date_from_ordinal": True}
        route = {"tool": tool, "params": params, "road_hint": None,
                 "rationale": "统一模型计划经结构与边界校验后执行", "via": "llm-intent",
                 "intent_plan": validated}
        if tool == "visualize_map" and not params.get("focus"):
            focus = self._resolve_focus(question)
            if focus:
                params["focus"] = focus
        if tool in ("chicago_query", "dashboard_stats"):
            params["question"] = question
        if tool == "query_traffic":
            road = (params.get("road_id") or route.get("road_hint") or sig.get("road"))
            if not road:
                return self._query_clarification(question, lang, "road")
            params["road_id"] = road
        if sig.get("hard_refusal") and tool != "capability" and not (
                tool == "dashboard_stats" and params.get("date")):
            ans, res = self._unsupported_metric_answer(question)
            out = {"tool": "capability", "params": {"question": question}, "answer": ans,
                   "result": res, "trace": res["_trace"], "via": "llm-intent",
                   "route": route, "synth_via": "deterministic"}
            return self._unified_trace(out, validated, "hard-boundary")
        res = self.execute(tool, params)
        self._fire_exec(res, tool, question)
        self._remember_focus(tool, res)
        from engine.result_tools import ranked_answer
        text = ranked_answer(res, lang, validated.get("detail")) if not validated.get("analysis") else None
        if tool == "compare_periods" and lang=="zh" and validated.get("detail")!="evidence":
            from engine.result_tools import summary
            text = summary(dict(tool=tool,result=self._trim(tool,res),
                                trace={"query_executed":True}), lang, validated.get("detail"), question)
        if text:
            ans, trimmed, synth_via = text, self._trim(tool, res), "verified-facts"
        else:
            ans, trimmed, synth_via = self.synthesize(question, tool, res, lang)
        execution_trace = dict(res.get("_trace") or {}) if isinstance(res, dict) else {}
        # This branch is reached only after execute() returned. Some tools omit
        # the flag in their own trace; the unified boundary must still report
        # the real execution rather than making consumers infer it from text.
        execution_trace["query_executed"] = True
        out = {"tool": tool, "params": params, "answer": ans, "result": trimmed,
               "trace": execution_trace,
               "route": route, "via": "llm-intent", "synth_via": synth_via}
        return self._unified_trace(out, validated, "deterministic-tool")

    def _model_judge(self, question, lang="zh"):
        """Legacy A1 classifier. The unified graph deliberately does not call it."""
        import os
        if os.environ.get("ALL_VIA_MODEL", "1").strip() == "0": return None
        if self.llm is None:
            return {"judge_failed":"not_configured"} if os.getenv("REQUIRE_MODEL") == "1" else None
        try:
            sys = ('交通意图判别器。只输出JSON: '
                   '{"intent":"data_query|capability|clarify|chitchat|out_of_scope",'
                   '"has_date":true/false}')
            j = self.llm.chat_json(
                [{"role": "system", "content": sys},
                 {"role": "user", "content": question}],
                temperature=0.0, max_tokens=256, timeout=10)
            if (not isinstance(j, dict) or type(j.get("has_date")) is not bool
                    or j.get("intent") not in ("data_query","capability","clarify","chitchat","out_of_scope")):
                return {"judge_failed": "invalid_schema"}
            return {"intent": j["intent"], "has_date": j["has_date"]}
        except Exception as e:
            return {"judge_failed": "parse_error" if isinstance(e,ValueError) else _classify_llm_fault(e)}

    def _effective_params(self, out):
        """本轮实际生效的筛选条件 —— 只从结果自身字段取，不从问句反推。

        用户问的日期可能被规则丢弃，如实记「实际用了什么」才是追问能核对
        的前提（T10 之问题正是没有这个字段可查）。
        """
        res = out.get("result") if isinstance(out.get("result"), dict) else {}
        tr = out.get("trace") if isinstance(out.get("trace"), dict) else {}
        eff = {}
        # 工具层已记录的「实际生效参数」优先（看板/查询类工具都写了这个字段）
        if isinstance(tr.get("effective_params"), dict):
            eff.update(tr["effective_params"])
        for k in ("window", "date_from", "date_to", "n_days", "scope_label",
                  "sensor_id", "coverage_threshold", "excluded_below_threshold"):
            if res.get(k) not in (None, "", [], {}):
                eff.setdefault(k, res.get(k))
        if isinstance(res.get("window_pick"), dict):
            eff.setdefault("window_pick", res["window_pick"])
        if isinstance(tr.get("params"), dict) and tr["params"]:
            eff.setdefault("trace_params", tr["params"])
        return eff

    def remember_result_id(self, rid, question=None, session_id=None):
        """Web 外壳把同一份结果存进 result store 后回填编号。

        外壳的 on_exec 回调在 answer() 返回之后才生成 result_id，agent 此刻
        拿不到，故留这个回填入口：下一轮追问可按编号引用「同一份结果」，
        不必重新选工具、不必重算。

        2026-12-15 GPT 架构评审（我方实测坐实）：原实现用 `_last_get()`/`_last_set()`
        走线程本地 sid，而 answer() 的 finally 已在返回前把 sid 恢复成 default，
        外壳此时回填写进 default 桶（常为空 → `if not cur: return` 直接丢），
        真实会话的 result_id 始终为 None。**修法：显式传 session_id，直接写对应桶，
        不依赖易变的线程本地状态**；同时兼容老调用（不传则用当前 sid）。
        """
        if not rid:
            return
        try:
            sid = (str(session_id).strip() if session_id is not None
                   else None) or self._sid()
            cur = dict(self._last.get(sid) or {})
            if not cur:
                # 外壳回填可能发生在 _remember_turn 之后但本轮无数据结果，
                # 此时仍要留一个最小记录，避免 result_id 凭空丢失。
                cur = {"tool": None, "answer_head": ""}
            is_preview = (cur.get("tool")=="weekly_diagnosis" and cur.get("active_result_id")
                          and cur.get("displayed_result_id"))
            if is_preview:
                cur["displayed_result_id"] = str(rid)
                cur["result_id"] = cur["active_result_id"]
            else:
                cur["result_id"] = str(rid)
            cur["recorded_at"] = datetime.now(timezone.utc).timestamp()
            if question and not is_preview:
                cur["question"] = question
            self._last[sid] = cur
            # 会话持久化：与内存同步落盘（无 DB 时是 no-op）
            self._persist_session(sid)
        except Exception:
            pass

    def _split_for_fallback(self, question):
        """P0-3 用的保守拆分：只在句子边界切，切不出两段就认作单句。

        不用 plan.split_subquestions，因为它按「另外/还有」直接切，会把
        「热力图除了这七天你还能另外给我7天数据吗」切成「除了这七天你还能」
        这种残片——残片送去执行只会得到更奇怪的回答。这里要求每段至少 6 字。
        """
        q = (question or "").strip()
        parts = [p.strip(" ，,。.") for p in re.split(r"[？?！!；;]+", q) if p.strip(" ，,。.")]
        if len(parts) < 2:
            parts = [p.strip(" ，,。.")
                     for p in re.split(r"[，,]\s*(?:另外|还有|以及|同时|顺便|再问|接着)", q)
                     if p.strip(" ，,。.")]
        return [p for p in parts if len(p) >= 6]

    def _downgrade_split(self, question, out, lang=None):
        """2026-12-14 P0-3：复合句整轮失败时拆开逐句答，先答能答的。

        线上现象（T7、复跑 B1/B2）：一句里两个问题，规划器一次判不清，
        要么整轮给澄清卡，要么落到能力范围分支、模型合成又失败，正文只剩
        「当前数据为 METR-LA，覆盖 … 至 …。可做 …」这种残句——两个子问题
        一个都没答。老师课上举的三连问正是这种形态。

        这里不改路由、不猜意图：只对「整轮没给出有效业务答案」的复合句，
        逐子句各跑一次（fast 模式，数字仍由工具算），把能答的答出来，
        答不了的逐条说明，不再整轮放弃、也不输出残句。
        """
        if not isinstance(out, dict):
            return out
        res = out.get("result") if isinstance(out.get("result"), dict) else {}
        kind = res.get("kind")
        via = str(out.get("via") or "")
        tr = out.get("trace") if isinstance(out.get("trace"), dict) else {}
        _planner_fail = (out.get("planner_status") == "failed" or
                         tr.get("planner_status") == "failed")
        _no_body = (out.get("synthesis_status") == "not_generated" and
                    not tr.get("query_executed"))
        if not (kind == "intent_clarify" or via == "intent-guard" or
                _planner_fail or _no_body):
            return out
        parts = self._split_for_fallback(question)
        if len(parts) < 2:
            return out
        solved, unsolved = [], []
        for p in parts[:4]:
            sub = None
            try:
                sub = self._answer_body(p, False, lang, True, None, None)
            except Exception:
                sub = None
            if not isinstance(sub, dict):
                unsolved.append({"q": p, "why": "这句执行异常，本轮没有结果"})
                continue
            _sk = (sub.get("result") or {}).get("kind")
            _sv = str(sub.get("via") or "")
            _txt = " ".join(str(sub.get("answer") or "").split())
            if _sk == "intent_clarify" or _sv == "intent-guard" or not _txt:
                unsolved.append({"q": p, "why": "这句我没能确定该怎么执行，没有给数"})
                continue
            solved.append({"q": p, "tool": sub.get("tool"), "kind": _sk,
                           "answer": _txt[:400],
                           "via": _sv,
                           "query_executed": bool((sub.get("trace") or {}).get("query_executed"))})
        if not solved:
            return out  # 一段都答不出来：保留原澄清，别用更差的东西替换
        lines = ["这一句里我读到 %d 个问题，原句一次规划没成功，下面逐句单独执行：" % len(parts)]
        for i, s in enumerate(solved, 1):
            lines.append("%d) 「%s」→ %s" % (i, s["q"], s["answer"]))
        for j, u in enumerate(unsolved, len(solved) + 1):
            lines.append("%d) 「%s」→ %s" % (j, u["q"], u["why"]))
        lines.append("以上数字都由工具当场计算；没答出来的子问题没有编造任何结果。")
        head_res = {"kind": "composite_partial",
                    "n_parts": len(parts), "n_solved": len(solved),
                    "n_unsolved": len(unsolved),
                    "parts": solved + unsolved,
                    "note": "整轮规划失败后按子句降级执行，未答项如实标注"}
        return {"tool": "composite", "params": {"question": question},
                "answer": "\n".join(lines), "result": head_res,
                "trace": {"tool": "composite", "rendered": False,
                          "rule": "split-fallback", "via": "rule-split",
                          "query_executed": any(s["query_executed"] for s in solved),
                          "origin_kind": kind, "origin_via": via,
                          "n_parts": len(parts), "n_solved": len(solved),
                          "lang": lang or "zh"},
                "route": {"tool": "composite", "params": {"question": question},
                          "road_hint": None,
                          "rationale": "原句一次规划失败 → 按子句降级，先答能答的",
                          "via": "rule-split"},
                "via": "rule-split", "synth_via": "rule-text"}

    def _answer_once(self, question, _composite=True, lang=None, fast=False, on_exec=None, road_context=None):
        """唯一出口：跑完 _answer_body 后统一写上下文（P0-2）。"""
        out = self._answer_body(question, _composite, lang, fast, on_exec, road_context)
        if _composite and out.get("via") != "model_unavailable":
            out = self._downgrade_split(question, out, lang)
        return out

    def _answer_body(self, question, _composite=True, lang=None, fast=False, on_exec=None, road_context=None):
        # on_exec(res, tool, question)：execute 完成后回调，让调用方把同一份
        # 结果存进 result store。解释阶段只 synthesize 这份结果，不重跑工具。
        self._local.on_exec = on_exec
        scope = self._signals(question)
        if self.ds.source == "METR-LA" and (scope.get("region_out") or
                (scope.get("chicago_word") and "chicago_query" not in self.tool_catalog)):
            labels = {"zh":"当前站点只接入洛杉矶历史路况，所问地区暂无数据。",
                      "en":"Only historical Los Angeles data is available for this site.",
                      "vi":"Trang này chỉ có dữ liệu lịch sử của Los Angeles."}
            self._local.on_exec = None
            return {"tool":"capability", "via":"scope-guard","answer":labels.get(lang,labels["zh"]),
                    "result":{"kind":"region_unavailable","query_executed":False},
                    "trace":{"query_executed":False,"scope":"METR-LA"},"synth_via":"deterministic"}
        from engine import direct_queries
        # Keep safety boundaries and typed clarification flows ahead of open-ended planning.
        _model_owns = _composite and self._llm_enabled() and not scope.get('hard_refusal')
        out = direct_queries.resolve(self, question, scope, lang, road_context,
                                     safe_only=_model_owns) if _composite else None
        # Direct tools have already validated scope and parameters. A failed
        # model request must not block a selection, date reply or known query.
        _model_judgement = None
        if not out and self.ds.source == "METR-LA":
            _model_judgement = self._model_judge(question, lang)
            failure = (_model_judgement or {}).get("judge_failed")
            if failure:
                # A2：模型超时/不可用时，理解权回归规则——完整 direct_queries 兜底。
                # 这是"模型不可用→规则兜底"既有契约，不是抢占模型理解。
                try:
                    from engine import direct_queries as _dq
                    _fb = _dq.resolve(
                        self, question, scope, lang, road_context, safe_only=False)
                    if _fb:
                        _fb.setdefault("trace", {})["model_unavailable_fallback"] = failure
                        out = _fb
                        failure = None
                except Exception:
                    pass
            if failure:
                message = {"zh":"模型暂时无法完成意图判断，请稍后重试。",
                           "en":"Intent service unavailable. Please retry.",
                           "vi":"Không thể xác định ý định. Vui lòng thử lại."}
                return {"tool":"general", "answer":message.get(lang,message["zh"])+" ("+failure+")",
                        "via":"model_unavailable", "result":{"kind":"model_unavailable"},
                        "trace":{"model_judged":False,"fault_type":failure,"query_executed":False},
                        "planner_status":"failed","tool_status":"not_run","synthesis_status":"not_run"}
        if not out and fast:
            self._local.fast_mode = True
            try:
                out = self._answer_impl(question, _composite, lang)
            finally:
                self._local.fast_mode = False
        elif not out:
            out = self._answer_impl(question, _composite, lang)
        self._local.on_exec = None
        # 三阶段状态（只读、可追溯，不含模型内部思考、不含上游原始异常）。
        # planner_status 从实际 via 判定：经过模型规划才算 ok；
        # tool_status 看是否真的执行了工具；synthesis_status 看正文来源。
        _via = out.get("via") or ""
        _trace = out.get("trace") if isinstance(out.get("trace"), dict) else {}
        # 2026-12-13：trace.lang 落真实值（缺省 zh），供语种断言与诊断包使用。
        if _model_judgement:
            _trace.update(model_judged=True, model_intent=_model_judgement)
        _lang = lang or "zh"
        _trace["lang"] = _lang
        _ans_text = str(out.get("answer") or "")
        _cjk = sum(1 for c in _ans_text if "\u4e00" <= c <= "\u9fff")
        # 非中文界面却几乎全中文正文 → 记 lang_match=false（不擅自改答案，只标注）。
        _trace["lang_match"] = bool(_lang == "zh" or len(_ans_text) == 0 or
                                    _cjk / len(_ans_text) <= 0.5)
        out["trace"] = _trace
        _plan_ok = bool((out.get("route") or {}).get("intent_plan")) or \
            _via in ("llm-intent", "action-plan")
        out["planner_status"] = (
            _trace.get("planner_status") or
            ("ok" if _plan_ok else
             "failed" if _via in ("intent-guard",) else "fallback"))
        out["tool_status"] = (
            "not_run" if out.get("tool") in ("general", "capability")
            else "ok" if out.get("result") else "failed")
        out["synthesis_status"] = (
            _trace.get("synthesis_status") or
            ("ok" if out.get("synth_via") == "llm" else
             "not_generated" if out.get("via") == "intent-guard" else
             "deterministic"))
        # 2026-12-11 i18n-root: structured rendering for deterministic answers.
        # General/capability answers often have synth_via=llm but status=not_generated;
        # only trust a body if the model actually generated it this round.
        _body_from_llm = (out.get("synth_via") == "llm" and
                          out.get("synthesis_status") == "ok")
        if lang in ("en", "vi") and not _body_from_llm and \
                out.get("tool") in ("general", "capability"):
            try:
                from .i18n_answer import render as _render_i18n
                _kind = (out.get("result") or {}).get("kind")
                _rendered = _render_i18n(_kind, out.get("result"), lang, question)
                if _rendered:
                    out["answer"] = _rendered
                    out["synth_via"] = "structured-i18n"
                    out["synthesis_status"] = "ok"
            except Exception:
                pass
        # 2026-12-14 P0-2：_last_set / _push_chat 已上移到外层 _answer_once。
        # 原先写在这里，而六条前置规则在函数中段就 return，永远走不到这行
        # （T10 热力图规则就是其中之一，导致下一轮追问读到 T4 的上下文）。
        return out

    def _composite_parts(self, question, sig, _composite):
        """判断一句是否该走复合工具串联（多个子句落到不同分析工具）。

        2026-11-21 前置修复：这段判定原先在意图规划之后，复合问句会被
        needs_model_first 先送进模型、模型对两个子问题判 clarify，
        永远走不到拆解器。现在在模型调用之前先判，命中就直接确定性拆解。
        硬越界、Chicago 旁路、递归内部（_composite=False）一律不拆。
        """
        if not _composite or sig["hard_refusal"] or sig.get("chicago"):
            return None
        parts = split_subquestions(question)
        if len(parts) < 2:
            return None
        tools = []
        for p in parts:
            t = self._route_fallback(p)["tool"]
            if t not in ("capability", "general") and t not in tools:
                tools.append(t)
        return parts if len(tools) >= 2 else None

    def sensor_hour_date(self, question, signals=None):
        if self.ds.source != "METR-LA":
            return None
        day = hourly_speed.query_date(question)
        if day:
            sig = signals if signals is not None else self._signals(question)
            if not any(sig.get(k) for k in ("region_out", "chicago_word", "realtime",
                                             "unsupported_metric", "unsupported_condition")):
                return day
        return None

    def _missing_data_answer(self, question, sig):
        missing = None
        if "chicago_query" not in self.tool_catalog and sig.get("chicago_word") and not any(
                term in self.ds.city.lower() for term in _CHICAGO_WORDS):
            missing = "当前未接入所问城市的观测。请提供该地区的道路编号、时间戳及速度或拥堵指数。"
        elif (_is_causal_claim_question(question) or ("天气" in question and "拥堵" in question)) and "chicago_query" not in self.tool_catalog:
            missing = ("要分析天气与拥堵的关系，需要同路段、同时段的交通和天气观测、时区与对照时段。"
                       "地图标注还需要事件经纬度。现有数据不足以归因。")
        elif sig.get("unsupported_metric") and "chicago_query" not in self.tool_catalog:
            missing = "当前没有车辆计数，不能由速度直接推算车流量。车流量分析需要道路编号、计数时段和各时段的车辆数。"
        if missing:
            trace = {"tool": "capability", "data_version": self.ds.version, "query_executed": False}
            ans = f"当前数据为 {self.ds.source}（{self.ds.city}），覆盖 {self._date_range[0]} 至 {self._date_range[1]}。{missing}"
            return {"tool": "capability", "answer": ans, "params": {}, "trace": trace,
                    "result": {"available": False, "reason": missing, "_trace": trace},
                    "route": {"tool": "capability", "params": {}, "rationale": missing},
                    "via": "deterministic-guard", "synth_via": "deterministic"}
        return None

    def _answer_impl(self, question, _composite=True, lang=None):
        sig = self._signals(question)
        missing = self._missing_data_answer(question, sig)
        if missing:
            return missing
        # 2026-12-13：并入 7ff353f 的欠指定问句澄清逻辑（保留线上硬守门 in_sig）。
        if not any(sig.get(k) for k in ("hard_refusal", "chicago_word", "unsupported_metric",
                                        "unsupported_condition", "date", "road")):
            q = re.sub(r"\s+", "", question or "").rstrip("。？?!！")
            if re.fullmatch(r"(?:洛杉矶)?(?:帮我)?(?:查一下|看看|看一下)?(?:洛杉矶)?"
                            r"(?:拥堵|路况|(?:有)?哪里(?:比较慢|经常堵|比较堵))", q):
                return self._query_clarification(question, lang, "metric")
            if re.match(r"^(?:那|这)(?:一)?天", q) and not self._last_get():
                return self._query_clarification(question, lang, "date")
            if (re.match(r"^(?:那|这)(?:条|段)(?:路|道路)", q) and
                    not self._focus_get() and not sig["map"]):
                return self._query_clarification(question, lang, "road")
        day = self.sensor_hour_date(question, sig) if not _composite else None
        if day and not sig.get("hard_refusal"):
            out = SpeedPlan(Metric.SLOWEST, day, show_map=sig.get("map")).run(self.ds, lang)
            self._fire_exec(out["result"], out["tool"], question)
            return out
        forced_route = None
        # 2026-11-24 架构纠偏：主路径必须是「模型理解 → 结构化意图 →
        # 代码校验 → 执行确定性工具」。_dashboard_intent 只作为模型不可用/
        # 输出不合法时的兜底，不再抢在模型前面枚举关键词直接拼答案。
        _di = _dashboard_intent(question) if "dashboard_stats" in self.tool_catalog else None
        fallback_route = None
        if _di:
            _metric, _date, _sid, _top, _df, _dt, _pick, _wd, _sn = _di
            fallback_route = {"tool": "dashboard_stats",
                              "params": {"question": question, "metric": _metric,
                                         "date": _date, "date_from": _df,
                                         "date_to": _dt, "pick": _pick,
                                         "window_days": _wd, "select_n": _sn,
                                         "sensor_id": _sid, "top_n": _top},
                              "road_hint": None,
                              "rationale": "模型路由不可用时的确定性兜底",
                              "via": "fallback(dashboard-rule)"}
        # 站内页面链接是确定性事实，不能交给生成层——实测「给我跳转链接」
        # 被答成「没有联网能力、给不出外部网址」，而 /dashboard 与 /la-map 一直存在。
        if (not self._llm_enabled() or sig["hard_refusal"]) and _di is None and _is_site_link_question(question):
            _last = self._last_get() or {}
            _ans, _res = _site_links_answer(question, _last)
            _route = {"tool": "general", "params": {"site_links": True},
                      "road_hint": None,
                      "rationale": "信号守门：站内页面相对路径，确定性生成",
                      "via": "deterministic-guard"}
            return {"tool": "general", "params": {"site_links": True},
                    "answer": _ans, "result": _res, "trace": _res["_trace"],
                    "route": _route, "via": "deterministic-guard",
                    "synth_via": "deterministic"}
        # 系统自身记忆/限度元问题：实算正面回答，最高优先级。
        # 绝不交给生成层——实测「怎么就有限制了」被编成「高职院校打了三次招呼」。
        # 硬越界、单路档案仍走各自守门，不被这条吞掉。
        # 2026-12-19：有LLM时模型把meta问题判成capability→clarify，实测线上一直答非所问。
        # 这类问题模型不可信（会编剧情），无论有无LLM都由代码实算，始终优先。
        # memory_ask 信号在 _signals 已排除年份/地区/实时/档案，不会误吞那些。
        if sig.get("memory_ask"):
            ans, res = self._memory_answer(question)
            route = {"tool": "general", "params": {"memory_ask": True},
                     "road_hint": None,
                     "rationale": "信号守门：系统记忆/限度元问题，实算回答",
                     "via": "deterministic-guard"}
            return {"tool": "general", "params": {"memory_ask": True},
                    "answer": ans, "result": res, "trace": res["_trace"],
                    "route": route, "via": route.get("via"),
                    "synth_via": "deterministic"}
        # 能力/数据范围是确定事实，尤其「不是还有芝加哥的数据吗」是承接上文的
        # 纠正追问，不是事故统计请求。先于生成式和 Chicago 旁路硬守门。
        if ((not self._llm_enabled() or sig["hard_refusal"]) and
                (sig.get("scope") or sig.get("chat") == "capability") and
                fallback_route is None):
            scope_followup = bool(sig.get("scope"))
            route = {"tool": "general", "params": {"scope": True},
                     "road_hint": None,
                     "rationale": "信号守门：双数据集能力/范围元问题，不执行统计",
                     "via": "deterministic-guard"}
            ans, res = self._capability_overview_answer(question, scope_followup)
            return {"tool": "general", "params": {"scope": True}, "answer": ans,
                    "result": res, "trace": res["_trace"], "route": route,
                    "via": route.get("via"), "synth_via": "deterministic"}
        # 2026-12-14：数据范围/能力元问题本身就是确定事实，模型可用时也不该先送
        # 规划器、再因「tool=general + 置信 0.6」被判 low_confidence 甩澄清卡。
        # 5 轮会话第 3 轮「能计算什么数据」即此：模型已判 capability 仍被拒答。
        # 只在没有看板兜底路由、且非硬越界时生效；真实数据查询带动作词，
        # _is_data_scope_question 已在入口排除，不会走到这里。
        if sig.get("scope") and fallback_route is None and not sig.get("hard_refusal"):
            route = {"tool": "general", "params": {"scope": True},
                     "road_hint": None,
                     "rationale": "确定性守门：数据范围/能力元问题直接实算回答",
                     "via": "deterministic-guard"}
            ans, res = self._capability_overview_answer(question, True)
            return {"tool": "general", "params": {"scope": True}, "answer": ans,
                    "result": res, "trace": res["_trace"], "route": route,
                    "via": route.get("via"), "synth_via": "deterministic"}
        # 没有的数据直接说没有，不能用 Chicago 事故数或单日速度切片顶包。
        # 11-22：补上「每小时过了多少车」这类没有「流量」二字的动态交通量问法，
        # 否则会落到后面的 chicago_query 强制路由，拿 13 条事故记录顶包车流量。
        _vq = re.sub(r"\s+", "", (question or "").lower())
        _asks_vehicle_volume = (
            any(k in _vq for k in ("每小时", "逐时", "按小时", "小时车")) and
            any(k in _vq for k in ("多少车", "车数", "过了多少", "几辆车", "多少辆车")))
        # 「能给出…吗/能否」是能力询问，按既有设计交给模型理解（O-capability）；
        # 直接下命令的「给我每小时过了多少车」才确定性拦截，避免多花一次模型调用。
        if ((not self._llm_enabled() or sig["hard_refusal"] or not sig["chicago_word"]) and
                (sig.get("unsupported_metric") or
                 (_asks_vehicle_volume and
                  not _is_capability_ask_question(question)))):
            ans, res = self._unsupported_metric_answer(question)
            route = {"tool": "capability", "params": {"question": question},
                     "road_hint": None,
                     "rationale": "信号守门：用户要求当前未接入的动态交通量数据",
                     "via": "deterministic-guard"}
            return {"tool": "capability", "params": {"question": question},
                    "answer": ans, "result": res, "trace": res["_trace"],
                    "route": route, "via": route.get("via"),
                    "synth_via": "deterministic"}
        # 因果判断守门（2026-11-21）：「天气造成拥堵」这类问句在数据里
        # 没有对应字段，若不前置拦截会白花一次模型调用，模型失败时又变成
        # 「服务繁忙」的通用提示。放在所有模型调用之前，确定性说明数据范围。
        # 只拦因果问句；「天气因素的事故有多少」仍走真实统计工具。
        if ((not self._llm_enabled() or sig["hard_refusal"]) and
                _is_causal_claim_question(question) and not sig["hard_refusal"]):
            ans, res = self._causal_claim_answer(question)
            route = {"tool": "capability", "params": {"question": question},
                     "road_hint": None,
                     "rationale": "信号守门：因果判断无对应数据字段，不调用模型",
                     "via": "deterministic-guard"}
            return {"tool": "capability", "params": {"question": question},
                    "answer": ans, "result": res, "trace": res["_trace"],
                    "route": route, "via": route.get("via"),
                    "synth_via": "deterministic"}
        # 未支持条件守门（2026-11-19）：用户提到数据里不存在的筛选维度时，
        # 明确说这个条件查不了，不执行相近查询，也不给生成式层空头承诺。
        if ((not self._llm_enabled() or sig["hard_refusal"]) and
                sig.get("unsupported_condition") and not sig["hard_refusal"]):
            ans, res = self._intent_clarify_answer(
                question,
                {"code": "unsupported_condition",
                 "message": "这句话里的筛选条件在当前数据里没有对应字段，不能拿相近字段代替"},
                None)
            route = {"tool": "general", "params": {}, "road_hint": None,
                     "rationale": "信号守门：用户条件无对应数据字段",
                     "via": "deterministic-guard"}
            return {"tool": "general", "params": {}, "answer": ans,
                    "result": res, "trace": res["_trace"], "route": route,
                    "via": route.get("via"), "synth_via": "deterministic"}
        # 复合任务前置判定（2026-11-21）：多个子句落到不同分析工具时，
        # 确定性拆解优先于模型理解，避免「哪几条路在恶化？峰值时段是几点」
        # 被模型判成 clarify / low_confidence 而拒答。
        # 放在硬守门与因果守门之后、needs_model_first 之前：越界/无数据
        # 的问句仍由各自守门处理，不被拆成假答链条。
        # A2：带模型时复合拆解交给模型规划，不在这里用规则抢先理解。
        _parts = None if self._llm_enabled() else self._composite_parts(question, sig, _composite)
        if _parts:
            return self._answer_composite(question, _parts)
        # 2026-12-06：『最堵日 + 地图』单一复合意图的确定性链。
        # 这句没有问号/连接词，split_subquestions 拆不出两个子句，规则复合层
        # 走不到；落到 LLM 规划就甩澄清卡。实测用户问法意图清楚（找最堵的那天
        # + 在地图上显示），因此在模型之前用两个确定性工具串联：
        #   1) dashboard_stats(day_rank, select_n=1) 取全量 207 路日均速度最低日
        #   2) visualize_map(hour=地图工具返回的 peak_hour) 渲染，并如实说明口径
        # hour 取自地图工具真实返回的 peak_hour，不猜、不编。
        # A2：带模型时最堵日+地图也交给模型规划，规则链只在 no-llm 兜底。
        if _composite and not self._llm_enabled() and self._daymap_chain(question, sig):
            return self._daymap_chain(question, sig, execute=True)
        # 混合路由主路径（2026-11-24 架构纠偏）：所有数据类对话一律先由模型
        # 理解，代码按工具清单/参数白名单/硬守门校验后，才允许执行确定性工具。
        # 不再因为「离线关键词已匹配」就跳过模型——那等于让正则替模型理解问法。
        if (_intent_planner and _composite and self._llm_enabled() and
                not sig.get("hard_refusal") and
                _intent_planner.needs_model_first(question, sig, True)):
            plan, intent_error = None, None
            # 把原问句交给校验层（副本，不改 sig）：用于拦住「是多少」被判成范围问句。
            _isig = dict(sig)
            _isig["question"] = question
            # 2026-11-24 22:1x：把上一轮结果的**有序日期列表**作为只读事实
            # 注入规划模型，让「第一个日期」能解析成具体日期；不靠模型猜。
            from engine import day_constraints as _dcx
            _last_res = (self._last_get() or {}).get("result") or {}
            _facts_text, _ordinal_date, _ordinal_idx = _dcx.context_facts(
                question, _last_res)
            inherit = bool(_ordinal_date or action_plan.has_explicit_context(question)
                           or sig.get("chat") == "followup")
            if _dcx.explicit_day_order(question):
                inherit = False
                _ordinal_date = None
            if not inherit:
                _facts_text = ""
            if (_last_res.get("kind") == "daily_speed_map" and _last_res.get("ranked_days")
                    and _dcx.explicit_day_order(question) and "换成" in question
                    and _dcx.parse_day_count(question) == 1
                    and not any(k in question for k in ("表格", "文字", "曲线", "不要地图"))):
                # Carry presentation only. The old computed day is not a filter.
                _isig["repeat_rank_map"] = True
                _facts_text = "延续地图展示方式，重新按新方向排名，output=map。"
            _profile = self.describe_data() + ("\n\n" + _facts_text if _facts_text else "")
            if _ordinal_date:
                _isig["ordinal_date"] = _ordinal_date
            try:
                # Supply structured facts for explicit references only. Never feed old
                # clarification cards back to the planner for an independent request.
                _hist2 = self._history() if inherit else []
                plan = _intent_planner.build_plan(
                    self.llm, question, self.tool_catalog, _profile,
                    history=_hist2)
                validated, intent_error = _intent_planner.validate_plan(
                    plan, self.tool_catalog, _isig)
                if intent_error and intent_error.get("code") != "low_confidence":
                    plan = _intent_planner.build_plan(
                        self.llm, question, self.tool_catalog, _profile,
                        intent_error, history=_hist2)
                    validated, intent_error = _intent_planner.validate_plan(
                        plan, self.tool_catalog, _isig)
                    if intent_error and intent_error.get("code") == "composite_rule_layer":
                        _rule_parts = self._composite_parts(question, sig, True)
                        if _rule_parts:
                            return self._answer_composite(question, _rule_parts)
            except Exception as exc:
                # 模型服务层故障（限流/超时/网络/输出不可解析）与「问句歧义」是两类事：
                # 前者不是用户没说清楚，不能让用户改问法。原始异常可能含
                # api_key / 限流报文，绝不回显到正文，只用类型名做无敏感标注。
                # 2026-11-21：把 llm_client 的 [kind] 类别解析出来并落脱敏日志，
                # 便于区分鉴权失败/余额不足/限流/超时/解析失败，而不是一句
                # 「服务繁忙」把原因盖住。日志不含密钥、不含问句原文。
                intent_error = {"code": "planner_unavailable",
                                "message": "模型理解服务暂时不可用，请稍后重试同一句",
                                "fault_type": _classify_llm_fault(exc)}
                _log_llm_fault(intent_error["fault_type"], question)
                validated = None
            if intent_error:
                # 2026-12-13 G01：模型服务抖动（超时/解析失败）时，带明确日期的
                # dashboard 查询不该变成「取不到数」——用规则路径直接算（0.1 已验证
                # 规则版能正确出数），并如实标 via。只针对 planner_unavailable，
                # 歧义问句仍走澄清。
                _qd2 = re.sub(r"\s+", "", (question or "").lower())
                if intent_error.get("code") == "planner_unavailable":
                    # A2：模型超时/解析失败时理解权回归规则——用完整 direct_queries
                    # 兜底（safe_only=False），否则模型不可用就没有任何理解路径。
                    # 这是"模型不可用→规则兜底"的既有契约，不是抢占模型理解。
                    try:
                        from engine import direct_queries as _dq
                        _fallback = _dq.resolve(
                            self, question, sig,
                            getattr(self._local, "answer_lang", None),
                            getattr(self._local, "road_context", None), safe_only=False)
                        if _fallback:
                            return _fallback
                    except Exception:
                        pass
                    _m = re.search(r"(\d{4}-\d{2}-\d{2})", question or "")
                    _dash_word = any(k in (question or "") for k in (
                        "均速", "平均速度", "速度", "最慢", "低速", "全网", "多少",
                        "mean speed", "average speed", "slowest"))
                    if _m and _dash_word:
                        try:
                            from engine import dashboard_data as _ddx
                            _days = (_ddx.daily() or {}).get("days") or []
                            if _m.group(1) in _days:
                                forced_route = {
                                    "tool": "dashboard_stats",
                                    "params": {"question": question, "metric": "overview",
                                               "date": _m.group(1)},
                                    "road_hint": None,
                                    "rationale": "模型抖动降级：明确日期看板查询按规则算",
                                    "via": "fallback(dashboard-rule)",
                                    "intent_plan": None}
                                intent_error = None
                        except Exception:
                            pass
                # 上一轮有序日期已由代码解析成功时，「第一个日期几点最慢」
                # 不该因模型低置信而卡在澄清：只读事实足以确定查询参数。
                _hour2 = any(k in _qd2 for k in ("几点", "小时", "逐时", "每小时", "日内"))
                if (_ordinal_date and _hour2 and
                        "2012-03-01" <= _ordinal_date <= "2012-06-27" and
                        intent_error.get("code") in
                        ("low_confidence", "needs_user", "clarify")):
                    forced_route = {
                        "tool": "dashboard_stats",
                        "params": {"question": question, "metric": "hourly",
                                   "date": _ordinal_date,
                                   "date_from_ordinal": True,
                                   "planner_low_confidence": True},
                        "road_hint": None,
                        "rationale": "模型低置信但上一轮有序日期已由代码解析",
                        "via": "llm-intent",
                        "intent_plan": validated}
                    intent_error = None
                # 站内链接类问句：模型低置信也要先过模型（已过），
                # 再由代码给只读页面事实 + 模型表达，不甩空澄清卡。
                if intent_error and _is_site_link_question(question) and \
                        intent_error.get("code") in ("low_confidence", "needs_user",
                                                     "invalid_plan"):
                    _f_ans, _f_res = _site_links_answer(
                        question, self._last_get() or {})
                    _ph2 = ""
                    try:
                        _g = self._generative_reply(
                            question + "\n\n[只读事实：站内可用页面 %s。约束：只能说明这些页面路径及用途；不得声称已执行或即将执行任何查询/出图，不得给出具体日期、参数或数值]" % ", ".join(
                                _f_res.get("links") or []),
                            "chitchat", lang or "zh")[0]
                        # 2026-12-14：与能力分支同一层兜底——模型若仍写出「我就取某天出图」
                        # 这类本轮未执行的动作，直接丢弃正文，只保留页面清单。
                        _ph2 = _false_promise_hit(_g)
                        _ans = (_f_ans if _ph2 else _g + "\n\n" + "\n".join(
                            "· [%s](%s)" % (x, x) for x in
                            (_f_res.get("links") or [])))
                    except Exception:
                        _ans = _f_ans
                    _res = dict(_f_res)
                    _res["_trace"] = dict(_res.get("_trace") or {})
                    if _ph2:
                        _res["_trace"]["promise_removed"] = _ph2
                    _res["_trace"].update({"intent_plan": validated,
                                           "via": "llm-intent",
                                           "planner_status": "ok",
                                           "read_only_facts": "site_links"})
                    _route = {"tool": "general", "params": {"site_links": True},
                              "road_hint": None,
                              "rationale": "模型理解后由只读页面事实生成表达",
                              "via": "llm-intent"}
                    return {"tool": "general", "params": {"site_links": True},
                            "answer": _ans, "result": _res, "trace": _res["_trace"],
                            "route": _route, "via": "llm-intent", "synth_via": "llm"}
                # 2026-12-13：模糊「任意/最近一周」缺日期 → 用确定性示例周直接算，
                # 而不是甩空澄清卡。示例周固定、可复现，并明确标注可改日期。
                if intent_error and intent_error.get("code") in ("low_confidence", "needs_user"):
                    _ex = self._answer_example_week(question, lang)
                    if _ex:
                        return _ex
                # 2026-11-24：模型可用但规划失败（限流/超时/无效输出/低置信）
                # 一律终止本轮，不执行工具、不给业务正文。降级只在完全无模型
                # （CLI / --no-llm）时由前置确定性守门提供，并如实标注 via。
                ans, res = self._intent_clarify_answer(question, intent_error, plan)
                res["_trace"]["planner_status"] = "failed"
                route = {"tool": "general", "params": {}, "road_hint": None,
                         "rationale": "本轮未完成问题理解，未执行任何工具",
                         "via": "intent-guard"}
                return {"tool": "general", "params": {}, "answer": ans,
                        "result": res, "trace": res["_trace"], "route": route,
                        "via": route.get("via"), "synth_via": "deterministic"}
            intent = (validated or {}).get("intent_type")
            if intent == "scope_answer":
                if fallback_route is not None:
                    # 模型把看板统计当成能力介绍：回灌纠正，让它按工具清单重选，
                    # 而不是拿 12 路抽样的能力说明顶包。
                    try:
                        plan = _intent_planner.build_plan(
                            self.llm, question, self.tool_catalog, self.describe_data(),
                            {"code": "dashboard_stat_not_scope",
                             "message": "这是可查的看板统计，必须选 query_tool + dashboard_stats"})
                        validated, _e2 = _intent_planner.validate_plan(
                            plan, self.tool_catalog, _isig)
                        if validated and validated.get("intent_type") == "query_tool" and not _e2:
                            forced_route = {"tool": validated["tool"],
                                            "params": dict(validated.get("params") or {}),
                                            "road_hint": None,
                                            "rationale": "模型回灌后由工具清单唯一匹配",
                                            "via": "llm-intent",
                                            "intent_plan": validated}
                    except Exception:
                        pass
                    if forced_route is not None:
                        # 跳过下面的能力介绍 return，落入正常工具执行主流程
                        intent = "query_tool"
                if intent == "scope_answer":
                    # 模型已理解意图；正文由模型基于只读事实生成，不再套模板抢答。
                    # 实算的能力/范围事实仍随结果返回，供前端与证据链核对。
                    _f_ans, _f_res = self._capability_overview_answer(question, True)
                    _ph = ""
                    try:
                        _g_ans, _g_res = self._chat_answer(
                            question, "capability", {"tool": "general"}, lang)
                        # _chat_answer 生成失败会回退到内置 chitchat 模板，
                        # 此时不能把模板当"本轮生成正文"，如实标未生成。
                        if (_g_res.get("generated_by") != "llm" or
                                "这句我没有对应的数据或工具" in _g_ans):
                            raise ValueError("capability synthesis unavailable")
                        ans = _g_ans
                        # 2026-12-14：能力/范围正文由模型生成，若它承诺了本轮并未执行的
                        # 动作（「由工具实际绘制」「我就取某天出图」），丢弃该正文，
                        # 改用代码实算事实文本；命中片段只进 trace，不给用户看。
                        _ph = _false_promise_hit(_g_ans)
                        if _ph:
                            ans = _f_ans
                        # 结果类型仍用代码实算的范围/能力事实，供前端与证据链核对；
                        # 只把**正文**换成模型基于同一份事实生成的表达。
                        res = dict(_f_res)
                        res["model_answer"] = _g_ans
                        res["model_result"] = _g_res
                        res["read_only_facts"] = {
                            "data_range": _f_res.get("data_range"),
                            "capabilities": _f_res.get("capabilities"),
                            "not_included": _f_res.get("not_included")}
                        if sig.get("memory_ask"):
                            _m_ans, _m_res = self._memory_answer(question)
                            _facts = {
                                "kind": _m_res.get("kind"),
                                "answer_head": _m_ans[:200],
                                "note": "会话记忆由代码实算，模型只据此组织语言"}
                            res["read_only_facts"]["session_memory"] = _facts
                            # 让模型基于实算记忆事实表达，而不是套能力清单；
                            # 若模型正文偏离事实（编造交互），回退到实算文本。
                            try:
                                _mm = self._generative_reply(
                                    question + "\n\n[只读事实：%s]" % json.dumps(
                                        _facts, ensure_ascii=False)[:400],
                                    "memory", lang or "zh")[0]
                                ans = _mm
                                res["_trace"]["memory_synthesis"] = "llm"
                            except Exception:
                                ans = _m_ans
                                res["_trace"]["memory_synthesis"] = "code-facts"
                        res["_trace"] = dict(_f_res.get("_trace") or {})
                        res["_trace"].update({"intent_plan": validated,
                                              "via": "llm-intent",
                                              "query_executed": False,
                                              "facts_source": "code-computed"})
                        if _ph:
                            # 只在证据链里留证：模型正文被空承诺兜底替换过。
                            res["_trace"]["promise_removed"] = _ph
                    except Exception:
                        # 生成失败：保留实算事实卡，明确标注"解释未生成，可重试"，
                        # 不用模板话术冒充模型正文，也不标成已生成。
                        _caps = ", ".join(str(x) for x in
                                          (_f_res.get("capabilities") or [])[:3])
                        ans = f"当前数据为 {self.ds.source}，覆盖 {self._date_range[0]} 至 {self._date_range[1]}。可做 {_caps or '道路时段分析'}。"
                        res = dict(_f_res)
                        res["_trace"] = dict(_f_res.get("_trace") or {})
                        res["_trace"].update({"intent_plan": validated,
                                              "via": "llm-intent",
                                              "query_executed": False,
                                              "synthesis_status": "not_generated"})
                    route = {"tool": "general", "params": {"scope": True},
                             "road_hint": None, "rationale": "模型理解为能力范围问句",
                             "via": "llm-intent"}
                    return {"tool": "general", "params": {"scope": True}, "answer": ans,
                            "result": res, "trace": res["_trace"], "route": route,
                            "via": route.get("via"), "synth_via": "llm"}
            # 上一轮有序日期解析成功已生成 forced_route 时，不再走澄清卡。
            if forced_route is not None and intent == "clarify":
                intent = "query_tool"
            if intent == "clarify":
                # 2026-12-13：模糊「任意/最近一周」→ 确定性示例周直接算，不甩空卡。
                _ex = self._answer_example_week(question, lang)
                if _ex:
                    return _ex
                # 站内页面路径是只读事实：模型判不清"要哪个链接"时，
                # 由代码给出完整路径卡片，正文由模型基于该事实表达，
                # 而不是甩一张空澄清卡、更不是模板业务答案。
                if _is_site_link_question(question):
                    _f_ans, _f_res = _site_links_answer(
                        question, self._last_get() or {})
                    try:
                        _g = self._generative_reply(
                            question + "\n\n[只读事实：站内可用页面 %s。约束：只能说明这些页面路径及用途；不得声称已执行或即将执行任何查询/出图，不得给出具体日期、参数或数值]" % ", ".join(
                                _f_res.get("links") or []),
                            "chitchat", lang or "zh")[0]
                        ans = _g + "\n\n" + "\n".join(
                            "· [%s](%s)" % (x, x) for x in
                            (_f_res.get("links") or []))
                    except Exception:
                        ans = _f_ans
                    res = dict(_f_res)
                    res["_trace"] = dict(res.get("_trace") or {})
                    res["_trace"].update({"intent_plan": validated,
                                          "via": "llm-intent",
                                          "read_only_facts": "site_links"})
                    route = {"tool": "general", "params": {"site_links": True},
                             "road_hint": None,
                             "rationale": "模型理解后由只读页面事实生成表达",
                             "via": "llm-intent"}
                    return {"tool": "general", "params": {"site_links": True},
                            "answer": ans, "result": res, "trace": res["_trace"],
                            "route": route, "via": "llm-intent", "synth_via": "llm"}
                ans, res = self._intent_clarify_answer(
                    question, {"code": "needs_user",
                               "message": validated.get("reason") or "意思还不够明确"},
                    validated)
                res["_trace"]["intent_plan"] = validated
                route = {"tool": "general", "params": {}, "road_hint": None,
                         "rationale": "模型判断需要用户确认", "via": "llm-intent"}
                return {"tool": "general", "params": {}, "answer": ans,
                        "result": res, "trace": res["_trace"], "route": route,
                        "via": route.get("via"), "synth_via": "deterministic"}
            if intent == "refuse_out_of_scope":
                # 不要用通用 capability_tool：它会拿主数据集日期范围回答，
                # 用户问 Chicago 的动态交通量时会得到不相干的 LA 范围。
                # 11-22：按内容分流，避免「Chicago 天气因素事故」被套上
                # 「没有动态交通量」这种不相干的拒绝理由。
                _qd = re.sub(r"\s+", "", (question or "").lower())
                # 2026-12-13：导出「对话历史/本次会话」是界面功能，不能套动态交通量模板。
                _asks_meta_export = knowledge.is_chat_export(question)
                _asks_volume = (
                    sig.get("unsupported_metric") or
                    _is_unsupported_metric_question(question) or
                    (any(k in _qd for k in ("每小时", "逐时", "按小时", "小时")) and
                     any(k in _qd for k in ("多少车", "车数", "过了多少", "几辆"))))
                if _asks_meta_export:
                    ans, res = self._meta_export_answer(question)
                elif _is_causal_claim_question(question):
                    ans, res = self._causal_claim_answer(question)
                elif _asks_volume:
                    # 真问「每小时过了多少车」这类动态交通量，必须直说做不了，
                    # 不能被 Chicago 范围说明冲淡（回归 O-capability）。
                    ans, res = self._unsupported_metric_answer(question)
                elif (sig.get("realtime") or
                      any(k in _qd for k in ("实时", "当前路况", "现在堵",
                                             "今天的路况", "当下路况", "live"))):
                    # 2026-12-14：实时类拒绝有自己的实话，不能落到交通量模板。
                    ans, res = self._realtime_unavailable_answer(question)
                elif sig.get("chicago"):
                    ans, res = self._chicago_scope_answer(question)
                else:
                    ans, res = self._unsupported_metric_answer(question)
                res["_trace"].update({"intent_plan": validated,
                                      "via": "llm-intent"})
                route = {"tool": "capability",
                         "params": {"question": question},
                         "road_hint": None,
                         "rationale": "模型理解为当前能力不支持",
                         "via": "llm-intent"}
                return {"tool": "capability", "params": {"question": question},
                        "answer": ans, "result": res, "trace": res["_trace"],
                        "route": route, "via": route.get("via"),
                        "synth_via": "deterministic"}
            elif intent == "query_tool":
                _pp = dict(validated.get("params") or {})
                if validated["tool"] == "dashboard_stats" and _pp.get("output") == "map":
                    mapped = self._ranked_day_map(question, _pp)
                    if mapped:
                        mapped["trace"]["intent_plan"] = validated
                        mapped["trace"]["planner_status"] = "ok"
                        return mapped
                    return {"tool": "dashboard_stats", "result": {"available": False},
                            "answer": "该范围没有可用于排名的有效日期。", "trace": {"via": "rank-map-empty"}}
                # 上一轮有序日期的 ordinal 引用（第一个/最后一个…）：
                # 用户原句里的事实由代码解析，不能让模型猜或漏传。
                if _ordinal_date and _pp.get("date") != _ordinal_date:
                    _pp["model_original_date"] = _pp.pop("date", None)
                    _pp["date"] = _ordinal_date
                    _pp["date_from_ordinal"] = True
                # 「几点最慢 / 逐小时」且日期落在 Dashboard 全量 207 路范围内
                # （2012-03-01~06-27）时，不能用 12 路抽样的 daily_profile
                # （只到 2012-05-13），改走 dashboard_stats 的 hourly。
                _qd = re.sub(r"\s+", "", (question or "").lower())
                _hour_words = any(k in _qd for k in
                                  ("几点", "小时", "逐时", "每小时", "日内"))
                if (_ordinal_date and _hour_words and
                        "2012-03-01" <= _ordinal_date <= "2012-06-27"):
                    _pp = {"question": question, "metric": "hourly",
                           "date": _ordinal_date,
                           "date_from_ordinal": True,
                           "model_original_tool": validated["tool"]}
                    forced_route = {"tool": "dashboard_stats",
                                    "params": _pp, "road_hint": None,
                                    "rationale": "上一轮有序日期 + 全量看板日内口径",
                                    "via": "llm-intent", "intent_plan": validated}
                else:
                    forced_route = {"tool": validated["tool"],
                                    "params": _pp, "road_hint": None,
                                    "rationale": "模型理解后由完整工具清单唯一匹配",
                                    "via": "llm-intent",
                                    "intent_plan": validated}
        # 生成式对话优先：开放问句直接交给大模型，跳过「JSON 路由 → 能力边界卡」
        # 这条老链路。硬越界 / 状态 / 档案 / 模型身份仍然走各自的确定性路径。
        if (sig["generative"] and not sig["hard_refusal"] and
                not sig["status"] and not sig["dossier"] and
                forced_route is None and fallback_route is None):
            route = {"tool": "general",
                     "params": {"chat": sig["chat"] or "open"},
                     "road_hint": None,
                     "rationale": "生成式对话层：开放问句不进工具路由",
                     "via": "llm-chat"}
            ans, res = self._chat_answer(
                question, sig["chat"] or "open", route, lang or "zh")
            return {"tool": "general", "params": {}, "answer": ans,
                    "result": res, "trace": res["_trace"], "route": route,
                    "via": route.get("via"),
                    "synth_via": ("llm" if res.get("generated_by") == "llm"
                                  else "rule-chat")}
        # 芝加哥旁路信号守门：先于生成式与复合任务，强制走确定性旁路工具。
        # 否则 LLM 会按"我只有 METR-LA"的 system 事实自由回答"芝加哥未接入"。
        if sig.get("chicago") and "chicago_query" in self.tool_catalog and forced_route is None:
            # 动态交通量没有对应数据：不能被 chicago 强制路由用事故条数顶包。
            # 能力询问（能…吗）保留模型理解路径，其余直接给边界说明+相近选项。
            _vq2 = re.sub(r"\s+", "", (question or "").lower())
            _veh2 = (
                any(k in _vq2 for k in ("每小时", "逐时", "按小时", "小时车")) and
                any(k in _vq2 for k in ("多少车", "车数", "过了多少", "几辆车", "多少辆车")))
            if _veh2 and not _is_capability_ask_question(question):
                _ans, _res = self._unsupported_metric_answer(question)
                return {"tool": "capability", "params": {"question": question},
                        "answer": _ans, "result": _res, "trace": _res["_trace"],
                        "route": {"tool": "capability", "via": "deterministic-guard",
                                  "rationale": "动态交通量未接入，不用事故记录顶包"},
                        "via": "deterministic-guard", "synth_via": "deterministic"}
            route = {"tool": "chicago_query", "params": {"question": question},
                     "road_hint": None, "rationale": "信号守门：芝加哥旁路真实 CSV",
                     "via": "deterministic-guard"}
            res = self.execute("chicago_query", route["params"])
            self._fire_exec(res, "chicago_query", question)
            self._remember_focus("chicago_query", res)
            ans, trimmed, synth_via = self.synthesize(question, "chicago_query", res, lang)
            trace = res.get("_trace") if isinstance(res, dict) else None
            return {"tool": "chicago_query", "params": route["params"], "answer": ans,
                    "result": trimmed, "trace": trace, "route": route,
                    "via": route.get("via"), "synth_via": synth_via}

        # 复合任务已前置到 _answer_impl 开头（见 _composite_parts），
        # 此处不再重复判定，保持单一决策入口。
        # 硬越界连路由模型都不要问：避免把越界请求发给模型再丢弃。
        if sig["hard_refusal"] and forced_route is None and fallback_route is None:
            forced_route = {"tool": "capability",
                            "params": {"question": question},
                            "road_hint": None,
                            "rationale": "信号守门：地区/实时/年份越界",
                            "via": "deterministic-guard"}
        # 优先级：模型规划结果 > 确定性兜底（无 LLM / 模型故障）> 常规路由
        route = forced_route or fallback_route or self.route(question)
        tool = route["tool"]

        # 统一信号守门：外部地区 / 实时路况 / 越界年份，无论大模型怎么路由
        # 都不许换个工具编数据。这是对 LLM 误路由的硬约束，不只是兜底分支。
        # 例外：带具体日期的看板查询保留 dashboard_stats —— 它是确定性工具，
        # 会按 2012-03-01~06-27 自己拒绝并给出看板范围，不编数；
        # 若在这里改成 capability，就会拿主数据集 28 天窗口 + 芝加哥问法顶包。
        _dash_date_query = (tool == "dashboard_stats" and
                            bool(route.get("params", {}).get("date")))
        if sig["hard_refusal"] and tool != "capability" and not _dash_date_query:
            route = {"tool": "capability", "params": {"question": question},
                     "road_hint": None, "rationale": "信号守门：地区/实时/年份越界",
                     "via": route.get("via")}
            tool = "capability"
        # 单路全景档案同样要守门：即使大模型把它当成寒暄，也不许只回一段能力介绍
        if sig["dossier"] and not sig["hard_refusal"] and tool != "road_dossier":
            route = {"tool": "road_dossier", "params": {},
                     "road_hint": None, "rationale": "信号守门：单路全景档案意图",
                     "via": route.get("via")}
            tool = "road_dossier"
        # 系统状态元问题：盖过 LLM 路由，用实算状态正面回答
        if sig["status"] and not sig["hard_refusal"] and tool != "general":
            route = {"tool": "general", "params": {"status": True},
                     "road_hint": None, "rationale": "信号守门：系统状态元问题",
                     "via": route.get("via")}
            tool = "general"
        # 对话意图守门：LLM 也不许把「你能理解我说话吗」路由去算一份数据
        if sig["chat"] and not sig["hard_refusal"] and tool != "general":
            route = {"tool": "general", "params": {"chat": sig["chat"]},
                     "road_hint": None, "rationale": "信号守门：对话意图",
                     "via": route.get("via")}
            tool = "general"
        # 数据出处元问题：盖过 LLM 路由，用实算画像正面回答，不甩能力清单。
        # 对话意图（尤其 model 身份问句）优先，别把「你基于什么模型」抢成数据介绍。
        if (sig["source"] and not sig["chat"] and not sig["hard_refusal"]
                and tool != "general"):
            route = {"tool": "general", "params": {"source": True},
                     "road_hint": None, "rationale": "信号守门：询问数据出处",
                     "via": route.get("via")}
            tool = "general"
        # general 只在寒暄 / 系统状态 / 对话层时保留；其余「不会/越界」
        # 统一交给能力边界真工具，走正常 execute → 带 _trace，
        # 后端与离线样张说同一套话，不再硬编码答案。
        if (tool == "general" and not sig["status"] and not sig["chat"] and
                not sig["source"] and
                not any(k in (question or "") for k in _GENERAL_KEYWORDS)):
            route["tool"] = "capability"
            route["params"] = {"question": question}
            tool = "capability"
        # LLM 路由能力边界时常给空 params，统一补上原问句，scope 才能实算
        if tool == "capability":
            route["params"]["question"] = question
        # 两种路由（LLM / 确定性兜底）都在这里补上下文，避免追问被当成孤立问题
        if tool == "visualize_map" and not route["params"].get("focus"):
            f = self._resolve_focus(question)
            if f:
                route["params"]["focus"] = f
        if tool == "general":
            if sig["status"]:
                ans, res = self._status_answer()
                return {"tool": "general", "params": {}, "answer": ans,
                        "result": res, "trace": res["_trace"], "route": route,
                        "via": route.get("via")}
            if sig["chat"] or route["params"].get("chat"):
                ans, res = self._chat_answer(
                    question, sig["chat"] or route["params"].get("chat"), route,
                    lang or "zh")
                return {"tool": "general", "params": {}, "answer": ans,
                        "result": res, "trace": res["_trace"], "route": route,
                        "via": route.get("via"),
                        "synth_via": ("llm" if res.get("generated_by") == "llm"
                                      else "rule-chat")}
            if sig["source"] or route["params"].get("source"):
                ans, res = self._source_answer()
                return {"tool": "general", "params": {}, "answer": ans,
                        "result": res, "trace": res["_trace"], "route": route,
                        "via": route.get("via")}
            ans, res = self._capability_overview_answer(question, False)
            return {"tool": "general", "params": {}, "answer": ans,
                    "result": res, "trace": res["_trace"], "route": route,
                    "via": route.get("via"), "synth_via": "deterministic"}
        # 原句是事实，不是模型可复述的参数：无论模型漏传、改写还是给全，
        # 执行层一律用用户原句覆盖，避免 map_query 拿到空/错的 q 跑出全量统计。
        # 只改执行入参；validated.params / intent_plan 保留模型原始值供审计。
        if tool == "chicago_query":
            route.setdefault("params", {})["question"] = question
        # 看板同理：模型路由可能只给 {"metric":"overview"}，而确定性回答需要
        # 用户原句判断「问的是均速还是总数」。原句是事实，执行层一律覆盖。
        if tool == "dashboard_stats":
            route.setdefault("params", {})["question"] = question
        if tool == "query_traffic":
            road = (route["params"].get("road_id") or route["params"].get("road_hint") or
                    route.get("road_hint") or sig["road"])
            if not road:
                return self._query_clarification(question, lang, "road")
            route["params"]["road_id"] = road
        res = self.execute(tool, route["params"])
        self._fire_exec(res, tool, question)
        self._remember_focus(tool, res)
        ans, trimmed, synth_via = self.synthesize(question, tool, res, lang)
        trace = res.get("_trace") if isinstance(res, dict) else None
        if route.get("intent_plan") and isinstance(trace, dict):
            trace["intent_plan"] = route["intent_plan"]
        return {"tool": tool, "params": route["params"], "answer": ans,
                "result": trimmed, "trace": trace, "route": route,
                "via": route.get("via"), "synth_via": synth_via}
