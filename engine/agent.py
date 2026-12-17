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
from datetime import datetime, timezone

from engine.llm_client import SJTUClient
from engine.plan import split_subquestions
from engine import hourly_speed, replay, direct_queries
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
    _has_date = bool(re.search(r"20\d{2}-\d{2}-\d{2}", q))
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
    return any(k in q for k in ("跳转链接", "链接", "网址", "地址", "打开看板",
                               "怎么看", "在哪看", "给我看看", "进看板", "页面入口"))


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
    "composite": ("复合问句拆解：一句话里含多个独立子问题（如「哪些路恶化最明显？"
                  "主要发生在什么时段？有哪些疏导措施？」）时，依次规划并执行多件工具，"
                  "每步独立带证据溯源，最后汇总成一份有数据依据的诊断与建议。"),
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
                  "接着说", "继续说", "那然后呢")),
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
    return bool(volume and temporal)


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
    if not ask_tail:
        return False
    if any(k in q for k in asks):
        return True
    return any(k in q for k in ("能", "可以", "支持"))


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


class TrafficAgent:
    def __init__(self, dataset, llm=None):
        self.ds = dataset
        self.tool_catalog = TOOL_CATALOG.copy()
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

    # ---------- 会话隔离访问器 ----------
    # 会话 ID 由 Web 外壳注入到线程本地；命令行/测试不注入则用 default，
    # 保证既有测试与老客户端行为逐字不变。所有共享状态的读写都走这里。
    def _sid(self):
        return getattr(self._local, "session_id", None) or self._DEFAULT_SESSION

    def _set_session(self, session_id):
        self._local.session_id = (str(session_id).strip() or self._DEFAULT_SESSION
                                  if session_id is not None else self._DEFAULT_SESSION)

    def _history(self):
        sid = self._sid()
        with self._chat_lock:
            return list(self._chat_history.get(sid) or [])

    def _push_chat(self, question, reply):
        sid = self._sid()
        with self._chat_lock:
            h = self._chat_history.setdefault(sid, [])
            h.append({"role": "user", "content": question})
            h.append({"role": "assistant", "content": reply})
            if len(h) > self._CHAT_HISTORY_MAX:
                del h[:-self._CHAT_HISTORY_MAX]

    def _last_get(self):
        return self._last.get(self._sid()) or {}

    def _last_set(self, value):
        self._last[self._sid()] = value

    def _focus_get(self):
        return self._ctx_focus.get(self._sid()) or []

    def _focus_set(self, items):
        self._ctx_focus[self._sid()] = items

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
        rt = self.runtime or {}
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

    def _generative_reply(self, question, intent, lang):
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
            "5) 不要输出 Markdown 标题、编号列表或 JSON；就是几句正常的话。"
        ) % (lang_name, self._chat_context())
        # 目标语言强指令：system 末尾 + 用户消息末尾双保险，deepseek 对末尾指令遵循更好。
        if lang_force:
            system = system.rstrip() + "\n\n" + lang_force
        history = self._history()
        user_content = question + (("\n\n[" + lang_force + "]") if lang_force else "")
        messages = [{"role": "system", "content": system}] + history + [
            {"role": "user", "content": user_content}]
        text = self.llm.chat(messages, temperature=0.75, max_tokens=320,
                             timeout=45, retries=1)
        text = (text or "").strip()
        if not text:
            raise ValueError("模型返回空文本")
        # 语言校验：目标非中文时，若返回仍含大量中文（CJK 占比高），视为未遵循语言，
        # 抛异常让 _chat_answer 降级到确定性译本，确保越语/英语界面永不出现中文回答。
        if (lang or "zh") != "zh":
            cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
            if len(text) and cjk / len(text) > 0.1:
                raise ValueError("reply not in target language (lang=%s)" % (lang or "zh"))
        return text, {"model": getattr(self.llm, "model", "unknown"),
                      "history_turns": len(history) // 2,
                      "lang": lang or "zh", "intent": intent}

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
        # 抽 YYYY-MM-DD / M月D日 / M-D；抽不到返回 None（引擎选观测最完整的一天）
        q = question or ""
        m = re.search(r"((?:19|20)\d{2})[-/年](\d{1,2})[-/月](\d{1,2})", q)
        if m:
            return "%04d-%02d-%02d" % (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        m = re.search(r"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]", q)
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

    def _signals(self, question):
        q = question or ""
        stripped = re.sub(r"20\d{2}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}\s*日?", " ", q)
        my = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", stripped)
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
                for _kind, _words in _CHAT_INTENTS:
                    if any(k in ql for k in _words):
                        chat = _kind
                        break
                if chat is None and any(k in ql for k in _CHITCHAT_WORDS):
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
                _cp_sig = _condition_parser.parse_cause_condition(q, llm=None)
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
        hy = re.search(r"((?:19|20)\d{2})\s*[-/年]\s*(\d{1,2})\s*[-/月]?\s*(\d{1,2})?\s*日?", q)
        if hy:
            ctx["date_from"] = "%s-%02d-%02d" % (hy.group(1), int(hy.group(2)), int(hy.group(3) or 1))
            ctx["date_to"] = ctx["date_from"]
        elif re.search(r"((?:19|20)\d{2})\s*年", q):
            y = re.search(r"((?:19|20)\d{2})\s*年", q).group(1)
            ctx["date_from"], ctx["date_to"] = y + "-01-01", y + "-12-31"
        hm = re.search(r"(?:上午|下午|早上|晚上)?\s*(\d{1,2})\s*点", q)
        if hm:
            h = int(hm.group(1))
            if "下午" in q or "晚上" in q:
                h += 12 if h < 12 else 0
            ctx["hour_from"] = ctx["hour_to"] = min(h, 23)
        # 成因筛选：统一交给 condition_parser（单一事实来源）。
        # 旧实现用"让行专用短语列表"判正向意图，"跟车太近虽在词表却判 False"
        # 导致静默全量——这是 GPT 第三轮指出的根因。新解析器用通用句式 + 40 枚举白名单。
        # 注意：agent 侧只做确定性解析（llm=None），不做模型理解。
        # 受约束 LLM 理解统一在 map_query 真正执行查询前做一次，避免同一次
        # 问答调两次模型、也避免 fast 首屏被模型拖慢。这里的结果仅用于 ctx。
        cp = (_condition_parser.parse_cause_condition(q, llm=None) if _condition_parser else
              {"status": "none", "mode": None, "values": [], "conditions": [],
               "candidates": [], "reason": "解析器不可用"})
        ctx["condition_parse"] = cp
        if cp["status"] == "ok":
            if cp["mode"] == "include":
                ctx["cause_include"] = cp["values"]
                ctx["cause_include_label"] = "、".join(
                    c["label"] for c in cp["conditions"])
                ctx["cause_evidence"] = [c["evidence"] for c in cp["conditions"]]
            else:
                ctx["cause_exclude"] = cp["values"]
                ctx["cause_exclude_label"] = "、".join(
                    c["label"] for c in cp["conditions"])
                ctx["cause_evidence"] = [c["evidence"] for c in cp["conditions"]]
        elif cp["status"] == "crash_type":
            ctx["crash_type"] = cp["values"]
            ctx["crash_type_label"] = "、".join(c["label"] for c in cp["conditions"])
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
                select_n=params.get("select_n"))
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
            return analyze_time_slots_tool(self.ds, road_ids=rids, hour_range=params.get("hour_range"))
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
            return daily_profile_tool(self.ds, date=params.get("date"),
                                      road_id=params.get("road_id"))
        if tool == "visualize_heatmap":
            w = (params.get("window") or "W1").upper()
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
                    "n_days", "links", "window_pick", "caliber_note",
                    "ranked_days", "select_n", "ranked_by", "coverage_note",
                    "provenance", "kpi", "top10", "top_n", "sensor_id", "sensor",
                    "n_buckets", "n_days", "eligible",
                    "excluded_below_threshold", "coverage_threshold",
                    "available_from", "available_to", "asked_date", "dataset",
                    "not_this", "example", "example2", "source_md5",
                    "error")
                   if k in res}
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
            # 全局统计实算后随结果一起交给 LLM：ranking_top 只有前 6 条，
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
                "ranking_top": res.get("ranking", [])[:6],
                "absolute_top": res.get("absolute_top"),
                "stability": res.get("stability"),
                "n_ranked": len(res.get("ranking", [])),
                "excluded": [{"road": v["road_name"], "coverage": v["coverage"]}
                             for v in _pr.values()
                             if not v.get("passes_cov")],
                "trace": res.get("_trace"),
                "hint": ("summary(_from_all_roads) 是全部参与排名道路的实算统计；"
                         "ranking_top 只列前 6 条，不许据此推断全体符号，"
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
            if n in out:
                return True
            m = re.match(r"(\d{4})-(\d{2})-(\d{2})$", n)
            if m:
                y, mo, d = m.groups()
                return any(k in text for k in (
                    "%s-%s-%s" % (y, mo, d), "%s-%d-%d" % (y, int(mo), int(d)),
                    "%d月%d日" % (int(mo), int(d)), "%s/%s/%s" % (y, mo, d)))
            return any(o.startswith(n) for o in out)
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
                          "后者看本周相对上周的变化；下方结果卡两者都给了。")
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
            return head + "\n\n日内典型曲线共 %s 个小时桶；口径为跨日同钟点聚合，与按日趋势不同。" % (
                res.get("n_buckets"))
        return head + _scope_block + "\n\n已返回看板统计结果。"

    def synthesize(self, question, tool, res, lang="zh"):
        trimmed = self._trim(tool, res)

        def fallback_text(original):
            if lang == "en":
                return "An English explanation is unavailable. See the structured results for the computed values."
            if lang == "vi":
                return "Chưa có phần diễn giải tiếng Việt. Hãy xem số liệu trong kết quả phân tích."
            return original

        def valid_answer(text, baseline, key_numbers):
            if lang in ("en", "vi") and direct_queries.language(text, default="en") != lang:
                return False
            return bool(text) and self._synth_numbers_ok(baseline, text, key_numbers)

        if getattr(self._local, "fast_mode", False):
            # 结果先出：数字/图表/来源已由工具算好，用确定性摘要立即返回，
            # 不调 LLM（实测合成中位 21s，工具仅 45ms）。标记 synth_via
            # 供前端区分"先出的结果"与"后补的解释"。
            return fallback_text(self._format_basic(question, tool, res)), trimmed, "deterministic-fast"
        if tool == "dashboard_stats":
            # 2026-11-24 22:1x：正文也由模型基于同一份结构化结果生成，
            # 数字/日期/链接仍由程序提供。模型只组织语言，不改数。
            # 关键数字逐项校验；失败回退确定性正文并如实标注未生成。
            _zh = self._dashboard_answer(question, res)
            if self.llm is None or res.get("error"):
                return fallback_text(_zh), trimmed, "deterministic" if lang == "zh" else "fallback(localized-status)"
        elif tool == "chicago_query":
            # 芝加哥旁路：答案由 map_query 从真实 CSV 当场算出，一字不改直接用，
            # 绝不交给 LLM 改写（避免数字被润色错）。
            _zh = str(res.get("answer") or "未能从芝加哥数据得到答案。")
            if lang == "zh" or self.llm is None:
                return fallback_text(_zh), trimmed, "deterministic" if lang == "zh" else "fallback(localized-status)"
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
                    if valid_answer(ans, _zh, _kn):
                        break
                    if _synth_try == 0:
                        # 首轮空返回或漏数字：追加一次明确指令重试，不换数据。
                        _synth_msgs = list(_synth_msgs) + [
                            {"role": "user", "content":
                             "Try again in the specified target language. Preserve the required tool values."}]
                if valid_answer(ans, _zh, _kn):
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
                        else:
                            scope = {"en": "Analysis window", "vi": "Khoảng thời gian phân tích"}[lang]
                            ans += f"\n\n**{scope}**: {_actual.replace('、', ', ')}"
                        db = (res.get("links") or {}).get("dashboard")
                        if db:
                            label = {"en": "Open dashboard", "vi": "Mở dashboard", "zh": "打开看板查看"}[lang]
                            ans += f"\n\n[{label}]({db})"
                    return ans, trimmed, "llm"
                return fallback_text(_zh or self._format_basic(question, tool, res)), trimmed, "fallback(output-check)"
            except Exception as e:
                return fallback_text(self._format_basic(question, tool, res)), trimmed, f"fallback({type(e).__name__})"
        return fallback_text(self._format_basic(question, tool, res)), trimmed, "fallback(no-llm)"

    # ---------- 复合问句：一次规划多件工具 ----------
    def _answer_composite(self, question, parts):
        steps, evidence = [], []
        # 2026-11-22 修复：拆解判据用 _route_fallback（对「它们的峰值时段是什么」
        # 判 analyze_time_slots），但递归执行用 _signals，该句因含代词且
        # data_ask=False 落进 llm-chat/general 被跳过 → 只剩 1 步就回退成单工具。
        # 确定性兜底：若递归落 general/capability 而拆解阶段给它分配了真实
        # 分析工具，按同一工具重跑一次（默认参数，不编数字、不改问句语义），
        # 保证「判定两件工具、执行也是两件」。不改用户看到的子句文本。
        for p in parts:
            # 决策类子任务要带上前面几步的真实诊断结论，措施才不是空泛模板
            aq = p
            if any(k in p for k in ("措施", "疏导", "建议", "治理", "对策")) and evidence:
                aq = p + "（前序诊断结论：" + "；".join(evidence) + "）"
            sub = self.answer(aq, _composite=False)
            # 判定与执行统一：拆解阶段 _route_fallback 给这个子句分配了真实
            # 分析工具，但递归执行可能因 data_ask=False 落进 general/对话。
            # 此时按同一份确定性工具重跑一次（用默认参数，不编数字、不改问句
            # 语义），避免「判定说要两件工具、执行只剩一件」导致整句回退。
            if sub.get("tool") in ("general", "capability"):
                expected = self._route_fallback(p)["tool"]
                if expected not in ("general", "capability"):
                    sub = self.answer(p + "（按前序同一数据集工具：" + expected + "）",
                                      _composite=False)
            if sub["tool"] in ("capability", "general"):
                continue
            steps.append({
                "q": p, "tool": sub["tool"], "params": sub.get("params") or {},
                "answer": sub["answer"], "result": sub.get("result"),
                "trace": sub.get("trace"), "via": sub.get("via"),
                "synth_via": sub.get("synth_via"),
            })
            # 只从真实返回里提取结论关键词，不编造
            t, res = sub["tool"], sub.get("result") or {}
            if t == "analyze_time_slots" and (res.get("per_road") or {}):
                evidence.append("高峰低速反复出现")
            if t == "compare_periods" and (res.get("ranking_top") or []):
                evidence.append("绕行需求")
            if t == "detect_anomalies" and res.get("n_anom"):
                evidence.append("事故处置")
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
        """读取当前 Chicago 数据目录，只用于能力说明，不触发事故/许可统计。"""
        if self.ds.source == "uploaded_csv":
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
        {"q": "哪条路这周恶化最严重？",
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
        claims_event = any(k in q for k in ("打过招呼", "记得我", "你记得",
                                            "还记得", "记得之前", "记得刚才",
                                            "说过什么"))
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
                "只记当前这一段对话，而且很短：最多 %d 轮（%d 条消息），"
                "现在这段已经用了 %d 轮；超出就丢掉最早的，不往磁盘写。"
                "另外「上一轮查了哪条路」这类上下文只留 1 轮；"
                "查询结果按编号只留 15 分钟。"
                % (self._CHAT_HISTORY_MAX // 2, self._CHAT_HISTORY_MAX, turns_now)
            )
        ans = body + (
            " 换算成使用上的意思：刷新页面，前端聊天气泡清空；"
            "服务重启，服务端的对话记忆也清零；换个浏览器或设备，"
            "从头开始、不共享记忆。数字一律由确定性工具当场算，我这边不存任何统计结论。"
        )
        res = {
            "kind": "memory_facts",
            "question": question,
            "memory_turns_max": self._CHAT_HISTORY_MAX // 2,
            "memory_messages_max": self._CHAT_HISTORY_MAX,
            "turns_in_current_session": turns_now,
            "per_session": True,
            "persisted_to_disk": False,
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

    def _intent_clarify_answer(self, question, error, plan=None, *, lang="zh"):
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
            if lang == "en":
                ans = "The planning service is temporarily unavailable. Please retry the same question."
            elif lang == "vi":
                ans = "Dịch vụ phân tích câu hỏi tạm thời chưa khả dụng. Hãy thử lại cùng câu hỏi."
            res = {"kind": "intent_clarify", "needs_user": True,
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
        why = error.get("message") or "我还没可靠地判断你要做哪一项操作"
        candidates = error.get("candidates") or []
        extra = ""
        if candidates:
            extra = "可选方向是：" + "、".join(str(x) for x in candidates[:6]) + "。"
        missing = (plan or {}).get("missing_fields") or []
        if missing:
            extra += "还缺：" + "、".join(str(x) for x in missing[:4]) + "。"
        # 2026-11-24：规划失败只报本轮状态，不附带任何预录的「相近问法」
        # 业务推荐。那些 Chicago 例句是固定话术，会把因果/链接问句引向
        # 不相干的事故统计，属于用户要求删净的固定答复。
        ans = ("我读到你问的是「%s」，但目前还不能可靠确定该怎么执行：%s。%s"
               "为避免拿错数据，本轮不执行任何查询、也不给出业务答案；"
               "请把对象或动作说具体一点，或原句重试一次。" %
               (question or "", why, extra))
        if lang == "en":
            ans = "I couldn't identify a supported analysis. Which location, time period, and measure are you asking about?"
        elif lang == "vi":
            ans = "Tôi chưa xác định được phân tích phù hợp. Bạn muốn xem vị trí, khoảng thời gian và chỉ số nào?"
        res = {"kind": "intent_clarify", "needs_user": True,
               "error": error,
               "question": question, "plan": plan,
               "nearby_options": [],
               "_trace": {"tool": "intent_planner", "kind": "intent_clarify",
                          "query_executed": False,
                          "data_version": self.ds.version,
                          "computed_at": datetime.now(timezone.utc).isoformat()}}
        return ans, res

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
            "想看具体数字，直接问「哪条路这周恶化最严重」，或点页面上的示例问题。",
        ]
        return "\n".join(lines), res

    # ---------- 对外入口 ----------
    # ---------- 对话层：先接住人话，再谈边界 ----------
    def _chat_answer(self, question, kind, route, lang="zh"):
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
                "zh": "你好，我在。想聊两句还是查路况都行——查数据的话给我一个具体问题，比如「哪条路这周恶化最严重？」",
                "en": "Hi, I'm here. We can just talk, or you can ask for an analysis — e.g. \"Which road deteriorated most this week?\"",
                "vi": "Xin chào, tôi ở đây. Có thể trò chuyện hoặc hỏi phân tích — ví dụ \"Tuyến nào xuống cấp nhiều nhất tuần này?\"",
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
        if llm_usable:
            # 生成/降级两种结果都进记忆，下一轮才接得上；规则版不写，避免污染。
            self._push_chat(q, replies["zh"])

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
        sug = (self.suggestions or [])[:4] or ["哪条路这周恶化最严重？"]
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
        return replies["zh"], res

    def _fire_exec(self, res, tool, question):
        cb = getattr(self._local, "on_exec", None)
        if cb:
            try:
                cb(res, tool, question)
            except Exception:
                pass  # 存储失败不能拖垮回答本身

    def answer(self, question, _composite=True, lang=None, fast=False, on_exec=None,
               session_id=None):
        """对外入口：跑完一次回答后记下真实结论，供下一轮追问接得上。

        session_id：Web 外壳传来的会话标识（浏览器标签/设备级）。
        不传则用 default，保证命令行、回归测试与老客户端行为逐字不变。
        复合任务内部用 _composite=False 递归，不会污染上下文。
        lang 由 Web 外壳按界面语言传入（zh/en/vi），只影响生成式对话的用词。
        fast=True：跳过生成式合成，用确定性摘要立即返回（工具数字已算好）。
        实测（2026-11-17）：工具执行中位数 45ms，回答合成中位数 21.4s，
        故 fast 模式能让用户先看到数字/图表/来源，解释再异步补上。
        """
        # 会话 ID 写入线程本地：本线程这一轮所有访问器都按它隔离。
        # 用 try/finally 恢复，避免嵌套递归调用污染外层会话。
        _prev_sid = getattr(self._local, "session_id", None)
        self._set_session(session_id)
        try:
            return self._answer_once(question, _composite, lang, fast, on_exec)
        finally:
            self._local.session_id = _prev_sid

    def _answer_once(self, question, _composite=True, lang=None, fast=False, on_exec=None):
        # on_exec(res, tool, question)：execute 完成后回调，让调用方把同一份
        # 结果存进 result store。解释阶段只 synthesize 这份结果，不重跑工具。
        self._local.on_exec = on_exec
        if fast:
            self._local.fast_mode = True
            try:
                out = self._answer_impl(question, _composite, lang)
            finally:
                self._local.fast_mode = False
        else:
            out = self._answer_impl(question, _composite, lang)
        self._local.on_exec = None
        # 三阶段状态（只读、可追溯，不含模型内部思考、不含上游原始异常）。
        # planner_status 从实际 via 判定：经过模型规划才算 ok；
        # tool_status 看是否真的执行了工具；synthesis_status 看正文来源。
        _via = out.get("via") or ""
        _trace = out.get("trace") if isinstance(out.get("trace"), dict) else {}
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
        if _composite and out.get("tool") not in ("general", "capability"):
            ans = " ".join((out.get("answer") or "").split())
            self._last_set({"tool": out.get("tool"), "answer_head": ans[:160],
                            "result": out.get("result")})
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

    def _answer_impl(self, question, _composite=True, lang=None):
        lang = direct_queries.language(question, lang or "zh")
        direct = direct_queries.answer(self, question, lang)
        if direct is not None:
            return direct
        sig = self._signals(question)
        last = self._last_get() or {}
        prior = (last.get("result") or {}).get("params", {}) if last.get("tool") == replay.TOOL else {}
        follow = prior and re.search(r"准不准|准确|精度|误差|那.{0,4}分钟呢", question)
        if (self.ds.source == "METR-LA" and (replay.matches(question) or follow)
                and not sig.get("region_out") and not sig.get("chicago_word")
                and not _is_causal_claim_question(question)):
            params = replay.parameters(question, prior if follow or re.search(r"刚才|这个|该点|它", question) else None)
            result = replay.query(params)
            answer = replay.describe(result, lang)
            if (result["available"] and params["forecast"]=="speed" and not params.get("sensor")):
                example = {"en":"Example sensor replay","vi":"Ví dụ cảm biến"}.get(lang,"检测器示例回放")
                answer = example + " · " + answer
                if re.search(r"准|精度|误差|全网|模型|accura|error",question,re.I):
                    metrics = replay.network_metrics()
                    label = {"en":"Network test MAE (207 sensors)","vi":"MAE kiểm thử (207 cảm biến)"}.get(lang,"全网 207 个点的测试平均绝对误差")
                    answer = label + " · " + " / ".join(
                        f"{r['minutes']} min {float(r['mae_forest']):.2f} mph" for r in metrics
                        if not params.get("minutes") or r["minutes"]==params["minutes"]) + "\n" + answer
            if re.search(r"明天|今天|现在|实时|tomorrow|today|live",question,re.I):
                note = {"en":"Current observations are unavailable. Historical example:",
                        "vi":"Chưa có quan trắc hiện tại. Ví dụ lịch sử:"}.get(lang,"当前没有接入近期观测。以下为历史回放。")
                answer = note + " " + answer
            trace = {"tool": replay.TOOL, "params": result["params"], "data_source": params["forecast"],
                     "evaluation": "held-out test", "query_executed": result["available"]}
            self._fire_exec(result, replay.TOOL, question)
            return {"tool": replay.TOOL, "answer": answer, "result": result, "trace": trace,
                    "params": result["params"], "route": {"tool": replay.TOOL, "params": result["params"]},
                    "via":"deterministic", "synth_via":"deterministic"}
        missing = None
        if "chicago_query" not in self.tool_catalog and sig.get("chicago_word") and not any(
                term in self.ds.city.lower() for term in _CHICAGO_WORDS):
            missing = "当前未接入所问城市的观测。请提供该地区的道路编号、时间戳及速度或拥堵指数。"
        elif (_is_causal_claim_question(question) or ("天气" in question and "拥堵" in question)) and "chicago_query" not in self.tool_catalog:
            missing = ("要分析天气与拥堵的关系，需要同路段、同时段的交通和天气观测、时区与对照时段。"
                       "地图标注还需要事件经纬度。现有数据不足以归因。")
        elif sig.get("unsupported_metric") and "chicago_query" not in self.tool_catalog:
            missing = "车流量分析需要道路编号、计数时段和各时段的车辆数。"
        if missing:
            trace = {"tool": "capability", "data_version": self.ds.version, "query_executed": False}
            ans = f"当前数据为 {self.ds.source}（{self.ds.city}），覆盖 {self._date_range[0]} 至 {self._date_range[1]}。{missing}"
            return {"tool": "capability", "answer": ans, "params": {}, "trace": trace,
                    "result": {"available": False, "reason": missing, "_trace": trace},
                    "route": {"tool": "capability", "params": {}, "rationale": missing},
                    "via": "deterministic-guard", "synth_via": "deterministic"}
        day = self.sensor_hour_date(question, sig)
        if day:
            tool = "daily_slowest_sensor"
            result = hourly_speed.slowest(self.ds, day)
            result["show_map"] = sig["map"]
            answer = hourly_speed.describe(result, lang)
            trace = {"tool": tool, "data_source": self.ds.source, "data_version": self.ds.version,
                     "params": {"date": day}, "aggregation": "mean of finite positive raw speeds by sensor and hour",
                     "query_executed": result.get("reason") not in ("invalid_date", "out_of_range")}
            result["_trace"] = trace
            self._fire_exec(result, tool, question)
            return {"tool": tool, "answer": answer, "result": result, "trace": trace,
                    "params": trace["params"], "route": {"tool": tool, "params": trace["params"]},
                    "via": "deterministic", "synth_via": "deterministic"}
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
        if (not self._llm_enabled() or sig["hard_refusal"]) and sig.get("memory_ask"):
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
        # 没有的数据直接说没有，不能用 Chicago 事故数或单日速度切片顶包。
        # 11-22：补上「每小时过了多少车」这类没有「流量」二字的动态交通量问法，
        # 否则会落到后面的 chicago_query 强制路由，拿 13 条事故记录顶包车流量。
        _vq = re.sub(r"\s+", "", (question or "").lower())
        _asks_vehicle_volume = (
            any(k in _vq for k in ("每小时", "逐时", "按小时", "小时车")) and
            any(k in _vq for k in ("多少车", "车数", "过了多少", "几辆车", "多少辆车")))
        # 「能给出…吗/能否」是能力询问，按既有设计交给模型理解（O-capability）；
        # 直接下命令的「给我每小时过了多少车」才确定性拦截，避免多花一次模型调用。
        if ((not self._llm_enabled() or sig["hard_refusal"]) and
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
                None, lang=lang)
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
        _parts = self._composite_parts(question, sig, _composite)
        if _parts:
            return self._answer_composite(question, _parts)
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
            _profile = self.describe_data() + ("\n\n" + _facts_text if _facts_text else "")
            if _ordinal_date:
                _isig["ordinal_date"] = _ordinal_date
            try:
                plan = _intent_planner.build_plan(
                    self.llm, question, self.tool_catalog, _profile)
                validated, intent_error = _intent_planner.validate_plan(
                    plan, self.tool_catalog, _isig)
                if intent_error:
                    plan = _intent_planner.build_plan(
                        self.llm, question, self.tool_catalog, _profile,
                        intent_error)
                    validated, intent_error = _intent_planner.validate_plan(
                        plan, self.tool_catalog, _isig)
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
                # 上一轮有序日期已由代码解析成功时，「第一个日期几点最慢」
                # 不该因模型低置信而卡在澄清：只读事实足以确定查询参数。
                _qd2 = re.sub(r"\s+", "", (question or "").lower())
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
                    try:
                        _g = self._generative_reply(
                            question + "\n\n[只读事实：站内可用页面 %s]" % ", ".join(
                                _f_res.get("links") or []),
                            "chitchat", lang or "zh")[0]
                        _ans = _g + "\n\n" + "\n".join(
                            "· [%s](%s)" % (x, x) for x in
                            (_f_res.get("links") or []))
                    except Exception:
                        _ans = _f_ans
                    _res = dict(_f_res)
                    _res["_trace"] = dict(_res.get("_trace") or {})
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
                # 2026-11-24：模型可用但规划失败（限流/超时/无效输出/低置信）
                # 一律终止本轮，不执行工具、不给业务正文。降级只在完全无模型
                # （CLI / --no-llm）时由前置确定性守门提供，并如实标注 via。
                ans, res = self._intent_clarify_answer(question, intent_error, plan, lang=lang)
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
                    try:
                        _g_ans, _g_res = self._chat_answer(
                            question, "capability", {"tool": "general"}, lang)
                        # _chat_answer 生成失败会回退到内置 chitchat 模板，
                        # 此时不能把模板当"本轮生成正文"，如实标未生成。
                        if (_g_res.get("generated_by") != "llm" or
                                "这句我没有对应的数据或工具" in _g_ans):
                            raise ValueError("capability synthesis unavailable")
                        ans = _g_ans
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
                # 站内页面路径是只读事实：模型判不清"要哪个链接"时，
                # 由代码给出完整路径卡片，正文由模型基于该事实表达，
                # 而不是甩一张空澄清卡、更不是模板业务答案。
                if _is_site_link_question(question):
                    _f_ans, _f_res = _site_links_answer(
                        question, self._last_get() or {})
                    try:
                        _g = self._generative_reply(
                            question + "\n\n[只读事实：站内可用页面 %s]" % ", ".join(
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
                    validated, lang=lang)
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
                _asks_volume = (
                    sig.get("unsupported_metric") or
                    _is_unsupported_metric_question(question) or
                    (any(k in _qd for k in ("每小时", "逐时", "按小时", "小时")) and
                     any(k in _qd for k in ("多少车", "车数", "过了多少", "几辆"))))
                if _is_causal_claim_question(question):
                    ans, res = self._causal_claim_answer(question)
                elif _asks_volume:
                    # 真问「每小时过了多少车」这类动态交通量，必须直说做不了，
                    # 不能被 Chicago 范围说明冲淡（回归 O-capability）。
                    ans, res = self._unsupported_metric_answer(question)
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
