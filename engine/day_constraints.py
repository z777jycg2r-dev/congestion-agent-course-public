# -*- coding: utf-8 -*-
"""看板查询的用户约束解析与校验（模型路由 / 规则兜底共用）。

2026-11-24：用户实测「最拥堵三天」被兜底套成 15 天、被模型理解成
连续三天滑窗。根因是两条路径各写一套参数，且都不回看用户原句。
本模块只做一件事：从原句抽出**用户明确给的约束**，在执行前与
实际参数逐项对照；冲突或不可靠解析时要求确认，绝不静默套默认值。

设计边界：
- 不计算任何统计数字，只解析约束与校验参数。
- 「三天 / 3 天」都认；中文数字支持 一~三十。
- 「哪三天 / 最拥堵三天」= 独立日期排名（可不相邻）；
  「连续…三天」= 连续滑窗。两者用 day_mode 明确区分。
- 给了起止日期时，排名/滑窗都必须限定在该区间。
- 明确只问某一天时，禁止带任何窗口/排名参数。
"""
import re

_CN_NUM = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    "十一": 11, "十二": 12, "十三": 13, "十四": 14, "十五": 15,
    "十六": 16, "十七": 17, "十八": 18, "十九": 19, "二十": 20,
    "二十一": 21, "二十二": 22, "二十三": 23, "二十四": 24,
    "二十五": 25, "二十六": 26, "二十七": 27, "二十八": 28,
    "二十九": 29, "三十": 30,
}

_DATE = r"(20\d{2}-\d{2}-\d{2})"


def _norm(question):
    return re.sub(r"\s+", "", (question or "").lower())


def parse_day_count(question):
    """从原句抽「N 天」，返回 int 或 None。三天 / 3 天 / 连续最堵三天都认。"""
    q = _norm(question)
    # 「这一天 / 某一天 / 那一天」是单日指代，不是「要 1 天」的数量约束。
    # 先剔除这类词，避免把日内曲线问句误判成 day_rank。
    for w in ("这一天", "某一天", "那一天", "这一天里", "当天", "单日"):
        q = q.replace(w, "")
    # 「一天的变化 / 一天内 / 一天里」是时间范围描述，不是「选 1 天」。
    for w in ("一天的变化", "一天内", "一天里", "一天的", "一天情况"):
        q = q.replace(w, "")
    m = re.search(r"(\d{1,3})\s*天", q)
    if m:
        return int(m.group(1))
    for word in sorted(_CN_NUM, key=len, reverse=True):
        if word + "天" in q:
            # 「一天」在「一天的变化」等语境里是时间范围，不是选 1 天
            if word == "一" and any(k in q for k in ("变化", "曲线", "小时", "日内", "情况")):
                continue
            return _CN_NUM[word]
    return None


def parse_range(question):
    """抽显式起止日期，返回 (from, to)；单日返回 (date, date)。"""
    ds = re.findall(_DATE, _norm(question))
    if len(ds) >= 2:
        a, b = ds[0], ds[1]
        return (a, b) if a <= b else (b, a)
    if len(ds) == 1:
        return ds[0], ds[0]
    # 2026-12-21 B40 值守补：省略年份的 M-D 区间（如「5-01到5-10最拥堵三天」）。
    # 完整年份分支未命中时原逻辑直接返回 (None,None)，但 n_days=3 仍判 distinct，
    # 静默退化为全期排名、答出区间外日期（与完整年份写法行为不一致，违反
    # check_params 第3条「排名不得跑出用户给的起止日期」）。仅在「成对 M-D + 区间
    # 连接词」时补数据集年份 2012 限定区间；单个 M-D / 纯数字 / 中文月日均不碰。
    _m = re.search(r"(?<!\d)(\d{1,2})-(\d{1,2})(?:到|至|~|—|－)(\d{1,2})-(\d{1,2})(?!\d)",
                   _norm(question))
    if _m:
        a = "2012-%02d-%02d" % (int(_m.group(1)), int(_m.group(2)))
        b = "2012-%02d-%02d" % (int(_m.group(3)), int(_m.group(4)))
        return (a, b) if a <= b else (b, a)
    return None, None


def day_mode(question):
    """返回 'chosen' | 'single' | 'distinct' | 'consecutive' | 'overview'。

    - 明确某一天（带具体日期 + 当天/那天）→ single，禁止窗口
    - 「任选 / 随便 / 任意」→ chosen，取一段连续 N 天，不做最低滑窗
    - 「连续」+「最堵」→ consecutive 滑窗挑最低
    - 「最堵 N 天 / 哪 N 天最堵」→ distinct 独立日期排名
    """
    q = _norm(question)
    d1, d2 = parse_range(question)
    n = parse_day_count(question)
    single_words = ("当天", "那一天", "这天", "该日", "单日", "就这天")
    if d1 and d1 == d2 and any(w in q for w in single_words):
        return "single"
    if any(w in q for w in ("任选", "随便", "任意")) and n:
        return "chosen"
    if "连续" in q and n:
        return "consecutive"
    if n and any(w in q for w in ("最堵", "最拥堵", "拥堵", "最慢", "最低", "哪几天", "哪天")):
        return "distinct"
    if d1 and d1 == d2 and not n:
        return "single"
    if n and "连续" in q:
        return "consecutive"
    return "overview" if not n else "distinct"


def wants_visual(question):
    q = _norm(question)
    return any(w in q for w in ("可视化", "图上", "高亮", "画出来", "趋势图", "看看图"))


def extract_constraints(question):
    """统一约束结构，供两条路径共用。"""
    d1, d2 = parse_range(question)
    return {
        "n_days": parse_day_count(question),
        "date_from": d1,
        "date_to": d2,
        "mode": day_mode(question),
        "wants_visual": wants_visual(question),
        "question": question or "",
    }


def check_params(question, params):
    """执行前对照原句。返回 (ok, code, message)。

    有明确天数时禁止套用默认 15 天；天数/日期/形式冲突一律要求确认。
    只检查约束，不计算、不改数字。
    """
    c = extract_constraints(question)
    p = params or {}
    n = c["n_days"]
    mode = c["mode"]

    # 1) 明确天数必须落到实际参数
    if n is not None:
        actual = None
        if mode in ("consecutive", "chosen"):
            actual = p.get("window_days")
        elif mode == "distinct":
            actual = p.get("select_n") or p.get("window_days")
        if actual is None:
            return False, "missing_day_count", (
                "原句明确要 %d 天，但参数里没有天数；不能用默认窗口顶包" % n)
        try:
            if int(actual) != n:
                return False, "day_count_mismatch", (
                    "原句要 %d 天，实际参数是 %d 天，不能替用户改问题" % (n, int(actual)))
        except (TypeError, ValueError):
            return False, "invalid_day_count", "天数参数不是整数：%r" % actual

    # 2) 明确单日时禁止任何窗口/排名参数
    if mode == "single":
        for k in ("window_days", "select_n", "pick", "date_from", "date_to"):
            if p.get(k) not in (None, "", False):
                return False, "single_day_conflict", (
                    "原句只问 %s 当天，参数里不该带 %s" % (c["date_from"], k))
        if not p.get("date"):
            return False, "single_day_missing_date", "单日查询必须带 date"

    # 3) 区间约束：排名/滑窗都不能跑出用户给的起止日期
    if c["date_from"] and c["date_to"] and mode in ("distinct", "consecutive"):
        pf, pt = p.get("date_from"), p.get("date_to")
        if pf and str(pf) < c["date_from"]:
            return False, "range_overflow", "实际起始 %s 早于用户给的 %s" % (pf, c["date_from"])
        if pt and str(pt) > c["date_to"]:
            return False, "range_overflow", "实际结束 %s 晚于用户给的 %s" % (pt, c["date_to"])

    # 4) 独立日期排名与连续滑窗不能混用
    if mode == "distinct" and p.get("pick") == "lowest":
        return False, "mode_mismatch", "独立日期排名不能套用连续滑窗 pick=lowest"
    if mode == "chosen" and p.get("pick") == "lowest":
        return False, "mode_mismatch", "「任选」是取一段窗口，不是挑最低滑窗"
    if mode == "consecutive" and p.get("select_n"):
        return False, "mode_mismatch", "连续滑窗不能套用独立日期排名 select_n"

    return True, None, None


def describe_requirements(question):
    """答复里「用户要求」一栏：只复述原句里能判定的条件，不编、不套默认值。"""
    c = extract_constraints(question)
    bits = []
    if c["mode"] == "single":
        bits.append("只查 %s 当天" % c["date_from"])
    elif c["mode"] == "distinct":
        bits.append("按每日均速选 %d 个最低的独立日期（可不相邻）" % c["n_days"])
    elif c["mode"] == "consecutive":
        bits.append("连续 %d 天的窗口" % c["n_days"])
    if c["date_from"] and c["date_to"] and c["mode"] != "single":
        bits.append("限定在 %s ~ %s 内" % (c["date_from"], c["date_to"]))
    if c["wants_visual"]:
        bits.append("要看可视化/趋势图高亮")
    return "；".join(bits) if bits else "未识别出明确约束"


# ---- 上一轮有序日期列表的 ordinal 引用（2026-11-24 22:1x）----
_ORDINAL = {
    "第一个": 0, "第一": 0, "首个": 0, "头一个": 0, "最前面的": 0,
    "第二个": 1, "第二": 1,
    "第三个": 2, "第三": 2,
    "第四个": 3, "第四": 3,
    "第五个": 4, "第五": 4,
    "最后一个": -1, "最后一天": -1, "末尾": -1,
    "第二个日期": 1, "第一个日期": 0, "第三个日期": 2,
}


def ordered_dates_from_result(result):
    """从上一轮结果里取**有序日期列表**（只用真实字段，不推测）。"""
    if not isinstance(result, dict):
        return []
    rk = result.get("ranked_days") or []
    out = []
    for x in rk:
        d = (x or {}).get("date")
        if d:
            out.append(str(d))
    return out


def resolve_ordinal(question, dates):
    """把「第一个日期」解析成列表里的具体日期；解析不出返回 None。

    只认完整 ordinal 词 + 明确的"日期/天"语境，避免误伤「第一天堵不堵」
    这类没有上一轮列表的问句。返回 (date, index) 或 (None, None)。
    """
    q = _norm(question)
    if not dates:
        return None, None
    # 长词优先，避免「第一个」被「第一」截断
    for word in sorted(_ORDINAL, key=len, reverse=True):
        if word in q and any(k in q for k in ("日期", "这天", "那天", "一天", "哪天", "几点", "最慢", "最堵")):
            i = _ORDINAL[word]
            idx = i % len(dates) if i < 0 else i
            if 0 <= idx < len(dates):
                return dates[idx], idx
    # 纯「第一个/第二个」+ 追问语境
    for word in sorted(_ORDINAL, key=len, reverse=True):
        if word in q:
            i = _ORDINAL[word]
            idx = i % len(dates) if i < 0 else i
            if 0 <= idx < len(dates):
                return dates[idx], idx
    return None, None


def context_facts(question, last_result):
    """给规划模型的只读事实文本；同时返回代码侧已解析的 ordinal 日期。"""
    dates = ordered_dates_from_result(last_result)
    d, idx = resolve_ordinal(question, dates)
    if not dates:
        return "", None, None
    lines = [
        "上一轮真实结果的**有序日期列表**（代码从结果字段读出，按顺序，不得改序）：" +
        "、".join("%d.%s" % (i + 1, x) for i, x in enumerate(dates)),
        "用户说「第一个日期/第二个日期/最后一个」时，按下表序号对应到上面的具体日期；"
        "不得自己编日期、不得用数据集范围里别的日期代替。",
    ]
    if d:
        lines.append("本轮「%s」按上一轮列表对应到 **%s**（第 %d 个）；"
                     "这是代码解析的只读事实，可直接作为查询参数。" %
                     (question, d, idx + 1))
    return "\n".join(lines), d, idx


def day_directions(question):
    """Keep both polarities and their order for multi-goal plans."""
    q = question.lower()
    hits = []
    for m in re.finditer(
        r"(?P<high>最不(?:拥)?堵|最畅通|最通畅|最快|均速最高|最高日均速|least congested|fastest|ít (?:ùn tắc|kẹt xe) nhất)"
        r"|(?P<low>最堵|最拥堵|最慢|均速最低|最低日均速|most congested|slowest|(?:ùn tắc|kẹt xe) nhất)", q):
        if m.lastgroup not in hits:
            hits.append(m.lastgroup)
    return hits


def explicit_day_order(question):
    """Positive evidence of a new daily ranking, independent of presentation."""
    q = _norm(question).lower()
    if not (parse_day_count(q) or " day" in (question or "").lower() or "ngày" in q or any(w in q for w in
            ("一天", "哪天", "那天", "的日子", "最堵日", "最慢日"))):
        return None
    slow = any(w in q for w in ("最堵", "最拥堵", "最慢", "均速最低", "mostcongested"))
    slow = slow or bool(re.search(r"(?<!ít)(?:ùntắc|kẹtxe)nhất", q))
    fast = any(w in q for w in ("最不堵", "最不拥堵", "最畅通", "最通畅", "均速最高", "leastcongested", "ítùntắcnhất", "ítkẹtxenhất"))
    if slow == fast:
        return None
    return "asc" if slow else "desc"


def requests_map(question):
    return any(w in (question or "").lower() for w in
               ("地图", "标出", "标注", "画出来", "路况图", "显示在图", "map", "bản đồ"))
