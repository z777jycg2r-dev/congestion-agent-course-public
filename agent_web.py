"""②层智能体 · 零依赖本地 Web 对话界面（成品外壳）。

启动：
  python agent_web.py                 # 默认加载 METR-LA 真实数据
  python agent_web.py --data synthetic
  python agent_web.py --data metr-la --no-llm
  python agent_web.py --port 8080

然后浏览器打开 http://127.0.0.1:8080

后端：stdlib http.server；前端：单页 HTML（浅色主题 / 交大红 #C8161E），
不引任何 CDN，图表为纯 CSS/SVG。所有分析仍走 engine.tools 确定性引擎，
调度层支持 LLM 路由 / 中文合成 / 带多轮记忆的生成式对话，
也支持纯规则模式（--no-llm）；API 不可达自动降级并如实标注。
生成式只组织语言，数字仍全部来自 engine.tools 确定性引擎。
"""

import argparse
import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
try:
    import map_query as _map_query
except ImportError:  # 精简公网包不含 map_query.py；芝加哥旁路不可用但不能拖垮整站
    _map_query = None
from urllib.parse import urlparse, parse_qs
from datetime import datetime, timezone, timedelta as _td
import hashlib
import threading
import time as _time

from engine.synthetic import generate
from engine.adapters import from_csv, from_metr_la, validate_csv, from_mapped_json
from engine.llm_client import SJTUClient
from engine.agent import TrafficAgent, _language_trace, _resolve_answer_lang
import engine.action_plan as _action_plan
from engine import hourly_speed, knowledge, road_search
from engine.day_constraints import _CN_NUM as _A49_CN_NUM  # A49：复用现成中文数字映射（到三十），不另造
# 2026-12-21 GPT 技术选型：中文数字用现成 cn2an，不造车。
# 线上若未装则 fallback 到项目原字典（保留兼容），但已在 requirements.txt 列为硬依赖。
try:
    import cn2an as _cn2an
except Exception:
    _cn2an = None


def _cn_to_int(tok):
    """中文数字→int，优先 cn2an（现成库，支持百/千），fallback 项目字典。"""
    if tok is None:
        return None
    tok = str(tok).strip()
    if tok.isdigit():
        return int(tok)
    if _cn2an is not None:
        try:
            v = _cn2an.cn2an(tok, "smart")
            if isinstance(v, (int, float)) and v >= 1:
                return int(v)
        except Exception:
            pass
    return _A49_CN_NUM.get(tok)


TOOL_LABELS = {
    "dashboard_stats": ("看板统计", "全量 207 路 · 有效观测/均速/低速 Top10"),
    "chicago_query": ("芝加哥数据", "事故/许可/单日速度 · 真实 CSV · 不混 LA"),
    "compare_periods": ("周度恶化对比", "哪条路在变差 · ΔC 排名"),
    "analyze_time_slots": ("时段画像", "峰值时段与持续拥堵段"),
    "detect_anomalies": ("异常识别", "事故尖峰 / 突变（工作阈值）"),
    "predict_traffic": ("短时预测", "15/30/60min 基线对照"),
    "retrieve_measures": ("疏导建议", "条件化措施库 + 缺数据提示"),
    "query_traffic": ("观测查询", "单路原始观测序列"),
    "simulate_options": ("方案仿真", "扩展项 · 需 SUMO 仿真引擎"),
    "visualize_heatmap": ("拥堵热力图", "道路 × 时段，一张图看哪里堵"),
    "visualize_map": ("路况地图", "真实经纬度路网 · 24 小时时间轴"),
    "daily_profile": ("单日变化", "指定日期 0–23 点曲线 · 与周均对照"),
    "capability": ("能力边界", "超范围/未匹配时明确拒绝，给出真实可查范围"),
    "road_dossier": ("单路全景档案", "一条路的 7 个可查维度 · 每节标明来源工具"),
    "composite": ("复合任务", "一句话多个子问题 → 拆解并串联多件工具"),
    "general": ("系统介绍", "系统能力说明与数据画像"),
}

# ---- 一次查询、多处复用：结果存储（GPT 审阅要求） ----
# 查询只执行一次 -> 以 result_id 存下"同一份结果 + 标准化筛选条件"。
# 卡片、解释、导出、追问都引用这份，解释请求不得重新选工具/重新计算。
# 有界 + TTL，避免长期运行内存膨胀；线程安全（ThreadingHTTPServer 会并发）。
_RESULT_STORE = {}
_RESULT_STORE_LOCK = threading.Lock()
_RESULT_TTL_SEC = 900          # 15 分钟内可补解释
_RESULT_STORE_MAX = 200        # 超过则淘汰最旧的


def _store_result(entry):
    rid = entry.get("result_id") or hashlib.md5(("%s|%s|%s" % (
        entry["question"], entry["tool"],
        datetime.now().isoformat(timespec="microseconds"))).encode("utf-8")).hexdigest()[:16]
    entry["result_id"] = rid
    entry["created_at"] = _time.time()
    with _RESULT_STORE_LOCK:
        _RESULT_STORE[rid] = entry
        while len(_RESULT_STORE) > _RESULT_STORE_MAX:
            oldest = min(_RESULT_STORE, key=lambda k: _RESULT_STORE[k]["created_at"])
            _RESULT_STORE.pop(oldest, None)
    return rid


def _get_result(rid):
    with _RESULT_STORE_LOCK:
        e = _RESULT_STORE.get(str(rid or ""))
        if not e:
            return None
        if _time.time() - e["created_at"] > _RESULT_TTL_SEC:
            _RESULT_STORE.pop(str(rid), None)
            return None
        return dict(e)  # 浅拷贝：调用方不得改动 store 内的 result/trace


def _latest_result_for_session(sid):
    """同一会话里最近一次查询结果（前端漏传 result_id 时的兜底）。

    只认服务端 store 里的 created_at，不信任客户端传的任何 tool/数字。
    跨会话绝不共享：sid 为空或没有匹配项一律返回 None。
    """
    if not sid:
        return None
    found = []
    with _RESULT_STORE_LOCK:
        for rid, e in _RESULT_STORE.items():
            if (e.get("session_id") == sid and
                    _time.time() - e.get("created_at", 0) <= _RESULT_TTL_SEC):
                found.append((e["created_at"], rid, dict(e)))
    if not found:
        return None
    _, rid, entry = max(found, key=lambda x: x[0])
    return {"result_id": rid, "tool": entry.get("tool"),
            "question": entry.get("question"), "entry": entry}


def _trusted_context(raw, session_id=None):
    """前端提交的上下文只认服务端 result store；客户端传来的 tool 一律不信。"""
    if not isinstance(raw, dict):
        return None
    rid = str(raw.get("result_id") or "").strip()
    if not rid:
        return None
    entry = _get_result(rid)
    if not entry or entry.get("session_id") != session_id:
        return None
    return {"result_id": rid, "tool": entry.get("tool"),
            "question": entry.get("question"), "entry": entry}


def _resolve_session_context(q, session_id, raw_context):
    """统一上下文解析（2026-12-19 结构性修复）。

    优先级：
      1) 前端带 result_id 且校验通过 → 用它（原行为不变，最可信）。
      2) 同 sid 有最近真实结果，且问句含指代/操作词 → 自动绑定最近结果。
         "这天/现在/那个/标出来/它"这类追问不该依赖前端记得传 result_id。
      3) 否则 None。
    只从服务端 _RESULT_STORE 取，绝不信任客户端传来的 tool/数字。
    """
    # A deictic map request must follow the newest turn, even when the
    # browser still holds an older card ID. Explicit exports remain available.
    if session_id and any(w in q for w in _action_plan._MAP_WORDS):
        current = _latest_result_for_session(session_id)
        if current and current["entry"].get("date_unresolved"):
            return None
        if current and re.search("这天|当天|那天", q):
            return current
    explicit = _trusted_context(raw_context, session_id)
    if explicit is not None:
        return explicit
    if not session_id:
        return None
    # 指代或操作追问才自动绑定；纯新查询（含新日期）不绑，避免拿旧结果顶包。
    _q = re.sub(r"\s+", "", (q or "").lower())
    # 2026-12-20 值守补：与 engine/action_plan._MAP_WORDS 对齐。此前"定位一下/画出来/
    # 再标/显示"等纯操作词不在本表，导致不带指代的纯操作追问无法绑定上一轮 scope，
    # 掉进 capability/unmatched，并把下一轮"再标一下"也带歪（实测 G 组）。
    _ref = any(w in _q for w in (
        "这天", "那天", "当天", "现在", "那个", "这个", "它", "刚才",
        "上一轮", "标出来", "标注出来", "标一下", "在地图上", "解释", "为什么",
        "定位", "画出来", "画一下", "画出", "再标", "标出", "标注", "高亮",
        "在图上", "显示出来", "显示", "画一遍",
        # 2026-12-21 B58 值守：与 action_plan._CONTEXT_WORDS 对齐。
        # 此前"导出这份结果/该结果导出/把前述结果导出"等显式指代不在本表，
        # _resolve_session_context 不绑定上下文 → 落 missing_context 谎报
        # "上一份结果不存在或已过期"，而同义的"下载刚才那个"（含"刚才"）却成功导出，
        # 自相矛盾。补这 6 个 _CONTEXT_WORDS 里缺失的显式指代短语，使导出/操作类
        # 追问能正确绑定同 sid 最近结果；新查询/前端会话导出仍由各自门控拦截，不误伤。
        "这份结果", "前述", "该结果", "刚查的", "刚说的", "前一轮"))
    _fresh_query = bool(re.search(r"20\d{2}[-/年]?\d{1,2}[-/月]?\d{1,2}", _q))
    if _ref and not _fresh_query:
        return _latest_result_for_session(session_id)
    return None


def _action_clarification(error, question, context):
    extra = ""
    if error:
        candidates = error.get("candidates") or error.get("allowed_actions") or []
        if candidates:
            extra = "可选项是：" + "、".join(str(x) for x in candidates[:6]) + "。"
        elif error.get("code") == "missing_context":
            extra = "请先在一条有结果的问题上提问，再让我操作它。"
    why = (error or {}).get("message") or "无法确认要执行哪个操作"
    ans = ("我读到你是在要求操作上一份结果，但这一步不能猜：%s。%s"
           "我不会重新算一份结果，也不会拿别的记录代替。" % (why, extra))
    result = {"kind": "action_clarify", "needs_user": True,
              "error": error or {"code": "unresolved_action"},
              "question": question, "result_id": (context or {}).get("result_id")}
    return {
        "answer": ans, "tool": "general", "via": "action-plan",
        "synth_via": "deterministic", "data_version": Handler.agent.ds.version,
        "result": result, "trace": {"tool": "action_plan", "kind": "action_clarify",
                                    "query_executed": False,
                                    "result_id": (context or {}).get("result_id")},
        "result_id": (context or {}).get("result_id"), "actions": [],
    }


def _explain_from_stored(question, stored, result):
    """用同一份 result_id 里已存的结构化字段做确定性对比解释。

    只处理「为什么排名不同 / 谁第一 / 差多少」这类能从 ranking_top、
    absolute_top 直接读出的问句；其余返回 ""，交给原文复述路径。
    绝不重新查询、绝不调用模型、绝不补数（NA 不写成 0）。
    """
    evidence = stored.get("evidence") if isinstance(stored, dict) else None
    if evidence and stored.get("matches"):
        values = evidence["readings"]
        return (f'{stored["date"]}，比较 {stored["sensors"]} 个传感器的 {evidence["eligible_groups"]} 个有效小时均值。'
                f'最低组为 {evidence["sensor_id"]}，{evidence["hour"]:02d} 时。'
                f'有效速度之和 {sum(values):.6f} ÷ {len(values)} = {stored["mean_mph"]:.2f} mph（四舍五入）。'
                '只计有限且大于零的读数。[查看计算口径](/knowledge#speed)')
    rank = stored.get("ranking_top") if isinstance(stored, dict) else None
    abs_top = stored.get("absolute_top") if isinstance(stored, dict) else None
    if not rank and isinstance(result, dict):
        rank = result.get("ranking_top")
        abs_top = abs_top or result.get("absolute_top")
    if not isinstance(rank, list) or not rank:
        return ""
    q = question or ""
    asks_compare = any(k in q for k in ("为什么", "为何", "同一个", "不是同一", "区别",
                                         "不一样", "不同", "差在哪", "解释"))
    asks_who = any(k in q for k in ("第一", "排第一", "最", "哪一个", "多少", "恶化"))
    if not (asks_compare or asks_who):
        return ""

    def _fmt(v, digits=3):
        if v is None:
            return "NA（未取得）"
        try:
            return ("%." + str(digits) + "f") % float(v)
        except (TypeError, ValueError):
            return str(v)

    top = rank[0] if isinstance(rank[0], dict) else {}
    lines = []
    if asks_compare and isinstance(abs_top, list) and abs_top:
        a0 = abs_top[0] if isinstance(abs_top[0], dict) else {}
        # 找恶化第一在绝对排名里的位置
        pos, same = None, False
        for i, x in enumerate(abs_top, 1):
            if isinstance(x, dict) and str(x.get("road_id") or "") == str(top.get("road_id") or ""):
                pos = i
                break
        same = (pos == 1)
        lines.append(
            "用上一份结果的原编号解释，没有重新查询：**两个「第一」衡量的不是同一个量**。")
        lines.append(
            "「恶化第一」是跨周变化量 ΔC = W1 均值 − W0 均值，最大的是 %s，"
            "ΔC=+%s（W1 均值 %s，W0 均值 %s，有效配对 %s，覆盖率 %s）。" %
            (top.get("road_name") or top.get("road_id") or "NA",
             _fmt(top.get("delta_c")), _fmt(top.get("mean_c_w1")),
             _fmt(top.get("mean_c_w0")),
             top.get("n_valid_pairs") if top.get("n_valid_pairs") is not None else "NA",
             _fmt(top.get("coverage"))))
        lines.append(
            "「绝对最堵」是 W1 当周的拥堵指数水平（不看变化量），最高的是 %s，"
            "均值 %s%s。" %
            (a0.get("road_name") or a0.get("road_id") or "NA",
             _fmt(a0.get("mean_c_w1")),
             ("（%s）" % a0.get("band")) if a0.get("band") else ""))
        if pos:
            lines.append(
                "同一个 %s 在绝对水平里排第 %s（均值 %s），所以变化量第一"
                "与绝对水平第一落在%s传感器上：两者是不同口径的排名，不是数据矛盾。" %
                (top.get("road_name") or top.get("road_id") or "NA", pos,
                 _fmt(top.get("mean_c_w1")),
                 "同一个" if same else "不同"))
        n = stored.get("summary(_from_all_roads)") if isinstance(stored, dict) else None
        if isinstance(n, dict) and n.get("n_ranked") is not None:
            lines.append("以上排名基于全量 %s 条道路的实算统计，不是前几条的外推。" %
                         n["n_ranked"])
        return "\n".join(lines)
    if asks_who:
        lines.append(
            "按上一份结果（同一 result_id，没有重新查询）：排第一的是 %s，"
            "ΔC=+%s，W1 均值 %s，有效配对 %s。" %
            (top.get("road_name") or top.get("road_id") or "NA",
             _fmt(top.get("delta_c")), _fmt(top.get("mean_c_w1")),
             top.get("n_valid_pairs") if top.get("n_valid_pairs") is not None else "NA"))
        return "\n".join(lines)
    return ""


# 2026-12-21 A47 值守：用户问「把第二名/第3个标出来」时，dashboard 的 open_map
# 此前无条件取 stored.sensor_id（第一名），静默顶包成第一名。这里从问题里解析
# 明确的「第X名/个/位」序数，取 top10[X-1] 的真实 sensor_id；只认精确序数，
# 多序数/区域模糊词（前三/前5）/无「第」写法一律返回 None 保持既有行为。
# 2026-12-21 A49 值守：A47 自建字典只到「二十」，「第二十一名/第三十名」解析不到
# → 静默回退标第一名（与第十一/二十名诚实拒绝不一致，违反诚实红线）。改为复用
# day_constraints 现成 _CN_NUM（到三十），不另造一套；量词补「条」（第2条路），
# 但「第X条」只在整句含地图操作词时才当初次名，护住「第2条道路的数据」这类查询句。
_A47_CN_NUM = _A49_CN_NUM
_A47_RANK_RE = re.compile(r"第([一二两三四五六七八九十百千万零〇]{1,6}|\d{1,4})(名|个|位|条)")
_A47_MAP_OPS = ("标出来", "标一下", "标出", "标到", "标在", "标", "画出来",
                "画一下", "画", "显示", "定位", "打开", "地图上")
# 2026-12-21 A51 值守：历轮只覆盖正序数，倒数/末位（最后一名/倒数第二/末位）此前
# 解析不到 → 静默回退标第一名；更糟的是「倒数第二名」会被 _A47_RANK_RE 的「第二名」
# 子串吃掉错标成第2名，违反诚实红线。这里新增倒数/末位识别，按榜单长度换算名次。
_A51_REV_RE = re.compile(r"倒数第?([一二两三四五六七八九十百千万零〇]{1,6}|\d{1,4})(名|个|位|条)")
_A51_LAST_RE = re.compile(r"最后一名|最后一个|最后那个|最后一位|最末一名|最末位|末位")


def _result_anchor(res):
    """P0-1：从已存结果里统一提取"用户已选定的定位字段"（date/sensor_id/road_id）。

    背景：历史上 date 语义散落在 date / date_from+date_to / scope_from+scope_to /
    ranked_days[0].date 等多处，各工具写入不一致。地图/曲线等下游各自判断，
    day_rank 结果（选中日存在 scope_* 与 ranked_days，计算区间在 date_from/to）
    被 open_map 误判为"没有可用日期"。

    统一规则（优先级从高到低，只认服务端已存结果，不重算、不猜）：
      1. selection.date —— 若将来结果带显式选中字段，最高优先；
      2. date —— 单日查询类结果的直接日期；
      3. scope_from == scope_to —— day_rank/区间结果的"唯一选中日"；
      4. date_from == date_to —— 计算区间恰好为单日；
      5. ranked_days 只有 1 项 —— 排名只选出 1 天时取它的 date。
    ranked_days 多于 1 项（如"最堵三天"）不给出单一日期，交给上层如实澄清，
    避免静默挑一天顶包（A53 既定边界）。date_from != date_to 绝不覆盖选中日。

    返回 {"date": str|None, "sensor_id": str|None, "road_id": str|None}。
    """
    out = {"date": None, "sensor_id": None, "road_id": None}
    if not isinstance(res, dict):
        return out
    DATE_RE = r"\d{4}-\d{2}-\d{2}"
    # 0) 统一结果模型（engine.result_model.ResultLocation）——单一权威来源，
    #    synthesize 已 attach，selection.date 是唯一选中日锚点。优先读它。
    sel = res.get("selection")
    if isinstance(sel, dict):
        d = sel.get("date")
        if d and re.fullmatch(DATE_RE, str(d)):
            out["date"] = str(d)
        if sel.get("sensor_id"):
            out["sensor_id"] = str(sel["sensor_id"])
        if sel.get("road_id"):
            out["road_id"] = str(sel["road_id"])
    if out["date"] and out["sensor_id"]:
        return out  # 统一字段已给全，不必再走散落字段回退
    # 1) 直接 date
    if not out["date"]:
        d = res.get("date")
        if d and re.fullmatch(DATE_RE, str(d)):
            out["date"] = str(d)
    # 2) scope_from == scope_to（day_rank 单日选中）
    if not out["date"]:
        sf, st = res.get("scope_from"), res.get("scope_to")
        if sf and sf == st and re.fullmatch(DATE_RE, str(sf)):
            out["date"] = str(sf)
    # 3) 计算区间恰好单日
    if not out["date"]:
        df, dt = res.get("date_from"), res.get("date_to")
        if df and df == dt and re.fullmatch(DATE_RE, str(df)):
            out["date"] = str(df)
    # 4) 排名只有 1 项时取其 date（多天不选，交上层澄清）
    if not out["date"]:
        ranked = res.get("ranked_days")
        if isinstance(ranked, list) and len(ranked) == 1:
            d = (ranked[0] or {}).get("date")
            if d and re.fullmatch(DATE_RE, str(d)):
                out["date"] = str(d)
    # 传感器/道路编号（单选优先，避免多结果顶包）
    sid = res.get("sensor_id")
    if sid is None:
        ranked = res.get("ranked_days")
        if isinstance(ranked, list) and len(ranked) == 1:
            sid = (ranked[0] or {}).get("sensor_id")
    if sid is not None:
        out["sensor_id"] = str(sid)
    rid = res.get("road_id")
    if rid is None:
        sel = res.get("selection")
        if isinstance(sel, dict):
            rid = sel.get("road_id")
    if rid is not None:
        out["road_id"] = str(rid)
    return out


def _has_unparsed_rank(question):
    """P0-4/U9：句中有明确的"第X名/位/个/条"名次结构，但序数超出已支持范围
    （如"第一百名"——现有中文数字字典只到三十，正则不认"百"）时返回 True。
    用于阻止"解析失败→静默标第一名"的数据真实性 bug：解析不了就如实澄清，
    绝不拿第一名顶包。不引入 cn2an 等新依赖（PA 磁盘/兼容未验证），按最小边界处理。
    """
    q = re.sub(r"\s+", "", (question or "").strip())
    # 明确的序数结构（含中文"百/千"等大数或超长数字）
    if re.search(r"第[一二两三四五六七八九十百千万零〇0-9]{1,8}(名|个|位|条)", q):
        return True
    return False


def _parse_rank_ordinal(question, n_total=None):
    """从「第X名/个/位/条」或「倒数第X名/末位」解析 1-based 名次；多序数/无精确序数返回 None。
    n_total 为榜单条目数，倒数/末位须有它才能换成真实名次；缺失时倒数表达返回 None。
    """
    q = re.sub(r"\s+", "", (question or "").strip())
    # A51：倒数/末位是明确名次，先识别。倒数须有地图操作词且非数据查询句，
    # 并剥离倒数表达后再查是否混入其它正序精确名次（多序数交既有逻辑）。
    _rev = _A51_REV_RE.findall(q)
    _last = bool(_A51_LAST_RE.search(q))
    if _rev or _last:
        if not n_total or not any(op in q for op in _A47_MAP_OPS):
            return None
        stripped = _A51_REV_RE.sub("", q)
        stripped = _A51_LAST_RE.sub("", stripped)
        if _A47_RANK_RE.findall(stripped):
            return None  # 倒数 + 其它精确名次 = 多序数
        if _rev:
            vals = [_cn_to_int(t) for t, _u in _rev]
            if any(v is None for v in vals) or len(set(vals)) != 1:
                return None
            n = vals[0]
            if n < 1:
                return None
            return n_total - n + 1  # 倒数第1 → 最后一名；超范围交给调用方如实澄清
        return n_total  # 末位 → 最后一名
    ms = _A47_RANK_RE.findall(q)
    if not ms:
        return None
    # 「条」量词守卫：仅当整句确有地图操作词才把「第X条」当名次，
    # 避免「第2条道路的数据」等查询句被误当成要标第2名。
    if any(m[1] == "条" for m in ms) and not any(op in q for op in _A47_MAP_OPS):
        return None
    toks = [m[0] for m in ms]
    uniq = set(_cn_to_int(t) for t in toks)
    if len(uniq) != 1:
        return None  # 多序数（第一名和第二名都标）交 infer_conflict / 默认逻辑
    tok = toks[0]
    return _cn_to_int(tok)


def _action_response(question, context, command=None):
    """Consume the planner's decision exactly once. Never infer an action from text."""
    if command is None:
        # Backwards compatible, read-only re-display when no command was granted.
        command = {"action":"answer_from_context", "arguments":{}}
    validated, error = _action_plan.validate_action(command, context)
    if error:
        return _action_clarification(error, question, context)
    action = validated["action"]
    args = validated.get("arguments") or {}
    if action == _action_plan.VIEW_ACTIONS["dashboard"]:
        local = getattr(Handler.agent, "_local", None)
        return _action_plan.open_view("dashboard", getattr(local, "answer_lang", "zh"))
    context = context or {}
    rid = context.get("result_id")
    if action == "clarify":
        return _action_clarification(
            {"code": "needs_user", "message": args.get("reason") or "需要你确认"},
            question, context)
    if action == "answer_from_context":
        # 2026-11-21 修复：追问要"用上一轮结果解释"，结构化结果里往往没有
        # answer 字符串（compare_periods 只有 ranking_top / absolute_top 等字段）。
        # 只读已存的结构化字段，由确定性层生成对比解释，不重新查询、不调模型、
        # 不编造数字；任何数字都来自同一份 result_id 对应的 entry。
        entry = context["entry"]
        stored = entry.get("res") or {}
        ans = _explain_from_stored(question, stored, entry.get("result") or {})
        if not ans:
            ans = str(entry.get("answer") or stored.get("answer") or
                      (entry.get("result") or {}).get("answer") or "")
            if ans:
                ans = "上一份结果的原文如下，没有重新查询：\n" + ans
        if not ans:
            # 2026-12-19：结构化结果没有 answer 正文时，从已存字段生成一句可复述的，
            # 不重新查询、不编数字。仅复述结果里真实存在的字段。
            _sr = (context.get("entry") or {}).get("res") or {}
            _bits = []
            if _sr.get("date"):
                _bits.append("日期 " + str(_sr["date"]))
            if _sr.get("day_mean") is not None:
                _bits.append("全天均值 %.3f" % float(_sr["day_mean"]))
            if isinstance(_sr.get("peak"), dict):
                _pk = _sr["peak"]
                _bits.append("峰值时段 %s:00" % _pk.get("hour", "?"))
            if _sr.get("mean_mph") is not None:
                _bits.append("最低均速 %.2f mph" % float(_sr["mean_mph"]))
            if _bits:
                ans = ("上一份结果（同一 result_id，没有重新查询）里确实有这些数：" +
                       "；".join(_bits) +
                       "。完整数值请看结果卡；我不在这里凭空补别的数字。")
        if not ans:
            return _action_clarification(
                {"code": "empty_context", "message": "上一份结果没有可复述的正文"},
                question, context)
        answer = ans
        ui_actions = []
    else:
        texts = {
            "open_map": "正在打开对应的地图。",
            "export_result": "收到。我会导出这份结果，导出内容与回答卡使用同一编号。",
            "switch_view": ("收到。正在切到数据视图；问题和结果都保留。" if
                            args.get("target") == "data" else
                            "收到。正在返回智能体问答；问题和结果都保留。"),
        }
        answer = texts.get(action, "收到，我会执行对应操作。")
        ui_actions = [{"type": action, "result_id": rid, "tool": context.get("tool"),
                       "format": args.get("format"), "target": args.get("target")}]
        # 看板低速排名结果带 sensor_id：从**已存储的结果**里读，
        # 不让模型填、不重新查询，供前端跳 /la-map 定位同一传感器。
        if action == "open_map" and context.get("tool") == "visualize_map":
            stored_map = (context.get("entry") or {}).get("res") or {}
            if not stored_map.get("nodes"):
                return _action_clarification({"message": "该结果缺少已定位的观测点"}, question, context)
            ui_actions[0]["hour"] = stored_map.get("hour")
            ui_actions[0]["sensors"] = [p["id"] for p in stored_map.get("focus", [])]
            answer = "打开这份结果对应的地图时段。"
        if action == "open_map" and context.get("tool") == "daily_slowest_sensor":
            observation = (context.get("entry") or {}).get("res") or {}
            if not any(p.get("lat") is not None for p in observation.get("matches", [])):
                return _action_clarification({"message": "该日期没有可定位的观测结果"}, question, context)
            ui_actions[0]["date"] = observation["date"]
            ui_actions[0]["road"] = observation.get("road")
            ui_actions[0]["hour"] = observation.get("requested_hour")
            evidence = observation.get("evidence") or {}
            if observation.get("road") and evidence.get("sensor_id"):
                ui_actions[0]["sensor_id"] = str(evidence["sensor_id"])
        if action == "open_map" and context.get("tool") == "dashboard_stats":
            _stored = (context.get("entry") or {}).get("res") or {}
            _top10 = _stored.get("top10") or []
            _rank = _parse_rank_ordinal(question, len(_top10))
            if _rank is not None:
                # A47：用户明确指定第 N 名 → 取 top10[N-1] 的真实 sensor_id，
                # 不再静默顶包成第一名。超范围如实澄清，不编造、不回退第一名。
                if 1 <= _rank <= len(_top10):
                    _sid = (_top10[_rank - 1] or {}).get("sensor_id")
                    if _sid:
                        ui_actions[0]["sensor_id"] = str(_sid)
                else:
                    return _action_clarification(
                        {"code": "rank_out_of_range",
                         "message": "这份排名只有 %d 名，没有第 %d 名，无法在地图上定位。"
                                    % (len(_top10), _rank)},
                        question, context)
            elif _has_unparsed_rank(question):
                # P0-4/U9：句中确有"第X名"但序数解析不出（如"第一百名"），
                # 不得静默回退第一名。如实澄清，并给出真实可用的排名范围。
                return _action_clarification(
                    {"code": "rank_parse_failed",
                     "message": "没法确认你说的名次（中文数字名次目前只支持到三十，"
                                "也可用阿拉伯数字如第5名）。这份结果只有 %d 名。"
                                % len(_top10)},
                    question, context)
            else:
                _sid = _stored.get("sensor_id") or (
                    ((_top10 or [{}])[0] or {}).get("sensor_id"))
                if _sid:
                    ui_actions[0]["sensor_id"] = str(_sid)
            # P0-1：统一结果定位。day_rank 选中日在 scope_* / ranked_days，
            # 计算区间在 date_from/date_to；原来只认 date_from==date_to 导致
            # "挑一天最不堵的"后无法上图。_result_anchor 按"选中日优先于计算区间"
            # 归一化，绝不拿计算区间覆盖选中日，也不在多日排名里静默挑一天。
            _anchor = _result_anchor(_stored)
            if _anchor["date"]:
                ui_actions[0]["date"] = _anchor["date"]
            if not ui_actions[0].get("sensor_id") and _anchor["sensor_id"]:
                ui_actions[0]["sensor_id"] = _anchor["sensor_id"]
        if action == "open_map" and context["tool"] in ("daily_profile","observed_speed"):
            source = context["entry"]["res"]
            interval = source.get("hours_filter")
            if interval and interval[1] - interval[0] != 1:
                return _action_clarification({"message":"地图只能显示单个小时"}, question, context)
            ui_actions[0].update(date=source.get("date"),sensor_id=source.get("sensor_id"),
                                 road=source.get("road"),hour=interval[0] if interval else None)
        if action == "open_map":
            import uuid
            ui_actions[0]["action_id"] = uuid.uuid4().hex
            if not ui_actions[0].get("hour") and ui_actions[0].get("hour") != 0:
                answer = "正在定位。地图展示逐小时数据。"
        # 2026-12-19 空承诺守卫：open_map 若没有任何可定位参数(date/sensor_id/nodes)，
        # 前端跳不了地图。如实说明，不返回会被前端静默丢弃的动作卡。
        if action == "open_map":
            _a = ui_actions[0]
            if not (_a.get("date") or _a.get("sensor_id") or _a.get("nodes") or _a.get("sensors")):
                return _action_clarification(
                    {"code": "no_map_anchor",
                     "message": "上一份结果里没有可用的日期或传感器编号，无法在地图上定位。请给出具体日期或传感器"},
                    question, context)
    result = {"kind": "action_plan", "question": question,
              "result_id": rid, "action": action,
              "arguments": args, "query_executed": False}
    return {
        "answer": answer, "tool": "general", "via": "action-plan",
        "synth_via": "deterministic", "data_version": Handler.agent.ds.version,
        "result": result,
        "trace": {"tool": "action_plan", "kind": "action_plan", "action": action,
                  "query_executed": False, "result_id": rid,
                  "plan_via": validated.get("via"),
                  "confidence": validated.get("confidence")},
        "result_id": rid, "actions": ui_actions, "action_plan": validated,
    }


def _normalize_conditions(question, res):
    """标准化查询条件，供"条件真正变化才标旧"用（GPT 审阅 §4）。
    只收真实字段，不猜；视图操作（缩放/展开/底图）不在其中。"""
    c = {"question": str(question or "").strip()}
    if isinstance(res, dict):
        tr = res.get("_trace") or {}
        # LA 工具没有 filter 字段：dataset 从 data_source 推、工具参数单列保存。
        src = str(tr.get("data_source") or "")
        if "METR-LA" in src or "metr" in src.lower():
            c["dataset_id"] = "metr_la"
        elif "Chicago" in src or "chicago" in src.lower():
            c["dataset_id"] = "chicago"
        # Chicago / map_query 风格：filter 在 _trace.filter
        flt = tr.get("filter") or {}
        for k in ("dataset_id", "date_from", "date_to", "hour_from", "hour_to",
                  "street", "cause_exclude", "cause_include", "crash_type",
                  "selected_feature_id"):
            if k in flt:
                c[k] = flt[k]
        ce = res.get("context_echo") or {}
        for k in ("dataset_id", "date_from", "date_to", "hour_from", "hour_to",
                  "street", "cause_exclude", "cause_include", "crash_type"):
            if k in ce and k not in c:
                c[k] = ce[k]
        params = tr.get("params") or {}
        if params:
            c["params"] = {k: params[k] for k in sorted(params)
                           if k in ("metric", "pairing", "hour", "date", "road_id",
                                    "horizon_min", "model_version", "problem_type")}
        c["tool"] = tr.get("tool") or ""
    return c


EXAMPLES = [
    ("研判", "W1 比 W0 哪条路恶化最严重？"),
    ("研判", "哪条路绝对最堵？"),
    ("时段", "早高峰一般是几点最堵？"),
    ("异常", "METR-717462 有没有异常尖峰？"),   # 2026-12-13 R4：带对象，示例句自身可执行
    ("预测", "预测 METR-717462 未来15分钟"),   # 30/60min 样本不足，文案对齐为 15min
    ("措施", "高峰低速反复出现有什么疏导建议？"),
    ("查询", "查询 METR-717462 的数据"),
    ("单日", "有没有特定年份特定日期一天的变化情况"),
    ("单日", "看 2012-05-09 这一天的曲线"),
    ("可视化", "给我一张图显示哪条路哪个时段最堵"),
    ("可视化", "把真实路网画出来，像高德那样看 17 点路况"),
    ("可视化", "把恶化前三标到地图上"),
    ("复合", "最近一周哪些道路的拥堵情况恶化最明显？主要发生在什么时段？有哪些可行的疏导措施？"),
    ("档案", "关于 METR-717462 的所有相关信息"),
    ("档案", "你能回答关于这条路的所有相关信息吗"),
    ("元问题", "你能回答所有问题吗"),
    ("元问题", "现在是离线还是在线"),
    ("边界", "有没有 2019 年的数据？"),
    ("边界", "温州今天堵不堵"),
]


def build_dataset(args):
    if args.data == "synthetic":
        cutoff = datetime.strptime(args.cutoff or "2026-11-06", "%Y-%m-%d").replace(
            tzinfo=timezone(_td(hours=8)))
        return generate(cutoff, slot_minutes=args.slot, seed=args.seed)
    if args.data == "metr-la":
        path = args.metr_la or "data/METR-LA.h5"
        try:
            return from_metr_la(path)
        except FileNotFoundError:
            print(f"[警告] 未找到 {path}，回退到合成数据。", file=sys.stderr)
            return generate(datetime(2026, 11, 6, tzinfo=timezone(_td(hours=8))),
                           slot_minutes=args.slot, seed=args.seed)
    if args.data == "json":
        import urllib.request
        if not args.feed or not args.city:
            raise SystemExit("--data json 需要 --feed 文件或 HTTPS 地址，以及 --city")
        if args.feed.startswith("https://"):
            # Only the operator supplies endpoints at startup. Keep authentication
            # on its original destination even when a feed redirects.
            class NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, *args, **kwargs):
                    return None
            request = urllib.request.Request(args.feed, headers={"Accept": "application/json"})
            token = os.environ.get("TRAFFIC_API_TOKEN")
            if token:
                request.add_unredirected_header("Authorization", "Bearer " + token)
            with urllib.request.build_opener(NoRedirect()).open(request, timeout=30) as resp:
                payload = json.load(resp)
        else:
            with open(args.feed, encoding="utf-8-sig") as f:
                payload = json.load(f)
        keys = ("road_id", "road_name", "timestamp", "congestion_index", "speed")
        mapping = json.loads(args.field_map) if args.field_map else {k: k for k in keys}
        return from_mapped_json(payload, mapping, records_path=args.records_path,
                                city=args.city, source="JSON", version=args.version or "json-v1",
                                cutoff=datetime.fromisoformat(args.cutoff) if args.cutoff else None,
                                slot_minutes=args.slot)
    if args.data == "csv":
        if not args.csv:
            raise SystemExit("--data csv 需要 --csv")
        cutoff = (datetime.strptime(args.cutoff, "%Y-%m-%d").replace(
            tzinfo=timezone(_td(hours=8))) if args.cutoff else None)
        validation = validate_csv(args.csv)
        if not validation["ok"]:
            raise SystemExit("CSV：" + "；".join(validation["issues"][:6]))
        return from_csv(args.csv, city=args.city or "自定义", source="CSV",
                       version=args.version or "csv-v1", cutoff=cutoff,
                       slot_minutes=args.slot)
    raise SystemExit(f"未知 --data：{args.data}")


from functools import lru_cache

@lru_cache(maxsize=1)
def _code_build():
    """部署版本指纹：对多个核心源码取组合短哈希，便于外部现抓判断托管端
    跑的是哪版代码。只报哈希，不含路径、密钥或源码内容。

    2026-11-22：原来只对 engine/agent.py 取哈希，改 agent_web.py（如新增
    /dashboard 路由）时指纹不变，会让上线复核失效。现覆盖三个核心文件。
    """
    try:
        base = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.md5()
        # 2026-11-22 22:2x：静态页/统计产物改动（如 Dashboard 三语）也要让
        # 指纹变化，否则只改 .html/.json 时外部无法判断托管端是否换包。
        for rel in ("agent_web.py", "engine/agent.py",
                    "engine/intent_planner.py", "engine/unified_graph.py", "engine/query_scope.py", "engine/action_plan.py",
                    "engine/dashboard_data.py", "engine/day_constraints.py",
                    # 2026-12-15：map_query.py 决定芝加哥旁路的数字与正文口径
                    # （日期/时段解析、当前条件、条数），原来不在指纹里，只改它
                    # 时 code_build 不变，外部无法判断是否换包。
                    "map_query.py", "condition_parser.py",
                    "wsgi_app.py",
                    "static/index.html", "static/dashboard.html", "static/site.css",
                    "static/site-header.html", "static/data.html", "static/la_real_map.js",
                    "static/la_demo.html", "data/dashboard_stats.json",
                    "data/la_observed_speed_w1.json", "data/catalog.json",
                    "data/dashboard_daily.json",
                    # 2026-12-15 GPT 评审：threads.js（左栏历史）与本次架构整改
                    # 新增的会话持久化/工具契约模块也要计入指纹，否则改了这些
                    # 文件 code_build 不变，外部无法判断托管端是否换包。
                    "static/threads.js", "engine/tools.py",
                    "engine/session_store.py", "engine/upload_service.py", "engine/auxiliary.py", "engine/tool_contract.py",
                    "engine/llm_client.py","engine/knowledge.py","engine/measures.py",
                    "engine/road_search.py","engine/hourly_speed.py","engine/evidence.py",
                    "static/vendor/maplibre-gl.js","static/vendor/maplibre-gl.css",
                    "static/vendor/chart.umd.js","engine/observations.py",
                    "engine/direct_queries.py","engine/i18n_answer.py","engine/road_flow.py","engine/speed_metrics.py", "engine/result_tools.py", "engine/dialogue.py", "engine/task_graph.py", "resources/cities.txt", "engine/weekly_diagnosis.py", "engine/road_decision.py", "engine/road_state.py", "engine/road_answer.py", "engine/knowledge_graph.py", "engine/diagnostic_advice.py", "engine/turn_plan.py", "engine/turn_state.py", "engine/turns.py", "engine/verified_query.py", "engine/turn_view.py", "engine/reply_state.py", "engine/conversation.py",
                    "engine/grounded.py","engine/retrieval.py","engine/traffic_notes.py","data/topic_vectors.npz","requirements.txt",
                    "i18n_vi.json","data/evidence.sqlite","data/metr_la_tsl/nearest_roads.json"):
            p = os.path.join(base, rel)
            if os.path.isfile(p):
                with open(p, "rb") as stream:
                    for chunk in iter(lambda: stream.read(131072), b""):
                        h.update(chunk)
            # 缺可选文件不再整批失败返回 unknown（GPT 指出的旧问题）：
            # 核心文件仍计入指纹，缺的可选文件跳过。
        return h.hexdigest()[:12]
    except Exception:
        return "unknown"


def build_info(agent, llm):
    """供 /api/info 与静态预览共用的结构化数据画像。"""
    ds, m = agent.ds, (agent.ds.meta or {})
    ws = (m.get("window_scan") or {}).get("chosen") or {}
    ip = m.get("index_proxy") or {}
    ss = m.get("sensor_selection") or {}
    # 看板全量口径：从真实产物读范围，不写死、不编数。
    _dash_cov = (None, None, 0, 0)
    try:
        from engine import dashboard_data as _dd
        _d = _dd.daily() or {}
        _days = _d.get("days") or []
        if _days:
            _dash_cov = (_days[0], _days[-1], len(_days), int(_d.get("n_sensors") or 0))
    except Exception:
        pass
    return {
        "desc": agent.describe_data(),
        "meta": {
            "city": ds.city, "source": ds.source, "version": ds.version,
            "date_from": agent._date_range[0], "date_to": agent._date_range[1],
            "records": len(ds.records), "slot": ds.slot_minutes,
            "roads": len(set(r.road_id for r in ds.records)),
            "is_real": bool(m.get("is_real")),
            "window": (f"{str(ws.get('W0_start',''))[:10]} ~ "
                       f"{str(ws.get('W1_end',''))[:10]}") if ws else "按截止日推 7+7 日",
            "proxy": f"{ip.get('mode','内置指数')} · {ip.get('v_free','—')}/{ip.get('v_jam','—')}" if ip else "内置拥堵指数",
            "sampling": (f"从 {ss.get('n_total')} 抽 {ss.get('n_used')}（{ss.get('method')}）"
                         if ss else "全量"),
            "tz_note": m.get("timezone_note", ""),
            "missing_note": (m.get("missing") or {}).get("note", ""),
        },
        # 2026-12-13 R3：三层口径显式结构化，避免首页/元问题/单路/看板各自显示
        # 不同范围造成自相矛盾。只展示真实字段，不新造数字。
        "coverage": {
            "default_window": {
                "from": str(ws.get("W0_start", ""))[:10] or None,
                "to": str(ws.get("W1_end", ""))[:10] or None,
                "note": "默认分析窗口（12 路抽样，W0/W1 各 7 天）",
            },
            "raw_observations": {
                "from": agent._date_range[0], "to": agent._date_range[1],
                "note": "单路可查原始序列（12 路抽样）",
            },
            "dashboard_full": {
                "from": _dash_cov[0], "to": _dash_cov[1], "days": _dash_cov[2],
                "sensors": _dash_cov[3],
                "note": "看板全量统计（与抽样口径不同，不可混算）",
            },
        },
        "tools": [{"id": k, "label": TOOL_LABELS[k][0], "desc": TOOL_LABELS[k][1]}
                  for k in agent.tool_catalog],
        "tools_desc": agent.tool_catalog,
        "status": {"llm": llm is not None,
                   "code_build": _code_build(),
                   "session_persistence": agent._session_store.enabled,
                   "model_required": os.getenv("REQUIRE_MODEL") == "1",
                   "model": (llm.model if llm else "确定性兜底"),
                   "chat_mode": ("generative" if llm is not None else "rule"),
                   "generative": llm is not None,
                   "mode": (agent.runtime or {}).get("mode", "interactive"),
                   "public": bool((agent.runtime or {}).get("public")),
                   "endpoint": (agent.runtime or {}).get("endpoint"),
                   "llm_switch": (agent.runtime or {}).get("llm_switch"),
                   "provider": (getattr(llm, "provider", None) or
                                (SJTUClient.active_provider() if llm else "none")),
                   "data_version": ds.version},
        "examples": [{"group": g, "q": q} for g, q in EXAMPLES],
    }


# ---------------- B 档「日 + 时段」跨日分析：只读证据链 ----------------
# 数据来源是 build_recurrence_integration.py 从 B 档验收台账生成的落盘文件，
# 本模块既不重算也不补数。台账缺失时 API 明确报错，不静默返回空结果。
# 与旧问答完全解耦：不改 engine、不动 EXAMPLES、不改任何既有路由分支。
_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_recurrence():
    try:
        with open(os.path.join(_HERE, "recurrence_ledger.json"),
                  encoding="utf-8") as f:
            ledger = json.load(f)
        with open(os.path.join(_HERE, "recurrence_b.tpl"),
                  encoding="utf-8") as f:
            page = f.read()
        return ledger, page
    except (OSError, ValueError) as e:
        print("[警告] B 档接入文件不可用，/recurrence 与 /api/recurrence 会明确报错：%s"
              % type(e).__name__, file=sys.stderr)
        return None, None


RECURRENCE_LEDGER, RECURRENCE_PAGE = _load_recurrence()


def _unpack_day_bits(hex60, off, ndays):
    """解 B 档 day_bits：30 个 hex 字符 = 120 bit，每 4 天一个 hex、MSB 优先。

    与 `_B档_跨日时段_20261112/build_b_data.py::bits_hex` 及原型前端 `unpack()`
    的编码方向一致；位图由 B 档验收台账原样落盘，不在请求时重算。
    """
    hx = hex60[off:off + 30]
    out = []
    for k in range(ndays):
        c = int(hx[k // 4], 16)
        out.append(bool((c >> (3 - (k % 4))) & 1))
    return out


def recurrence_answer(sensor=None, hour=None, date_from=None, date_to=None):
    """只读返回「哪里 / 几点 / 多久 / 是否反复」的结构化结果与证据链。

    默认（不传日期范围）数字全部来自已落盘台账，行为与接入版逐字一致。
    给出 date_from/date_to 时，只从同一份已落盘逐日位图做确定性子集计数：
    不重新判定低速、不改阈值、不补数。不可判传感器与分母为 0 的单元一律
    给 None（NA），绝不填 0。`dur_stats` 是全期逐传感器统计，不是所选时段
    或所选日期范围的统计，必须显式标注。
    """
    L = RECURRENCE_LEDGER
    if L is None:
        return {"error": "recurrence_ledger_unavailable",
                "trace": {"tool": "recurrence_hourly",
                          "reason": "recurrence_ledger.json missing or invalid"}}
    trace = {
        "tool": "recurrence_hourly",
        "kind": "relative_low_speed_recurrence",
        "data_version": L["version"],
        "computed_from": L["source"]["computed_from"],
        "h5_md5": L["source"]["h5_md5"],
        "geo_md5": L["source"]["geo_md5"],
        "ledger_md5": L["source"]["ledger_md5"],
        "params": L["params"],
        "method_order": L["method"]["order"],
        "day_bits": "B 档已验收逐日位图（前 30 hex = 覆盖合格，后 30 hex = 有低速事件）",
        "status": L["status"],
        "limits": [
            "只回答相对低速的时空重复，不证明低速 = 交通拥堵，不判成因",
            "UTC 标签钟点不可作上海 / 洛杉矶当地时钟解读",
            "分母只计覆盖合格日期；不可判与分母为 0 记 NA（未取得），不是 0",
            "dur_stats 是全期逐传感器统计，不是所选时段或日期范围的事件时长",
            "给出日期范围时，最长连续天数只在所选范围内计算，不跨范围边界拼接",
            "日期范围切片只按已落盘位图计数，不重新判定低速、不改阈值",
        ],
    }
    if date_from is not None or date_to is not None:
        if sensor is None or hour is None:
            return {"error": "sensor_and_hour_required_for_date_range",
                    "trace": trace}
    if sensor is None and hour is None:
        return {
            "tool": "recurrence_hourly", "kind": "recurrence_overview",
            "answer": ("跨日时段分析（B 档）：%d 个自然日、%d 个观测点，"
                       "低速槽 %d 个 → 连续事件 %d 段；%d 个「日期×时段」合格单元中"
                       " %d 个有事件。查询具体位置请带 sensor 与 hour 参数。"
                       % (L["time"]["n_days"], len(L["node_ids"]),
                          L["headline_counts"]["n_low_slots"],
                          L["headline_counts"]["n_events_total"],
                          L["headline_counts"]["n_valid_hour_cells"],
                          L["headline_counts"]["n_cell_event_valid"])),
            "result": {
                "headline_counts": L["headline_counts"],
                "four_questions_example": L["four_questions_example"],
                "sensitivity": L["sensitivity"],
                "agg_order_sensitivity": L["agg_order_sensitivity"],
            },
            "trace": trace,
        }

    ids = L["node_ids"]
    if sensor not in ids:
        return {"error": "sensor_not_found", "sensor": sensor,
                "n_available": len(ids), "trace": trace}
    try:
        h = int(hour)
    except (TypeError, ValueError):
        return {"error": "hour_invalid", "hour": hour, "trace": trace}
    if not 0 <= h <= 23:
        return {"error": "hour_out_of_range", "hour": hour, "trace": trace}

    i = ids.index(sensor)
    node = L["nodes"][i]
    numer = L["numer"][h][i]
    denom = L["denom"][h][i]
    rate_full = L["rate"][h][i]
    run_full = L["max_run"][h][i]
    scope = "full_period"
    d0 = d1 = None
    days = L.get("days") or []
    if date_from is not None or date_to is not None:
        bits = L.get("day_bits")
        if not days or not bits:
            return {"error": "day_bits_unavailable", "trace": trace}
        nd = len(days)
        if date_from is not None and date_from not in days:
            return {"error": "date_from_out_of_range", "date_from": date_from,
                    "available_range": [days[0], days[-1]], "trace": trace}
        if date_to is not None and date_to not in days:
            return {"error": "date_to_out_of_range", "date_to": date_to,
                    "available_range": [days[0], days[-1]], "trace": trace}
        d0 = days.index(date_from) if date_from is not None else 0
        d1 = days.index(date_to) if date_to is not None else nd - 1
        if d0 > d1:
            return {"error": "date_range_reversed", "date_from": date_from,
                    "date_to": date_to, "trace": trace}
        valid = _unpack_day_bits(bits[h][i], 0, nd)[d0:d1 + 1]
        event = _unpack_day_bits(bits[h][i], 30, nd)[d0:d1 + 1]
        # 确定性子集计数：分母只计范围内覆盖合格日，分子只计范围内有事件日。
        numer = sum(1 for x in event if x)
        denom = sum(1 for x in valid if x)
        rate_full = (numer / denom) if denom else None
        cur = best = 0
        for x in event:
            cur = cur + 1 if x else 0
            best = max(best, cur)
        run_full = best
        scope = "date_range_subset"
        trace["scope"] = scope
        trace["date_range"] = [days[d0], days[d1]]
        trace["recomputed_from_day_bits"] = True
        trace["day_bits_source"] = "recurrence_ledger.json（B 档验收台账逐日位图）"
    else:
        trace["scope"] = scope
        trace["recomputed_from_day_bits"] = False
    range_txt = ("（日期范围 %s ~ %s，仅该范围内计数）" % (days[d0], days[d1])
                 if scope == "date_range_subset" else "")
    by_sensor = sensor in L["undecidable_ids"]
    by_denom = denom == 0
    undecidable = by_sensor or by_denom
    reason = ("参考速度分布退化，该传感器已标「不可判」" if by_sensor
              else ("所选日期范围内覆盖合格日期数为 0"
                    if scope == "date_range_subset" else "有效日期分母为 0")
              if by_denom else None)
    # NA 是「未取得」不是 0：不可判时低速天数 / 比率 / 连续天数 / 事件时长全部留空；
    # 只有覆盖合格日期数 denom 是客观计数，照实保留。
    rate = None if undecidable else rate_full
    max_run = None if undecidable else run_full
    if max_run is not None and max_run < 0:
        max_run = None
    dur = L["dur_stats"][i]
    hlabel = "%02d:00–%02d:59" % (h, h)
    na_note = ("NA = 未取得，不是 0；原因：%s" % reason) if undecidable else None
    result = {
        "where": {"sensor_id": sensor, "lat": node["lat"], "lon": node["lon"],
                  "kind": "观测点（非道路面）"},
        "when": {"hour_utc_label": hlabel, "hour_index": h,
                 "date_range": ([days[d0], days[d1]] if scope == "date_range_subset"
                                else [L["time"]["first_day"], L["time"]["last_day"]]),
                 "scope": scope,
                 "note": ("原始时间戳无时区，绝对钟点不可作当地时钟解读；"
                          "日期范围只按已落盘逐日位图切片计数"
                          if scope == "date_range_subset" else
                          "原始时间戳无时区，绝对钟点不可作当地时钟解读")},
        "how_long": {
            "scope": "all_hours_full_period（逐传感器全期，不是本时段）",
            "n_events": None if undecidable else dur["n_events"],
            "median_min": None if undecidable else dur["median_min"],
            "max_min": None if undecidable else dur["max_min"],
            "n_at_least": None if undecidable else dur["n_at_least"],
            "total_min": None if undecidable else dur["total_min"],
            "na_note": na_note,
        },
        "recurrence": {
            "scope": scope,
            "n_days_with_low_event": None if undecidable else numer,
            "n_valid_days_denominator": denom,
            "repeat_rate": rate, "max_consecutive_days": max_run,
            "max_consecutive_days_scope": ("所选日期范围内连续，不跨范围边界拼接"
                                           if scope == "date_range_subset"
                                           else "全期连续自然日"),
            "undecidable": undecidable, "undecidable_reason": reason,
            "na_note": na_note,
        },
        "reference": {"v_ref_mph": node["vref"],
                      "low_threshold_mph": node["thr"],
                      "note": "v_ref 是经验参考速度，不冒充真实自由流速度"},
        "caveats": L["caveats"],
    }
    if undecidable:
        answer = ("传感器 %s 在 UTC 标签 %s%s 不可判（%s）：低速事件天数、重复率、"
                  "最长连续天数与事件时长均记 NA（未取得），不填 0；"
                  "该时段覆盖合格日期数为 %d。"
                  % (sensor, hlabel, range_txt, reason, denom))
    elif rate is None:
        answer = ("传感器 %s 在 UTC 标签 %s%s 无有效比率（NA，未取得）。"
                  % (sensor, hlabel, range_txt))
    else:
        run_txt = ("未取得（NA）" if max_run is None else "%d 个自然日" % max_run)
        answer = ("传感器 %s（观测点，非道路面）在 UTC 标签 %s%s：%d 个覆盖合格日中 "
                  "%d 日出现相对低速事件，重复率 %.1f%%，最长连续出现 %s。"
                  "低速阈值 %.3f mph（v_ref %.3f mph × %.2f）；"
                  "这是「相对低速时空重复」，不等于交通拥堵。"
                  % (sensor, hlabel, range_txt, denom, numer, rate * 100, run_txt,
                     node["thr"], node["vref"], L["params"]["ratio"]))
    return {"tool": "recurrence_hourly",
            "kind": "relative_low_speed_recurrence",
            "answer": answer, "result": result, "trace": trace}


# ---------------- 前端页面 ----------------
# 2026-11-24：移除内嵌的第二份首页（PAGE）。它曾带 window.__DEMO__ 预录答复
# 载荷、精确句/前缀匹配与自动回放，作为磁盘模板缺失时的兜底，构成"旧页复活"路径。
# 生产首页唯一来源是 static/index.html；模板缺失时明确报错，不回退到旧页、不编答案。



def _vi_payload():
    """把越南语词典注入页面模板；词典缺失时回退中英双语，服务不因此起不来。"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "i18n_vi.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {"exact": {}, "rules": [], "questions": {}, "groups": {}, "ui": {}}
    return "var VI_DATA=" + json.dumps(data, ensure_ascii=False) + ";"




# 2026-11-24：三语正文由 engine.agent.synthesize(lang) 在同一轮模型调用中
# 基于同一份结构化结果生成；不再额外做一次"翻译"，避免密集调用触发限流，
# 也不再出现中文正文被前端模板替换/覆盖的情况。

def _render_index():
    """每次请求从磁盘读取前端模板并注入 VI 词典，实现改完刷新即见（免重启）。
    模板缺失时回退内存中的内联 PAGE，保证向后兼容。"""
    tpl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
    try:
        with open(tpl_path, encoding="utf-8") as f:
            tpl = f.read()
        return tpl.replace("/*__VI_DATA__*/", _vi_payload(), 1)
    except (OSError, ValueError):
        return ("<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
                "<body><p>前端模板 static/index.html 缺失或读取失败，服务未启动完整页面。"
                "请检查部署包；此处不提供任何预录答复。</p></body></html>")


def _render_recurrence_page():
    """每次请求从磁盘重读 recurrence_b.tpl，前端改完刷新即见（免重启）。"""
    tpl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recurrence_b.tpl")
    try:
        with open(tpl_path, encoding="utf-8") as f:
            return f.read()
    except (OSError, ValueError):
        return None


def _render_editor_page():
    """每次请求从磁盘读取编辑器页面（dev 工具，非交付物），改完刷新即见。"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "editor.html")
    try:
        with open(p, encoding="utf-8") as f:
            return f.read()
    except (OSError, ValueError):
        return None


# 编辑器可写文件白名单：仅允许项目内这几份前端/配置，禁止任意路径写入（防越权）。
_EDITABLE = {
    "index.html": os.path.join(_HERE, "static", "index.html"),
    "recurrence_b.tpl": os.path.join(_HERE, "recurrence_b.tpl"),
    "i18n_vi.json": os.path.join(_HERE, "i18n_vi.json"),
}


def _read_editable(name):
    path = _EDITABLE.get(name)
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def _write_editable(name, content):
    path = _EDITABLE.get(name)
    if not path:
        return False
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return True
    except OSError:
        return False


# Chicago 平行试点的只读静态入口：与主站数据、引擎、问答完全不联动。
# 读的就是 static/chicago_demo.html 本身，且每次请求从磁盘重读（改完刷新即见，
# 免重启）；问答走 /api/map_query 旁路读 data/*.csv，二者仍不是同一份运行时数据。
# 速度视图的 window.CONG 内联在地图片里，问答后端 chicago_speed 未开放数值查询。
_CHICAGO_DEMO = os.path.join(_HERE, "static", "chicago_demo.html")


def _render_chicago_demo():
    # 二进制读：文本模式的 universal newlines 会把 CRLF 静默改成 LF，
    # 导致返回内容与原快照不是逐字节一致（实测少 387 B）。
    try:
        with open(_CHICAGO_DEMO, "rb") as f:
            return f.read()
    except OSError:
        return None


# 统一地图切换页与 LA 地图：同样是只读静态快照，不与主站数据/引擎联动。
_MAPS_PAGE = os.path.join(_HERE, "static", "maps.html")
_LA_DEMO = os.path.join(_HERE, "static", "la_demo.html")
_DATA_PAGE = os.path.join(_HERE, "static", "data.html")


def _read_static_binary(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


from engine import upload_service


class Handler(BaseHTTPRequestHandler):
    agent = None
    llm = None

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, default=str)
        data = body.encode("utf-8") if isinstance(body, str) else body
        if ctype.startswith("text/html") and b"<!--site-header-->" in data:
            header = _read_static_binary(os.path.join(_HERE, "static", "site-header.html"))
            path = urlparse(self.path).path.removesuffix(".html")
            map_route = "/la-real-map"
            if self.agent.ds.source != "METR-LA":
                map_route = "/maps"
                header = (header.decode().replace('href="/la-real-map"', 'href="/maps"')
                          .replace("真实街道底图", "交互地图").replace("Real street map", "Sensor map")
                          .replace("Bản đồ đường phố", "Bản đồ").encode())
            active = {"/maps": map_route, "/la-map": map_route, "/index": "/"}.get(path, path)
            link = f'href="{active}"'.encode()
            data = data.replace(b"<!--site-header-->", header.replace(link, link + b' aria-current="page"', 1))
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        # 内置预览面板可能把页面挂在代理 host 上，跨域 POST 先发预检；
        # 放行后前端即可回退到本机服务，仍然能真对话。
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_recurrence(self, query):
        """B 档证据链：只读、带 trace；download=1 时作为 JSON 附件导出。

        可选 date_from / date_to 只从已落盘逐日位图做子集计数，不重新判定低速。
        """
        q = parse_qs(query or "")
        sensor = (q.get("sensor") or [None])[0]
        hour = (q.get("hour") or [None])[0]
        date_from = (q.get("date_from") or [None])[0]
        date_to = (q.get("date_to") or [None])[0]
        out = recurrence_answer(sensor, hour, date_from, date_to)
        if "error" in out:
            self._send(400, out)
            return
        if (q.get("download") or ["0"])[0] in ("1", "true", "yes"):
            body = json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Disposition",
                             'attachment; filename="recurrence_evidence.json"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send(200, out)

    def do_GET(self):
        u = urlparse(self.path)
        la_views = ("/la-real-map", "/maps", "/la-map", "/dashboard")
        if self.agent.ds.source != "METR-LA" and u.path.removesuffix(".html") in la_views:
            has_points = self.agent.ds.meta.get("geo_network")
            page = (_render_index() if has_points and u.path.removesuffix(".html") != "/dashboard"
                    else _read_static_binary(_DATA_PAGE))
            self._send(200, page, "text/html; charset=utf-8")
            return
        if (self.agent.ds.source != "METR-LA" and
                u.path in ("/api/dashboard", "/api/dashboard_daily", "/api/la_observed_speed")):
            self._send(404, {"error": "当前数据源未提供该统计"})
            return
        if u.path == "/knowledge":
            _kq = parse_qs(u.query)
            self._send(200, knowledge.page((_kq.get("q") or [""])[0],
                                           (_kq.get("lang") or ["zh"])[0]), "text/html; charset=utf-8")
        elif u.path == "/knowledge/source":
            excerpt = knowledge.source((parse_qs(u.query).get("id") or [""])[0])
            self._send(200 if excerpt else 404, excerpt or "未知资料", "text/plain; charset=utf-8")
        elif u.path in ("/vendor/maplibre-gl.css", "/vendor/maplibre-gl.js", "/vendor/chart.umd.js"):
            mime = "text/css" if u.path.endswith(".css") else "text/javascript"
            self._send(200, _read_static_binary(os.path.join(_HERE,"static",u.path[1:])),mime)
        elif u.path == "/threads.js":
            self._send(200, _read_static_binary(os.path.join(_HERE, "static", "threads.js")), "text/javascript; charset=utf-8")
        elif u.path == "/site.css":
            self._send(200, _read_static_binary(os.path.join(_HERE, "static", "site.css")), "text/css; charset=utf-8")
        elif u.path in ("/dashboard", "/dashboard.html"):
            # 新增独立 Analytics Dashboard（实施方案 §2）：只读离线预计算的
            # 紧凑统计，不加载 57MB HDF5；不改动任何现有页面/路由/工具。
            p = os.path.join(_HERE, "static", "dashboard.html")
            try:
                with open(p, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            except OSError:
                self._send(503, {"error": "dashboard page unavailable"})
        elif u.path in ("/api/dashboard", "/api/dashboard_daily"):
            # 11-23：看板接口与智能体工具共用 engine.dashboard_data 数据层，
            # 页面拿到的字节与此前一致，智能体走同一份缓存的 query()。
            from engine import dashboard_data as _dd
            b = (_dd.stats_bytes() if u.path == "/api/dashboard"
                 else _dd.daily_bytes())
            if b is None:
                self._send(503, {"error": "dashboard data unavailable"})
            else:
                self._send(200, b, "application/json; charset=utf-8")
        elif u.path == "/api/la_map_daily":
            from engine import map_daily
            day = (parse_qs(u.query).get("date") or [""])[0]
            try:
                self._send(200, map_daily.query(self.agent.ds, day))
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
            except (OSError, KeyError):
                self._send(503, {"error": "Daily map data unavailable"})
        elif u.path == "/api/la_observed_speed":
            # 新增只读数据：W1 窗口 207 路 × 24 小时实测观测速度（非指数），
            # 供 /la-map 点击圆点时显示「该时段观测速度」。不改任何既有路由。
            p = os.path.join(_HERE, "data", "la_observed_speed_w1.json")
            try:
                with open(p, "rb") as f:
                    self._send(200, f.read(), "application/json; charset=utf-8")
            except OSError:
                self._send(503, {"error": "observed speed data unavailable"})
        elif u.path in ("/", "/index.html"):
            self._send(200, _render_index(), "text/html; charset=utf-8")
        elif u.path == "/api/info":
            if self.headers.get("X-Dataset-ID"):
                try:
                    agent = upload_service.resolve(self.headers.get("X-Dataset-ID"), self.headers.get("X-Dataset-Token"))
                    self._send(200, build_info(agent, agent.llm))
                except upload_service.UploadError as exc:
                    self._send(exc.status, exc.payload)
            else:
                self._send(200, build_info(Handler.agent, Handler.llm))
        elif u.path in ("/recurrence", "/recurrence.html"):
            rp = _render_recurrence_page()
            if rp is None:
                self._send(503, {"error": "recurrence page unavailable"})
            else:
                self._send(200, rp, "text/html; charset=utf-8")
        elif u.path == "/api/recurrence":
            self._send_recurrence(u.query)
        elif u.path in ("/editor", "/editor.html"):
            ep = _render_editor_page()
            if ep is None:
                self._send(503, {"error": "editor page unavailable"})
            else:
                self._send(200, ep, "text/html; charset=utf-8")
        elif u.path in ("/chicago", "/chicago.html"):
            if "chicago_query" not in self.agent.tool_catalog:
                self._send(404, {"error":"unavailable"})
                return
            cd = _render_chicago_demo()
            if cd is None:
                self._send(503, {"error": "chicago demo unavailable"})
            else:
                self._send(200, cd, "text/html; charset=utf-8")
        elif u.path in ("/maps", "/maps.html"):
            legacy_view = (parse_qs(u.query).get("view") or [""])[0]
            use_legacy = legacy_view == "chicago" and "chicago_query" in self.agent.tool_catalog
            mp = _read_static_binary(_MAPS_PAGE if use_legacy else _LA_DEMO)
            if mp is None:
                self._send(503, {"error": "maps page unavailable"})
            else:
                self._send(200, mp, "text/html; charset=utf-8")
        elif u.path in ("/la-real-map", "/la-real-map.html"):
            page = _read_static_binary(_LA_DEMO)
            if page is None:
                self._send(503, {"error": "real street map unavailable"})
            elif "observation" in parse_qs(u.query):
                _obs_params = parse_qs(u.query)
                day = _obs_params["observation"][0]
                if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day):
                    self._send(400, {"error": "invalid observation date"})
                    return
                entry = _get_result(_obs_params.get("result_id", [""])[0])
                result = entry.get("res") if entry and entry["tool"] == "daily_slowest_sensor" else None
                road = _obs_params.get("road", [(result or {}).get("road")])[0]
                if road is not None and road not in hourly_speed.road_groups():
                    self._send(400, {"error": "unknown nearest-road label"})
                    return
                raw_hour = _obs_params.get("hour", [""])[0]
                if raw_hour and not re.fullmatch(r"(?:[01]?[0-9]|2[0-3])",raw_hour):
                    self._send(400, {"error":"invalid hour"})
                    return
                hour = int(raw_hour) if raw_hour else (result or {}).get("requested_hour")
                if result and (result.get("date"),result.get("road"),result.get("requested_hour")) != (day,road,hour):
                    self._send(409, {"error":"result scope mismatch"})
                    return
                sensor = _obs_params.get("sensor", [None])[0]
                if sensor and (result or road or not re.fullmatch(r"[0-9]{6}", sensor)):
                    self._send(400, {"error": "invalid sensor scope"})
                    return
                if not result:
                    result = hourly_speed.slowest(self.agent.ds, day, road=road,
                                                  requested_hour=hour, sensor=sensor)
                if not result["available"]:
                    self._send(404, {"error": result["reason"]})
                    return
                if not any(p.get("lat") is not None for p in result["matches"]):
                    self._send(404, {"error": "sensor coordinates unavailable"})
                    return
                from engine.evidence import day_layer
                layer = day_layer(day)
                if not layer:
                    self._send(503, {"error":"missing daily evidence"})
                    return
                result = dict(result, layer=layer)
                data = json.dumps(result, ensure_ascii=True).replace("<", "\\u003c").encode()
                page = page.replace(b"const DAY_RESULT = null;", b"const DAY_RESULT = " + data + b";")
                self._send(200, page, "text/html; charset=utf-8")
            else:
                self._send(200, page, "text/html; charset=utf-8")
        elif u.path in ("/vendor/maplibre-gl.js", "/vendor/maplibre-gl.css"):
            name = os.path.basename(u.path)
            asset = _read_static_binary(os.path.join(_HERE, "static", "vendor", name))
            if asset is None:
                self._send(404, {"error": "optional local MapLibre asset unavailable"})
            else:
                ctype = "text/css" if name.endswith(".css") else "application/javascript"
                self._send(200, asset, ctype)
        elif u.path == "/la-real-map.js":
            script = _read_static_binary(os.path.join(_HERE, "static", "la_real_map.js"))
            self._send(200, script, "application/javascript; charset=utf-8")
        elif u.path in ("/la-map", "/la-map.html"):
            lm = _read_static_binary(_LA_DEMO)
            if lm is None:
                self._send(503, {"error": "la demo unavailable"})
            else:
                self._send(200, lm, "text/html; charset=utf-8")
        elif u.path in ("/data", "/data.html"):
            dp = _read_static_binary(_DATA_PAGE)
            if dp is None:
                self._send(503, {"error": "data catalog page unavailable"})
            else:
                self._send(200, dp, "text/html; charset=utf-8")
        elif u.path == "/api/catalog":
            if "chicago_query" not in self.agent.tool_catalog:
                meta = build_info(self.agent, self.llm)["meta"]
                self._send(200, {"available": True, "datasets": {self.agent.ds.source: meta}})
                return
            try:
                self._send(200, _map_query.catalog_public())
            except Exception as e:
                self._send(503, {"error": "catalog unavailable: %s" % e})
        elif u.path == "/api/file":
            q = parse_qs(u.query or "")
            name = (q.get("name") or [None])[0]
            txt = _read_editable(name) if name else None
            if txt is None:
                self._send(404, {"error": "file not found or not editable"})
            else:
                self._send(200, txt, "text/plain; charset=utf-8")
        else:
            self._send(404, {"error": "not found"})

    def _handle_map_query(self):
        """地图上下文确定性查询：旁路接口，不触碰 /api/ask 的既有语义与回归。"""
        try:
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n) if n else b"{}"
            payload = json.loads(raw or b"{}")
            q = payload.get("q") or payload.get("question") or ""
            if not isinstance(q, str):
                q = str(q)
            # 不能用 `or {}`：[] / "" / 0 这类假值会被吞成合法空字典，
            # 非法 context 反而悄悄返回 200。
            context = payload.get("context")
            if context is None:
                context = {}
            if not isinstance(context, dict):
                self._send(400, {"error": "context must be a JSON object"})
                return
        except Exception:
            self._send(400, {"error": "bad request"})
            return
        if not q.strip():
            self._send(400, {"error": "empty question"})
            return
        if _map_query is None or (str(context.get("dataset_id", "")).startswith("chicago") and
                                  "chicago_query" not in self.agent.tool_catalog):
            self._send(503, {"error": "地图上下文旁路在当前部署不可用（缺少 map_query 模块）"})
            return
        try:
            out = _map_query.query(q, context, la_recurrence_fn=recurrence_answer)
        except Exception as e:
            self._send(503, {"error": "map_query failed: %s: %s"
                                      % (type(e).__name__, e)})
            return
        self._send(200, out)

    def _handle_map_base(self):
        """确定性拿一份真实路网底图（不经大模型），供首页「在地图上标出」
        按钮在尚未画过地图时秒开；不编造点位，节点/边来自 METR-LA 适配器。"""
        from engine.tools import visualize_map_tool
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except Exception:
            payload = {}
        hour = payload.get("hour", 17)
        try:
            hour = int(hour)
        except Exception:
            hour = 17
        hour = max(0, min(23, hour))
        try:
            out = visualize_map_tool(Handler.agent.ds, hour=hour)
        except Exception as e:
            self._send(503, {"error": "map_base failed: %s: %s" %
                             (type(e).__name__, e)})
            return
        self._send(200, out)

    def _handle_explain(self):
        """按 result_id 取回同一份结果，只做生成式解释——不重新路由、不重新计算。
        卡片/解释/导出/追问共用这一份 result，杜绝"A 工具结果 + B 工具解释"。"""
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            payload = {}
        rid = payload.get("result_id")
        e = _get_result(rid)
        if not e:
            self._send(410, {"error": "result_id 不存在或已过期（15 分钟）",
                             "result_id": rid})
            return
        try:
            ans, trimmed, via = Handler.agent.synthesize(
                e["question"], e["tool"], e["res"])
        except Exception as ex:
            self._send(503, {"error": "explain failed: %s: %s" %
                             (type(ex).__name__, ex)})
            return
        # 解释绝不改结果：校验 result/trace 与存储时逐字一致
        self._send(200, {
            "result_id": rid, "answer": ans, "tool": e["tool"],
            "synth_via": via, "via": via,
            "result": e["result"], "trace": e["trace"],
            "filters": e["filters"],
        })

    def _handle_map_result(self):
        """按 result_id 取同一份查询结果的匹配记录点，供地图高亮。
        地图高亮依据来自这里，不再依赖回答文字或某分支恰好返回 causes。"""
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            payload = {}
        e = _get_result(payload.get("result_id"))
        if not e:
            self._send(410, {"error": "result_id 不存在或已过期"})
            return
        res = e.get("result") or {}
        inner = (res.get("result") or {}) if isinstance(res, dict) else {}
        nested = inner.get("crashes") if isinstance(inner.get("crashes"), dict) else inner
        pts = (nested.get("matched_points") or []) if isinstance(nested, dict) else []
        self._send(200, {
            "result_id": e["result_id"], "tool": e["tool"],
            "points": pts,
            "grid": (nested.get("grid") or []) if isinstance(nested, dict) else [],
            "grid_cells": (nested.get("grid_cells") if isinstance(nested, dict) else None),
            "grid_total_points": (nested.get("grid_total_points") if isinstance(nested, dict) else None),
            "grid_step": (nested.get("grid_step") if isinstance(nested, dict) else None),
            "n_matched": (nested.get("matched_rows") if isinstance(nested, dict) else None),
            "n_with_coord": (nested.get("coord_rows") if isinstance(nested, dict) else None),
            "n_points": len(pts),
            "truncated": (nested.get("matched_points_truncated") if isinstance(nested, dict) else False),
            "filters": e["filters"],
        })

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/upload":
            try:
                result = upload_service.receive(self.headers, self.rfile)
            except upload_service.UploadError as exc:
                self.close_connection = True
                self._send(exc.status, exc.payload)
                return
            self._send(201, result)
            return
        if u.path == "/api/map_result":
            self._handle_map_result()
            return
        if u.path == "/api/explain":
            self._handle_explain()
            return
        if u.path == "/api/save_file":
            self._handle_save_file()
            return
        if u.path == "/api/map_query":
            self._handle_map_query()
            return
        if u.path == "/api/map_base":
            self._handle_map_base()
            return
        if u.path != "/api/ask":
            self._send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n) if n else b"{}"
            payload = json.loads(raw or b"{}")
            q = payload.get("q") or payload.get("question") or ""
            if not isinstance(q, str):
                q = str(q)
            lang = payload.get("lang")
            if lang not in ("zh", "en", "vi"):
                lang = "zh"
            lang_mode = "manual" if payload.get("lang_mode") == "manual" else "auto"
            fast = payload.get("fast") is True
            # 会话 ID 由前端按标签页生成并持久化；不传则 agent 用 default，
            # 老客户端与回归脚本行为不变。
            session_id = payload.get("session_id")
            if session_id is not None:
                session_id = str(session_id)[:128]
            if "dataset_id" in payload:
                if not q.strip():
                    self._send(400, {"error": "请输入问题"})
                    return
                try:
                    agent = upload_service.resolve(payload["dataset_id"], self.headers.get("X-Dataset-Token"))
                except upload_service.UploadError as exc:
                    self._send(exc.status, exc.payload)
                    return
                answer = upload_service.summary(agent, lang)
                answer.update(dataset_id=agent.ds.version, data_version=agent.ds.version)
                self._send(200, answer)
                return
        except Exception:
            self._send(400, {"error": "bad request"})
            return
        from contextlib import nullcontext
        guard = getattr(self.agent, "session_turn", None)
        with guard(session_id) if guard else nullcontext():
            self._serve_query(q, session_id, payload, lang, lang_mode, fast)

    def _serve_query(self, q, session_id, payload, lang, lang_mode, fast):
        raw = payload.get("context")
        trusted_context = _resolve_session_context(q, session_id, raw)
        # A worker may have an older local card or no copy after a reload.
        # Reconstruct only the current session's server-owned checkpoint.
        last = getattr(self.agent, "_last", {}).get(session_id) or {}
        rid = last.get("result_id")
        requested = raw.get("result_id") if isinstance(raw, dict) else None
        if last.get("tool") in ("verified_query", "weekly_diagnosis") and requested and requested != rid:
            # A read-only projection can have a different first parent from
            # the latest query. Allow exactly the handle returned to this
            # session, without handing it the active card's UI capabilities.
            displayed = (
                requested == last.get("displayed_result_id")
                and (
                    (last.get("tool") == "verified_query" and
                     any(s.get("id") == requested for s in last.get("snapshots", ())))
                    or (last.get("tool") == "weekly_diagnosis" and last.get("active_result_id")==rid)
                )
                and _time.time() - last.get("recorded_at", 0) <= _RESULT_TTL_SEC
            )
            trusted_context = None if displayed else {"invalid_reference": True}
        elif (session_id and rid and last.get("recorded_at") and
                (last.get("tool") in ("verified_query","weekly_diagnosis") or last.get("tool") in _action_plan.MAP_CAPABLE_TOOLS)):
            if (requested and requested != rid) or last.get("pending_scope"):
                trusted_context = None
            elif trusted_context and trusted_context.get("result_id")==rid:
                pass  # Keep the complete original card when present on this worker.
            elif _time.time() - last.get("recorded_at", 0) <= _RESULT_TTL_SEC:
                result = last.get("result") or {}
                entry = dict(result_id=rid, session_id=session_id, result=result, res=result,
                             tool=last["tool"], question=last.get("question"), answer=last.get("answer_head"))
                trusted_context = dict(result_id=rid, tool=entry["tool"], question=entry["question"], entry=entry)
            else:
                # Absence permits session-local resolution. An expired reference
                # explicitly denies it, even if the planner selects another route.
                trusted_context = {"invalid_reference": True}
        if not q.strip():
            # 空问题必须明确报错：静默当成「没匹配到工具」会让人误以为模型听不懂话
            self._send(400, {"error": "empty question: POST JSON {'q': '...'}"})
            return
        # 结构化动作链：只处理“对上一份真实结果做操作/复述”的追问。
        # 没有可信结果时不猜、不拿当前查询冒充上一份结果。
        # 2026-12-13：并入 7ff353f 的知识库/道路别名新查询门控，
        # 这类新查询优先于旧 action_plan 结构化动作链。
        # 2026-12-13：「导出对话历史/本次会话」是前端自动导出能力，
        # 不能落到 action_plan 当成「导出当前结果卡」。这里确定性回答。
        _unified = (self.agent._llm_enabled() and
                    os.environ.get("UNIFIED_GRAPH", "1").strip() != "0")
        _meta_export = knowledge.is_chat_export(q)
        if _meta_export and not _unified:
            ans, res = self.agent._meta_export_answer(q)
            _tr = res["_trace"]
            effective, source = _resolve_answer_lang(q, lang, lang_mode)
            _tr.update(_language_trace(ans, lang, lang_mode, effective, source))
            self._send(200, {"tool": "general", "answer": ans, "result": res, "trace": _tr,
                             "via": "meta-export", "synth_via": "deterministic",
                             "planner_status": "fallback", "tool_status": "not_run",
                             "synthesis_status": "deterministic",
                             "route": {"tool": "general", "params": {}, "via": "meta-export"}})
            return
        new_query = _action_plan.explicit_day_order(q) or (road_search._DATE_IN_QUERY.search(q) and re.search(r"地图|map|bản đồ",q,re.I)) or knowledge.lookup_terms(q) is not None or self.agent.sensor_hour_date(q) or (
            self.agent.ds.source == "METR-LA" and (road_search.query_choices(q) or road_search.date_reply(q)))
        if not _unified and not new_query and _action_plan.should_handle(q, trusted_context):
            self._send(200, _action_response(q, trusted_context))
            return
        if (not _unified and not new_query and _action_plan.has_operation_intent(q) and
                _action_plan.has_explicit_context(q) and not (trusted_context or {}).get("result_id")):
            self._send(200, _action_clarification(
                {"code": "missing_context", "message": "上一份结果不存在或已过期"},
                q, None))
            return
        # 一次查询多处复用：执行完把同一份结果存起来，返回 result_id。
        # 解释阶段只按 result_id 取这份结果做 synthesize，绝不重新路由/计算。
        captured = {}

        def _on_exec(res, tool, question):
            captured["res"] = res
            captured["tool"] = tool

        try:
            out = Handler.agent.answer(q, lang=lang, fast=fast, on_exec=_on_exec,
                                       session_id=session_id,
                                       road_context=payload.get("road_search", None if session_id else {}),
                                       action_context=trusted_context,
                                       action_executor=_action_response, lang_mode=lang_mode)
        except Exception as e:
            self._send(500, {"error": str(e)})
            return
        # New conversational replies already carry the user's language and formatting.
        # Legacy cards may still have a localized, structured fallback.
        _synth_status = out.get("synthesis_status")
        _i18n = {"zh": None, "en": None, "vi": None}
        _res_for_i18n = out.get("result") if isinstance(out.get("result"), dict) else {}
        trace = out.get("trace") or {}
        effective = trace.get("lang") or lang
        if (out.get("via") != "conversation" and not trace.get("conversation")
                and out.get("tool") in ("general", "capability")
                and (out.get("synth_via") == "structured-i18n" or _synth_status != "ok")):
            try:
                from engine.i18n_answer import render as _render_i18n
                for _lg in ("zh", "en", "vi"):
                    _i18n[_lg] = _render_i18n(_res_for_i18n.get("kind"), _res_for_i18n, _lg, q)
            except Exception:
                pass
        if _i18n.get(effective) and trace.get("lang_match") is not True:
            out["answer"] = _i18n[effective]
            _synth_status = "ok"
            language = _language_trace(out["answer"], lang, lang_mode, effective, trace.get("lang_source"))
            trace.update(language)
            if isinstance(_res_for_i18n.get("_trace"), dict):
                _res_for_i18n["_trace"].update(language)
        elif effective in ("en", "vi") and out.get("synth_via", "").startswith("fallback"):
            _synth_status = "not_generated"
        payload = {
            "answer": out["answer"], "tool": out["tool"],
            "answer_i18n": _i18n,
            "via": out["via"], "synth_via": out.get("synth_via"),
            "data_version": Handler.agent.ds.version,
            "result": out.get("result"),
            "trace": out.get("trace"),
            # 三阶段状态：只读、不含模型内部思考或上游原始异常
            "planner_status": out.get("planner_status"),
            "tool_status": out.get("tool_status"),
            "synthesis_status": _synth_status,
        }
        # Stored-result actions are produced inside the unified graph but remain
        # frontend commands. Preserve their payload instead of dropping it here.
        for _extra_key in ("actions", "result_id", "filters"):
            if out.get(_extra_key) is not None:
                payload[_extra_key] = out[_extra_key]
        # 2026-11-24：前端不再发 fast=true（生产每轮必经模型）。
        # result_id 必须始终写入，否则「把刚才第一名标出来」等追问
        # 拿不到可信上下文；与 fast 与否无关。
        # 2026-12-21 B52 值守修：capability 拒绝类结果（unmatched/out_of_range）
        # 不带任何可定位参数，却因 _fire_exec 触发 on_exec 被存进 result store，
        # 成为会话"最近结果"，污染下一轮指代自动绑定——meta 读 agent._last 报得出
        # 旧 scope，标图读 result store 却绑定到这条空结果退化成 action_clarify，
        # 两处状态自相矛盾。这类拒绝结果与 knowledge/chat 一样不该产生可引用 result_id。
        _b52_res = out.get("result") if isinstance(out.get("result"), dict) else {}
        _b52_skip = (captured.get("tool") == "capability" and
                     _b52_res.get("kind") in ("unmatched", "out_of_range"))
        if "res" in captured and not _b52_skip:
            rid = _store_result({
                "result_id": out.get("result_id") if out.get("via") in ("structured-turn","day-map","forecast","road-decision") else None,
                "question": q, "tool": captured["tool"], "res": captured["res"],
                "answer": out.get("answer"),
                "result": out.get("result"), "trace": out.get("trace"),
                "filters": _normalize_conditions(q, captured["res"]),
                "session_id": session_id,
            })
            payload["result_id"] = rid
            payload["filters"] = _normalize_conditions(q, captured["res"])
            # 2026-12-14 P0-2：把 result_id 回填给 agent 的 _last，下一轮追问
            # 才能按编号引用「同一份结果」，而不是重新选工具/重算。
            # 2026-12-15 GPT 评审修正：answer() 的 finally 已恢复 sid，
            # 必须显式传 session_id 才能写进真实会话桶（原来是 None→default，丢失）。
            try:
                Handler.agent.remember_result_id(rid, q, session_id=session_id)
            except Exception:
                pass
        if session_id and road_search._DATE_IN_QUERY.search(q) and (
                not payload.get("result_id") or _b52_res.get("available") is False):
            # Keep historical cards for export but never silently reuse a map
            # after an unresolved dated query.
            with _RESULT_STORE_LOCK:
                for entry in _RESULT_STORE.values():
                    if entry.get("session_id") == session_id:
                        entry["date_unresolved"] = True
        self._send(200, payload)

    def _handle_save_file(self):
        if os.environ.get("ENABLE_LOCAL_EDITOR") != "1" or self.client_address[0] not in ("127.0.0.1", "::1"):
            self._send(403, {"error": "editor disabled"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(n) if n else b"{}"
            payload = json.loads(raw or b"{}")
            name = payload.get("name")
            content = payload.get("content")
            if not isinstance(name, str) or not isinstance(content, str):
                self._send(400, {"ok": False, "error": "invalid payload"})
                return
            if _write_editable(name, content):
                self._send(200, {"ok": True})
            else:
                self._send(400, {"ok": False, "error": "write failed or not allowed"})
        except Exception as e:
            self._send(500, {"ok": False, "error": str(e)})

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "metr-la", "csv", "json"], default="metr-la")
    ap.add_argument("--locations", help="自有道路的 GeoJSON Point 坐标，按 road_id 匹配")
    ap.add_argument("--feed", help="JSON 文件或返回单批记录的 HTTPS GET 接口")
    ap.add_argument("--field-map", help="标准字段到来源字段的 JSON 对象")
    ap.add_argument("--records-path", help="记录数组的点分路径，如 data.rows")
    ap.add_argument("--csv")
    ap.add_argument("--city")
    ap.add_argument("--metr-la")
    ap.add_argument("--cutoff")
    ap.add_argument("--slot", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--version")
    ap.add_argument("--no-llm", action="store_true")
    # 云端部署：平台注入 PORT 并要求绑 0.0.0.0；本机不带 PORT 时仍只绑回环，避免误暴露。
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    ap.add_argument("--host", default=os.environ.get("HOST") or
                    ("0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"))
    args = ap.parse_args()

    ds = build_dataset(args)
    if args.locations:
        if args.data not in ("csv", "json"):
            ap.error("--locations 适用于 CSV 或 JSON 数据")
        from engine.geo import attach_locations
        attach_locations(ds, args.locations)
    llm = None
    if not args.no_llm:
        try:
            llm = SJTUClient()
        except RuntimeError as e:
            print(f"[警告] 大模型不可用，降级确定性兜底：{e}", file=sys.stderr)
    # 本机/校内网：把同一个受约束理解客户端注入 map_query（仅口语→枚举映射用）。
    # --no-llm / 公网规则版 llm=None → 只走确定性词表 + 澄清候选，不调模型。
    # 精简公网包没有 map_query 模块，此时跳过，绝不让整站因可选旁路崩溃。
    if _map_query is not None:
        _map_query.set_llm(llm)
    Handler.agent = TrafficAgent(ds, llm=llm)
    Handler.agent.suggestions = [q for g, q in EXAMPLES if g != "边界"]
    public_base = os.environ.get("PUBLIC_BASE_URL", "").strip()
    Handler.agent.runtime = {
        "mode": "interactive", "llm": llm is not None,
        "model": (llm.model if llm else "确定性兜底"),
        "public": bool(public_base),
        "endpoint": public_base or f"http://{args.host}:{args.port}",
    }
    Handler.llm = llm
    print("=" * 60)
    print("交通拥堵研判智能体 · Web 界面")
    print("=" * 60)
    print(Handler.agent.describe_data())
    print(f"大模型：{'启用' if llm else '禁用（确定性兜底）'}")
    print(f"打开浏览器：http://{args.host}:{args.port}")
    print("=" * 60)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")


if __name__ == "__main__":
    main()
