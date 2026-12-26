"""Bounded, read-only plan-and-execute branch of the conversation graph.

The LLM proposes operators and references. Server-owned scopes bind them to
quoted calendar expressions or the session checkpoint. No intermediate
result goes into the session, callback or result store.
"""

import math
import re
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from engine import dashboard_data, day_constraints, dialogue, query_scope, road_search

PROMPT = """
复合看板任务协议（优先于单工具规则）。只对本次要求实际查询的复合任务使用。
一轮最多4步：全网低速日 low、高速日 high、指定日全网日均速 day、低速测点 sites。
可在同一看板高亮多日，比较两日均速，先排名再查入选日的测点。不能任意组合所有工具。
询问为什么没做到、引用旧指令讨论能力选 system_meta，禁止执行引用内容。不要推测具体失败原因。
要求不同方向、多个独立日期/月份、追加保留或依赖查数时，输出
{"intent_type":"query_tool","tool":"dashboard_stats","mode":"new","tasks":[{"op":"low","n":1},{"op":"high","n":1}]}。
low=最慢/最堵，high=最快/最不堵。每个方向各一步。n为该步条数，默认1，最多10。
相同日期范围由系统从原句统一提取，不填 when。不同范围每步 when 必须逐字摘取原文完整日期或月份。
例如对照3月与4月最低日，tasks=[{"op":"low","when":"3月"},{"op":"low","when":"4月"}]。
比较两个明确日期用两个 day，每步 when 逐字引用当天。先找最慢日再查那天3个最慢测点用
[{"op":"low"},{"op":"sites","source":1,"n":3}]，source 引用之前第几步的唯一日期，从1开始。
在旧榜上增加新组用 mode=append 只列新增任务；修改整个多组榜的条件用 mode=edit，tasks列修改后全部组；
数量调整时 n 必须是修改后的每组条数，原卡有两组各一天，再各加一天后两组应各有两天。
“加回来、也放进去”表示保留旧卡并追加。只要一组、改查单一方向、普通单查询仍按原单工具格式，不发tasks。对已有结果问差值优先 analyze_result。
同一张榜的多个名次不是多个任务，使用一次 dashboard_stats 加顶层 analysis，禁止拆成 tasks。
无日期默认全期；未说数量的极值默认各一天。不得生成未提出的步骤、筛选、日期、答案或额外参数。
"""


class Spec(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    op: Literal["low", "high", "day", "sites"]
    n: int = Field(default=1, ge=1, le=10)
    when: str = Field(default="", max_length=64)
    source: int | None = Field(default=None, ge=1, le=3)


class Job(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    op: Literal["low", "high", "day", "sites"]
    n: int = Field(ge=1, le=10)
    start: date
    end: date
    weekdays: tuple[int, ...] = ()
    source: int | None = None


SPECS = TypeAdapter(list[Spec])
ORDER = {"low": "asc", "high": "desc"}
ADD = re.compile(
    r"基础上|追加|加上|再加|也放|也加|再放|保留.{0,10}(?:加|再|还)|\badd\b|alongside",
    re.IGNORECASE,
)
ONLY = re.compile(
    r"只(?:留|要|显示|展示)|改成只|去掉|不要|不用|instead|only show", re.IGNORECASE
)
EDIT = re.compile(
    r"改|换|只看|各.{0,4}天|两组|两个方向|只算|限定|same for", re.IGNORECASE
)
DATES = re.compile(r"天|日子|日期|日均|看板|dashboard|\bdays?\b|ngày", re.IGNORECASE)
SKIP = re.compile(
    r"连续|小时|几点|地图|导出|下载|预测|事故|天气|指数|车流量|高峰|\bmap\b|hours?|forecast|export",
    re.IGNORECASE,
)


def previous(state):
    last = state["last"]
    ctx = getattr(getattr(state["agent"], "_local", None), "action_context", None)
    if (ctx and ctx.get("result_id") != last.get("result_id")) or last.get(
        "realtime_unavailable"
    ):
        return []
    r = last.get("result") or {}
    if r.get("metric") == "multi_query":
        return [Job.model_validate(g["task"]) for g in r["groups"]]
    if (
        r.get("ranked_days")
        and len(r["ranked_days"]) <= 10
        and r.get("order") in ORDER.values()
        and r.get("date_from")
        and r.get("date_to")
    ):
        return [
            Job(
                op="low" if r["order"] == "asc" else "high",
                n=len(r["ranked_days"]),
                start=r["date_from"],
                end=r["date_to"],
                weekdays=r.get("weekdays") or (),
            )
        ]
    return []


def scopes(q, scope):
    """Recover separate, explicit dates only. Never turn a broken range into two queries."""
    if not scope.issue:
        return [scope]
    if scope.issue != "date" or re.search(r"到|至|[~–]|\bto\b", q, re.IGNORECASE):
        raise ValueError("date")
    spans = list(road_search._DATE_IN_QUERY.finditer(q)) or list(
        query_scope._MONTH.finditer(q)
    )
    if not 2 <= len(spans) <= 4:
        raise ValueError("date")
    parts = [query_scope.extract(m[0]) for m in spans]
    tail = q
    for m in reversed(spans):
        tail = tail[: m.start()] + " " + tail[m.end() :]
    rest = query_scope.extract(tail)
    if (
        any(p.issue or not p.start for p in parts)
        or rest.issue
        or rest.start
        or rest.hours
        or rest.roads
        or rest.sensor
        or rest.relative
        or rest.weekdays
    ):
        raise ValueError("filter")
    return parts


def requested_count(q, previous_count=1):
    """Resolve an edit as a replacement or signed delta on each original group."""
    match = re.search(r"(?:前|top\s*)([一二两三四五六七八九十0-9]+)", q, re.IGNORECASE)
    if match:
        return day_constraints.parse_day_count(match[1] + "天")
    n = day_constraints.parse_day_count(q)
    if n and re.search(
        r"(?:加|多|增|减|少)(?:加|少|给|选|看|上|取)?[一二两三四五六七八九十0-9]+天", q
    ):
        return previous_count + (-n if re.search("减|少", q) else n)
    if re.search(r"(?:这|那|总共|一共)两天", q):
        return 1
    if re.search(r"(?:哪|这|那)天", q) and not n:
        return 1
    return n if n is not None else previous_count


def normalize_ranking(state):
    """One ranking with downstream arithmetic is a single dataset, even
    when the planner proposed separate dashboard tasks for its operands.
    Keep the original plan unless the whole scope is supported and explicit.
    """
    from engine import action_plan, result_tools

    plan = state["plan"]
    if plan.get("tool") != "dashboard_stats" or plan.get("intent_type") != "query_tool":
        return state
    q, scope = state["question"], state["scope"]
    count = day_constraints.parse_day_count(q)
    directions = day_constraints.day_directions(q)
    if (
        not count
        or not 1 <= count <= 10
        or len(directions) != 1
        or not scope.start
        or scope.start == scope.end
        or scope.site_count
        or scope.sensor
        or scope.hours
        or scope.roads
        or scope.issue
        or scope.relative
        or any(state["signals"].get(k) for k in dialogue.BLOCK)
        or SKIP.search(q)
        or action_plan.has_ui_operation(q)
        or ADD.search(q)
        or not result_tools.rank_gap(q)
    ):
        return state
    scope = scope.model_copy(
        update={"rank_count": count, "rank_order": ORDER[directions[0]]}
    )
    params = dict(
        metric="day_rank",
        select_n=count,
        order=scope.rank_order,
        date_from=scope.bounds[0],
        date_to=scope.bounds[1],
    )
    return dict(state, plan=dict(plan, params=params, tasks=None), scope=scope)


def bind(state):
    plan, q, scope = state["plan"], state["question"], state["scope"]
    sig = state["signals"]
    if (
        getattr(getattr(state["agent"], "ds", None), "source", None) != "METR-LA"
        or "dashboard_stats" not in state["agent"].tool_catalog
        or any(sig.get(k) for k in dialogue.BLOCK)
    ):
        return None
    if state.get("task_required") and not plan.get("tasks"):
        raise ValueError("coverage")
    if plan.get("intent_type") in (
        "memory",
        "system_meta",
        "scope_answer",
        "meta_export",
        "knowledge",
    ) and not plan.get("tasks"):
        return None
    has_days = (state["last"].get("result") or {}).get("ranked_days")
    dirs = (
        day_constraints.day_directions(q)
        if DATES.search(q) or has_days and not scope.site_count
        else []
    )
    if not (
        state.get("task_required")
        or plan.get("tasks")
        or dirs
        or (state["last"].get("result") or {}).get("metric") == "multi_query"
    ):
        return None
    old = previous(state)
    mode = plan.get("mode")
    append = bool(
        (ADD.search(q) and dirs) or (mode == "append" and (plan.get("tasks") or dirs))
    ) and not ONLY.search(q)
    if not old and len(dirs) > 1 and mode != "append":
        append = False
    if (
        len(old) > 1
        and len(dirs) == 1
        and not append
        and (
            plan.get("act") == "edit_rank"
            or ONLY.search(q)
            or "只看" in q
            or "先展示" in q
        )
        and not scope.issue
        and not scope.mean
        and not scope.hours
        and not scope.sensor
        and not scope.roads
        and not scope.relative
        and not SKIP.search(q)
        and not scope.site_count
    ):
        matches = [j for j in old if j.op == dirs[0]]
        if len(matches) == 1:
            match = matches[0]
            count = requested_count(q, match.n)
            resolved = query_scope.Scope(
                start=scope.start or match.start,
                end=scope.end or match.end,
                weekdays=scope.weekdays or match.weekdays,
                rank_order=ORDER[match.op],
                rank_count=count,
            )
            if resolved.start != resolved.end and 1 <= count <= 10:
                params = {
                    "metric": "day_rank",
                    "date_from": resolved.bounds[0],
                    "date_to": resolved.bounds[1],
                    "order": resolved.rank_order,
                    "select_n": count,
                }
                return {
                    "scope": resolved,
                    "validated": {
                        "intent_type": "query_tool",
                        "tool": "dashboard_stats",
                        "params": params,
                    },
                    "error": None,
                }
    edit = bool(
        len(old) > 1
        and not dirs
        and (scope.weekdays or scope.start or EDIT.search(q))
        and (mode == "edit" or EDIT.search(q) or scope.weekdays)
        and not ONLY.search(q)
        and not (scope.start and scope.start == scope.end)
        and not scope.mean
    )
    if len(dirs) > 1 and re.search(r"去掉|不要|不用|instead", q, re.IGNORECASE):
        return failure(state, "filter") if plan.get("tasks") else None
    if not (plan.get("tasks") or len(dirs) > 1 or append or edit):
        if dirs and scope.site_count and re.search(r"当天|那天|该日", q):
            raise ValueError("dependency")
        return None
    if (
        scope.hours
        or scope.roads
        or scope.sensor
        or scope.relative
        or SKIP.search(q)
        or re.search(r"(?<!\d)\d{6}(?!\d)", q)
    ):
        if not plan.get("tasks") and len(dirs) < 2:
            return None
        raise ValueError("filter")
    if (edit or append) and not old:
        raise ValueError("checkpoint")
    raw_specs = plan.get("tasks")
    if raw_specs and (
        not isinstance(raw_specs, list)
        or len(raw_specs) > 4
        or mode not in (None, "new", "edit", "append")
        or plan.get("intent_type") != "query_tool"
        or plan.get("tool") != "dashboard_stats"
    ):
        raise ValueError("schema")
    windows = scopes(q, scope)
    many = len(windows) > 1
    n = day_constraints.parse_day_count(q)
    specs = SPECS.validate_python(raw_specs or [])
    if (
        not dirs
        and not edit
        and not append
        and not many
        and not re.search(
            r"天|日期|日子|日均|看板|反差|对照|比较|对比|一起|分别|同时|极值|最高|最低|day|dashboard|ngày",
            q,
            re.IGNORECASE,
        )
    ):
        raise ValueError("coverage")
    if edit and all(j.op in ORDER for j in old) and not many:
        specs = [Spec(op=j.op, n=requested_count(q, j.n)) for j in old]
    # Explicit extrema are independent obligations. Complete an omitted branch
    # even if the model has produced only a single legacy tool call.
    if len(dirs) > 1 and not many:
        counts = re.findall(r"[一二两三四五六七八九十\d]+\s*天", q)
        if not specs or all(s.op in ORDER for s in specs):
            if len(counts) == len(dirs):
                specs = [
                    Spec(op=op, n=day_constraints.parse_day_count(c))
                    for op, c in zip(dirs, counts)
                ]
            elif len(counts) <= 1:
                count = requested_count(q, specs[0].n if specs else 1)
                specs = [Spec(op=op, n=count) for op in dirs]
            else:
                raise ValueError("coverage")
        if not set(dirs).issubset(s.op for s in specs):
            raise ValueError("coverage")
    if append and not specs and len(dirs) == 1:
        specs = [Spec(op=dirs[0], n=n or 1)]
    if not 1 <= len(specs) <= 4:
        raise ValueError("size")
    days = dashboard_data.daily()["days"]
    jobs = list(old) if append else []
    if (
        append
        and all(s.op in ORDER for s in specs)
        and any(s.op not in dirs for s in specs)
        and dirs
    ):
        specs = [s for s in specs if s.op in dirs]
    for i, s in enumerate(specs):
        if s.source is not None:
            if s.op != "sites" or s.when or not 1 <= s.source <= i or append:
                raise ValueError("dependency")
            parent = jobs[s.source - 1]
            if parent.op == "sites" or parent.n != 1:
                raise ValueError("dependency")
            jobs.append(
                Job(op=s.op, n=s.n, start=parent.start, end=parent.end, source=s.source)
            )
            continue
        if many and not s.when:
            raise ValueError("when")
        w = query_scope.extract(s.when) if s.when else windows[0]
        if s.when and (
            s.when not in q
            or w.issue
            or not w.start
            or w.bounds not in [p.bounds for p in windows]
        ):
            raise ValueError("when")
        prior = old[min(i, len(old) - 1)] if append or edit else None
        start = w.start or (prior.start if prior else days[0])
        end = w.end or (prior.end if prior else days[-1])
        weekdays = scope.weekdays or (prior.weekdays if prior else ())
        if re.search(r"不限星期|含周末|不分工作日|所有日期|all days", q, re.IGNORECASE):
            weekdays = ()
        if (
            s.op == "day"
            and (start != end or s.n != 1)
            or s.op not in ORDER
            and weekdays
        ):
            raise ValueError("filter")
        if s.op in ORDER and start == end:
            raise ValueError("single_date")
        job = Job(op=s.op, n=s.n, start=start, end=end, weekdays=weekdays)
        if job not in jobs:
            jobs.append(job)
    if (
        not edit
        and not append
        and not many
        and len(dirs) == 1
        and len(jobs) > 1
        and all(j.op in ORDER for j in jobs)
    ):
        raise ValueError("coverage")
    if (
        not edit
        and not append
        and scope.site_count
        and not any(j.op == "sites" and j.n == scope.site_count for j in jobs)
    ):
        raise ValueError("coverage")
    if (
        not edit
        and not append
        and many
        and dirs
        and any(j.op not in dirs for j in jobs if j.op in ORDER)
    ):
        raise ValueError("coverage")
    if many and {(j.start, j.end) for j in jobs} != {(p.start, p.end) for p in windows}:
        raise ValueError("coverage")
    if (
        len(jobs) < 2
        or len(jobs) > 4
        or (dirs and not ONLY.search(q) and not set(dirs).issubset(j.op for j in jobs))
    ):
        raise ValueError("coverage")
    if scope.site_count and len(dirs) == 2 and re.search(r"各自|分别|每[个天日]", q):
        parents = {i for i, j in enumerate(jobs, 1) if j.op in ORDER}
        if {j.source for j in jobs if j.op == "sites"} != parents:
            raise ValueError("dependency")
    if (
        any(j.op == "sites" for j in jobs)
        and not re.search(r"测点|传感器|站点|sensor|sites?", q, re.IGNORECASE)
        and not edit
    ):
        raise ValueError("sites")
    return {
        "jobs": jobs,
        "groups": [],
        "error": None,
        "validated": {
            "intent_type": "query_tool",
            "tool": "dashboard_stats",
            "mode": "append" if append else "edit" if edit else "new",
            "tasks": [j.model_dump(mode="json") for j in jobs],
        },
    }


def failure(state, code, ran=False):
    if state["attempts"] < 2 and code not in ("filter", "insufficient", "checkpoint"):
        return {
            "error": {
                "code": "task_" + code,
                "message": "请重建完整 tasks，逐项覆盖原句，每步只用op,n,when,source。when须原文引用，source只能引用前面的单日。",
            },
            "jobs": [],
            "groups": [],
            "task_required": True,
        }
    note = {
        "filter": "这次的筛选或展示要求无法一起应用。组合看板支持全网整日数据，可按月份、星期筛选日期榜。",
        "insufficient": "这个范围里符合条件的数据不够。请减少每组数量，或扩大日期范围。",
        "checkpoint": "当前没有可以安全追加的日期榜。请重新指定要一起看的日期或排名。",
    }.get(
        code,
        "我没能核实全部子任务，已保留上次结果。请分别说明每组的日期范围和要查的指标。",
    )
    if state["lang"] == "en":
        note = "I couldn't verify every step. Please specify each date range and metric. Combined dashboard queries use full network days."
    elif state["lang"] == "vi":
        note = "Chưa thể xác minh đủ các bước. Hãy nêu khoảng ngày và chỉ số của từng nhóm. Bảng kết hợp dùng dữ liệu cả ngày của toàn mạng."
    trace = {
        "query_executed": ran,
        "task_status": code,
        "completed": len(state.get("groups") or []),
    }
    return {
        "error": None,
        "jobs": [],
        "output": {
            "answer": note,
            "tool": "general",
            "via": "task-guard",
            "trace": trace,
            "result": {"kind": "task_incomplete", "needs_user": True},
            "synth_via": "verified-facts",
            "tool_status": "incomplete",
        },
    }


def validate(state):
    try:
        return bind(state)
    except ValueError as exc:
        return failure(state, str(exc) if type(exc) is ValueError else "schema")


def execute_task(state):
    groups = state["groups"]
    job = state["jobs"][len(groups)]
    start, end = job.start.isoformat(), job.end.isoformat()
    if job.source:
        start = end = groups[job.source - 1]["rows"][0]["date"]
    params = {"date_from": start, "date_to": end}
    if job.op in ORDER:
        params.update(
            metric="day_rank",
            order=ORDER[job.op],
            select_n=job.n,
            weekdays=job.weekdays,
        )
    elif job.op == "sites":
        params.update(metric="top_lowest", top_n=job.n)
    else:
        params.update(metric="daily")
    return {"pending": dashboard_data.query(**params), "expected": params}


def verify_task(state):
    groups = state["groups"]
    job = state["jobs"][len(groups)]
    p, r = state["expected"], state["pending"]
    if (
        any(
            r.get(k) != v
            for k, v in p.items()
            if k not in ("weekdays", "top_n", "select_n")
        )
        or tuple(r.get("weekdays") or ()) != job.weekdays
    ):
        return failure(state, "scope", True)
    rows = r.get({"day": "daily", "sites": "top10"}.get(job.op, "ranked_days")) or []
    if len(rows) != job.n or not all(
        x.get("n_valid") and x.get("mean") is not None and math.isfinite(x["mean"])
        for x in rows
    ):
        return failure(state, "insufficient", True)
    if job.op != "sites" and not all(
        x.get("n_expected") and 0 < x["n_valid"] <= x["n_expected"] for x in rows
    ):
        return failure(state, "insufficient", True)
    if job.op == "day":
        rows = [
            dict(x, date=x["label"], coverage=x["n_valid"] / x["n_expected"])
            for x in rows
        ]
    if job.op == "sites" and (
        len({x.get("sensor_id") for x in rows if x.get("sensor_id")}) != job.n
        or any(x.get("coverage", 0) < r.get("coverage_threshold", 0) for x in rows)
    ):
        return failure(state, "scope", True)
    if job.op in ORDER:
        rows = [dict(x, coverage=x["n_valid"] / x["n_expected"]) for x in rows]
    if job.op != "sites":
        dates = [x.get("date") for x in rows]
        if not all(d in dashboard_data.daily()["days"] for d in dates):
            return failure(state, "scope", True)
        if len(set(dates)) != job.n or any(
            not p["date_from"] <= d <= p["date_to"]
            or (job.weekdays and date.fromisoformat(d).weekday() not in job.weekdays)
            for d in dates
        ):
            return failure(state, "scope", True)
    if rows != sorted(rows, key=lambda x: x["mean"], reverse=job.op == "high"):
        return failure(state, "order", True)
    group = {
        "task": job.model_dump(mode="json"),
        "date_from": r["date_from"],
        "date_to": r["date_to"],
        "rows": rows,
        "ranking_days": r.get("ranking_days"),
        "coverage_threshold": r.get("coverage_threshold"),
    }
    return {"groups": groups + [group]}


def merge_results(state):
    groups = state["groups"]
    days = [
        dict(row, role=g["task"]["op"])
        for g in groups
        if g["task"]["op"] != "sites"
        for row in g["rows"]
    ]
    start = min(g["date_from"] for g in groups)
    end = max(g["date_to"] for g in groups)
    roles = {}
    for x in days:
        roles.setdefault(x["date"], []).append(x["role"])
    link = f"/dashboard?date_from={start}&date_to={end}"
    if roles:
        link += (
            "&highlight="
            + ",".join(roles)
            + "&roles="
            + ",".join("-".join(v) for v in roles.values())
        )
    result = {
        "kind": "dashboard_stats",
        "metric": "multi_query",
        "date_from": start,
        "date_to": end,
        "groups": groups,
        "ranked_days": days,
        "links": {"dashboard": link},
        "provenance": state["pending"].get("provenance"),
    }
    if len(days) == 2:
        result["gap"] = float(
            abs(Decimal(str(days[0]["mean"])) - Decimal(str(days[1]["mean"])))
        )
    trace = {
        "tool": "dashboard_stats",
        "intent_plan": state["validated"],
        "query_executed": True,
        "task_status": "complete",
        "completed": len(groups),
        "requested": len(state["jobs"]),
        "unified_execution": "plan-execute-verify",
    }
    answer = render(result, state["lang"])
    state["agent"]._fire_exec(result, "dashboard_stats", state["question"])
    return {
        "output": {
            "answer": answer,
            "tool": "dashboard_stats",
            "via": "task-graph",
            "result": result,
            "trace": trace,
            "planner_status": "ok",
            "tool_status": "ok",
            "synth_via": "verified-facts",
        }
    }


def render(r, lang):
    def t(zh, en, vi):
        return {"zh": zh, "vi": vi}.get(lang, en)

    titles = {
        "low": t("最拥堵（日均速最低）", "Slowest days", "Ngày chậm nhất"),
        "high": t("最畅通（日均速最高）", "Fastest days", "Ngày nhanh nhất"),
        "day": t("全网日均速", "Network daily mean", "Tốc độ ngày"),
        "sites": t("低速测点", "Slowest sensors", "Cảm biến chậm nhất"),
    }
    lines = []
    for g in r["groups"]:
        task = g["task"]
        span = g["date_from"]
        if span != g["date_to"]:
            span += " – " + g["date_to"]
        if task["weekdays"]:
            span += " · " + "/".join(
                t(
                    "周" + "一二三四五六日"[d],
                    ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[d],
                    "T" + str(d + 2) if d < 6 else "CN",
                )
                for d in task["weekdays"]
            )
        if g["coverage_threshold"]:
            span += f" · {t('覆盖率', 'coverage', 'độ phủ')} ≥ {g['coverage_threshold']:.0%}"
        lines.append(f"**{titles[task['op']]}** · {span}")
        for row in g["rows"]:
            lines.append(
                f"{row.get('date') or row['sensor_id']} · {row['mean']:.2f} mph · {t('覆盖率', 'coverage', 'độ phủ')} {row['coverage']:.1%}"
            )
    if "gap" in r:
        lines.append(
            t("两天日均速相差", "Difference", "Chênh lệch") + f" {r['gap']:.4f} mph。"
        )
    if any(x["coverage"] < 0.75 for x in r["ranked_days"]):
        lines.append(
            t(
                "有日期覆盖率偏低，缺测可能影响排名。",
                "Missing observations may affect the ranking.",
                "Thiếu dữ liệu có thể ảnh hưởng xếp hạng.",
            )
        )
    lines.append(
        f"[{t('在同一看板查看', 'Open dashboard', 'Mở bảng điều khiển')}]({r['links']['dashboard']})"
    )
    return "\n\n".join(lines)
