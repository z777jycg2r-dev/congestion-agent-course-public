"""Resolve a road-week request against the active session, then project verified evidence."""

import re
import unicodedata
from functools import lru_cache, partial
from pathlib import Path
from uuid import uuid4

from engine import dialogue, hourly_speed, result_tools
from engine.diagnostic_advice import diagnostic_advice
from engine.turn_plan import RoadPlan
from engine.turn_view import local
from engine.weekly_diagnosis import weekly_diagnosis


@lru_cache(maxsize=1)
def _cities():
    names = Path(__file__).resolve().parents[1] / "resources" / "cities.txt"
    return frozenset(names.read_text(encoding="utf-8").splitlines()) - {"los angeles"}


def _unbound_region(text):
    # Gazetteer matches are scope checks only. They cannot dispatch a tool,
    # change the city, or grant permission to use the map.
    words = re.findall(r"[^\W\d_]+", text)
    return any(
        " ".join(words[i : i + n]) in _cities()
        for i in range(len(words))
        for n in range(1, min(5, len(words) - i) + 1)
    )


def time_span(start, end):
    return f"{start:02d}:00–{end:02d}:00"


def _ranking(result, t):
    ctx = result["road_context"]
    sections = ctx["sections"]
    lines = []
    label = t(
        "洛杉矶历史数据",
        "Historical Los Angeles observations",
        "Dữ liệu lịch sử Los Angeles",
    )
    period = f"{result['previous_start']} – {result['previous_end']} → {result['current_start']} – {result['current_end']}"
    span = time_span(*ctx["hours"])
    if ctx["style"] != "brief":
        lines.append(f"{label} · {period} · {span}")
    if not result["items"]:
        lines.append(
            t(
                "这个范围内没有达到覆盖要求且均速下降的道路组。",
                "No qualifying road group had a speed decline in this window.",
                "Không có nhóm đường đủ dữ liệu và giảm tốc trong khoảng này.",
            )
        )
        return lines
    if "ranking" in sections:
        n, total = result["declining"], result["eligible"]
        if ctx["style"] != "brief":
            lines.append(
                t(
                    f"按邻近测点的配对均速降幅排名。{total} 组达标，{n} 组降速。降速仅是拥堵变化的线索，无法证明严重拥堵。",
                    f"Ranked by paired mean speed loss near each road. {n} of {total} eligible groups slowed. This is a congestion proxy.",
                    f"Xếp theo mức giảm tốc độ trung bình ghép cặp gần từng đường. {n}/{total} nhóm đủ dữ liệu giảm tốc. Đây là chỉ báo gián tiếp.",
                )
            )
            shown = len(result["items"])
            if shown < n:
                lines.append(
                    t(
                        f"本次列出其中 {shown} 组。",
                        f"Showing {shown} of these groups.",
                        f"Hiển thị {shown} nhóm trong số đó.",
                    )
                )
    if set(sections) & {"ranking", "hours"}:
        columns = [t("邻近道路", "Nearby road", "Đường gần nhất")]
        if "ranking" in sections:
            if ctx["style"] != "brief":
                columns += [
                    t(
                        "前周 → 本周 (mph)",
                        "Previous → recent (mph)",
                        "Tuần trước → tuần sau (mph)",
                    ),
                    t("配对覆盖", "Pair coverage", "Độ phủ"),
                ]
            columns.append(t("下降 (mph)", "Loss (mph)", "Giảm (mph)"))
        if "hours" in sections:
            columns += [
                t("降幅最大小时", "Largest hourly loss", "Giờ giảm nhiều nhất"),
                t("小时降幅 (mph)", "Loss at that hour (mph)", "Mức giảm giờ đó (mph)"),
                t("降速日/可比日", "Slower/paired days", "Ngày giảm/có cặp"),
            ]
        table = ctx["style"] == "table" or (
            ctx["style"] == "normal" and len(columns) > 3
        )
        rows = []
        for item in result["items"]:
            row = [f"{item['rank']}. {item['name']}"]
            if "ranking" in sections:
                if ctx["style"] != "brief":
                    row += [
                        f"{item['previous']:.2f} → {item['current']:.2f}",
                        f"{item['coverage']:.1%}",
                    ]
                row.append(f"{item['drop']:.2f}")
            if "hours" in sections:
                p = item["peak"]
                if p["drop"] > 0:
                    row += [
                        time_span(p["hour"], p["hour"] + 1),
                        f"{p['drop']:.2f}",
                        f"{p['days_down']}/{p['days_total']}",
                    ]
                else:
                    row += ["—", "—", "—"]
            rows.append(row)
        if table:
            lines.append(
                "\n".join(
                    "| " + " | ".join(row) + " |"
                    for row in [columns, ["---"] * len(columns)] + rows
                )
            )
        elif ctx["style"] == "brief" and "hours" not in sections:
            lines.append(" · ".join(f"{r[0]} ↓{r[1]} mph" for r in rows))
        else:
            lines.append("\n".join(" · ".join(row) for row in [columns] + rows))
    if "hours" in sections and ctx["hour_limit"] > 1:
        for item in result["items"]:
            eligible = sorted(
                (h for h in item["hourly"] if h["eligible"] and h["drop"] > 0),
                key=lambda h: -h["drop"],
            )
            if len(eligible) > 1:
                lines.append(
                    item["name"]
                    + " · "
                    + t(
                        "其余降速时段", "Other declining hours", "Các giờ giảm tốc khác"
                    )
                    + " · "
                    + " / ".join(
                        time_span(h["hour"], h["hour"] + 1) + f" ↓{h['drop']:.2f} mph"
                        for h in eligible[1 : ctx["hour_limit"]]
                    )
                )
    if "method" in sections or ("ranking" in sections and ctx["style"] != "brief"):
        m, k, pct = (
            result["min_samples_per_hour"],
            result["expected_samples_per_hour"],
            f"{result['coverage_threshold']:.0%}",
        )
        lines.append(
            t(
                f"同测点、同星期、同小时配对，两周每小时各需 ≥{m}/{k} 个有效正读数。道路及候选小时配对率各需 ≥{pct}。按原始钟面，缺测可能影响排名，不能代表整条路。",
                f"Pair the same sensor, weekday and source-clock hour with ≥{m}/{k} valid positive readings in each week. Require ≥{pct} pair coverage per road and candidate hour. Gaps can affect ranking. Sensors represent only nearby conditions.",
                f"Ghép cùng cảm biến, thứ và giờ gốc, mỗi tuần cần ≥{m}/{k} số đo dương hợp lệ mỗi giờ. Độ phủ đường và giờ xét ≥{pct}. Thiếu mẫu có thể đổi thứ hạng. Chỉ đại diện gần cảm biến.",
            )
        )
    if ctx["style"] != "brief" and set(sections) & {"ranking", "method"}:
        for item in result["items"]:
            if item["reversals"]:
                day = item["reversals"][0]["excluded_date"]
                lines.append(
                    item["name"]
                    + " · "
                    + t(
                        f"剔除 {day} 与前周对应日后，均速不再下降。建议优先复核该日记录。",
                        f"Removing {day} and its matched day eliminates the decline. Check that date first.",
                        f"Khi bỏ {day} và ngày ghép cặp, tốc độ không còn giảm. Cần kiểm tra ngày này trước.",
                    )
                )
    if "method" in sections:
        href = "/knowledge/source?id=road_week"
        title = t("道路周对比计算方法", "Weekly road method", "Cách tính theo tuần")
        lines.append(f"[{title}]({href})")
        result["sources"].append("road_week")
        result["citations"].append({"id": "road_week", "title": title, "href": href})
        lines.append(
            t(
                "每个配对小时等权，前周均速减本周均速。先用未舍入值排序，再显示两位小数。",
                "Each sensor-hour pair has equal weight. Subtract the recent speed from the previous speed before rounding.",
                "Mỗi cặp cảm biến–giờ có trọng số bằng nhau. Lấy tốc độ tuần trước trừ tuần sau trước khi làm tròn.",
            )
        )
        for r in result["items"]:
            lines.append(
                f"{r['name']} · {r['sites']} "
                + t("个测点", "sensors", "cảm biến")
                + f" · {r['pairs']}/{r['expected_pairs']} "
                + t("对", "pairs", "cặp")
                + f" · {r['previous']:.4f} − {r['current']:.4f} ≈ {r['drop']:.4f} mph"
            )
    return lines


def _advice(result, plan, lang, t):
    groups = {}
    excluded = []
    items = result["items"] if plan.mode != "scenario" else [None]
    for row in items:
        if row and row["peak"]["drop"] <= 0:
            excluded.append(
                row["name"]
                + " · "
                + t(
                    "合格小时未见降速，暂不指定疏导时段。请先核查其他小时的缺测。",
                    "No qualifying hour shows a loss. Inspect gaps before targeting a time.",
                    "Không giờ đủ mẫu nào giảm tốc. Cần kiểm tra dữ liệu thiếu trước khi chọn giờ.",
                )
            )
            continue
        case = diagnostic_advice(row, lang, plan.options or 2)
        if row:
            peak = row["peak"]
            when = time_span(peak["hour"], peak["hour"] + 1)
            label = f"{row['name']} · {when} ({peak['days_down']}/{peak['days_total']})"
            case.update(road=row["name"], hour=peak["hour"])
        else:
            label = t(
                "假设高峰反复拥堵",
                "Recurring peak congestion scenario",
                "Giả định ùn tắc giờ cao điểm lặp lại",
            )
        result["advice"].append(case)
        for opt, citation in zip(case["options"], case["citations"]):
            groups.setdefault(opt["id"], (opt, []))[1].append(label)
            if citation["id"] not in result["sources"]:
                result["citations"].append(citation)
                result["sources"].append(citation["id"])
    if not groups:
        if not result["advice"]:
            return excluded
        return excluded + [
            t(
                "图谱没有可核验的措施依据。",
                "No verified guidance is available from the graph.",
                "Không có biện pháp đã đối chiếu từ đồ thị.",
            )
        ]
    lines = [
        t(
            "候选措施需现场核实。括号内为该小时降速日数与可比日数。速度无法单独证明成因。",
            "Verify before acting. Parentheses show slower days versus comparable days at that hour. Speed alone cannot establish cause.",
            "Cần kiểm tra thực địa. Trong ngoặc là số ngày giảm tốc trên số ngày so sánh được vào giờ đó. Tốc độ chưa đủ xác định nguyên nhân.",
        )
        if items[0]
        else t(
            "假设高峰反复拥堵，以下措施需核实。",
            "Options for recurring congestion, subject to verification.",
            "Phương án cho ùn tắc lặp lại, cần kiểm chứng.",
        )
    ]
    if plan.options and len(groups) > plan.options:
        # Allocate one highest-priority intervention per road before extras.
        ordered = dict.fromkeys(
            opt["id"]
            for stage in range(plan.options)
            for case in result["advice"]
            for opt in case["options"][stage : stage + 1]
        )
        groups = {key: groups[key] for key in list(ordered)[: plan.options]}
    for i, (opt, labels) in enumerate(groups.values(), 1):
        prefix = " / ".join(labels) + " · " if items[0] else ""
        lines.append(f"{i}. {prefix}{opt['text']}")
    lines.append(
        t("依据", "Sources", "Nguồn")
        + " · "
        + " · ".join(
            f"[{c['title']}](/knowledge?lang={lang}#{c['id']})"
            for c in result["citations"]
        )
    )
    return lines + excluded


def decide(state):
    lang = state["lang"]
    t = partial(local, lang)
    agent = state["agent"]
    plan = RoadPlan.model_validate(state["validated"]["road"])
    last = state["last"]
    scope = state["scope"]
    parent = last.get("result") or {}
    follow = plan.mode == "follow"
    old = parent.get("road_context", {}) if follow else {}
    trace = {"intent_plan": state["validated"], "query_executed": False, "tools": []}

    def unavailable(message, reason):
        return {
            "output": {
                "tool": "general",
                "answer": message,
                "via": "road-decision",
                "actions": [],
                "result": {
                    "kind": "road_clarify",
                    "needs_user": True,
                    "reason": reason,
                },
                "trace": trace,
                "planner_status": "ok",
                "synth_via": "verified-facts",
            }
        }

    question = state["question"]
    normalized = unicodedata.normalize("NFKC", question).casefold()
    named = [
        name
        for name in hourly_speed.road_groups()
        if not name.isdigit() and name.casefold() in normalized
    ]
    for name in named:
        normalized = normalized.replace(name.casefold(), " ")
    ordinals = result_tools.positions_in(question)
    if (
        plan.mode == "unsupported"
        or agent.ds.source != "METR-LA"
        or any(state["signals"].get(k) for k in dialogue.BLOCK)
        or scope.start
        or scope.end
        or scope.weekdays
        or scope.sensor
        or scope.sensors
        or scope.issue
        or _unbound_region(normalized)
        or (named and (not follow or set(named) - set(old.get("names", []))))
        or (
            not scope.hours
            and dialogue.DAY_PART.search(question)
            and plan.mode != "scenario"
        )
        or (
            plan.hours
            and not scope.hours
            and plan.hours != (0, 24)
            and list(plan.hours) != old.get("hours")
        )
        or (plan.ranks and ordinals and set(plan.ranks) != set(ordinals))
        or (scope.hours and plan.hours and scope.hours != plan.hours)
    ):
        return unavailable(
            t(
                "道路周对比只覆盖洛杉矶历史数据最近两个完整七天，可指定整点区间。无法提供实时或其他地区的路况，请核对筛选条件。",
                "Road comparisons only cover the last two full seven-day windows in historical Los Angeles data, with whole-hour filters.",
                "Chỉ so sánh được hai kỳ bảy ngày đầy đủ cuối trong dữ liệu lịch sử Los Angeles theo giờ tròn.",
            ),
            "scope",
        )
    ctx = getattr(agent._local, "action_context", None) or {}
    if follow and (
        last.get("tool") != "weekly_diagnosis"
        or not old
        or ctx.get("invalid_reference")
        or old.get("schema") != 2
        or parent.get("version") != agent.ds.version
        or ctx.get("result_id")
        and ctx["result_id"] != last.get("result_id")
    ):
        return unavailable(
            t(
                "请先查询最近一周的道路降速排名。",
                "Please request the weekly road ranking first.",
                "Hãy tra bảng xếp hạng giảm tốc theo tuần trước.",
            ),
            "missing_parent",
        )
    if not plan.sections and old:
        plan = plan.model_copy(
            update={
                "options": plan.options or old.get("options"),
                "hour_limit": plan.hour_limit or old.get("hour_limit"),
            }
        )
    sections = list(plan.sections or old.get("sections") or ["ranking"])
    scenario = plan.mode == "scenario"
    result = {
        "kind": "traffic_guidance" if scenario else "road_week",
        "advice": [],
        "sources": [],
        "citations": [],
        "items": [],
    }
    lines = []
    if not scenario:
        hours = list(scope.hours or plan.hours or old.get("hours") or (0, 24))
        if follow:
            trace["source_result_id"] = last.get("result_id")
        fresh = not follow or old["hours"] != hours or bool(plan.limit)
        if fresh:
            try:
                report = weekly_diagnosis(start_hour=hours[0], end_hour=hours[1])
            except (ValueError, OSError, KeyError):
                return unavailable(
                    t(
                        "无法核验周数据与道路映射。",
                        "Weekly observations or road mapping unavailable.",
                        "Không thể xác minh dữ liệu tuần và nhãn đường.",
                    ),
                    "data",
                )
            trace.update(query_executed=True, tools=["weekly_diagnosis"])
            roads = report.pop("roads")
            declining = [r for r in roads if r["drop"] > 0]
            result.update(
                report,
                eligible=len(roads),
                declining=len(declining),
                version=agent.ds.version,
            )
            ranked = declining[: plan.limit or old.get("limit", 3)]
        else:
            result.update(
                {
                    k: v
                    for k, v in parent.items()
                    if k not in (*result, "road_context", "_trace", "answer")
                }
            )
            ranked = parent["ranking"]
            trace["tools"].append("read_road_ranking")
        # Ranks are keys in the displayed order, never offsets in a subset.
        requested = list(plan.ranks)
        if follow and named and not requested:
            requested = [x["rank"] for x in parent["ranking"] if x["name"] in named]
        # Re-ranking in a new interval opens the cohort again. A request
        # for evidence/advice keeps the selected identity through hour edits.
        rerank = fresh and "ranking" in plan.sections
        bound = (
            ordinals
            or named
            or (plan.selection_quote and plan.selection_quote in question)
        )
        if follow and rerank and not bound and requested == old["ranks"]:
            # Copied ranks do not prove selection in the new interval.
            requested = []
        if follow and not requested and not plan.limit and (not rerank or bound):
            requested = old["ranks"]
        source = parent["ranking"] if follow else ranked
        by_rank = {row["rank"]: row["name"] for row in source}
        if any(i not in by_rank for i in requested):
            return unavailable(
                t(
                    "该名次不在当前降速榜中。请先确认范围和名次。",
                    "That rank is outside the current decline ranking.",
                    "Hạng này ngoài danh sách giảm tốc hiện tại.",
                ),
                "rank",
            )
        items = ranked
        if requested:
            by_name = {row["name"]: row for row in (declining if fresh else ranked)}
            if any(by_rank[i] not in by_name for i in requested):
                return unavailable(
                    t(
                        "原道路未进入新时段的合格降速榜。",
                        "The original road is outside the new decline ranking.",
                        "Đường đã chọn không thuộc bảng giảm tốc mới.",
                    ),
                    "cohort",
                )
            items = [by_name[by_rank[i]] for i in requested]
            if fresh and follow:
                ranked = items
        result.update(
            items=items,
            ranking=ranked,
            road_context={
                "schema": 2,
                "hours": hours,
                "ranks": [row["rank"] for row in items] if requested else [],
                "sections": sections,
                "style": plan.style,
                "options": plan.options,
                # A focused time profile includes secondary declines when
                # available. The overview shows a single peak per road.
                "hour_limit": plan.hour_limit
                or (3 if sections == ["hours"] and len(items) == 1 else 1),
                "limit": plan.limit or old.get("limit", 3),
                "names": [r["name"] for r in ranked],
            },
        )
        trace["effective_params"] = result["road_context"]
        lines += _ranking(result, t)
    if scenario or ("advice" in sections and result["items"]):
        lines += _advice(result, plan, lang, t)
        if result["advice"]:
            trace["tools"].append("knowledge_graph")
        trace["graph_paths"] = [p for a in result["advice"] for p in a["paths"]]
    tool = "general" if scenario else "weekly_diagnosis"
    trace["tool"] = "knowledge_graph" if scenario else tool
    out = {
        "tool": tool,
        "via": "road-decision",
        "answer": "\n\n".join(lines),
        "actions": [],
        "result": result,
        "trace": trace,
        "synth_via": "verified-facts",
        "planner_status": "ok",
        "tool_status": "ok",
    }
    if not scenario:
        out.update(result_id=uuid4().hex[:16], _snapshots=[])
        agent._fire_exec(result, tool, state["question"])
    return {"output": out}
