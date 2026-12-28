"""Render only the current road selection. No questions, model calls or tool access."""

from functools import partial
import re

from engine import road_draft, road_priority
from engine.road_state import Window
from engine.turn_view import local

_HEADINGS = {
    "road": ("道路", "Road", "Đường"),
    "recurrence": ("变慢日/可比日", "Slower/comparable days", "Ngày chậm/ngày so sánh"),
    "interval": ("时段", "Interval", "Khung giờ"),
    "date_pair": ("日期对", "Paired dates", "Cặp ngày"),
    "rank": ("名次", "Rank", "Hạng"),
    "window_slower_days": ("整窗变慢天数", "Slower days (full window)", "Số ngày chậm hơn trong toàn khung giờ"),
    "window_comparable_days": ("整窗可比天数", "Comparable days (full window)", "Số ngày so sánh trong toàn khung giờ"),
    "window_recurrence": ("整窗变慢日/可比日", "Slower/comparable days (full window)", "Ngày chậm/ngày so sánh trong toàn khung giờ"),
    "window_drop": ("均速降幅", "Mean drop", "Mức giảm trung bình"),
    "period": ("比较周期", "Periods", "Các tuần"),
    "previous": ("前周均速", "Previous speed", "Tốc độ tuần trước"),
    "current": ("本周均速", "Recent speed", "Tốc độ tuần sau"),
    "peak_time": ("降幅最大小时", "Peak hour", "Giờ giảm mạnh nhất"),
    "peak_drop": ("小时降幅", "Hourly drop", "Mức giảm theo giờ"),
    "slower_days": ("变慢天数", "Slower days", "Số ngày chậm hơn"),
    "comparable_days": ("可比天数", "Comparable days", "Số ngày so sánh"),
    "advice": ("建议", "Recommendation", "Đề xuất"),
    "pairs": ("配对", "Pairs", "Cặp"),
    "coverage": ("覆盖率", "Coverage", "Độ phủ"),
}

_DROPS = {
    "ranking": "window_drop",
    "hours": "peak_drop",
}


def heading(result, t):
    ctx = result["road_context"]
    label = t(
        "洛杉矶历史数据",
        "Historical Los Angeles observations",
        "Dữ liệu lịch sử Los Angeles",
    )
    period = f"{result['previous_start']} – {result['previous_end']} → {result['current_start']} – {result['current_end']}"
    start, end = ctx["hours"]
    span = f"{start:02d}:00–{end:02d}:00"
    if ctx.get("weekdays"):
        labels = t(
            ["周一", "周二", "周三", "周四", "周五", "周六", "周日"],
            ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            ["T2", "T3", "T4", "T5", "T6", "T7", "CN"],
        )
        weekdays = ctx["weekdays"]
        days = (
            t("工作日", "Weekdays", "Ngày trong tuần")
            if weekdays == list(range(5))
            else ", ".join(labels[i] for i in weekdays)
        )
        span += " · " + days
    return f"{label} · {period} · {span}"


def table(headers, rows):
    """One header and one record per object. Never promote a report to a cell."""
    lines = [headers, ["---"] * len(headers), *rows]
    if not rows or any(len(row) != len(headers) for row in rows):
        return None
    if any(not s or "|" in s or "\n" in s or "\r" in s for row in lines for s in row):
        return None
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def message(text, rules, lang):
    """A failure can have a shape, but cannot acquire measurements or more rows."""
    if rules.form == "table":
        return table([local(lang, "说明", "Note", "Ghi chú")], [[text]])
    if rules.chars and len(text) > rules.chars:
        brief = local(lang, "无法核实", "Unverified", "Chưa rõ")
        return brief if len(brief) <= rules.chars else "—"
    return text


def grid(result, fields, lang):
    """Materialize the visible rows once, independently of the output layout."""
    # Bind an unqualified interval to the only measure being displayed.
    # A peak value has an hourly coordinate, not the filter window.
    if ("interval" in fields and "peak_time" not in fields and "peak_drop" in fields
            and set(result["road_context"]["sections"]) == {"hours"}
            and not set(fields).intersection({"window_drop", "previous", "current", "coverage", "pairs"})):
        fields = tuple("peak_time" if k == "interval" else k for k in fields)
    labels = [local(lang, *_HEADINGS[k]) for k in fields]
    if set(fields) == set(_DROPS.values()):
        labels[fields.index("window_drop")] = local(
            lang, "全时段均速降幅", "Mean drop over the full window", "Mức giảm trung bình toàn khung giờ")
        labels[fields.index("peak_drop")] = local(
            lang, "最大小时降幅", "Largest hourly drop", "Mức giảm lớn nhất trong một giờ")
    # Reuse the verified recurrence projection. Join by road identity,
    # never by the order of the recurrence ranking.
    window_rows = {}
    if {"window_slower_days", "window_comparable_days", "window_recurrence"}.intersection(fields):
        projection = road_priority.compare(
            result, road_priority.PrioritySpec(metric="window_recurrence", direction="max", scope="selected"),
            subjects=[r["name"] for r in result["items"]],
        )
        window_rows = {row["name"]: row for row in projection["rows"]}
    # Keep historical peak columns explicit even if the model omits peak_time.
    # A read of audit dates has a separate calendar and its own labels.
    if (window_rows or ("peak_time" not in fields and not result["road_context"].get("audit")
                        and result.get("end_hour", 0) - result.get("start_hour", 0) > 1)):
        for key in ("slower_days", "comparable_days", "recurrence"):
            if key in fields:
                i = fields.index(key)
                labels[i] = local(lang, "峰时", "Peak hour · ", "Giờ giảm mạnh nhất · ") + labels[i]
    advice = {a["road"]: a for a in result.get("advice", [])}
    rows = []
    for r in result["items"]:
        peak = r["peak"]
        has_peak = peak["drop"] > 0
        hour = peak["hour"] if has_peak else None
        values = {
            "period": f"{result['previous_start']}–{result['previous_end']} → {result['current_start']}–{result['current_end']}",
            "previous": f"{r['previous']:.2f} mph",
            "current": f"{r['current']:.2f} mph",
            "road": r["name"],
            "rank": str(r["rank"]) if r["drop"] > 0 else "—",
            "window_drop": f"{r['drop']:.2f} mph",
            "peak_time": f"{hour:02d}:00–{hour + 1:02d}:00" if has_peak else "—",
            "peak_drop": f"{peak['drop']:.2f} mph" if has_peak else "—",
            "slower_days": str(peak["days_down"]) if has_peak else "—",
            "comparable_days": str(peak["days_total"]) if has_peak else "—",
            "pairs": f"{r['pairs']}/{r['expected_pairs']}",
            "coverage": f"{r['coverage']:.1%}",
            "advice": _advice_cell(result["road_context"], r, advice.get(r["name"]), lang, fields)
            if "advice" in fields else "",
        }
        # A singleton interval has its own observations even when it got
        # faster. Eligibility to name a *slowing peak* is a different test.
        if len(r.get("hourly", ())) == 1:
            values.update(slower_days=str(peak["days_down"]),
                          comparable_days=str(peak["days_total"]))
        if "interval" in fields:
            bounds = result["road_context"].get("hours")
            values["interval"] = (
                f"{bounds[0]:02d}:00–{bounds[1]:02d}:00" if bounds else ""
            )
        if "date_pair" in fields:
            before = result.get("previous_dates") or ()
            after = result.get("current_dates") or ()
            values["date_pair"] = (
                " / ".join(f"{a} → {b}" for a, b in zip(before, after, strict=True))
                if len(before) == len(after) else ""
            )
        observation = (result["road_context"].get("audit") or {}).get("observations", {}).get(r["name"])
        if observation and set(fields) <= {"road", "comparable_days", "slower_days", "recurrence"}:
            values.update(comparable_days=str(observation["days_total"]),
                          slower_days=str(observation["days_down"]))
        values["recurrence"] = (
            f"{values['slower_days']}/{values['comparable_days']}"
            if values["comparable_days"] not in ("—", "0") else "—"
        )
        window = window_rows.get(r["name"])
        values.update(
            window_slower_days=str(window["days_down"]) if window else "—",
            window_comparable_days=str(window["days_total"]) if window else "—",
            window_recurrence=f"{window['days_down']}/{window['days_total']}" if window else "—",
        )
        rows.append([values[k] for k in fields])
    return labels, rows


def normalize_layout(rules):
    """Explicit row count takes precedence over an implicit single-line form."""
    if rules.form in ("line", "value") and (rules.lines or 0) > 1:
        return rules.model_copy(update={"form": "text"})
    return rules


def presentation_plan(plan):
    """Column hints cannot express an open explanation.

    Keep the typed task, calendar, subjects and hard output budgets. In
    particular, do not reinterpret a scalar, audit or ranking as prose.
    """
    rules = plan.delivery
    if (
        plan.purpose == "explain"
        and "explain" in plan.sections and rules.fields
        and (rules.form == "table" or (rules.form == "normal" and plan.style == "table"))
        and not (plan.measure or plan.priority or plan.samples or plan.operation == "audit")
    ):
        return plan.model_copy(update={"delivery": rules.model_copy(update={"fields": ()})})
    return plan


def project_fields(result, rules, lang):
    rules = normalize_layout(rules)
    fields = rules.fields
    if not fields or len(fields) != len(set(fields)) or not result["items"]:
        return None
    if rules.form == "rewrite" or rules.cite:
        return None
    if (rules.form == "table" and len(result["items"]) == 1
            and rules.lines == len(fields) and set(fields) == set(_DROPS.values())):
        text = series_table(result, fields, lang)
        return text if fits(text, rules) else None
    labels, rows = grid(result, fields, lang)
    if any(not cell for row in rows for cell in row):
        return None
    if rules.form == "table" or (rules.form == "normal" and not rules.lines):
        text = table(labels, rows)
    elif rules.form == "value" and len(rows) == len(fields) == 1:
        text = rows[0][0]
    else:
        # Numeric counts and speeds need a label when their bases could be confused.
        labelled = {"slower_days", "comparable_days", "rank", "previous", "current",
                    "window_slower_days", "window_comparable_days", "window_recurrence"}
        if "window_recurrence" in fields:
            labelled.add("recurrence")
        if {"peak_drop", "window_drop"} <= set(fields):
            labelled.update(("peak_drop", "window_drop"))
        parts = [
            [
                f"{label} {value}" if key in labelled else value
                for label, key, value in zip(labels, fields, row)
            ]
            for row in rows
        ]
        if len(rows) == 1 and rules.lines and rules.lines > 1:
            text = "\n".join(parts[0])
        else:
            separator = " / " if rules.form == "line" or rules.lines == 1 else "\n"
            text = separator.join(" · ".join(row) for row in parts)
    return text if fits(text, rules) else None


def fits(text, rules):
    rules = normalize_layout(rules)
    if not text or rules.chars and len(text) > rules.chars:
        return False
    if rules.form in ("line", "value") and "\n" in text:
        return False
    if rules.sentences and sentence_count(text) > rules.sentences:
        return False
    if rules.lines:
        lines = len([s for s in text.splitlines() if s.strip()])
        if lines - (2 if rules.form == "table" else 0) != rules.lines:
            return False
    return True


def sentence_count(text):
    return len(re.findall(r"[。！？!?]|\.(?=\s|$)", text))


def allows_sources(rules):
    return rules.form in ("normal", "text") and not any(
        (rules.chars, rules.lines, rules.sentences, rules.fields)
    )


def membership(result, rules, lang):
    """The window records the contributing sensors, not every mapped sensor."""
    labels = [
        local(lang, "邻近道路标签", "Nearby road label", "Nhãn đường gần nhất"),
        local(lang, "参与配对的测点编号", "Contributing sensor IDs", "Mã cảm biến có cặp"),
    ]
    rows = [[r["name"], ", ".join(r["site_ids"])] for r in result["items"]]
    if not rows or not all(row[1] for row in rows):
        return None
    if rules.form == "table":
        text = table(labels, rows)
    else:
        text = "\n".join(f"{labels[0]} “{name}” · {labels[1]} {ids}" for name, ids in rows)
    return text if fits(text, rules) else None


# Localized labels for prerequisite data, keyed by the graph's actual inputs.
_INPUTS = {
    "分时流量": ("hourly traffic counts", "lưu lượng theo giờ"),
    "出行需求": ("travel demand", "nhu cầu đi lại"),
    "替代通道剩余容量": ("spare capacity on the alternate route", "năng lực còn dư của tuyến thay thế"),
    "限行信息": ("traffic restrictions", "hạn chế lưu thông"),
    "事件记录": ("incident reports", "hồ sơ sự cố"),
    "占用车道数": ("number of blocked lanes", "số làn bị chiếm"),
    "预计清障时间": ("estimated clearance time", "thời gian dự kiến giải tỏa"),
    "施工计划": ("work schedule", "kế hoạch thi công"),
    "占道许可": ("lane closure permits", "giấy phép chiếm dụng đường"),
    "工期": ("work duration", "thời gian thi công"),
    "匝道流量": ("ramp flows", "lưu lượng đường dẫn"),
    "匝道排队": ("ramp queues", "hàng chờ ở đường dẫn"),
}


def _prerequisite(option, lang):
    from engine.diagnostic_advice import requirements_for_options

    inputs = requirements_for_options().get(option["id"])
    if (not inputs or option.get("actionable") is not False
            or set(inputs) != set(option.get("missing", ()))
            or any(key not in _INPUTS for key in inputs)):
        return None
    labels = [local(lang, key, *_INPUTS[key]) for key in inputs]
    check = local(lang, "先核查", "First check ", "Trước tiên kiểm tra ")
    joined = ("、" if lang == "zh" else ", ").join(labels)
    return check + joined


def check_text(name, hour, option, lang):
    """The same localized prerequisite is used in the body and the card."""
    check = _prerequisite(option, lang)
    return f"{name} · {hour:02}:00–{hour+1:02}:00 · {check}" if check else None


def advice_lines(result, lang, *, scenario_limit=None):
    """Render complete graph paths only after the presentation IDs are bound."""
    t = partial(local, lang)
    groups = {}
    scenario = result["kind"] == "traffic_guidance"
    shown = result.get("road_context", {}).get("presented_options", {})
    for case in result["advice"]:
        label = ""
        if scenario:
            options = case["options"][:scenario_limit]
        else:
            hour = case["hour"]
            label = (f"{case['road']} · {hour:02}:00–{hour+1:02}:00 "
                     f"({case['days_down']}/{case['days_total']})")
            ids = shown.get(case["road"], ())
            options = [o for o in case["options"] if o["id"] in ids]
        for opt in options:
            groups.setdefault(opt["id"], (opt, []))[1].append(label)
    if not groups:
        if not result["advice"]:
            return []
        return [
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
        if not scenario
        else t(
            "假设高峰反复拥堵，以下措施需核实。",
            "Options for recurring congestion, subject to verification.",
            "Phương án cho ùn tắc lặp lại, cần kiểm chứng.",
        )
    ]
    # Bound the template per road, just like the writer. The result retains
    # alternatives for later selection, but their links are not published.
    visible = {opt["card"] for opt, _ in groups.values()}
    for i, (opt, labels) in enumerate(groups.values(), 1):
        prefix = " / ".join(labels) + " · " if not scenario else ""
        lines.append(f"{i}. {prefix}{opt['text']}")
    sources = {k: v for k, v in road_draft.catalog(result, lang).items() if k in visible}
    if sources:
        lines.append(t("依据", "Sources", "Nguồn") + " · " + road_draft.links(sources, lang))
    return lines


# A single outcome is a separate projection, independent of the table layout.
_TRIALS = {
    "shift": ("需求集中时试行错峰出发，比较试行前后延误", "If demand clusters, pilot staggered departures and compare delay before and after", "Nếu nhu cầu tập trung, thử lệch giờ và so sánh độ trễ trước và sau"),
    "M02": ("确认可分流后试行绕行提示，比较旅行时间变化", "If feasible, pilot diversion advisories and compare travel time", "Nếu khả thi, thử hướng dẫn phân luồng và so sánh thời gian đi lại"),
    "M03": ("若证实事件，评估快速处置后的恢复时间", "If confirmed, evaluate incident response by recovery time", "Nếu xác nhận sự cố, đánh giá thời gian phục hồi"),
    "M04": ("若施工时段重合，试行调整工期，观察排队长度", "If works overlap, pilot rescheduling and track queue length", "Nếu trùng lịch thi công, thử đổi lịch và theo dõi chiều dài hàng chờ"),
    "ramp": ("确认汇入条件后评估匝道控制，观察主线速度", "At a confirmed merge, assess metering by mainline speed", "Nếu xác nhận điểm nhập dòng, đánh giá điều tiết qua tốc độ dòng chính"),
}


# Short conditional actions. Never infer an option from a road or a clock.
_PROPOSALS = {
    "shift": ("若需求反复集中，可试行错峰出发", "If demand repeatedly peaks, pilot staggered departures", "Nếu nhu cầu thường xuyên tập trung, thử lệch giờ xuất phát"),
    "M02": ("若替代路线有余量且允许通行，可试行分流提示", "If capacity and restrictions permit, pilot diversion advisories", "Nếu còn đủ năng lực và được phép, thử hướng dẫn phân luồng"),
    "M03": ("若确认事件，再协调清障和预警", "If an incident is confirmed, coordinate clearance and warnings", "Nếu xác nhận sự cố, phối hợp giải tỏa và cảnh báo"),
    "M04": ("若施工与降速重合，可协商错开作业", "If roadworks overlap the slowdown, review rescheduling", "Nếu thi công trùng giờ giảm tốc, xem xét đổi giờ thi công"),
    "ramp": ("若确认是入口汇入段，再评估匝道控制", "Only at a confirmed merge, assess ramp metering", "Chỉ khi xác nhận điểm nhập dòng, đánh giá điều tiết đường dẫn"),
}


def _advice_parts(ctx, row, case, lang):
    """Bind the content stage before choosing sentences, columns or lines."""
    from engine.diagnostic_advice import OPTIONS, POLICIES

    name, peak = row["name"], row["peak"]
    if not case or case.get("road") != name or case.get("basis") != "matched_days":
        return None
    hour = case.get("check_hour", case.get("hour"))
    if hour is None or hour != peak["hour"] or peak["drop"] <= 0 or row["drop"] <= 0:
        return None
    shown = ctx.get("presented_options")
    options = [o for o in case["options"] if shown is None or o["id"] in shown.get(name, ())]
    if len(options) != 1:
        return None
    option = options[0]
    check = _prerequisite(option, lang)
    if not check:
        return None
    phase, key = ctx.get("advice_scope"), option["id"]
    if phase not in ("compact", "single_metric"):
        return check, ""
    template = (_PROPOSALS if phase == "compact" else _TRIALS).get(key)
    if (not template or not shown or shown.get(name) != [key]
            or key not in POLICIES.get(case.get("pattern"), ())
            or option.get("card") != OPTIONS[key][0]
            or option.get("text") != local(lang, *OPTIONS[key][1:])):
        return None
    return check, local(lang, *template)


def _advice_prose(result, actions, rules, lang):
    by_name = {case["road"]: case for case in actions}
    ctx = result["road_context"]
    end = "。" if lang == "zh" else "."
    gap = "" if lang == "zh" else " "
    # Only a single subject can spend both rows on time and advice.
    two_rows = len(result["items"]) == 1 and rules.lines == 2
    two_sentences = len(result["items"]) == 1 and rules.sentences == 2
    lines = []
    for row in result["items"]:
        name, peak = row["name"], row["peak"]
        parts = _advice_parts(ctx, row, by_name.get(name), lang)
        if not parts:
            return None
        check, proposal = parts
        h = peak["hour"]
        span = f"{h:02}:00–{h+1:02}:00"
        subject = local(lang, f"针对 {name} 的 {span} 时段",
                        f"On {name} at {span}", f"Trên {name} lúc {span}")
        comma = "，" if lang == "zh" else ", "
        # A single line may contain several sentences. Keep clauses together
        # only when the sentence budget also requires it.
        boundary = "，" if lang == "zh" else (" · " if rules.sentences or two_rows else end + gap)
        if "hours" in ctx["sections"]:
            loss = f"{peak['drop']:.2f} mph"
            days = f"{peak['days_down']}/{peak['days_total']}"
            subject = local(lang, f"在覆盖率达标的时段中，{name} 在 {span} 降速最多，平均下降 {loss}（{days} 天变慢）",
                            f"Among hours meeting the coverage threshold, {name} slowed most at {span}, down {loss} ({days} days slower)",
                            f"Trong các giờ đủ độ phủ, {name} giảm mạnh nhất lúc {span}, giảm {loss} ({days} ngày chậm hơn)")
            if two_rows and ctx.get("advice_scope") == "compact" and not two_sentences:
                subject = f"{name} · {span}"
            first, second = subject, boundary.join(filter(None, parts))
        elif (two_rows or two_sentences) and not proposal:
            first = local(lang, f"{name} 的核查时段为 {span}",
                          f"Check {name} at {span}", f"Kiểm tra {name} lúc {span}")
            second = check
        else:
            first, second = subject + comma + check[:1].lower() + check[1:], proposal
        if second:
            join = end + gap if two_sentences else boundary
            if two_rows:
                join = (end if two_sentences else "") + "\n"
            first += join + second
        lines.append(first + end)
    join = gap if rules.form == "line" or rules.lines == 1 else "\n"
    text = join.join(lines)
    return text if fits(text, rules) else None


def bounded_advice(result, actions, rules, lang):
    """A restricted stage has no free-text or full-catalogue escape path."""
    if result["road_context"].get("advice_scope") == "compact":
        # The writer sees a narrowed menu. Verify its option against the
        # original path before publishing even a conditional action.
        cases = {case["road"]: case for case in result["advice"]}
        for action in actions:
            source = cases.get(action["road"])
            if not source or source["pattern"] != action["pattern"]:
                return None
            ids = result["road_context"].get("presented_options", {}).get(action["road"], ())
            for option in action["options"]:
                if option["id"] not in ids:
                    continue
                path = ["observation:" + source["pattern"], "measure:" + option["id"],
                        "card:" + option["card"]]
                if not any(o == option and p == path and c["id"] == option["card"]
                           for o, p, c in zip(source["options"], source["paths"], source["citations"])):
                    return None
    display = dict(result, advice=actions)
    shape = normalize_layout(rules).model_copy(update={"cite": False})
    if rules.form == "normal" and not rules.fields:
        shape = shape.model_copy(update={"form": "text"})
    if rules.fields:
        text = project_fields(display, shape, lang)
    elif (shape.form in ("text", "line") and "ranking" not in result["road_context"]["sections"]
          and (rules.sentences or rules.lines or "hours" in result["road_context"]["sections"]
               or result["road_context"].get("advice_scope") == "compact")):
        text = _advice_prose(result, actions, shape, lang)
    elif set(result["road_context"]["sections"]) & {"ranking", "hours"}:
        text = facts(display, shape, lang, compact=rules.form != "table")
    else:
        fields = ("road", "advice") if rules.form == "table" else ("advice",)
        text = project_fields(display, shape.model_copy(update={"fields": fields}), lang)
    if not text:
        return None
    if rules.cite and allows_sources(rules):
        sources = road_draft.catalog(result, lang)
        ids = dict.fromkeys(o["card"] for a in actions for o in a["options"]
                            if o.get("card") in sources)
        if ids:
            text += "\n\n" + road_draft.links(sources, lang, ids)
    return text


def _advice_cell(ctx, row, case, lang, fields=()):
    if not case:
        return ""
    phase = ctx.get("advice_scope")
    if phase not in (None, "full"):
        parts = _advice_parts(ctx, row, case, lang)
        if not parts:
            return ""
        hour = row["peak"]["hour"]
        name = "" if "road" in fields else row["name"]
        span = "" if "peak_time" in fields else f"{hour:02}:00–{hour+1:02}:00"
        return " · ".join(filter(None, (name, span, *parts)))
    shown = ctx.get("presented_options")
    options = case["options"]
    if shown is not None:
        options = [o for o in options if o["id"] in shown.get(row["name"], ())]
    return " ".join(o["text"] for o in options if o.get("text"))


def first_check(result, actions, rules, lang):
    """A prerequisite check never authorizes the later field intervention."""
    by_road = {a["road"]: a for a in actions}
    rows = []
    ctx = dict(result["road_context"], advice_scope="check")
    for row in result["items"]:
        line = _advice_cell(ctx, row, by_road.get(row["name"]), lang)
        if not line:
            return None
        rows.append(line)
    text = "\n".join(rows) + ("。" if lang == "zh" else ".")
    return text if rows and fits(text, rules) else None


def allows_card(trace, result, plan, rules):
    """The final layout and the bound request are both upper bounds."""
    choice = trace.get("presentation_selection") or {}
    return (
        plan.view != "none" and plan.style == "normal"
        and trace["intent_plan"]["road"].get("view", "auto") == plan.view
        and allows_sources(plan.delivery) and allows_sources(rules)
        and not (plan.requirements or plan.measure or plan.samples or plan.priority
                 or result.get("preview") or result["road_context"].get("audit")
                 or trace.get("writer_errors") or trace.get("layout_reused")
                 or choice.get("reuse") or choice.get("members"))
    )


def _advice_publication(trace, result, plan, rules, lang):
    """Bind the path to the writer's selection. A count only limits IDs.

    A free-text answer does not authorize a second, operational narrative.
    A verified check has a lossless projection even in a text layout.
    """
    ctx = result["road_context"]
    selection = trace.get("presentation_selection") or {}
    phase = ctx.get("advice_scope") or selection.get("projection")
    if selection.get("projection") and phase != selection["projection"]:
        return None
    composition = trace.get("composition")
    if (selection.get("prior") or phase not in (None, "full", "check")
            or composition not in ("evidence-writer", "verified_check",
                                   "verified_table", "verified_interventions")):
        return None
    if composition == "verified_check":
        phase = "check"
    explicit = plan.view == "advice_path"
    if not explicit and phase != "check" and "text" in (plan.delivery.form, rules.form):
        return None
    count = selection.get("count")
    if count is not None and (type(count) is not int or not 1 <= count <= 3
                              or plan.options and count != plan.options):
        return None
    cap = plan.options or count
    if (cap == 1 or phase == "check") and (
        len(result["items"]) != 1 or set(ctx["sections"]) != {"advice"}
        or not explicit and plan.purpose != "advice"
    ):
        return None
    cases = result["advice"]
    if not cases or [path for case in cases for path in case["paths"]] != trace.get("graph_paths"):
        return None
    row = result["items"][0]
    name = row["name"]
    if (row["drop"] <= 0 or ctx.get("selected") and name not in ctx["selected"]
            or len(result["items"]) == 1 and ctx.get("selected") not in ([], [name])):
        return None
    shown = ctx.get("presented_options")
    if not shown or sorted({k for keys in shown.values() for k in keys}) != trace.get("offered_options"):
        return None
    keys = shown.get(name)
    if (not keys or not set(shown) <= {item["name"] for item in result["items"]}
            or len(set(keys)) != len(keys) or cap and len(keys) > cap
            or phase == "check" and len(keys) != 1):
        return None
    if not explicit and composition == "evidence-writer" and count is None:
        return None
    if len(keys) == 1 and phase is None and composition == "evidence-writer":
        # Numbered measures are library references in the writer's input.
        # Their graph descriptions contain additional operational steps.
        from engine.measures import MEASURES
        if any(m["id"] in keys for m in MEASURES):
            if not explicit:
                return None
            phase = "check"
    return dict(road=name, ids=list(keys), phase=phase or "full", lang=lang)


def bind_advice_view(trace, result, plan, rules, lang):
    """Validate the output projection without changing any source option."""
    from engine.visualizations.roads import advice_path, suppress_view

    ctx = result["road_context"]
    ctx.pop("advice_publication", None)
    if "advice" not in ctx["sections"] or plan.view not in ("auto", "advice_path"):
        return
    if not allows_card(trace, result, plan, rules):
        suppress_view(trace, plan.view)
        return
    try:
        publication = _advice_publication(trace, result, plan, rules, lang)
        if publication:
            ctx["advice_publication"] = publication
            advice_path(result)
            return
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        ctx.pop("advice_publication", None)
    suppress_view(trace, plan.view)


def facts(result, rules, lang, *, compact=False):
    """A single-window ranking, peak or coverage projection, including missing peaks."""
    ctx = result["road_context"]
    sections = set(ctx["sections"])
    fields = ["road"]
    if "ranking" in sections:
        if not compact:
            fields += ["rank", "previous", "current", "pairs", "coverage"]
        fields.append("window_drop")
    if "hours" in sections:
        fields.extend(("peak_time", "peak_drop"))
        fields.extend(("slower_days", "comparable_days"))
    if "advice" in sections:
        fields.append("advice")
    if "method" in sections or len(fields) == 1:
        fields.extend(k for k in ("pairs", "coverage") if k not in fields)
    if rules.form != "table":
        return project_fields(
            result, rules.model_copy(update={"fields": tuple(fields)}), lang
        )
    t = partial(local, lang)
    if sections <= {"ranking", "hours"}:
        labels, rows = stats_grid(result, t)
        if "ranking" in sections and not rules.fields and ctx["style"] != "brief":
            # Stand-alone tables otherwise lose the provenance printed by
            # the surrounding report. Keep it in the shared header.
            previous = f"{result['previous_start']}–{result['previous_end']}"
            current = f"{result['current_start']}–{result['current_end']}"
            labels[1] += f" · {previous} → {current}"
        if "ranking" in sections and not ctx.get("selected") and not rules.fields:
            start, end = ctx["hours"]
            n, total = result["declining"], result["eligible"]
            selection = t(f"{total} 组达标，{n} 组降速", f"{n} of {total} eligible groups slowed",
                          f"{n}/{total} nhóm đủ dữ liệu giảm tốc")
            labels[0] += f" ({start:02}:00–{end:02}:00 · {selection})"
    else:
        labels, rows = grid(result, fields, lang)
    if "hours" in sections and ctx["hour_limit"] > 1:
        extras = []
        for r in result["items"]:
            hours = sorted(
                (h for h in r["hourly"] if h["eligible"] and h["drop"] > 0),
                key=lambda h: -h["drop"],
            )
            extras.append(
                " / ".join(
                    f"{h['hour']:02}:00–{h['hour'] + 1:02}:00 ↓{h['drop']:.2f} mph"
                    for h in hours[1 : ctx["hour_limit"]]
                )
            )
        if any(extras):
            labels.append(t("其他降幅靠前的时段", "Other top declines", "Giờ giảm mạnh khác"))
            for row, other in zip(rows, extras):
                row.append(other or "—")
    if rules.cite and (sources := road_draft.catalog(result, lang)):
        labels.append(t("依据", "Sources", "Nguồn"))
        for row in rows:
            row.append(road_draft.links(sources, lang))
    text = table(labels, rows)
    return text if fits(text, rules) else None


def recover(result, rules, lang, *, actions=(), reason=None, measure=None):
    """Make a fresh projection. Neither a draft nor the preceding answer is an input."""
    t = partial(local, lang)
    sections = set(result["road_context"]["sections"])
    if reason == "no_graph_evidence":
        note = t(
            "没有可核验的措施依据。",
            "No verified intervention is available.",
            "Chưa có căn cứ cho biện pháp cụ thể.",
        )
    elif not result["items"]:
        note = (
            t(
                "没有达标且降速的道路组。",
                "No eligible group slowed.",
                "Không có nhóm đủ mẫu nào giảm tốc.",
            )
            if result["eligible"]
            else t(
                "配对覆盖不足，无法排名。",
                "Insufficient paired coverage to rank.",
                "Độ phủ ghép cặp không đủ để xếp hạng.",
            )
        )
        if not result["eligible"] and result.get("coverage_threshold"):
            minimum = f"{result['coverage_threshold']:.0%}"
            note = t(
                f"没有路组达到 {minimum} 的配对覆盖门槛，无法排名。缺测不能当作畅通。",
                f"No group met the {minimum} paired coverage threshold. No ranking is possible. Missing data do not imply free flow.",
                f"Không nhóm nào đạt độ phủ cặp {minimum} để xếp hạng. Thiếu dữ liệu không đồng nghĩa đường thông thoáng.",
            )
    elif reason == "no_peak":
        note = t(
            "合格小时未见降速，暂不指定疏导时段。先核查各小时的缺测和配对覆盖，不据此派人。",
            "No qualifying hour shows a loss. No time can be selected. Check missing readings and hourly pair coverage before assigning staff.",
            "Không giờ đủ mẫu nào giảm tốc để chọn thời điểm. Kiểm tra dữ liệu thiếu và độ phủ từng giờ trước khi bố trí nhân lực.",
        )
    else:
        # A rejected draft is not permission to restore a full intervention.
        # Preserve the selection and its evidence, including requested links.
        ctx = result["road_context"]
        if "advice" in sections and actions:
            ctx = dict(ctx, advice_scope="check")
            actions = [dict(a, options=a["options"][:1]) for a in actions]
        current = dict(result, advice=actions, road_context=ctx)
        if ("ranking" in sections and allows_sources(rules) and not measure
                and not rules.cite and not result.get("preview")):
            # A failed narrative must preserve the entire bound ranking.
            # Missing graph evidence for one road cannot erase the others.
            numeric = dict(current, road_context=dict(ctx, sections=[
                k for k in ctx["sections"] if k in ("ranking", "hours")
            ]))
            body = facts(numeric, rules, lang, compact=True)
            if body:
                lines = [heading(result, t), body]
                if "advice" in sections:
                    by_name = {a["road"]: a for a in actions}
                    for row in result["items"]:
                        check = _advice_cell(ctx, row, by_name.get(row["name"]), lang)
                        if check:
                            lines.append(check)
                    lines.append(t("降速不能单独证明成因，缺测可能影响排名。",
                                   "Speed loss alone cannot establish cause. Gaps may affect ranks.",
                                   "Giảm tốc không chứng minh nguyên nhân. Thiếu dữ liệu có thể đổi thứ hạng."))
                return "\n".join(lines)
        if (
            sections == {"advice", "explain"} and rules.cite and allows_sources(rules)
            and not measure and actions and result["road_context"].get("presented_options")
        ):
            # A failed explanation cannot be replaced by another intervention.
            # Keep the observed comparison and its limits, with sources only
            # from the options that survived the presentation selection.
            shape = rules.model_copy(update={"cite": False})
            summary = evidence_summary(result, shape, lang) or project_fields(
                result, shape.model_copy(update={"fields": ("road", "peak_time", "recurrence", "advice")}), lang)
            # Writer actions can contain library references instead of option
            # IDs. The original result binds IDs through presented_options.
            sources = road_draft.catalog(result, lang)
            if summary and sources:
                return summary + "\n\n" + road_draft.links(sources, lang)
        if rules.fields and (text := project_fields(current, rules.model_copy(update={"cite": False}), lang)):
            return text
        if ("advice" in sections and not rules.fields and not measure
                and rules.form in ("normal", "text", "line")
                and (sections == {"advice"} or rules.lines or rules.form == "line"
                     or rules.sentences or rules.chars)
                and (text := first_check(current, actions, rules, lang))):
            if rules.cite and allows_sources(rules):
                sources = road_draft.catalog(result, lang)
                shown = ctx.get("presented_options") or {}
                ids = [o["card"] for case in actions for o in case["options"]
                       if o.get("card") in sources and o.get("id") in shown.get(case["road"], ())]
                if ids:
                    text += "\n\n" + road_draft.links(sources, lang, dict.fromkeys(ids))
            return text
        if not rules.fields and not measure and (sections == {"explain"} or (
            rules.form == "table" and "explain" in sections
            and result["road_context"].get("purpose") == "explain"
        )):
            if projection := evidence_summary(result, rules, lang):
                return projection
        if (
            not measure
            and rules.form not in ("rewrite", "value")
            and not rules.fields
            and sections & {"ranking", "hours", "advice", "method"}
            and (text := facts(current, rules, lang, compact=rules.form != "table"))
        ):
            return text
        note = t(
            "当前证据不足以核实这项结论。",
            "The available evidence does not verify this conclusion.",
            "Chưa đủ bằng chứng để xác minh kết luận này.",
        )
    return message(note, rules, lang)


def stats_grid(result, t):
    """Shared by the standard report and the stand-alone table."""
    ctx = result["road_context"]
    sections = ctx["sections"]
    headers = [t("邻近道路", "Nearby road", "Đường gần nhất")]
    if "ranking" in sections:
        if ctx["style"] != "brief":
            headers.extend(
                [
                    t(
                        "前周 → 本周 (mph)",
                        "Previous → recent (mph)",
                        "Tuần trước → tuần sau (mph)",
                    ),
                    t("配对覆盖", "Pair coverage", "Độ phủ"),
                ]
            )
        headers.append(t("下降 (mph)", "Loss (mph)", "Giảm (mph)"))
    if "hours" in sections:
        headers.extend(
            [
                t(*_HEADINGS["peak_time"]),
                t("小时降幅 (mph)", "Loss at that hour (mph)", "Mức giảm giờ đó (mph)"),
                t("降速日/可比日", "Slower/paired days", "Ngày giảm/có cặp"),
            ]
        )
    records = []
    for item in result["items"]:
        name = item["name"]
        row = [f"{item['rank']}. {name}" if item["drop"] > 0 else name]
        if "ranking" in sections:
            if ctx["style"] != "brief":
                row.extend(
                    [
                        f"{item['previous']:.2f} → {item['current']:.2f}",
                        f"{item['pairs']}/{item['expected_pairs']} ({item['coverage']:.1%})",
                    ]
                )
            row.append(f"{item['drop']:.2f}")
        if "hours" in sections:
            p = item["peak"]
            if p["drop"] > 0:
                row.extend(
                    [
                        f"{p['hour']:02d}:00–{p['hour'] + 1:02d}:00",
                        f"{p['drop']:.2f}",
                        f"{p['days_down']}/{p['days_total']}",
                    ]
                )
            else:
                row.extend(["—", "—", "—"])
        records.append(row)
    return headers, records


def audit_table(data, lang):
    t = partial(local, lang)
    headers = [
        t("邻近道路", "Road", "Đường"),
        t(*_HEADINGS["previous"]) + " (mph)",
        t(*_HEADINGS["current"]) + " (mph)",
        t(*_HEADINGS["pairs"]),
        t("降速 (mph)", "Speed loss (mph)", "Giảm tốc (mph)"),
        t("参与测点", "Contributing sensors", "Cảm biến tham gia"),
    ]
    rows = [
        [
            r["name"],
            f"{r['previous']:.4f}" if r["pairs"] else "—",
            f"{r['current']:.4f}" if r["pairs"] else "—",
            f"{r['pairs']}/{r['expected_pairs']}",
            f"{r['drop']:+.4f}" if r["pairs"] else "—",
            ", ".join(r["sensors"]) or "—",
        ]
        for r in data["items"]
    ]
    return table(headers, rows)


def hour_detail(result, bounds, rules, lang, *, candidates=None):
    """Read the cells of an existing window even when ineligible to rank alone."""
    if rules.fields or rules.form not in ("normal", "text", "table") or rules.cite:
        return None
    t = partial(local, lang)
    rows = []
    threshold = result["coverage_threshold"]
    for r in result["items"]:
        peak = r["peak"] if candidates is not None and r["peak"]["drop"] > 0 else None
        eligible_hours = [h for h in r["hourly"] if h["eligible"] and bounds[0] <= h["hour"] < bounds[1]]
        best = peak or max(eligible_hours, key=lambda x: x["drop"], default=None)
        for h in r["hourly"]:
            if not bounds[0] <= h["hour"] < bounds[1]:
                continue
            if candidates is not None and h["hour"] not in candidates:
                # Include the winning cell or, when there is no decline,
                # the best qualifying observation explaining its absence.
                if not best or h["hour"] != best["hour"]:
                    continue
            name = r["name"]
            when = f"{h['hour']:02d}:00–{h['hour'] + 1:02d}:00"
            observed = "—" if h["drop"] is None else f"{h['drop']:+.2f}"
            samples = f"{h['pairs']}/{h['expected_pairs']} ({h['coverage']:.1%})"
            eligible = (
                t("纳入", "Included", "Đủ")
                if h["eligible"]
                else t("不足", "Below", "Dưới") + f" {threshold:.0%}"
            )
            if candidates is not None:
                if peak and peak["hour"] == h["hour"]:
                    eligible = t("达标，降幅最大", "Eligible, largest drop", "Đủ, giảm mạnh nhất")
                elif not peak:
                    if not eligible_hours:
                        eligible += t("，全窗无达标小时", ", no eligible hour", ", không giờ nào đủ")
                    elif h["eligible"]:
                        eligible += t("，达标小时均未降速", ", no eligible drop", ", không giờ đủ nào giảm tốc")
                if h["drop"] is not None:
                    observed = (t("降", "Slower by", "Chậm hơn") if h["drop"] > 0 else
                                t("升", "Faster by", "Nhanh hơn")) + f" {abs(h['drop']):.2f}"
                    if not h["drop"]:
                        observed = t("持平", "Unchanged", "Không đổi")
                    elif rules.form != "table":
                        observed += " mph"
            rows.append([name, when, observed, samples, eligible])
    if not rows:
        return None
    headers = [
        t("道路", "Road", "Đường"),
        t("时段", "Time", "Giờ"),
        t("速度变化 (mph)", "Change (mph)", "Thay đổi (mph)") if candidates is not None
        else t("降速 (mph)", "Loss (mph)", "Giảm (mph)"),
        t("配对覆盖", "Paired coverage", "Độ phủ"),
        t("峰时评选", "Peak eligibility", "Xét giờ đỉnh"),
    ]
    if rules.form == "table":
        answer = table(headers, rows)
    else:
        lines = [
            f"{name} · {when} · {v} · {headers[3]} {pairs} · {status}" if candidates is not None
            else f"{name} · {when} · {headers[2]} {v} · {headers[3]} {pairs} · {headers[4]} {status}"
            for name, when, v, pairs, status in rows
        ]
        if any(row[-1].endswith("%") for row in rows):
            lines.append(
                t(
                    "整段均值按有效配对计算，单小时覆盖不足时仍保留其有效配对，但该小时不参与峰时排名。",
                    "All valid pairs contribute to the window mean. A low-coverage hour is excluded only from peak selection.",
                    "Trung bình cả khung dùng mọi cặp hợp lệ. Giờ thiếu độ phủ chỉ bị loại khi chọn giờ đỉnh.",
                )
            )
        answer = "\n".join(lines)
    return answer if fits(answer, rules) else None


def evidence_summary(result, rules, lang):
    """When prose cannot be verified, preserve observed facts and their limits separately."""
    if (
        rules.form not in ("table", "text", "normal")
        or rules.cite
        or rules.sentences
        or len(result["items"]) != 1
    ):
        return None
    t = partial(local, lang)
    rows = []
    for r in result["items"]:
        period = f"{result['current_start']} – {result['current_end']}"
        if result.get("previous_start") and result.get("previous_end"):
            period = f"{result['previous_start']} – {result['previous_end']} → {period}"
        summary = (
            f"{r['name']} · {period} · {r['previous']:.2f} → {r['current']:.2f} mph"
        )
        caveat = t(
            "仅为邻近测点配对均速，不能确认成因、实时路况或措施效果。",
            "Paired nearby speeds cannot establish the cause, current conditions or intervention effect.",
            "Tốc độ ghép cặp gần đường không xác định nguyên nhân, hiện trạng hay hiệu quả biện pháp.",
        )
        if r.get("reversals"):
            impacts = [
                f"{v['excluded_previous']} ↔ {v['excluded_date']} ({v['drop']:+.2f} mph)"
                + (f" · {v['pairs']}/{v['expected_pairs']} ({v['coverage']:.2%}) "
                   + t("低于入榜门槛", "below ranking threshold", "dưới ngưỡng xếp hạng")
                   + f" {result['coverage_threshold']:.0%}"
                   if v.get("reason") == "insufficient_coverage" else "")
                for v in r["reversals"]
            ]
            summary += (
                " · "
                + t(
                    "剔除对应日期后降速变为 ",
                    "Loss after excluding each date pair: ",
                    "Mức giảm khi bỏ từng cặp ngày: ",
                )
                + " / ".join(impacts)
            )
            caveat = t(
                "去掉该日期对后不再降速，应先核实异常日记录，不能据此认定原因。",
                "Without the date pair there is no loss. Check the records before attributing a cause.",
                "Bỏ cặp ngày thì không còn giảm tốc. Cần kiểm tra trước khi kết luận nguyên nhân.",
            )
        rows.append([summary, caveat])
    if not rows:
        return None
    if rules.form == "table":
        text = table(
            [
                t("可核实事实", "Verified", "Đã xác minh"),
                t("证据边界", "Limits", "Giới hạn"),
            ],
            rows,
        )
    else:
        text = "\n".join(" · ".join(r) for r in rows)
    return text if fits(text, rules) else None


def drop_series(prior, current, rules):
    """Return a candidate series for one road. A single grain cannot create a pair."""
    ctx = current["road_context"]
    sections = ctx["sections"]
    if (len(current["items"]) != 1 or not ctx.get("selected")
            or not sections or not set(sections) <= set(_DROPS)
            or ctx.get("hour_limit", 1) != 1 or rules.cite
            or rules.lines not in (None, len(_DROPS))
            or (rules.fields and (len(rules.fields) != len(_DROPS)
                                  or set(rules.fields) != set(_DROPS.values())))
            or rules.form not in ("normal", "text", "table")):
        return ()
    # A layout-only table may reuse both committed fields even when the
    # planner reports just one of their evidence sections on the new turn.
    # Re-read the values from the verified item, even if rounding made them equal.
    old = prior.get("road_context") or {}
    saved = old.get("delivery") or {}
    fields = tuple(saved.get("fields") or ())
    if (rules.form == "table" and prior.get("kind") == "road_week"
            and len(fields) == len(_DROPS)
            and set(fields) == set(_DROPS.values())
            and prior.get("items") == current["items"]
            and not old.get("audit") and Window.load(old) == Window.load(ctx)):
        return rules.fields or fields
    if set(sections) == set(_DROPS) and rules.lines == len(_DROPS) and not rules.fields:
        return tuple(_DROPS[key] for key in dict.fromkeys(sections))
    return ()


def visible_series(prior, current, message):
    """Identify a lossless scalar series, only when each displayed cell has one source."""
    if message.get("role") != "assistant" or prior.get("kind") != "road_week":
        return ()
    if len(current["items"]) != 1 or prior.get("items") != current["items"]:
        return ()
    old = prior.get("road_context") or {}
    new = current["road_context"]
    if any(old.get(k) != new.get(k) for k in ("hours", "weekdays", "include_dates", "exclude_dates", "audit")):
        return ()
    metrics = ("previous", "current", "window_drop", "peak_drop", "coverage", "pairs")
    _, cells = grid(current, metrics, "en")
    lines = [s.strip().replace(",", ".") for s in message.get("content", "").splitlines() if s.strip()]
    # Localized captions are display metadata. Accept exactly one typed
    # scalar per line, matched against the verified row, never a naked number.
    for index, line in enumerate(lines):
        matches = re.findall(r"(?<![+−\d.\-])\d+(?:\.\d+)?(?: mph\b|%|/\d+\b)", line)
        if len(matches) != 1:
            return ()
        lines[index] = matches[0]
    if len(lines) < 2 or len(set(lines)) != len(lines):
        return ()
    if any(cells[0].count(line) != 1 or line == "—" for line in lines):
        return ()
    return tuple(metrics[cells[0].index(line)] for line in lines)


def series_table(result, series, lang):
    labels, rows = grid(result, series, lang)
    if len(rows) != 1:
        return None
    return table([local(lang, "指标", "Metric", "Chỉ số"), local(lang, "数值", "Value", "Giá trị")],
                 list(zip(labels, rows[0], strict=True)))


def explain_empty(result, rules, lang):
    """Distinguish failure of the coverage gate from no positive declines."""
    t = partial(local, lang)
    threshold = f"{result['coverage_threshold']:.0%}"
    if result["eligible"]:
        n = result["eligible"]
        reason = t(
            f"{n} 组达到覆盖门槛，但均持平或变快",
            f"{n} groups met coverage, but all held steady or sped up",
            f"{n} nhóm đủ độ phủ nhưng đều giữ nguyên hoặc nhanh hơn",
        )
    else:
        reason = t(
            "没有路组达到覆盖门槛",
            "No group met the coverage threshold",
            "Không nhóm nào đạt ngưỡng độ phủ",
        )
        best = max((r["coverage"] for r in result["excluded_roads"]), default=None)
        if best is not None:
            reason += t(f"（最高 {best:.2%}）", f" (best {best:.2%})", f" (cao nhất {best:.2%})")
    text = t(
        f"{reason}，本次无路组入榜。排名同时要求配对覆盖率至少 {threshold} 且本周配对均速低于前周，达标但持平或变快也不入榜。缺测不能当作畅通。",
        f"{reason}. Ranking requires at least {threshold} paired coverage and a lower paired mean speed this week. Missing data do not imply free flow.",
        f"{reason}. Chỉ xếp hạng khi độ phủ cặp đạt ít nhất {threshold} và tốc độ trung bình theo cặp tuần này giảm. Thiếu dữ liệu không có nghĩa là thông thoáng.",
    )
    return message(text, rules, lang)


def relation(book, rules, lang):
    """Keep the inspection and its matched parent in separate, labeled rows."""
    detail = book["inspection"]
    parents = {row["road"]: row for row in book["selected"]}
    rows = []
    complements = []
    t = partial(local, lang)
    for row in detail["selected"]:
        parent = parents.get(row["road"])
        if not parent or not row.get("pairs"):
            continue
        start, end = detail["window"]["hours"]
        peak = parent.get("peak")
        if peak and (start, end) == (peak["hour"], peak["hour"] + 1):
            basis = peak
            bounds = (start, end)
        else:
            basis = parent
            bounds = book["window"]["hours"]
        parent_days = ((peak["slower"], peak["comparable"]) if basis is peak
                       else (parent.get("days_slower"), parent.get("comparable_days")))
        sub_days = (row.get("days_down"), row.get("days_total"))
        # inspection_parent verified the same road, interval and paired dates.
        # Subtract counts only. Weighted mean changes are not additive.
        if None not in (*parent_days, *sub_days) and parent_days[1] > sub_days[1]:
            down, total = (p - c for p, c in zip(parent_days, sub_days))
            complements.append(t(
                f"{row['road']} 的核验日期已包含在原统计中，其余 {total} 个可比日有 {down} 天变慢。",
                f"The inspection is part of the original total for {row['road']}. Of the remaining {total} comparable days, {down} slowed.",
                f"Ngày kiểm tra đã được tính trong thống kê của {row['road']}. Trong {total} ngày so sánh còn lại, {down} ngày giảm tốc.",
            ))
        for label, facts, hours, days in (
            (t("核验子集", "Inspection", "Tập con") + " " + ", ".join(detail["calendar"]), row, (start, end), sub_days),
            (t("原统计", "Parent", "Tổng thể"), basis, bounds, parent_days),
        ):
            rows.append([
                row["road"], label.strip(), f"{hours[0]:02d}:00–{hours[1]:02d}:00",
                f"{facts['before']:.2f} → {facts['after']:.2f} mph",
                f"{facts['drop']:+.2f} mph",
                f"{days[0]}/{days[1]}" if None not in days and days[1] else "—",
            ])
    if not rows or rules.fields:
        return None
    if rules.form == "table":
        text = table([t(*_HEADINGS["road"]), t("范围", "Scope", "Phạm vi"),
                      t(*_HEADINGS["interval"]), t("均速", "Mean", "Tốc độ"),
                      t(*_HEADINGS["window_drop"]), t(*_HEADINGS["recurrence"])], rows)
    else:
        text = "\n".join(" · ".join(row[:4] + [t(*_HEADINGS["window_drop"]) + " " + row[4],
                         t(*_HEADINGS["recurrence"]) + " " + row[5]]) for row in rows)
        text = "\n".join([*complements, text])
    return text if fits(text, rules) else None


def proposal_record(book, sources, lang):
    """Cite a single selected graph proposal without promoting it to a library record."""
    from engine.diagnostic_advice import OPTIONS

    # A request to cite a prior proposal may also ask about attribution,
    # effectiveness or uncertainty. A catalogue entry alone cannot answer
    # those questions. Leave the cited facts available to the evidence writer.
    if "explain" in (book.get("window") or {}).get("sections", ()):
        return None
    if len(book["actions"]) != 1 or len(book["selected"]) != 1:
        return None
    row, case = book["selected"][0], book["actions"][0]
    peak = row.get("peak")
    if not peak or case["road"] != row["road"] or case.get("check_hour") != peak["hour"]:
        return None
    if len(case["options"]) != 1 or case.get("basis") != "matched_days":
        return None
    key = case["options"][0].get("id")
    if key not in book.get("proposal_sources", {}) or key not in OPTIONS:
        return None
    card, *texts = OPTIONS[key]
    if card not in sources or case["options"][0].get("card") != card:
        return None
    t = partial(local, lang)
    observation = t("历史观测", "Observed", "Quan sát")
    proposal = t(
        "项目图谱候选建议，非编号措施，效果尚未验证",
        "Project graph proposal, unnumbered and not yet evaluated",
        "Đề xuất từ đồ thị dự án, chưa đánh số và chưa kiểm chứng",
    )
    h = peak["hour"]
    ratio = t("变慢日/可比日", "Slower/comparable days", "Ngày chậm/ngày so sánh")
    return "\n\n".join([
        f"{observation} · {row['road']} · {h:02d}:00–{h+1:02d}:00 · {ratio} {peak['slower']}/{peak['comparable']}",
        f"{proposal} · {t(*texts)}",
        road_draft.links(sources, lang, (card,)),
    ])
