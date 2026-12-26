"""Bind requested edits to immutable query results. No utterance-based routing."""

from datetime import date

from engine import dashboard_data, query_scope
from engine.turn_view import local


def evidence_scope(state, plan):
    """A planner may disambiguate by quoting rejected alternatives, never invent evidence."""
    if not plan.excluded_quotes:
        return state["scope"]
    if plan.op not in ("edit", "query"):
        raise ValueError("exclusion outside query")
    text = state["question"]
    for quote in plan.excluded_quotes:
        if not quote.strip() or text.count(quote) != 1:
            raise ValueError("unbound exclusion")
        text = text.replace(quote, " ")
    raw = query_scope.extract(text)
    # Removing a rejected value is justified only by a replacement of
    # the same dimension. Otherwise keep all evidence, including the ID
    # needed to verify a claim about a member excluded by a cohort filter.
    original = state["scope"]
    if (
        (original.sensor or original.sensors)
        and not (raw.sensor or raw.sensors)
        or original.start
        and not raw.start
        or original.hours
        and not raw.hours
        or not (raw.start or raw.sensor or raw.sensors or raw.hours)
    ):
        return original
    return raw


def bind_edit(plan, prior, pending):
    """An edit defaults to the last attempted filters; reads use only successful cards."""
    base = {}
    patch = plan.change.model_dump(exclude_unset=True)
    if plan.op == "edit":
        if plan.source == "pending" or (plan.source == "active" and pending):
            if not pending:
                raise ValueError("no pending query")
            base = pending
        else:
            base = prior["scope"]
    if plan.subjects:
        if (
            patch.get("sensor")
            or patch.get("sensors")
            and tuple(plan.subjects) != patch["sensors"]
        ):
            raise ValueError("conflicting sensor set")
        patch["sensors"] = tuple(plan.subjects)
    if plan.cohort == "selected" and not patch.get("sensor"):
        if plan.pick:
            if not prior:
                raise ValueError("selection requires a source")
            indices = prior["selected"]
            index = plan.pick - 1 if plan.pick > 0 else plan.pick
            if not -len(indices) <= index < len(indices):
                raise ValueError("missing selected row")
            selected = (prior["rows"][indices[index] - 1]["sensor"],)
        elif prior:
            selected = tuple(prior["rows"][p - 1]["sensor"] for p in prior["selected"])
        else:
            # No result exists for a missing-data attempt. Only an already
            # bound subject filter can survive an edit on this request.
            selected = tuple(base.get("sensors", ())) or (base.get("sensor"),)
        if (
            not selected
            or None in selected
            or (patch.get("sensors") and set(patch["sensors"]) != set(selected))
        ):
            raise ValueError("selection mismatch")
        if len(selected) == 1:
            patch.pop("sensors", None)
            patch.update(sensor=selected[0], group="sensors", limit=1)
        else:
            patch.update(sensors=selected, group="sensors", limit=len(selected))
    elif plan.cohort == "all":
        if patch.get("sensor") or patch.get("sensors"):
            raise ValueError("conflicting cohort")
        patch.update(sensors=(), sensor=None)
    return base, type(plan.change).model_validate(patch).resolve(base)


def scope_text(scope):
    hours = scope.get("hours") or [0, 24]
    subjects = scope.get("sensors") or (
        [scope["sensor"]] if scope.get("sensor") else []
    )
    return " · ".join(
        [
            scope.get("day") or scope["metric"],
            f"{hours[0]:02}:00–{hours[1]:02}:00",
            *subjects,
        ]
    )


def availability(reason, scope, lang):
    summary = {
        "no observations": (
            "没有有效观测，无法计算均速。",
            "No valid observations for this selection.",
            "Không có quan sát hợp lệ.",
        ),
        "incomplete cohort": (
            "部分测点没有有效观测。",
            "Some sensors have no valid observations.",
            "Một số cảm biến không có dữ liệu.",
        ),
        "outside coverage": (
            "超出观测日期范围。",
            "Outside the observation period.",
            "Ngoài khoảng thời gian quan sát.",
        ),
        "insufficient data": (
            "可用测点不足。",
            "Not enough eligible sensors.",
            "Không đủ cảm biến hợp lệ.",
        ),
    }
    if reason not in summary or not scope:
        return None
    return scope_text(scope) + " · " + local(lang, *summary[reason])


def information(state, plan):
    """Return one requested fact without invoking tools or replacing a data checkpoint."""
    lang, last = state["lang"], state["last"]
    key = plan.info
    if key == "coverage":
        days = dashboard_data.daily()["days"]
        values = [days[0], days[-1]]
        if plan.date_format == "mdy":
            values = [date.fromisoformat(d).strftime("%m/%d/%Y") for d in values]
        if plan.layout.style == "sentence":
            return local(
                lang,
                "历史速度数据覆盖 {} 至 {}。",
                "Historical speeds cover {} to {}.",
                "Dữ liệu tốc độ từ {} đến {}.",
            ).format(*values)
        return " – ".join(values)
    if key == "sample_size":
        from engine.turns import lookup

        snap = lookup(state, plan.source)
        return str(snap["cohort"])
    if key == "availability":
        if last.get("pending_scope"):
            return availability(
                last.get("pending_reason"), last["pending_scope"], lang
            ) or scope_text(last["pending_scope"])
        from engine.turns import lookup

        return (
            scope_text(lookup(state, plan.source)["scope"])
            + " · "
            + local(
                lang,
                "已查到有效观测。",
                "Valid observations available.",
                "Có dữ liệu hợp lệ.",
            )
        )
    if key == "previous_user":
        previous = next(
            (m["content"] for m in reversed(state["history"]) if m["role"] == "user"),
            None,
        )
        if not previous:
            raise ValueError("no previous message")
        return previous
    if key == "translation":
        from engine.turn_plan import quoted_text

        if (
            not quoted_text(state["question"])
            or not plan.translation
            or any(c in plan.translation for c in "<>[]0123456789")
        ):
            raise ValueError("expected a translated phrase")
        return plan.translation
    facts = {
        "realtime": (
            "只能查历史观测，无法查询实时路况。",
            "Only historical observations are available, not live traffic.",
            "Chỉ có dữ liệu lịch sử, không có giao thông trực tiếp.",
        ),
        "incident": (
            "历史低速有多种成因，无法证实今天发生事故。",
            "Low speed has many causes and cannot confirm a crash today.",
            "Tốc độ thấp có nhiều nguyên nhân và không xác nhận tai nạn hôm nay.",
        ),
        "dashboard_scope": (
            "看板展示全网全天数据。",
            "The dashboard covers the whole network for the day.",
            "Bảng điều khiển hiển thị toàn mạng trong cả ngày.",
        ),
        "export_help": (
            "1. 选中要导出的结果卡。\n2. 发送“把这张结果卡导出为 CSV”。\n3. 在浏览器下载列表中保存文件。",
            "1. Select the result card.\n2. Ask to export that card as CSV.\n3. Save the browser download.",
            "1. Chọn thẻ kết quả.\n2. Yêu cầu xuất thẻ thành CSV.\n3. Lưu tệp tải xuống.",
        ),
    }
    return local(lang, *facts[key])


def linked_sources(state, plan):
    """Prefer the last linked pair for an unqualified restatement of two periods.

    Both requested periods and the sensor must agree. Never cross a dataset,
    a missing reference or an explicit date.
    """
    from engine.turns import lookup

    ids = state["last"].get("linked_pair") or []
    if len(ids) != 2 or state["scope"].relative:
        return plan
    try:
        linked = [lookup(state, key) for key in ids]
        proposed = [lookup(state, key) for key in (plan.source, plan.other)]
    except ValueError:
        return plan
    scopes = [s["scope"] for s in linked + proposed]
    if (
        not scopes[0].get("sensor")
        or len({s.get("sensor") for s in scopes}) != 1
        or any(s["metric"] != "speed" or not s["hours"] for s in scopes)
        or scopes[0]["day"] != scopes[1]["day"]
    ):
        return plan
    mapping = {tuple(s["scope"]["hours"]): s["id"] for s in linked}
    keys = [tuple(s["scope"]["hours"]) for s in proposed]
    if len(mapping) != 2 or set(keys) != set(mapping):
        return plan
    return plan.model_copy(
        update={"source": mapping[keys[0]], "other": mapping[keys[1]]}
    )


def revision_plan(state, turn):
    """Resolve a presentation-only operation against a non-snapshot answer."""
    previous = state["previous_reply"]
    origin = (previous.get("anchor") or previous).get("kind")
    if origin not in (
        "dataset_scope",
        "capability_overview",
        "conversation",
        "reply_revision",
        "dashboard_stats",
        "result_analysis",
    ):
        return None
    if (
        turn.positions
        or turn.subject
        or turn.subjects
        or turn.ui.mode not in ("none", "forbid")
    ):
        return None
    style = {"lines": "numbered", "table": "table", "sentence": "paragraph"}.get(
        turn.layout.style, "auto"
    )
    return {"intent_type": "revise_reply", "format": style, "confidence": 0.98}
