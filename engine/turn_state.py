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


def observation_turn(state):
    """Bind legacy mean requests to a single current observation across planners.

    The ledger owns the filters. A planner-supplied day, a prior comparison,
    a selected row of a ranking or a failed edit cannot supply a missing day.
    This conversion grants no UI capabilities.
    """
    from engine import dialogue
    from engine.turns import lookup

    raw, last, plan = state["scope"], state["last"], state["plan"]
    if (plan.get("intent_type") != "query_tool"
            or plan.get("tool") not in ("dashboard_stats", "observed_speed")
            or (plan.get("params") or {}).get("metric") not in (None, "daily")
            or plan.get("analysis") or raw.start or not raw.mean or raw.sensors
            or last.get("tool") != "verified_query" or not last.get("result_id")
            or any(last.get(k) for k in ("pending_scope", "speed_draft", "pending_day",
                                        "pending_map", "road_search", "projection"))):
        return None
    context = getattr(getattr(state["agent"], "_local", None), "action_context", None)
    if context and (context.get("invalid_reference") or context.get("result_id") != last["result_id"]):
        return None
    try:
        snap = lookup(state, "active")
    except ValueError:
        return None
    prior = snap["scope"]
    card = last.get("result") or {}
    if (card.get("parents") != [snap["id"]] or card.get("scope") != prior
            or prior["metric"] != "speed" or prior.get("sensors")
            or not (prior.get("sensor") or prior["group"] == "network")):
        return None
    resolved = dialogue.resolve(state, observation={
        "date": prior["day"], "sensor_id": prior["sensor"], "hours_filter": prior["hours"],
    })
    if resolved.issue or not resolved.start or resolved.start != resolved.end or resolved.follow_road:
        return None
    change = dict(day=resolved.start.isoformat(), hours=resolved.hours, sensor=resolved.sensor,
                  group="sensors" if resolved.sensor else "network")
    if all((list(v) if isinstance(v, tuple) else v) == prior.get(k) for k, v in change.items()):
        return {"op": "read", "source": "active"}
    return {"op": "edit", "source": "active", "change": change}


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
            if prior:
                choices = [prior["rows"][i-1]["sensor"] for i in prior["selected"]]
            elif base.get("sensor"):
                # A failed single-sensor query still has one bound subject.
                # It has no ranks to inherit from an unrelated previous card.
                choices = [base["sensor"]]
            else:
                raise ValueError("selection requires a source")
            index = plan.pick - 1 if plan.pick > 0 else plan.pick
            if not -len(choices) <= index < len(choices):
                raise ValueError("missing selected row")
            selected = (choices[index],)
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


def dashboard_scope(lang):
    return local(
        lang,
        "不会自动联动。顶部的分析看板默认展示全网全部日期，不会沿用当前测点、日期或小时。指定日期或从单日链接进入时，看板展示当天全网全天的统计，选中测点只影响测点详情。",
        "No. The dashboard in the top menu starts with all dates across the network. It does not inherit the sensor, date or hour from your query. A dated link shows the whole network for that full day. Selecting a sensor only changes its detail panel.",
        "Không tự động đồng bộ. Bảng phân tích trên thanh menu mặc định hiển thị toàn mạng trong tất cả các ngày, không kế thừa cảm biến, ngày hay giờ vừa hỏi. Liên kết theo ngày hiển thị toàn mạng trong cả ngày đó. Chọn cảm biến chỉ thay đổi phần chi tiết.",
    )


def information(state, plan):
    """Return one requested fact without invoking tools or replacing a data checkpoint."""
    lang, last = state["lang"], state["last"]
    key = plan.info
    if key == "dashboard_scope":
        return dashboard_scope(lang)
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
            "仅凭低速无法确认事故，需核对同时间、同地点的事件记录。",
            "Speed alone cannot prove a crash. Check incident reports for the same time, place and direction.",
            "Tốc độ thấp chưa đủ để kết luận tai nạn. Cần đối chiếu báo cáo sự cố cùng giờ, địa điểm và hướng đi.",
        ),
        "metric_compatibility": (
            "不能把单测点某日的实测均速减去道路组两周的配对均速变化，作为改善量。即使钟点和单位相同，前者是速度水平，后者是变化量，样本和日期也不同。请固定测点、星期和时段比较前后均速，再用对照组排除其他影响。",
            "A sensor speed is a level. A weekly road-group drop is a change over different samples and dates. Even at the same hour and in mph, subtracting them cannot establish improvement. Compare matched locations, weekdays and hours before and after, with a control.",
            "Không thể lấy tốc độ của một cảm biến trừ mức thay đổi theo tuần của nhóm đường để kết luận cải thiện. Dù cùng giờ và đơn vị, mẫu và ngày khác nhau. Cần so sánh trước và sau tại cùng điểm, thứ và giờ, có đối chứng.",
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
    anchor = previous.get("anchor") or previous
    origin = anchor.get("kind")
    if (origin == "information" and anchor.get("topic") == "coverage"
            and not (turn.positions or turn.subject or turn.subjects or turn.other)
            and turn.ui.mode in ("none", "forbid") and state["scope"].can_replay()):
        # Render the known endpoints again. A proposed translation may
        # indicate the desired notation, but cannot supply dates or prose.
        fmt = turn.date_format
        if turn.translation and "/" in turn.translation:
            fmt = "mdy"
        return {"intent_type": "structured_turn",
                "turn": {"op": "info", "info": "coverage", "date_format": fmt}}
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
