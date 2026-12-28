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
    raw = query_scope.extract(text, bind_clock=True)
    # Removing a rejected value is justified only by a replacement of
    # the same dimension. Otherwise keep all evidence, including the ID
    # needed to verify a claim about a member excluded by a cohort filter.
    original = state["scope"]
    if (
        (original.sensor or original.sensors)
        and not (raw.sensor or raw.sensors)
        or original.start
        and not raw.start
        or (original.hours or original.issue == "time")
        and not raw.hours
        or not (raw.start or raw.sensor or raw.sensors or raw.hours)
    ):
        return original
    return raw


def hourly_partition(plan, query, prior, raw, *, inherited=False):
    """Bind the grouping key separately from the half-open selection.

    A time-series edit retains its grain. For legacy proposals only an
    implicit extension of a single sensor hour preserves the original bin.
    Presentation styles, columns and precision never select a calculation.
    """
    layout = plan.layout
    grain = layout.grain
    start, stop = query.hours or (0, 24)
    if grain == "hour" and query.metric != "speed":
        raise ValueError("hourly projection requires speed")
    if grain == "window" or stop == start + 1:
        return ()
    if grain is None and raw.whole_window:
        return ()
    if grain != "hour" and not inherited:
        if not prior or not query.hours or raw.hours or plan.op != "edit":
            return ()
        parent = prior["scope"]
        hours = parent.get("hours")
        if (not hours or hours[1] != hours[0] + 1
                or not start <= hours[0] < stop
                or not query.sensor or query.sensor != parent.get("sensor")
                or query.metric != "speed" or parent["metric"] != "speed"
                or query.day.isoformat() != parent["day"]):
            return ()
    if (query.metric != "speed" or not (query.sensor or query.group == "network")
            or plan.positions or plan.subject or plan.ui.mode not in ("none", "forbid")):
        raise ValueError("hourly projection needs one population and no action")
    return tuple(query.model_copy(update={"hours": (h, h + 1)}) for h in range(start, stop))


def displayed_comparison(last):
    """A fresh multi-source card and a read-only projection have equal lineage."""
    if "projection" in last:
        return last["projection"]
    result = last.get("result") or {}
    if (last.get("tool") == "verified_query" and result.get("compared_scopes")
            and last.get("displayed_result_id") in (None, last.get("result_id"))
            and last.get("result_id") in result.get("parents", ())):
        return result


def series_scope(state, projection):
    """Rebuild a selection from a complete, version-checked hourly partition.

    Row order belongs to the presentation. No endpoint, population or date
    from the saved projection can override the underlying query snapshots.
    """
    from engine.turns import lookup

    ids = projection.get("parents") or []
    rows = projection.get("items") or []
    if not 2 <= len(ids) <= 24 or len(set(ids)) != len(ids) or len(rows) != len(ids):
        raise ValueError("invalid series parents")
    sources = [lookup(state, key) for key in ids]
    scopes = [s["scope"] for s in sources]
    if scopes != projection.get("compared_scopes"):
        raise ValueError("changed series scopes")
    base = scopes[0]
    if base.get("metric") != "speed" or not (base.get("sensor") or base.get("group") == "network"):
        raise ValueError("invalid series population")
    bins = []
    for snapshot, scope, row in zip(sources, scopes, rows):
        hours = scope.get("hours")
        if (not hours or len(hours) != 2 or hours[1] != hours[0] + 1
                or scope != dict(base, hours=hours)
                or snapshot["rows"] != [row] or row.get("day") != base["day"]
                or row.get("sensor") != base.get("sensor")
                or row.get("hours") != f"{hours[0]:02}:00–{hours[1]:02}:00"):
            raise ValueError("mismatched series row")
        bins.append(hours[0])
    start, stop = min(bins), max(bins) + 1
    if (not 0 <= start < stop <= 24 or sorted(bins) != list(range(start, stop))
            or projection.get("window") != [start, stop]):
        raise ValueError("incomplete series window")
    return dict(base, hours=[start, stop])


def matches_period(raw, scope):
    """Match a stored query or legacy observation against explicit time filters."""
    day = scope.get("day") or scope.get("date")
    if raw.start and (raw.start != raw.end or raw.start.isoformat() != day):
        return False
    if raw.weekdays:
        if day:
            if date.fromisoformat(day).weekday() not in raw.weekdays:
                return False
        elif set(raw.weekdays) != set(scope.get("weekdays") or ()):
            return False
    hours = scope.get("hours") or scope.get("hours_filter") or (0, 24)
    return not raw.hours or tuple(hours) == raw.hours


def check_operands(raw, scopes, rows):
    """A common filter binds both sides. A sensor list binds the operand set."""
    if raw.issue or raw.roads or (raw.relative and scopes[0]["metric"] == "speed"):
        raise ValueError("unresolved comparison constraints")
    if not all(matches_period(raw, s) for s in scopes):
        raise ValueError("comparison period mismatch")
    requested = {raw.sensor} if raw.sensor else set(raw.sensors)
    if requested and requested != {row.get("sensor") for row in rows}:
        raise ValueError("operand mismatch")


def interpretation_pair(state, plan):
    """Bind two session-owned records without changing which one is active.

    Weekly checkpoints retain the observation ledger. Conversely a point
    checkpoint may suspend the weekly card. Never search prose or rerun a tool.
    """
    from engine.turns import lookup
    from engine.weekly_diagnosis import road_cohort

    last = state["last"]
    weekly = last.get("tool") == "weekly_diagnosis"
    if not weekly and last.get("tool") != "verified_query":
        return None
    if (plan.source != "active" or plan.other or last.get("projection")
            or last.get("road_unresolved")):
        return None
    card = last if weekly else last.get("suspended_road") or {}
    result = card.get("result") or {}
    ctx = result.get("road_context") or {}
    ds = state["agent"].ds
    rid = card.get("result_id")
    if (not rid or card.get("tool") != "weekly_diagnosis"
            or card.get("active_result_id") not in (None, rid)
            or card.get("displayed_result_id") not in (None, rid)
            or card.get("road_unresolved") or ctx.get("audit")
            or result.get("kind") != "road_week" or result.get("preview")
            or ds.source != "METR-LA" or result.get("version") != ds.version
            or result.get("source") not in (ds.source, ds.source + ".h5")):
        return None
    try:
        ref = "active" if weekly else last.get("displayed_result_id") or "active"
        if weekly:
            anchor = last.get("observation_anchor")
            if not anchor:
                return None
            # Only this read-only path can reach the closed observation.
            snap = lookup(dict(state, last={"snapshots": [anchor]}), ref)
        else:
            snap = lookup(state, ref)
        if not weekly and ref == "active" and (
            snap["id"] != last.get("result_id") or last["result"].get("compared_scopes")
        ):
            return None
        point = snap["scope"]
        if (point["metric"] != "speed" or not point.get("day")
                or not point.get("sensor") or point.get("sensors")
                or len(snap["rows"]) != 1 or snap["rows"][0]["sensor"] != point["sensor"]):
            return None
        raw = state.get("scope")
        if raw and (raw.issue or raw.relative or not matches_period(raw, point)):
            return None
        if plan.subject and plan.subject != point["sensor"]:
            return None
        if raw and (raw.sensor or raw.sensors):
            if ({raw.sensor} if raw.sensor else set(raw.sensors)) != {point["sensor"]}:
                return None
        cohort = road_cohort(result)
        names = {item["name"] for item in ctx["displayed"]}
        if not names or not names <= cohort.keys():
            return None
        if raw and raw.roads:
            if not set(raw.roads) <= names:
                return None
            names = set(raw.roads)
        rows = [cohort[name] for name in names]
        if plan.positions:
            rows = [r for r in rows if r.get("rank") in plan.positions]
            if {r["rank"] for r in rows} != set(plan.positions):
                return None
        dates = result["previous_dates"] + result["current_dates"]
        if not result["previous_dates"] or not result["current_dates"]:
            return None
        hours = point.get("hours") or (0, 24)
        peaks = {r["peak"]["hour"] for r in rows if r.get("peak") and r["peak"]["drop"] > 0}
        same_hour = (hours[1] == hours[0] + 1 and hours[0] in peaks)
        if raw and raw.hours and not (result["start_hour"] <= hours[0] < hours[1] <= result["end_hour"]):
            return None
        return point, weekly, point["day"] in dates, same_hour
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def hourly_source(state, source="active"):
    """Resolve the card the user is looking at before resolving any individual row."""
    from engine.turns import lookup

    last = state["last"]
    if state.get("rejected_reference"):
        raise ValueError("missing hourly source")
    if source != "active":
        return lookup(state, source)
    if last.get("pending_scope"):
        raise ValueError("pending scope")
    current = last.get("result_id")
    displayed = last.get("displayed_result_id") or current
    if last.get("tool") != "verified_query" or not displayed:
        raise ValueError("missing hourly source")
    snap = lookup(state, displayed)
    projection = displayed_comparison(last)
    if projection and projection.get("grain") != "hour":
        # Only the two extrema from the same calculation share an input
        # window. A comparison of independent cards has no default subject.
        source_ids = projection["parents"]
        parents = [lookup(state, key) for key in source_ids]
        analysis = snap.get("hourly_analysis") or {}
        if (analysis.get("stat") != "spread" or snap["id"] not in source_ids
                or any(p.get("hourly_analysis") != analysis for p in parents)):
            raise ValueError("ambiguous hourly source")
    return snap


def peak_turn(state):
    """Bind older tool schemas to the same scoped operation as a typed proposal."""
    from engine import dialogue

    candidate = state["plan"]
    params = candidate.get("params") or {}
    dashboard = candidate.get("tool") == "dashboard_stats"
    allowed = {"metric"} if dashboard else {"road_ids"}
    if candidate.get("analysis") or candidate.get("tasks") or params.keys() - allowed:
        raise ValueError("unbound hourly request")
    snap = hourly_source(state)
    ids = params.get("road_ids") or []
    if ids:
        requested = state["scope"].sensor
        if not requested and len(snap["selected"]) == 1:
            requested = snap["rows"][snap["selected"][0] - 1]["sensor"]
        if not requested or ids not in ([requested], ["METR-" + requested]):
            raise ValueError("unbound hourly subject")
    speed = snap["scope"]["metric"] == "speed"
    direction = dialogue.speed_direction(state["question"]) if speed else None
    if dashboard and not direction:
        raise ValueError("missing hourly statistic")
    return {"op": "hours", "stat": direction or ("min" if speed else "max")}


def hour_population(state, plan, raw, snap, rows, projection):
    """Resolve one population and comparison window independently of the output hour."""
    from engine import dialogue, result_tools
    from engine.turn_plan import Query

    scope = snap["scope"]
    if plan.source == "active" and projection and projection.get("grain") == "hour":
        if snap["id"] not in projection["parents"]:
            raise ValueError("detached series")
        scope = series_scope(state, projection)
    # An extremum over an extremum uses the comparison interval. Reading,
    # mapping or editing the chosen hour still uses its individual bin.
    if snap.get("hourly_analysis"):
        base = snap["hourly_analysis"]["scope"]
        start, stop = base["hours"] or (0, 24)
        if (not scope["hours"] or not start <= scope["hours"][0] < stop
                or scope != dict(base, hours=scope["hours"])):
            raise ValueError("invalid hourly lineage")
        scope = base
    q = state["question"]
    speed = scope["metric"] == "speed"
    if (raw.issue or raw.roads or raw.sensors or not matches_period(raw, scope)
            or query_scope.PRESENT_DAY.search(q) or dialogue.offset(q)
            or speed and raw.relative or any(state["signals"].get(k) for k in dialogue.READ_BLOCK)):
        raise ValueError("changed hourly scope")
    if not speed and query_scope.affirmed(query_scope.SPEED_UNIT, q):
        raise ValueError("hourly speed needs date")

    ordinals = result_tools.positions_in(q)
    point = query_scope.affirmed(query_scope.POINT_REFERENCE, q)
    network = query_scope.affirmed(dialogue.NETWORK, q)
    if network:
        if (point or plan.subject or plan.subjects or plan.positions or raw.sensor
                or ordinals or not speed or plan.cohort == "selected"):
            raise ValueError("conflicting hourly subjects")
        sensor = None
    else:
        if len(rows) != 1 or plan.cohort == "all":
            raise ValueError("ambiguous hourly subject")
        sensor = rows[0]["sensor"]
        if not sensor and (scope["group"] != "network" or point):
            raise ValueError("missing hourly subject")
        # A selector is evidence only if the user supplied it. A computed
        # ranking contains more rows than the ones displayed to the user.
        if raw.sensor and raw.sensor != sensor:
            raise ValueError("conflicting hourly subjects")
        if ordinals:
            if len(ordinals) != 1 or not 1 <= ordinals[0] <= len(snap["rows"]) or (
                    snap["rows"][ordinals[0] - 1]["sensor"] != sensor):
                raise ValueError("conflicting hourly subjects")
        elif not raw.sensor:
            selected = [snap["rows"][i - 1]["sensor"] for i in snap["selected"]]
            quote = (plan.selection_quote or "").strip()
            if selected != [sensor] and not (plan.positions and quote and quote in q and not point):
                raise ValueError("ambiguous hourly subject")
    return Query.model_validate(dict(scope, sensor=sensor, sensors=(), limit=1,
                                     group="sensors" if sensor else "network"))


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


def bind_edit(plan, prior, pending, *, selection=None, hours=None):
    """An edit defaults to the last attempted filters; reads use only successful cards."""
    base = {}
    patch = plan.change.model_dump(exclude_unset=True)
    if plan.op == "edit":
        if plan.source == "pending" or (plan.source == "active" and pending):
            if not pending:
                raise ValueError("no pending query")
            base = pending
        else:
            base = selection or prior["scope"]
        # Omission is different from an explicit reset or a conflicting clock.
        if hours and plan.ui.mode in ("none", "forbid"):
            patch.setdefault("hours", hours)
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
        "incomplete hours": (
            "部分小时没有有效观测，无法逐小时完整列出。",
            "Some hours lack valid readings. The hourly series is incomplete.",
            "Một số giờ không có mẫu hợp lệ, không thể lập bảng đầy đủ.",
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


def information(state, plan, *, trace=None):
    """Return one requested fact without invoking tools or replacing a data checkpoint."""
    lang, last = state["lang"], state["last"]
    from engine import turn_explanation

    key = plan.info
    if key in turn_explanation.TOPICS:
        return turn_explanation.explain(state, plan, trace if trace is not None else {})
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


def explanation_anchor(state):
    """Only a complete, server-tagged interpretation can anchor a restatement."""
    from engine.turn_explanation import TOPICS

    prior = state.get("previous_reply") or {}
    anchor = prior.get("anchor") or prior
    if (anchor.get("kind") == "information" and anchor.get("topic") in TOPICS
            and anchor.get("substantive") and not anchor.get("truncated")
            and isinstance(anchor.get("answer"), str) and anchor["answer"]):
        return anchor
    return None


def interpretation_revision(state):
    if explanation_anchor(state) and state["scope"].can_replay():
        return {"intent_type": "structured_turn",
                "turn": {"op": "info", "info": "interpretation"}}
    return None


def revision_plan(state, turn):
    """Resolve a presentation-only operation against a non-snapshot answer."""
    if (turn.op == "reformat" and turn.ui.mode in ("none", "forbid")
            and not (turn.positions or turn.subject or turn.subjects or turn.other)
            and ("source" not in turn.model_fields_set or turn.source == "displayed")):
        revision = interpretation_revision(state)
        if revision:
            return revision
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
