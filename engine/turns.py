"""Execute structured turns on session-owned data, independently of presentation."""

import json
from math import isfinite
from uuid import uuid4

from engine import query_scope, turn_state, turn_view, verified_query
from engine.action_plan import VIEW_ACTIONS, _comparison_target
from engine.time_utils import get_windows
from engine.turn_plan import Query, Turn, UI
from engine.turn_view import local


def append_snapshot(saved, snap):
    """Keep the first query and up to seven recent, distinct result IDs."""
    prior = [s for s in saved if s["id"] != snap["id"]]
    return prior[:1] + (prior[1:] + [snap])[-7:]


def _materialize(ds, query, *, flexible=False):
    snap = (verified_query.execute(ds, query, allow_short=True) if flexible
            else verified_query.execute(ds, query))
    snap.update(id=uuid4().hex[:16], selected=list(range(1, snap["scope"]["limit"] + 1)))
    return snap


def _extrema(ds, query, stat, source_ids, ledger):
    """Commit only complete extrema. Keep the source window apart from each display bin."""
    scope = query.model_dump(mode="json")
    provenance = {"scope": scope, "stat": stat, "parents": source_ids}
    results = []
    for hour, row in verified_query.hourly_bins(scope, stat):
        part = dict(scope, hours=[hour, hour + 1])
        snap = dict(id=uuid4().hex[:16], dataset=ds.source, version=ds.version,
                    cohort=1, scope=part, exclusions={}, selected=[1], rows=[row],
                    hourly_analysis=provenance)
        results.append(snap)
        ledger = append_snapshot(ledger, snap)
    return results, ledger


def _hourly_snapshots(ds, partitions, prior, ledger):
    """Read each bin independently. Commit the series only after every bin succeeds."""
    series = []
    created = []
    for part in partitions:
        if prior and part.model_dump(mode="json") == prior["scope"]:
            snap = prior
        else:
            try:
                snap = _materialize(ds, part)
            except ValueError as exc:
                if str(exc) == "no observations":
                    raise ValueError("incomplete hours") from exc
                raise
            created.append(snap)
        if len(snap["rows"]) != 1 or snap["selected"] != [1]:
            raise ValueError("invalid hourly observation")
        row = snap["rows"][0]
        start, stop = part.hours
        if (row.get("sensor") != part.sensor or row.get("day") != part.day.isoformat()
                or row.get("hours") != f"{start:02}:00–{stop:02}:00"
                or not row.get("count") or not isfinite(row["speed"])):
            raise ValueError("mismatched hourly observation")
        series.append(snap)
    # Retain all parents of the current view (at most one day). The next
    # independent write resumes the ordinary eight-snapshot retention policy.
    keep = max(7, len(series))
    prior_ids = {s["id"] for s in series}
    saved = [s for s in ledger if s["id"] not in prior_ids]
    if prior and prior["id"] in prior_ids:
        saved.append(prior)
    saved.extend(created)
    first = ledger[0] if ledger else saved[0]
    recent = [s for s in saved if s["id"] != first["id"]]
    return series, [first, *recent[-keep:]]


def bind_checkpoint(last, ds):
    """Project one verified sensor-hour into the edit ledger without requerying.

    The original card still owns road selection, exports and map actions. A tie
    or incompatible card must never leave a previous unrelated query active.
    """
    if last.get("tool") != "daily_slowest_sensor":
        return last
    result = last.get("result") or {}
    trace = result.get("_trace") or {}
    matches = result.get("matches") or []
    key = last.get("result_id")
    inactive = dict(last, snapshots=[], projection=None)
    if not (
        isinstance(key, str)
        and key
        and ds is not None
        and result.get("available")
        and result.get("road")
        and not result.get("ranked_days")
        and isinstance(matches, list)
        and len(matches) == 1
        and trace.get("tool") == last["tool"]
        and trace.get("query_executed")
        and trace.get("data_source") == result.get("source") == ds.source == "METR-LA"
        and trace.get("data_version") == ds.version
        and trace.get("unit") == "mph"
        and trace.get("grain") == "sensor,hour"
    ):
        return inactive
    try:
        (item,) = matches
        sensor, hour = item["sensor_id"], item["hour"]
        n, speed = item["samples"], result["mean_mph"]
        evidence = result["evidence"]
        if (
            not sensor
            or type(hour) is not int
            or type(n) is not int
            or n <= 0
            or not isfinite(speed)
            or speed <= 0
            or evidence["sensor_id"] != sensor
            or evidence["hour"] != hour
        ):
            return inactive
        query = Query(
            metric="speed", day=result["date"], sensor=sensor, hours=(hour, hour + 1)
        )
    except (TypeError, KeyError, ValueError, OverflowError):
        return inactive
    row = dict(
        sensor=sensor,
        day=query.day.isoformat(),
        hours=f"{hour:02}:00–{hour + 1:02}:00",
        count=n,
        speed=speed,
    )
    snap = dict(
        id=key,
        scope=query.model_dump(mode="json"),
        rows=[row],
        cohort=1,
        version=ds.version,
        dataset=ds.source,
        selected=[1],
    )
    return dict(
        last,
        snapshots=append_snapshot(last.get("snapshots", []), snap),
        projection=None,
    )


def _snapshot_references(last):
    saved = last.get("snapshots", [])
    refs = [
        {
            "id": s["id"],
            "scope": s["scope"],
            "aliases": [
                k
                for k, v in {
                    "active": len(saved) - 1,
                    "previous": len(saved) - 2,
                    "first": 0,
                }.items()
                if i == v
            ],
            "selected": s["selected"],
            "selected_sensors": [
                s["rows"][i - 1]["sensor"] for i in s["selected"][:20]
            ],
            "columns": s.get("columns"),
            **({"hourly_analysis": s["hourly_analysis"]} if s.get("hourly_analysis") else {}),
            **({"displayed_profile": s["profile"]["summary"]["sensor"]} if s.get("profile") else {}),
            "sensors": [r["sensor"] for r in s["rows"][:5]],
        }
        for i, s in enumerate(saved)
    ]
    parents = (turn_state.displayed_comparison(last) or {}).get("parents")
    # Keep the comparison read-only. Label its operands using the final
    # action gate's lineage check, without granting an action.
    if parents:
        for ref, snap in zip(refs, saved):
            if snap["id"] not in parents:
                continue
            try:
                command = target(UI(target="map"), snap, snap["selected"])
                reference = _comparison_target(last, dict(command, result_id=snap["id"]))
            except (KeyError, IndexError, TypeError, AttributeError, ValueError, OverflowError):
                continue
            if reference:
                ref["map_reference"] = reference
    return refs, parents


def context(last):
    refs, parents = _snapshot_references(last)
    if not refs and not last.get("pending_scope"):
        return ""
    return (
        "可用查询引用（最后一个是active），只读："
        + json.dumps(
            {
                "snapshots": refs,
                "last_comparison": parents,
                "pending": last.get("pending_scope"),
                "pending_reason": last.get("pending_reason"),
                "previous_comparison": last.get("linked_pair"),
            },
            ensure_ascii=False,
        )
        + "\n"
    )


def lookup(state, ref):
    snapshots = state["last"].get("snapshots", [])
    index = {"first": 0, "active": -1, "previous": -2}.get(ref)
    if index is not None and -len(snapshots) <= index < len(snapshots):
        s = snapshots[index]
    else:
        s = next((s for s in snapshots if s["id"] == ref), None)
    ds = state["agent"].ds
    if not s or (s["version"], s["dataset"]) != (ds.version, ds.source):
        raise ValueError("missing result")
    if ref == "first":
        return dict(s, selected=list(range(1, s["scope"]["limit"] + 1)))
    return s


def fail(state, reason, pending=None):
    text = local(
        state["lang"],
        "无法按全部条件执行。请确认日期、测点、时段或要引用的排名。",
        "I cannot apply all conditions. Please check the date, sensor, hours or ranking.",
        "Không thể áp dụng đủ điều kiện. Vui lòng kiểm tra ngày, cảm biến, giờ hoặc xếp hạng.",
    )
    if reason in ("missing hourly source", "ambiguous hourly source", "hourly speed needs date"):
        text = local(state["lang"], "请指定要分析的测点或排名。查询实测车速还需要具体日期。",
                     "Choose a sensor or rank. For measured speeds, specify the date as well.",
                     "Chọn cảm biến hoặc thứ hạng. Để tra tốc độ thực đo, hãy cho biết ngày.")
    if reason in ("ambiguous hourly subject", "conflicting hourly subjects", "missing hourly subject"):
        text = local(state["lang"], "请选择一个测点，告诉我编号或排名。",
                     "Which sensor? Give its ID or rank.",
                     "Bạn muốn xem cảm biến nào? Hãy cho biết mã hoặc thứ hạng.")
    if reason == "insufficient hours":
        text = local(state["lang"], "当前范围内有数据的小时不足两个，请扩大时段。",
                     "Fewer than two hours have data. Please extend the time window.",
                     "Chưa đủ hai giờ có dữ liệu. Vui lòng mở rộng khung giờ.")
    if reason in ("time:ambiguous", "time:contradictory", "time:unparsed"):
        detail = {
            "time:ambiguous": ("时段不唯一。", "The time is ambiguous.", "Khung giờ chưa rõ."),
            "time:contradictory": ("时段条件有冲突。", "The hours conflict.", "Các giờ mâu thuẫn."),
            "time:unparsed": ("无法核实该时间。", "I cannot verify that time.", "Không thể xác minh giờ đó."),
        }
        text = local(state["lang"], *detail[reason]) + local(
            state["lang"], "请用 24 小时制注明整点起止时间。",
            " Please give whole-hour endpoints on a 24-hour clock.",
            " Vui lòng ghi giờ bắt đầu và kết thúc theo hệ 24 giờ, không có phút lẻ.",
        )
    # A blocked action on an unresolved request must explain the actual
    # missing data, not invent a new slot problem or reuse the previous card.
    blocked = reason == "pending scope" and bool(state["last"].get("pending_scope"))
    if blocked:
        pending = state["last"]["pending_scope"]
        reason = state["last"].get("pending_reason") or reason
    message = turn_state.availability(reason, pending, state["lang"])
    if message:
        text = message
    else:
        pending = state["last"].get("pending_scope")
    return {
        "tool": "general",
        "via": "constraint",
        "synth_via": "deterministic",
        "answer": text,
        "actions": [],
        "result": {"kind": "constraint_error", "needs_user": True},
        "trace": {
            "constraint_error": reason,
            "query_executed": bool(
                message and not blocked and reason != "outside coverage"
            ),
            **({"blocked_by": "pending scope"} if blocked else {}),
        },
        "_pending_reason": reason if message else state["last"].get("pending_reason"),
        "_pending_scope": pending,
    }


def check_bindings(state, scope, excluded=None):
    """Parsed concrete entities are evidence, never a routing instruction."""
    raw = state["scope"]
    if (
        raw.start
        and scope.metric == "speed"
        and (scope.day != raw.start or raw.start != raw.end)
    ):
        raise ValueError("day")
    if raw.start and scope.metric != "speed":
        # An explicit interval may identify an existing index window.
        # Never coerce a different calendar or a single day into that week.
        cutoff = getattr(state["agent"].ds, "cutoff", None)
        windows = get_windows(cutoff) if cutoff else {}
        if (raw.start, raw.end) != windows.get(f"{scope.metric.upper()}_dates"):
            raise ValueError("cannot substitute a weekly indicator for dated data")
    if raw.issue == "time":
        raise ValueError("time:" + (raw.time_issue or "unparsed"))
    if not raw.hours and scope.hours and scope.hours in raw.quantity_ranges:
        raise ValueError("unbound quantity as clock")
    if raw.hours and tuple(raw.hours) != scope.hours:
        raise ValueError("time:contradictory")
    # A road group does not authorize an invented sensor. Only an
    # explicitly supplied or checkpoint-bound member can narrow this query.
    if ((state.get("last") or {}).get("tool") == "weekly_diagnosis"
            and (scope.sensor or scope.sensors) and not (raw.sensor or raw.sensors)):
        raise ValueError("sensor")
    if raw.sensors and set(raw.sensors) != set(scope.sensors):
        raise ValueError("sensor set mismatch")
    if raw.sensor and raw.sensor not in (scope.sensor, excluded, *scope.sensors):
        raise ValueError("sensor")
    if raw.weekdays and set(scope.weekdays) != set(raw.weekdays):
        raise ValueError("weekdays")
    if raw.roads or raw.issue:
        raise ValueError("unsupported scope")
    if raw.site_count and scope.limit != raw.site_count:
        raise ValueError("limit")
    if any(
        state["signals"].get(k)
        for k in (
            "hard_refusal",
            "year_out",
            "region_out",
            "realtime",
            "unsupported_metric",
        )
    ):
        raise ValueError("dataset boundary")


def view_query(state, plan, raw):
    """Bind a standalone view request to the dataset its UI actually displays.

    A map locates an existing record. A daily dashboard consumes a network
    aggregate, so only the date can be inherited from an individual record.
    """
    ui = plan.ui
    if plan.op != "ui" or ui.mode != "execute" or ui.target != "dashboard":
        return None
    if (
        raw.relative
        or raw.hours
        or raw.sensor
        or raw.sensors
        or raw.roads
        or ui.sensor
        or ui.position
        or plan.subject
        or plan.positions
        or plan.subjects
    ):
        raise ValueError("dashboard requires an unfiltered day")
    day = raw.start
    if not day:
        if state["last"].get("pending_scope"):
            raise ValueError("pending scope")
        day = lookup(state, plan.source)["scope"]["day"]
    query = Query(metric="speed", day=day, group="network")
    if ui.day and query.day != ui.day:
        raise ValueError("dashboard date mismatch")
    return query


def target(ui, snap, chosen):
    """Resolve only result-bound views. Page navigation bypasses snapshots."""
    action = VIEW_ACTIONS.get(ui.target)
    if not action:
        raise ValueError("unsupported view")
    scope = snap["scope"]
    if scope["metric"] != "speed":
        raise ValueError("no daily layer")
    day = scope["day"]
    if ui.target == "dashboard":
        if ui.sensor or ui.position or (ui.day and ui.day.isoformat() != day):
            raise ValueError("dashboard is network daily")
        if ui.mode == "execute" and (
            scope["group"] != "network"
            or scope["hours"]
            or scope["sensor"]
            or scope.get("sensors")
        ):
            raise ValueError("dashboard result must cover the network day")
        return {"type": action, "date": day}
    if ui.day and ui.day.isoformat() != day:
        raise ValueError("map date mismatch")
    hours = scope["hours"]
    if hours and (not 0 <= hours[0] < 24 or hours[1] != hours[0] + 1):
        raise ValueError("map needs one hour")
    if scope["group"] == "network" and not scope["sensor"]:
        if ui.sensor or ui.position or scope.get("sensors"):
            raise ValueError("network map has no selected sensor")
        if hours:
            return dict(
                type=action,
                tool="observed_speed",
                date=day,
                hour=hours[0],
                projection="hour",
            )
        return dict(type=action, tool="observed_speed", date=day, projection="daily")
    position = ui.position or chosen[0]
    if position > len(snap["rows"]):
        raise ValueError("missing position")
    row = snap["rows"][position - 1]
    if ui.sensor and not ui.position:
        row = next((r for r in snap["rows"] if r["sensor"] == ui.sensor), None)
    if not row or not row["sensor"] or ui.sensor and ui.sensor != row["sensor"]:
        raise ValueError("missing sensor")
    return {
        "type": action,
        "tool": "observed_speed",
        "date": day,
        "sensor_id": row["sensor"],
        "hour": hours[0] if hours else None,
        "projection": "hour" if hours else "location",
    }


def select(snap, positions):
    if any(i < 1 or i > len(snap["rows"]) for i in positions):
        raise ValueError("rank out of bounds")
    return [snap["rows"][i - 1] for i in positions]


def _information(plan, field, answer, **evidence):
    """A read-only reply never becomes a new result card or active snapshot."""
    return dict(
        tool="general",
        via="fact-projection",
        synth_via="verified-facts",
        answer=answer,
        actions=[],
        result=dict(kind="information", field=field),
        trace=dict(
            query_executed=False,
            intent_plan=plan.model_dump(mode="json", exclude_unset=True),
            **evidence,
        ),
    )


def _weekly_map_info(state, plan):
    """Explain the stored ranking without converting a road rank to a sensor."""
    from engine import geo, result_tools

    last, agent = state["last"], state["agent"]
    parent = last.get("result") or {}
    rid = last.get("result_id")
    ctx = getattr(getattr(agent, "_local", None), "action_context", None) or {}
    if (
        not rid
        or plan.source not in ("active", rid)
        or parent.get("kind") != "road_week"
        or not parent.get("road_context")
        or agent.ds.source != "METR-LA"
        or parent.get("version") != agent.ds.version
        or ctx.get("invalid_reference")
        or ctx.get("result_id", rid) != rid
        or last.get("pending_scope")
        or last.get("road_unresolved")
    ):
        raise ValueError("unbound weekly result")

    # Only resolve ordinals after the planner has selected a read-only map question.
    ranks = [plan.ui.position] if plan.ui.position else plan.positions
    if not ranks:
        ranks = result_tools.positions_in(state["question"])
    ranking = {row["rank"]: row for row in parent.get("ranking", [])}
    if any(rank not in ranking for rank in ranks):
        raise ValueError("unknown road rank")
    rows = [ranking[i] for i in ranks] if ranks else parent.get("items", [])
    if not rows:
        raise ValueError("empty road selection")
    lang = state["lang"]
    names = ", ".join(
        f"{r['name']} ({r['sites']} "
        + local(lang, "个测点", "sensors", "cảm biến")
        + ")"
        for r in rows
    )
    window = geo.load_network()["meta"]["window"]
    period = f"{window['label']} ({window['start'][:10]} – {window['end'][:10]})"
    weeks = (
        f"{parent['previous_start']} – {parent['previous_end']} → "
        f"{parent['current_start']} – {parent['current_end']}"
    )
    answer = local(
        lang,
        f"{names} 的周排名按邻近测点两周配对均速的降幅计算（{weeks}），不能把整条道路或周降幅直接标在地图上。"
        f"默认地图按 {period} 汇总各测点同一小时的拥堵指数。要核对实测速度，需指定日期和测点，可再选一个小时。路名仅表示就近匹配。",
        f"The weekly ranking for {names} compares paired mean speeds across nearby sensors ({weeks}). "
        f"The map cannot plot the whole road or its weekly drop. It shows each sensor’s hourly congestion index averaged over {period}. "
        "For observed speeds, choose a date and sensor, then an hour if needed. Road names indicate proximity only.",
        f"Thứ hạng tuần của {names} dựa trên mức giảm tốc độ trung bình ghép cặp ở các cảm biến gần đường ({weeks}). "
        f"Bản đồ không thể tô cả tuyến hay mức giảm theo tuần. Bản đồ mặc định hiển thị chỉ số ùn tắc theo giờ của từng cảm biến trong {period}. "
        "Để xem tốc độ quan sát, hãy chọn ngày và cảm biến, rồi chọn giờ nếu cần. Tên đường chỉ thể hiện vị trí gần nhất.",
    )
    return _information(
        plan,
        "weekly_map_scope",
        answer,
        source_result_id=rid,
        road_ranks=[r["rank"] for r in rows],
        ui_mode="ask",
    )


def bound_layout(plan: Turn, question: str, metric: str):
    """The query defines ranking. A secondary sort is a separate, evidenced edit.

    Apply at execution, after both normal and repair paths have converged.
    Reformatting an existing selection does not change the source order.
    """
    layout = plan.layout
    if (
        metric in ("w0", "w1", "delta")
        and plan.op in ("query", "edit")
        and layout.sort_by
    ):
        quote = (layout.sort_quote or "").strip()
        if not quote or quote not in question:
            return plan.model_copy(
                update={"layout": layout.model_copy(update={"sort_by": None})}
            )
    return plan


def presentation_plan(plan: Turn):
    """A layout-only delta cannot restart the aggregate behind a projection."""
    if (
        plan.op == "edit"
        and plan.source != "pending"
        and not plan.change.model_fields_set
        and plan.cohort == "inherit"
        and not (plan.positions or plan.subject or plan.subjects or plan.excluded_quotes)
        and plan.ui.mode in ("none", "forbid")
        and plan.view in ("none", "auto")
        and (plan.layout.style != "auto" or plan.layout.speed_unit)
    ):
        return plan.model_copy(update={"op": "reformat"})
    return plan


def process(state, plan: Turn):
    if (plan.op == "reformat" and state.get("previous_reply")
            and turn_state.explanation_anchor(state)
            and not (plan.layout.columns or plan.layout.summary or plan.layout.with_gap)
            and plan.layout.style in ("auto", "sentence", "lines")):
        revision = turn_state.revision_plan(state, plan)
        if revision:
            plan = Turn(**revision["turn"], layout=plan.layout)
    plan = presentation_plan(plan)
    agent = state["agent"]
    lang = state["lang"]
    last = state["last"]
    ledger = list(last.get("snapshots", []))
    # Capability checks have no query or write privileges, even if the
    # planner echoed the arguments of the most recent calculation.
    if plan.ui.mode == "ask" and plan.op != "ui":
        plan = Turn(op="ui", source=plan.source, ui=plan.ui)
    # A veto applies to the UI effect only. A projection remains executable
    # even when the planner encoded it on the cancelled action.
    if (
        plan.op == "ui"
        and plan.ui.mode == "forbid"
        and (plan.layout.style == "value" or plan.layout.columns)
    ):
        plan = Turn(
            op="read",
            source=plan.source,
            layout=plan.layout,
            ui=plan.ui,
            subject=plan.ui.sensor,
            positions=[plan.ui.position] if plan.ui.position else plan.positions,
        )
    pending = last.get("pending_scope")
    excluded = None
    condition = None
    series = None
    start_only = plan.layout.hour_label == "start"
    hourly_window = None
    analysis = None
    projection = turn_state.displayed_comparison(last)
    try:
        if plan.op == "ui" and plan.ui.mode in ("ask", "forbid"):
            if plan.ui.detail == "cancel":
                return _information(
                    plan, "cancel", local(lang, "已取消。", "Cancelled.", "Đã hủy.")
                )
            if plan.ui.target == "dashboard" and plan.ui.detail in ("scope", "target"):
                return _information(
                    plan, "dashboard_scope", turn_state.dashboard_scope(lang)
                )
            if (
                plan.ui.target == "map"
                and plan.ui.mode == "ask"
                and last.get("tool") == "weekly_diagnosis"
            ):
                # An explicit observation date outranks a stale weekly
                # topic. A capability question performs no read or action.
                from engine import dialogue as map_dialogue
                requested = query_scope.extract(state["question"], bind_clock=True)
                if (requested.start and requested.start == requested.end and not requested.issue
                        and not requested.roads and not requested.sensors
                        and not requested.relative and not requested.sensor
                        and (not requested.hours or requested.hours[1] - requested.hours[0] == 1)
                        and not any(state.get("signals", {}).get(k) for k in map_dialogue.READ_BLOCK)):
                    day = requested.start.isoformat()
                    period = f" {requested.hours[0]:02}:00" if requested.hours else ""
                    answer = local(lang,
                        f"{day}{period} 在单日地图的历史范围内，可查看测点小时均速。缺测点显示灰色。",
                        f"The daily map covers {day}{period}. It shows hourly sensor speeds. Missing readings are gray.",
                        f"Bản đồ theo ngày hỗ trợ {day}{period}. Màu xám biểu thị thiếu số liệu tốc độ.")
                    return _information(plan, "daily_map_scope", answer, ui_mode="ask")
                return _weekly_map_info(state, plan)
        raw = turn_state.evidence_scope(state, plan)
        evidence_text = state["question"]
        if plan.op == "reformat":
            evidence_text = query_scope.presentation_text(evidence_text)
            if evidence_text != state["question"]:
                raw = query_scope.extract(evidence_text, bind_clock=True)
        if (
            (plan.op in ("gap", "subtract", "compare", "query", "edit", "reformat", "read", "hours")
             or (plan.ui.target == "map" and plan.ui.mode in ("execute", "ask")))
            and not raw.hours
            and not raw.issue
            and not plan.excluded_quotes
        ):
            # A concrete hour may appear without an explicit metric.
            timed = query_scope.extract(evidence_text, bind_clock=True)
            # A period label alone cannot silently inherit yesterday's hour.
            # Existing explicit ranges and comparison labels are checked below.
            missing_period = (plan.op == "edit" and not plan.change.hours)
            if timed.hours or (timed.issue == "time" and (
                    missing_period or timed.time_issue != "ambiguous"
                    or query_scope.has_clock(state["question"]))):
                raw = raw.model_copy(
                    update={"hours": timed.hours, "issue": timed.issue,
                            "time_issue": timed.time_issue}
                )
        required = view_query(state, plan, raw)
        fresh = required is not None or plan.op in ("query", "edit")
        hourly_request = plan.stat is not None or (plan.op == "read" and plan.view == "weekly_profile")
        if plan.op == "info":
            evidence = {}
            answer = turn_state.information(state, plan, trace=evidence)
            out = _information(plan, plan.info, answer, **evidence)
            if evidence.get("composition"):
                out["synth_via"] = evidence["composition"]
            return out
        if fresh:
            prior = None
            if (
                (plan.op == "edit" or plan.cohort == "selected")
                and plan.source != "pending"
                and not (plan.source == "active" and pending)
            ):
                prior = lookup(state, plan.source)
            selection = None
            if (prior and plan.op == "edit" and plan.source == "active"
                    and projection and projection.get("grain") == "hour"):
                if prior["id"] not in projection["parents"]:
                    raise ValueError("detached series")
                selection = turn_state.series_scope(state, projection)
            # A range endpoint is not a single-day filter. Keep the full
            # user interval for exact window validation in check_bindings.
            if (required is None and plan.change.metric in ("w0", "w1")
                    and raw.start and raw.end and raw.start != raw.end
                    and plan.change.day in (raw.start, raw.end)
                    and plan.change.offset is None):
                plan = plan.model_copy(update={
                    "change": plan.change.model_copy(update={"day": None})
                })
            base, query = (
                ({}, required)
                if required is not None
                else turn_state.bind_edit(plan, prior, pending, selection=selection, hours=raw.hours)
            )
            pending = query.model_dump(mode="json")
            if (
                base
                and query.metric == base.get("metric") == "speed"
                and (
                    query.day.isoformat() != base.get("day")
                    and not raw.hours
                    and not raw.sensor
                )
                and (
                    pending["hours"] != base.get("hours")
                    or (
                        not raw.sensors
                        and plan.cohort == "inherit"
                        and (
                            pending["sensor"] != base.get("sensor")
                            or (base.get("sensors") and not query.sensors)
                        )
                    )
                )
            ):
                raise ValueError("implicit filter loss")
            # Validate every other dimension before looking up evidence
            # that a named member was removed by the completeness filter.
            membership = (
                raw.sensor if query.complete_pairs and not query.sensor else None
            )
            check_bindings(dict(state, scope=raw), query, membership)
            flexible = (
                query.metric != "speed"
                and not raw.site_count
                and (plan.op == "edit" or plan.view == "weekly_rank")
            )
            # A statistic consumes the verified population, not a projection
            # of every hour. A new query owns its own interval and parents.
            if plan.stat:
                if query.metric != "speed" or not (query.sensor or query.group == "network"):
                    raise ValueError("ambiguous hourly subject")
                projection = None
            partitions = () if plan.stat else turn_state.hourly_partition(
                plan, query, prior, raw, inherited=selection is not None and query.metric == "speed"
            )
            if partitions:
                series, ledger = _hourly_snapshots(agent.ds, partitions, prior, ledger)
                snap = ledger[-1]
            else:
                snap = _materialize(agent.ds, query, flexible=flexible)
                ledger = append_snapshot(ledger, snap)
            if membership and membership not in query.sensors:
                excluded = snap["exclusions"].get(membership)
                if not excluded:
                    raise ValueError("sensor")
        elif hourly_request:
            snap = turn_state.hourly_source(state, plan.source)
        elif (plan.op == "reformat" and "source" not in plan.model_fields_set
              and not projection and last.get("tool") == "verified_query"
              and last.get("displayed_result_id")):
            snap = lookup(state, last["displayed_result_id"])
        else:
            # The displayed projection can contain two distinct source cards.
            # Resolve its own lineage below. Explicit active means only the latest query.
            source = plan.source
            if plan.op == "ui" and plan.ui.target == "map" and source in ("faster", "slower"):
                # Bind the same typed reference that was exposed to the planner.
                # No fallback to the active query when the comparison is stale or tied.
                refs, _ = _snapshot_references(last)
                source, = [ref["id"] for ref in refs if ref.get("map_reference") == source]
            snap = lookup(state, "active" if source == "displayed" else source)
            if (
                last.get("pending_scope")
                and plan.source == "active"
                and plan.op == "ui"
            ):
                raise ValueError("pending scope")
        positions = (
            snap["selected"]
            if plan.op == "reformat"
            else plan.positions or snap["selected"]
        )
        subject = plan.subject or (plan.change.sensor if plan.op == "explain" else None)
        if hourly_request:
            subject = subject or raw.sensor
        if plan.op == "explain":
            subject = subject or raw.sensor
            if subject and raw.sensor == subject and not plan.positions:
                excluded = snap.get("exclusions", {}).get(subject)
        if (
            subject
            and not excluded
            and not fresh
            and not (snap["scope"]["complete_pairs"] and plan.op == "read" and not hourly_request)
        ):
            positions = [
                i for i, r in enumerate(snap["rows"], 1) if r["sensor"] == subject
            ]
            if not positions or (plan.positions and positions != plan.positions):
                raise ValueError("missing subject")
        if plan.subjects and not fresh and not plan.other:
            by_id = {r["sensor"]: i for i, r in enumerate(snap["rows"], 1)}
            if not all(sensor in by_id for sensor in plan.subjects):
                raise ValueError("unknown subject")
            positions = [by_id[sensor] for sensor in plan.subjects]
        if plan.extreme:
            metric = snap["scope"]["metric"]
            pool = (
                positions
                if plan.subjects or plan.positions
                else range(1, len(snap["rows"]) + 1)
            )
            candidates = select(snap, pool)
            reduce_value = max if plan.extreme == "max" else min
            best = reduce_value(row[metric] for row in candidates)
            positions = [i for i, row in zip(pool, candidates) if row[metric] == best]
        rows = select(snap, positions)
        scope = snap["scope"]
        metric = scope["metric"]
        weekly_peak = False
        if hourly_request:
            population = turn_state.hour_population(state, plan, raw, snap, rows, projection)
            if metric != "speed":
                if plan.op == "hours" and (plan.stat != "max" or metric == "w0"):
                    raise ValueError("unsupported weekly statistic")
                weekly_peak = True
                plan = plan.model_copy(update={"op": "read", "stat": None,
                    "view": "none" if plan.view == "none" else "weekly_profile"})
        profile_replay = bool(plan.op == "reformat" and snap.get("profile")
                              and (not plan.layout.columns or "hours" in plan.layout.columns))
        showing_profile = profile_replay or weekly_peak or (
            plan.op in ("read", "query", "edit") and plan.view == "weekly_profile"
        )
        if showing_profile and metric == "speed":
            raise ValueError("weekly profile requires weekly data")
        plan = bound_layout(plan, state["question"], metric)
        if (
            (fresh or excluded)
            and scope["complete_pairs"]
            and plan.layout.style in ("auto", "table")
            and not plan.layout.columns
            and not plan.layout.labels
        ):
            # The default projection includes the evidence for the filter.
            # Explicit column selections and scalar outputs take precedence.
            layout = plan.layout.model_copy(
                update={"columns": ["sensor", metric, "pairs"]}
            )
            plan = plan.model_copy(update={"layout": layout})
        replay = (plan.op == "reformat" and projection
                  and (plan.source == "displayed" or "source" not in plan.model_fields_set)
                  and not plan.subject)
        if series:
            scope = query.model_dump(mode="json")
        elif replay and projection.get("grain") == "hour":
            scope = turn_state.series_scope(state, projection)
            if plan.layout.grain == "window":
                raise ValueError("window mean requires a query")
        if not fresh and plan.op in ("read", "reformat", "ui", "explain"):
            if raw.sensors and set(raw.sensors) != {
                r["sensor"] for r in (candidates if plan.extreme else rows)
            }:
                raise ValueError("stale sensor set")
            if raw.start and (
                raw.start != raw.end or scope["day"] != raw.start.isoformat()
            ):
                raise ValueError("stale day")
            # A reformat of a stored comparison may name its two time
            # windows. It does not need a third concrete time filter.
            if raw.issue and not (
                replay and raw.time_issue == "ambiguous" and not query_scope.has_clock(state["question"])
            ):
                raise ValueError("unresolved constraints")
            if raw.hours and list(raw.hours) != scope["hours"]:
                raise ValueError("stale hours")
            if raw.weekdays and set(raw.weekdays) != set(scope["weekdays"]):
                raise ValueError("stale weekdays")
            if (
                raw.sensor
                and plan.op != "ui"
                and not excluded
                and not any(r["sensor"] == raw.sensor for r in rows)
            ):
                raise ValueError("stale sensor")
        parents = [snap["id"]]
        scopes = [scope] * len(rows)
        actions = []
        if series:
            parents = [s["id"] for s in series]
            scopes = [s["scope"] for s in series]
            rows = [s["rows"][0] for s in series]
            hourly_window = list(query.hours or (0, 24))
            if (plan.layout.grain is None and not plan.layout.labels
                    and "hour_label" not in plan.layout.model_fields_set):
                start_only = True
            answer = turn_view.project(rows, metric, plan.layout, lang, start_only=start_only)
        elif replay:
            parents = projection["parents"]
            sources = [lookup(state, ref) for ref in parents]
            scopes = [s["scope"] for s in sources]
            metric = scopes[0]["metric"]
            if projection.get("grain") != "hour":
                scope = scopes[0]
                if raw.hours and any(not turn_state.matches_period(raw, x) for x in scopes):
                    raise ValueError("changed comparison hours")
            rows = projection["items"]
            if (len(rows) != len(sources) or len(set(parents)) != len(parents)
                    or projection.get("compared_scopes", scopes) != scopes
                    or any(r not in s["rows"] for r, s in zip(rows, sources))):
                raise ValueError("stale projection")
            if raw.start and any(s["day"] != raw.start.isoformat() for s in scopes):
                raise ValueError("changed comparison date")
            if projection.get("grain") == "hour":
                hourly_window = projection["window"]
                if "hour_label" not in plan.layout.model_fields_set:
                    start_only = projection.get("hour_label") == "start"
            answer = turn_view.project(rows, metric, plan.layout, lang, start_only=start_only)
        elif plan.stat:
            if plan.stat == "spread" and plan.ui.mode == "execute":
                raise ValueError("two hourly targets")
            if plan.source == "active" and projection and projection.get("grain") == "hour":
                parents = projection["parents"]
            extrema, ledger = _extrema(agent.ds, population, plan.stat, parents, ledger)
            fresh = True
            snap = extrema[-1]
            analysis = snap["hourly_analysis"]
            scope = snap["scope"] if len(extrema) == 1 else analysis["scope"]
            rows = [s["rows"][0] for s in extrema]
            scopes = [s["scope"] for s in extrema]
            parents = [s["id"] for s in extrema]
            positions = [1]
            answer = turn_view.project(rows, metric, plan.layout, lang)
            if plan.stat == "spread":
                answer = turn_view.gap(*rows, metric, plan.layout, lang)
        elif showing_profile:
            # The profile renderer owns these columns. A weekly aggregate
            # cannot validate or format a derived hourly field.
            answer = ""
            ledger = [dict(s, selected=positions) if s["id"] == snap["id"] else s for s in ledger]
        elif plan.op == "ui":
            answer = ""
        elif plan.op == "explain" and excluded:
            answer = (
                turn_view.explain(excluded, lang, plan.focus, speed_unit=plan.layout.speed_unit)
                if plan.focus == "missing_slots"
                else turn_view.project(rows, metric, plan.layout, lang)
            )
        elif plan.op == "explain":
            answer = turn_view.explain(rows[0], lang, plan.focus, speed_unit=plan.layout.speed_unit)
            ledger = [
                dict(s, selected=positions[:1]) if s["id"] == snap["id"] else s
                for s in ledger
            ]
        elif plan.op in ("gap", "subtract", "compare"):
            if plan.other or plan.compare_offset:
                if plan.compare_offset:
                    from engine.turn_plan import Change

                    if len(rows) != 1 or not scope["day"] or not scope["sensor"]:
                        raise ValueError(
                            "relative comparison needs a single dated sensor"
                        )
                    derived = Change(offset=plan.compare_offset).resolve(scope)
                    # Validate the planned period before querying an adjacent day.
                    turn_state.check_operands(
                        raw, [scope, derived.model_dump(mode="json")], rows
                    )
                    other = verified_query.execute(agent.ds, derived)
                    other.update(id=uuid4().hex[:16], selected=[1])
                    # The derived observation is a comparison operand. Keep
                    # the original active result at the end of the ledger.
                    ledger = append_snapshot(ledger, other)
                    if ledger[-2]["id"] == snap["id"]:
                        ledger[-2:] = [other, snap]
                else:
                    other = lookup(state, plan.other)
                if other["id"] == snap["id"]:
                    raise ValueError("same result")
                if metric != other["scope"]["metric"]:
                    raise ValueError("different metrics")
                parents.append(other["id"])
                scopes = [scope, other["scope"]]
                rows = [rows[0], select(other, other["selected"])[0]]
                turn_state.check_operands(raw, scopes, rows)
                # Multiple dates for a time window are distinct observations.
                # A reference to a period alone cannot choose between them.
                if (
                    metric == "speed"
                    and scope["sensor"]
                    and scope["sensor"] == other["scope"]["sensor"]
                    and scope["day"] != other["scope"]["day"]
                    and scope["hours"] != other["scope"]["hours"]
                    and not raw.start
                    and not raw.relative
                ):
                    for row, source in zip(rows, scopes):
                        dates = sorted(
                            {
                                s["scope"]["day"]
                                for s in ledger
                                if s["version"] == snap["version"]
                                and s["dataset"] == snap["dataset"]
                                and all(
                                    s["scope"][k] == source[k]
                                    for k in ("sensor", "metric", "hours")
                                )
                            }
                        )
                        if len(dates) > 1:
                            out = fail(state, "ambiguous_period", pending)
                            choices = " / ".join(dates)
                            out["answer"] = local(
                                lang,
                                f"{row['hours']} 要用哪一天的数据？{choices}",
                                f"Which date for {row['hours']}? {choices}",
                                f"Dùng ngày nào cho {row['hours']}? {choices}",
                            )
                            out["trace"].update(
                                source_result_ids=parents,
                                intent_plan=plan.model_dump(
                                    mode="json", exclude_unset=True
                                ),
                            )
                            return out
            if len(rows) != 2:
                raise ValueError("need two references")
            if len(parents) == 1:
                turn_state.check_operands(raw, scopes, rows)
                ledger = [
                    dict(s, selected=positions) if s["id"] == snap["id"] else s
                    for s in ledger
                ]
            answer = (
                turn_view.gap(
                    *rows, metric, plan.layout, lang, signed=plan.op == "subtract"
                )
                if plan.op in ("gap", "subtract")
                else turn_view.project(rows, metric, plan.layout, lang)
            )
        else:
            layout = plan.layout
            if plan.op == "reformat" and not layout.columns and snap.get("columns"):
                layout = layout.model_copy(update={"columns": snap["columns"]})
            # A single value cannot identify an entry in a multi-sensor ranking.
            # Keep the row key unless the user explicitly requests a scalar.
            if (
                plan.op == "read"
                and snap["cohort"] > 1
                and len(rows) == 1
                and layout.style == "value"
                and layout.columns in ([], [metric])
                and not (layout.value_quote and layout.value_quote in state["question"])
            ):
                layout = layout.model_copy(
                    update={"columns": ["sensor", metric], "labels": []}
                )
            answer = turn_view.project(rows, metric, layout, lang)
            ledger = [
                dict(s, selected=positions, columns=layout.columns)
                if s["id"] == snap["id"]
                else s
                for s in ledger
            ]
        if not fresh and not showing_profile and plan.layout.grain == "hour" and any(
            s["metric"] != "speed" or not s.get("hours")
            or s["hours"][1] != s["hours"][0] + 1 for s in scopes
        ):
            raise ValueError("hourly data unavailable in this projection")
        if not showing_profile and plan.layout.sort_by and plan.op not in ("gap", "subtract", "ui"):
            key = {"value": (metric,), "sensor": ("sensor",), "time": ("day", "hours")}[
                plan.layout.sort_by
            ]
            if len(rows) != len(scopes) or any(
                row.get(k) is None for row in rows for k in key
            ):
                raise ValueError("unsupported sort field")
            ix = sorted(range(len(rows)), key=lambda i: tuple(rows[i][k] for k in key))
            rows = [rows[i] for i in ix]
            scopes = [scopes[i] for i in ix]
            if len(parents) == len(ix):
                parents = [parents[i] for i in ix]
            elif len(parents) == 1 and len(positions) == len(ix):
                positions = [positions[i] for i in ix]
                ledger = [
                    dict(s, selected=positions) if s["id"] == snap["id"] else s
                    for s in ledger
                ]
            answer = turn_view.project(rows, metric, plan.layout, lang, start_only=start_only)
        if not showing_profile and plan.layout.style == "sentence" and plan.op in (
            "query",
            "edit",
            "read",
            "compare",
            "reformat",
        ):
            answer = turn_view.narrative(state, rows, scopes, metric, plan.layout)
        if (
            plan.layout.summary
            and len(rows) == 2
            and (plan.layout.style != "sentence" or plan.layout.with_gap or fresh)
        ):
            answer += "\n" + turn_view.comparison(rows, metric, plan.layout, lang)
        if (
            fresh
            and plan.op == "edit"
            and (plan.layout.summary or plan.layout.with_gap)
            and len(rows) == 1
            and prior
            and metric == "speed"
        ):
            # An edit can also request a comparison with the value it replaces.
            # The active observation remains the new query after comparison.
            previous = select(prior, prior["selected"])
            if (
                len(previous) != 1
                or prior["scope"]["metric"] != metric
                or rows[0].get("sensor") != previous[0].get("sensor")
            ):
                raise ValueError("ambiguous comparison parent")
            if scope == prior["scope"]:
                raise ValueError("unchanged scope")
            parents.append(prior["id"])
            scopes.append(prior["scope"])
            rows = [rows[0], previous[0]]
            # Distinguish the operands even for a compact value layout. The
            # prior observation may be later than the edited one.
            changed = [k for k in ("day", "hours") if rows[0].get(k) != rows[1].get(k)]
            if not changed:
                raise ValueError("unqualified comparison")
            labels = [" ".join(row[k] for k in changed) for row in rows]
            digits = plan.layout.digits if plan.layout.digits is not None else 2
            gap = turn_view.gap(*rows, metric, plan.layout.model_copy(update={
                "style": "sentence", "digits": digits, "with_unit": False,
            }), lang)
            if rows[0][metric] == rows[1][metric]:
                relation = local(lang, "与 {} 相同", "equal to {}", "bằng {}")
            else:
                faster = rows[0][metric] > rows[1][metric]
                if plan.layout.summary and faster != (plan.layout.summary == "higher"):
                    labels.reverse()
                    faster = not faster
                relation = (
                    local(lang, "比 {} 更快", "faster than {}", "nhanh hơn {}")
                    if faster else local(lang, "比 {} 更慢", "slower than {}", "chậm hơn {}")
                )
            answer += f"\n{labels[0]} {relation.format(labels[1])} · {gap}"
        if plan.layout.check_tie:
            if len(rows) != 2:
                raise ValueError("need two ranks")
            tied = rows[0][metric] == rows[1][metric]
            answer += "\n\n" + (
                local(lang, "原始值并列。", "Exactly tied.", "Bằng nhau.")
                if tied
                else local(
                    lang, "原始值不同。", "Not exactly tied.", "Giá trị gốc khác nhau."
                )
            )
            if plan.layout.boolean_only:
                answer = (
                    local(lang, "是", "Yes", "Có")
                    if tied
                    else local(lang, "不是", "No", "Không")
                )
        if excluded:
            answer += (
                f"\n\n{excluded['sensor']} · {excluded['pairs']}/{excluded['possible']} · "
                + local(lang, "已排除", "Excluded", "Đã loại")
            )
        # A projection reads the bound snapshot. It never changes the set
        # of sensors that a subsequent ranking/filter edit applies to.
        detail = None
        if showing_profile:
            from engine.visualizations.weekly import weekly_profile
            from engine.visualizations import profile_text

            if len(rows) != 1:
                raise ValueError("one sensor required")
            if profile_replay:
                if snap["profile"]["summary"]["sensor"] != rows[0]["sensor"]:
                    raise ValueError("detached weekly profile")
                profile_data = snap["profile"]
            else:
                detail = profile_data = weekly_profile(agent.ds, rows[0]["sensor"], scope)
            answer = profile_text(profile_data, lang, plan.layout.style, layout=plan.layout)
        if detail:
            profile = dict(
                summary=detail["summary"],
                datasets={"hourly": detail["datasets"]["hourly"]},
            )
            ledger = [
                dict(s, profile=profile) if s["id"] == snap["id"] else s for s in ledger
            ]
        elif not showing_profile and plan.op in ("explain", "read", "reformat") and snap.get("profile"):
            ledger = [
                {k: v for k, v in s.items() if k != "profile"}
                if s["id"] == snap["id"]
                else s
                for s in ledger
            ]
        body = answer
        if plan.ui.mode in ("execute", "ask", "forbid") and (
            plan.op == "ui" or plan.ui.mode == "execute"
        ):
            try:
                action = target(plan.ui, snap, positions)
                if raw.sensor and action.get("sensor_id") != raw.sensor:
                    raise ValueError("unbound sensor")
                if action["type"] == "open_dashboard" and raw.hours:
                    raise ValueError("dashboard cannot filter by hour")
            except ValueError:
                if plan.ui.mode == "execute" and not fresh:
                    raise
                action = None
            if plan.ui.condition:
                if not action or not action.get("sensor_id"):
                    raise ValueError("no target for threshold")
                record = next(
                    r for r in snap["rows"] if r["sensor"] == action["sensor_id"]
                )
                condition = dict(
                    **plan.ui.condition.model_dump(),
                    speed=record["speed"],
                    sensor=record["sensor"],
                    met=plan.ui.condition.evaluate(record["speed"]),
                )
            if condition and not condition["met"]:
                msg = (
                    local(lang, "无需打开地图。", "No", "Không")
                    if plan.ui.otherwise == "no"
                    else local(
                        lang,
                        "无需打开地图。",
                        "No need to open the map.",
                        "Không cần mở bản đồ.",
                    )
                )
            elif plan.ui.mode == "execute" and action:
                action.update(result_id=snap["id"], action_id=uuid4().hex)
                actions.append(action)
                msg = local(
                    lang,
                    "正在打开所选视图。",
                    "Opening the requested view.",
                    "Đang mở chế độ xem.",
                )
                if action["type"] == "open_dashboard":
                    msg = (
                        local(
                            lang,
                            "打开全网全天看板",
                            "Opening daily network dashboard",
                            "Mở bảng tổng hợp cả ngày toàn mạng",
                        )
                        + " · "
                        + action["date"]
                    )
                if action.get("projection") == "location":
                    msg = local(
                        lang,
                        "地图仅定位测点，展示逐小时速度。",
                        "Location only. The map shows hourly speeds.",
                        "Chỉ định vị. Bản đồ hiển thị tốc độ từng giờ.",
                    )
                if action.get("projection") == "hour" and not action.get("sensor_id"):
                    msg = f"{action['date']} {action['hour']:02}:00 · " + local(
                        lang,
                        "打开全网单日地图，突出显示该小时均速最低的测点。",
                        "Opening the network map with the slowest sensors for this hour highlighted.",
                        "Mở bản đồ toàn mạng, đánh dấu cảm biến có tốc độ trung bình thấp nhất trong giờ này.",
                    )
            else:
                msg = (
                    local(lang, "能", "Yes", "Có")
                    if action
                    else local(lang, "不能", "No", "Không")
                )
                if action and plan.ui.detail == "target":
                    msg = " · ".join(
                        x
                        for x in [
                            msg,
                            action["date"],
                            rows[0].get("hours"),
                            action.get("sensor_id"),
                        ]
                        if x
                    )
            answer = (answer + "\n\n" + msg).strip()
        if plan.layout.max_chars and len(answer) > plan.layout.max_chars:
            compact = " ".join(r["sensor"] or "" for r in rows).strip()
            if (
                len(compact) > plan.layout.max_chars
                or (metric == "speed" and (plan.layout.speed_unit or plan.layout.with_unit))
                or hourly_window or detail or profile_replay or (plan.layout.columns and plan.layout.columns != ["sensor"])
                or not compact
                or plan.op not in ("read", "reformat", "query", "edit")
            ):
                raise ValueError("character budget")
            answer = compact
        if not answer:
            raise ValueError("empty projection")
    except (ValueError, OverflowError) as exc:
        out = fail(
            state, "unsupported_scope" if len(str(exc)) > 64 else str(exc), pending
        )
        out["trace"]["intent_plan"] = plan.model_dump(mode="json", exclude_unset=True)
        return out
    result = {
        "kind": "verified_view",
        "scope": scope,
        "items": rows,
        "parents": parents,
        "compared_scopes": scopes if len(parents) > 1 else [],
        "eligible": snap["cohort"],
        "format": plan.layout.style,
        "selected": positions,
        **({"hourly_analysis": analysis} if analysis else {}),
        **({"profile_summary": profile_data["summary"]} if showing_profile else {}),
        **({"grain": "hour", "window": hourly_window,
            "hour_label": "start" if start_only else "range"} if hourly_window else {}),
        **({"excluded": excluded} if excluded else {}),
    }
    if (
        fresh
        and metric == "speed"
        and len(rows) == 1
        and (scope.get("sensor") or scope["group"] == "network")
    ):
        # Retain the public observation fields for existing clients. Never
        # summarize a ranking as the mean of one station.
        row = rows[0]
        result.update(
            date=row["day"],
            hours_filter=scope["hours"],
            sensor_id=row["sensor"],
            n_valid=row["count"],
            mean_mph=row["speed"],
        )
    tool = "verified_query" if fresh else "general"
    if fresh:
        agent._fire_exec(result, tool, state["question"])
    return {
        "answer": answer,
        "tool": tool,
        "result_id": snap["id"],
        "via": "structured-turn",
        "_data_answer": body,
        "_projection_data": detail,
        "synth_via": "verified-facts",
        "actions": actions,
        "result": result,
        "_snapshots": ledger,
        "planner_status": "ok",
        "tool_status": "ok",
        "synthesis_status": "ok",
        "trace": {
            "intent_plan": plan.model_dump(mode="json", exclude_unset=True),
            "query_executed": fresh or bool(detail) or bool(plan.compare_offset),
            **({"hourly_analysis": analysis} if analysis else {}),
            "condition": condition,
            "source_result_ids": parents,
            "applied_scope": scope,
            "ui_mode": plan.ui.mode,
            "source_scopes": scopes if len(parents) > 1 else [scope],
            "tool": tool,
            "verified_projection": True,
        },
    }
