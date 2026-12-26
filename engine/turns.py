"""Execute structured turns on session-owned data, independently of presentation."""

import json
from math import isfinite
from uuid import uuid4

from engine import turn_view, verified_query
from engine.turn_plan import Query, Turn
from engine.turn_view import local


def append_snapshot(saved, snap):
    """Keep the first query and up to seven recent, distinct result IDs."""
    prior = [s for s in saved if s["id"] != snap["id"]]
    return prior[:1] + (prior[1:] + [snap])[-7:]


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


def context(last):
    saved = last.get("snapshots", [])
    if not saved and not last.get("pending_scope"):
        return ""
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
            "columns": s.get("columns"),
            "sensors": [r["sensor"] for r in s["rows"][:5]],
        }
        for i, s in enumerate(saved)
    ]
    return (
        "可用查询引用（最后一个是active），只读："
        + json.dumps(
            {
                "snapshots": refs,
                "last_comparison": (last.get("projection") or {}).get("parents"),
                "pending": last.get("pending_scope"),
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
    return {
        "tool": "general",
        "via": "constraint",
        "synth_via": "deterministic",
        "answer": text,
        "actions": [],
        "result": {"kind": "constraint_error", "needs_user": True},
        "trace": {"constraint_error": reason, "query_executed": False},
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
        raise ValueError("cannot substitute a weekly indicator for dated data")
    if raw.hours and tuple(raw.hours) != scope.hours:
        raise ValueError("hours")
    if raw.sensor and raw.sensor not in (scope.sensor, excluded):
        raise ValueError("sensor")
    if raw.weekdays and set(scope.weekdays) != set(raw.weekdays):
        raise ValueError("weekdays")
    if raw.roads or raw.issue in ("subject", "filter", "time", "date"):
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


def target(ui, snap, chosen):
    scope = snap["scope"]
    if scope["metric"] != "speed":
        raise ValueError("no daily layer")
    day = scope["day"]
    if ui.target == "dashboard":
        if ui.sensor or ui.position or (ui.day and ui.day.isoformat() != day):
            raise ValueError("dashboard is network daily")
        return {"type": "open_dashboard", "date": day}
    if ui.day and ui.day.isoformat() != day:
        raise ValueError("map date mismatch")
    if scope["group"] == "network" and not scope["sensor"]:
        if ui.sensor or ui.position or scope["hours"]:
            raise ValueError("network map needs a whole day")
        return dict(
            type="open_map", tool="observed_speed", date=day, projection="daily"
        )
    position = ui.position or chosen[0]
    if position > len(snap["rows"]):
        raise ValueError("missing position")
    row = snap["rows"][position - 1]
    if ui.sensor and not ui.position:
        row = next((r for r in snap["rows"] if r["sensor"] == ui.sensor), None)
    if not row or not row["sensor"] or ui.sensor and ui.sensor != row["sensor"]:
        raise ValueError("missing sensor")
    hours = scope["hours"]
    if hours and hours[1] - hours[0] != 1:
        raise ValueError("map needs one hour")
    return {
        "type": "open_map",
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


def process(state, plan: Turn):
    agent = state["agent"]
    lang = state["lang"]
    last = state["last"]
    ledger = list(last.get("snapshots", []))
    # Capability checks have no query or write privileges, even if the
    # planner echoed the arguments of the most recent calculation.
    if plan.ui.mode == "ask" and plan.op != "ui":
        plan = Turn(op="ui", source=plan.source, ui=plan.ui)
    fresh = plan.op in ("query", "edit")
    pending = last.get("pending_scope")
    excluded = None
    raw = state["scope"]
    try:
        if fresh:
            base = None
            if plan.op == "edit":
                if plan.source == "active" and pending:
                    raise ValueError("pending scope needs an explicit reference")
                if plan.source == "pending":
                    base = last.get("pending_scope")
                    if not base:
                        raise ValueError("no pending query")
                else:
                    base = lookup(state, plan.source)["scope"]
            pending = {
                **(base or {}),
                **plan.change.model_dump(mode="json", exclude_unset=True),
            }
            query = plan.change.resolve(base)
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
                    or pending["sensor"] != base.get("sensor")
                )
            ):
                raise ValueError("implicit filter loss")
            if query.complete_pairs and raw.sensor and not query.sensor:
                # An exclusion must be proved against an identical unfiltered cohort.
                scope_keys = ("metric", "hours", "weekdays")
                for prior in reversed(ledger):
                    if any(prior["scope"][k] != pending[k] for k in scope_keys):
                        continue
                    excluded = next(
                        (
                            r
                            for r in prior["rows"]
                            if r["sensor"] == raw.sensor and r["pairs"] < r["possible"]
                        ),
                        None,
                    )
                    if excluded:
                        break
            check_bindings(state, query, excluded and excluded["sensor"])
            snap = verified_query.execute(agent.ds, query)
            snap.update(id=uuid4().hex[:16], selected=list(range(1, query.limit + 1)))
            ledger = append_snapshot(ledger, snap)
        else:
            # The displayed projection can contain two distinct source cards.
            # Resolve its own lineage below. Explicit active means only the latest query.
            snap = lookup(
                state, "active" if plan.source == "displayed" else plan.source
            )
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
        if plan.op == "explain":
            subject = subject or raw.sensor
        if (
            subject
            and not fresh
            and not (snap["scope"]["complete_pairs"] and plan.op == "read")
        ):
            positions = [
                i for i, r in enumerate(snap["rows"], 1) if r["sensor"] == subject
            ]
            if not positions or (plan.positions and positions != plan.positions):
                raise ValueError("missing subject")
        if plan.subjects:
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
        if not fresh and plan.op in ("read", "reformat", "ui", "explain"):
            if raw.start and (
                raw.start != raw.end or scope["day"] != raw.start.isoformat()
            ):
                raise ValueError("stale day")
            if raw.hours and list(raw.hours) != scope["hours"]:
                raise ValueError("stale hours")
            if raw.weekdays and set(raw.weekdays) != set(scope["weekdays"]):
                raise ValueError("stale weekdays")
            if (
                raw.sensor
                and plan.op != "ui"
                and not any(r["sensor"] == raw.sensor for r in rows)
            ):
                raise ValueError("stale sensor")
        parents = [snap["id"]]
        scopes = [scope] * len(rows)
        actions = []
        projection = last.get("projection")
        if (
            plan.op == "reformat"
            and projection
            and (plan.source == "displayed" or "source" not in plan.model_fields_set)
            and not plan.subject
        ):
            parents = projection["parents"]
            scopes = [lookup(state, ref)["scope"] for ref in parents]
            metric = scopes[0]["metric"]
            scope = scopes[0]
            rows = projection["items"]
            if raw.start and any(s["day"] != raw.start.isoformat() for s in scopes):
                raise ValueError("changed comparison date")
            answer = turn_view.project(rows, metric, plan.layout, lang)
        elif plan.op == "hours":
            if (
                raw.start
                and raw.start.isoformat() != scope["day"]
                or raw.sensor
                and raw.sensor != scope["sensor"]
                or raw.hours
            ):
                raise ValueError("changed hourly scope")
            rows = verified_query.hourly(scope, plan.stat)
            answer = turn_view.project(rows, metric, plan.layout, lang)
            if plan.stat == "spread":
                answer = turn_view.gap(*rows, metric, plan.layout, lang)
        elif plan.op == "ui":
            answer = ""
        elif plan.op == "explain":
            answer = turn_view.explain(rows[0], lang)
            ledger = [
                dict(s, selected=positions[:1]) if s["id"] == snap["id"] else s
                for s in ledger
            ]
        elif plan.op in ("gap", "compare"):
            if plan.other:
                other = lookup(state, plan.other)
                if other["id"] == snap["id"]:
                    raise ValueError("same result")
                if metric != other["scope"]["metric"]:
                    raise ValueError("different metrics")
                parents.append(other["id"])
                scopes = [scope, other["scope"]]
                rows = [rows[0], select(other, other["selected"])[0]]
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
            answer = (
                turn_view.gap(*rows, metric, plan.layout, lang)
                if plan.op == "gap"
                else turn_view.project(rows, metric, plan.layout, lang)
            )
        else:
            layout = plan.layout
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
        if plan.layout.style == "sentence" and plan.op in (
            "query",
            "edit",
            "read",
            "compare",
            "reformat",
        ):
            answer = turn_view.narrative(state, rows, scopes, metric, plan.layout)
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
        if excluded:
            answer += (
                f"\n\n{excluded['sensor']} · {excluded['pairs']}/{excluded['possible']} · "
                + local(lang, "已排除", "Excluded", "Đã loại")
            )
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
            if plan.ui.mode == "execute" and action:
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
            else:
                msg = (
                    local(lang, "能", "Yes", "Có")
                    if action
                    else local(lang, "不能", "No", "Không")
                )
            answer = (answer + "\n\n" + msg).strip()
        if plan.layout.max_chars and len(answer) > plan.layout.max_chars:
            compact = " ".join(r["sensor"] or "" for r in rows).strip()
            if (
                len(compact) > plan.layout.max_chars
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
    }
    tool = "verified_query" if fresh else "general"
    if fresh:
        agent._fire_exec(result, tool, state["question"])
    return {
        "answer": answer,
        "tool": tool,
        "result_id": snap["id"],
        "via": "structured-turn",
        "_data_answer": body,
        "synth_via": "verified-facts",
        "actions": actions,
        "result": result,
        "_snapshots": ledger,
        "planner_status": "ok",
        "tool_status": "ok",
        "synthesis_status": "ok",
        "trace": {
            "intent_plan": plan.model_dump(mode="json", exclude_unset=True),
            "query_executed": fresh or plan.op == "hours",
            "source_result_ids": parents,
            "applied_scope": scope,
            "ui_mode": plan.ui.mode,
            "source_scopes": scopes if len(parents) > 1 else [scope],
            "tool": tool,
            "verified_projection": True,
        },
    }
