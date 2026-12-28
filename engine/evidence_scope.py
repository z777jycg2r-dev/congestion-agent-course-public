"""A pinned cohort is distinct from the qualified roads in a new ranking."""

from dataclasses import dataclass
from decimal import Decimal
from functools import partial

from engine import road_state, road_delivery
from engine.weekly_diagnosis import _daily, _paired_hours, _summary, road_cohort
from engine.turn_view import local
from engine.weekly_diagnosis import _calendar, _stats


def audit(parent, plan, lang):
    ctx = parent["road_context"]
    displayed = [r["name"] for r in parent.get("items", [])]
    if plan.reference != "active":
        history = parent.get("road_history") or []
        if not history:
            raise ValueError("missing historical scope")
        ctx = history[0 if plan.reference == "original" else -1]
        if ctx.get("schema") != road_state.VERSION:
            raise ValueError("incompatible historical scope")
        displayed = [r["name"] for r in ctx.get("displayed", [])]
    # Historical ordinals refer to the checkpoint's ranking window, not a
    # transient inspection that happened to be open when it was archived.
    reference = ctx.get("audit", {}) if plan.reference == "active" else {}
    if reference and reference.get("revision", parent.get("road_revision")) != parent.get("road_revision"):
        raise road_state.Unavailable("missing_parent")
    rows = road_cohort(parent)
    selected = (
        plan.names or reference.get("roads") or displayed
    )
    names = ctx["names"]
    if plan.ranks or plan.limit:
        positions = plan.ranks or range(1, plan.limit + 1)
        if any(i > len(names) for i in positions):
            raise ValueError("rank")
        selected = [names[i - 1] for i in positions]
    if not selected or set(selected) - set(rows) or len(selected) > 17:
        raise ValueError("cohort")
    child = None
    if reference and set(selected) <= set(reference["roads"]):
        # Validate inherited observations against the same parent as a later
        # inspection, even when the new request replaces part of the slice.
        child, _ = road_state._inspection_window(parent, reference, selected)
    window = _audit_window(ctx, child, plan)
    cached = _project_days(parent, window, rows, selected)
    if not cached and plan.snapshot_only:
        raise road_state.Unavailable("snapshot")
    calendar, items = cached or _measure(parent, window, rows, selected)
    state = dict(roads=list(selected), revision=parent["road_revision"],
                 parent_window=road_state.Window.load(ctx).fields(),
                 **window.fields(), observations={
        row["name"]: {k: row[k] for k in ("days_total", "days_down", "pairs", "expected_pairs",
                                         "previous","current","drop","coverage")}
        for row in items
    })
    output = dict(kind="road_audit", items=items, scope=state, calendar=calendar,
                  origin="snapshot" if cached else "measurement")
    rules = plan.delivery
    answer = _render(rules, window, calendar, items, lang, plan)
    # Only an identical calendar can use the ranking's eligibility evidence.
    # A day pair and an hour across two weeks are different measurements.
    if (plan.requirements and rules.form == "text" and not rules.fields
            and window.hours[1] - window.hours[0] == 1
            and calendar["current_dates"] == parent["current_dates"]
            and calendar["previous_dates"] == parent["previous_dates"]):
        evidence = dict(parent, items=[rows[r["name"]] for r in items])
        detail = road_delivery.hour_detail(evidence, window.hours, rules.model_copy(update={"cite":False}), lang)
        if detail and road_delivery.fits(answer + "\n" + detail, rules):
            answer += "\n" + detail
    return output, answer


def _audit_window(ctx, child, plan):
    """The ranking bounds an edit. The prior slice only supplies defaults."""
    ranking = road_state.Window.load(ctx)
    edited = ranking.apply(plan)
    if child is None:
        return edited
    # An explicit empty mask is an edit too. Never infer a calendar reset
    # from a new hour, a repeated road name or a requested output field.
    calendar = (edited if any(getattr(plan, k) is not None for k in road_state.CALENDAR)
                else child)
    return road_state.Window(plan.hours or child.hours, calendar.weekdays,
                             calendar.exclude_dates, calendar.include_dates)


def _render(rules, window, calendar, items, lang, plan=None):
    t = partial(local, lang)
    a, b = window.hours
    period = ", ".join(
        x + " → " + y
        for x, y in zip(calendar["previous_dates"], calendar["current_dates"])
    )
    if rules.fields:
        return _fields(rules, items, lang, period, f"{a:02}:00–{b:02}:00")
    detail = getattr(plan, "audit_detail", None)
    compact = (detail is not None or rules.sentences == 1 or rules.lines == 1 or rules.form == "line"
               or getattr(plan, "style", None) == "brief")
    if (compact and rules.form != "table" and len(calendar["current_dates"]) == 1
            and all(row["pairs"] for row in items)):
        parts = [period, f"{a:02}:00–{b:02}:00"]
        for row in items:
            parts.append(f"{row['name']} {row['previous']:.2f} → {row['current']:.2f} mph")
            if detail == "sites":
                parts.append(", ".join(row["sensors"]))
            elif detail == "change":
                delta = row["drop"]
                direction = (t("变慢", "slower", "chậm hơn") if delta > 0 else
                             t("变快", "faster", "nhanh hơn") if delta < 0 else
                             t("持平", "unchanged", "không đổi"))
                parts.append(f"{direction} {abs(delta):.2f} mph")
        text = " · ".join(parts)
        if road_delivery.fits(text, rules):
            return text
    lines = [f"{period} · {a:02}:00–{b:02}:00", ""]
    if rules.form == "text":

        def describe(row):
            prefix = f"{row['name']} · {row['pairs']}/{row['expected_pairs']}"
            if not row["pairs"]:
                return (
                    prefix
                    + " · "
                    + t(
                        "没有有效配对，均速和降速均不可计算。",
                        "No valid pairs. Means and loss are undefined.",
                        "Không có cặp hợp lệ, không tính được tốc độ và mức giảm.",
                    )
                )
            sign = (
                t("变慢", "slower", "chậm hơn")
                if row["drop"] > 0
                else t("变快", "faster", "nhanh hơn")
                if row["drop"] < 0
                else t("持平", "unchanged", "không đổi")
            )
            return (
                prefix
                + f" · {row['previous']:.4f} → {row['current']:.4f} mph"
                + f" · {sign} {abs(row['drop']):.4f} mph · "
                + ", ".join(row["sensors"])
            )

        lines.extend(describe(row) for row in items)
    else:
        grid = road_delivery.audit_table({"items": items}, lang)
        if rules.form == "table":
            lines = [grid]
        else:
            lines.append(grid)
    if not any(row["pairs"] for row in items) and rules.form != "table":
        lines.extend(
            [
                "",
                t(
                    "两侧同一测点在同一小时各需至少 10/12 条有效读数。与本次零配对冲突的计数应撤回。",
                    "Each side needs 10/12 valid readings for the same sensor-hour. Discard conflicting nonzero pair counts.",
                    "Cần 10/12 mẫu hợp lệ ở cả hai phía cho cùng trạm và giờ. Bỏ số cặp khác không trái với kết quả này.",
                ),
            ]
        )
    return "\n".join(lines)


def _fields(rules, items, lang, period, interval):
    """Project only requested quantities, in declared order, at audit grain."""
    fields = rules.fields
    labels = {
        "road": ("道路", "Road", "Đường"),
        "period": ("比较日期", "Dates", "Ngày"),
        "date_pair": ("日期对", "Date pair", "Cặp ngày"),
        "interval": ("时段", "Interval", "Khung giờ"),
        "previous": ("前周均速", "Previous speed", "Tốc độ tuần trước"),
        "current": ("本周均速", "Recent speed", "Tốc độ tuần sau"),
        "window_drop": ("均速降幅", "Speed loss", "Mức giảm"),
        "pairs": ("配对", "Pairs", "Cặp"),
        "coverage": ("覆盖率", "Coverage", "Độ phủ"),
        "slower_days": ("变慢天数", "Slower days", "Số ngày chậm hơn"),
        "comparable_days": ("可比天数", "Comparable days", "Số ngày so sánh"),
        "recurrence": ("变慢日/可比日", "Slower/comparable days", "Ngày chậm/ngày so sánh"),
    }
    if len(fields) != len(set(fields)) or set(fields) - labels.keys():
        raise road_state.Unavailable("invalid")
    headers = [local(lang, *labels[f]) for f in fields]
    rows = []
    for item in items:
        def speed(k):
            return f"{item[k]:.2f} mph" if item["pairs"] else "—"

        down, total = item["days_down"], item["days_total"]
        values = dict(
            road=item["name"], date_pair=period, period=period, interval=interval,
            previous=speed("previous"), current=speed("current"), window_drop=speed("drop"),
            pairs=f"{item['pairs']}/{item['expected_pairs']}", coverage=f"{item['coverage']:.1%}",
            slower_days=str(down), comparable_days=str(total),
            recurrence=f"{down}/{total}" if total else "—",
        )
        rows.append([values[f] for f in fields])
    if rules.form == "table" or (rules.form == "normal" and not rules.lines and not rules.sentences):
        text = road_delivery.table(headers, rows)
    elif rules.form == "value" and len(rows) == len(fields) == 1:
        text = rows[0][0]
    elif rules.form in ("normal", "line", "text"):
        if len(rows) == 1 and rules.lines == len(fields):
            text = "\n".join(rows[0])
        else:
            joiner = " / " if rules.form == "line" or rules.lines == 1 else "\n"
            text = joiner.join(" · ".join(row) for row in rows)
    else:
        raise road_state.Unavailable("invalid")
    if not road_delivery.fits(text, rules):
        raise road_state.Unavailable("invalid")
    return text


_STATS = ("previous","current","drop","pairs","expected_pairs","coverage",
          "previous_samples","current_samples")


def _project_days(parent, window, rows, selected):
    """Only identical aggregates are reusable. Never average rounded daily means."""
    entire = window.hours == (parent["start_hour"], parent["end_hour"])
    first, _, _, _, _, revision = _stats()
    if parent.get("road_revision") != revision:
        raise ValueError("revision")
    _, calendar = _calendar(first, window.weekdays, window.exclude_dates, window.include_dates)
    if len(calendar["current_dates"]) != 1:
        return None
    before, after = calendar["previous_dates"][0], calendar["current_dates"][0]
    if (before, after) not in zip(parent["previous_dates"], parent["current_dates"]):
        return None
    items = []
    for name in dict.fromkeys(selected):
        row = rows[name]
        source = row if entire else row.get("peak")
        if not source or (not entire and window.hours != (source["hour"], source["hour"] + 1)):
            return None
        key = "daily_sites" if entire else "peak_daily_sites"
        ids = row.get(key, {}).get(after)
        dates = [r for r in source.get("daily", ()) if
                 (r["previous_date"], r["current_date"]) == (before, after)]
        if ids is None:
            return None
        span = window.hours[1] - window.hours[0]
        if not ids and not dates:
            items.append(dict(name=name, sensors=[], days_total=0, days_down=0,
                              previous=None, current=None, drop=None, coverage=0.0, pairs=0,
                              previous_samples=0, current_samples=0,
                              expected_pairs=row["mapped_sites"] * span))
            continue
        if len(dates) != 1 or not ids:
            raise ValueError("inconsistent snapshot")
        day = dates[0]
        if (not set(ids).issubset(row["site_ids"]) or len(set(ids)) != len(ids)
                or day["expected_pairs"] != row["mapped_sites"] * span
                or not len(ids) <= day["pairs"] <= len(ids) * span):
            raise ValueError("invalid daily projection")
        items.append(dict(name=name, sensors=list(ids), days_total=1, days_down=int(day["drop"]>0),
                          **{key:day[key] for key in _STATS}))
    return calendar, items


def _measure(parent, window, rows, selected):
    calendar, ids, means, counts, _, _, mapping, revision = _paired_hours(
        *window.hours,
        window.weekdays,
        window.exclude_dates,
        window.include_dates,
        detail=True,
    )
    if parent.get("road_revision") != revision:
        raise ValueError("revision")
    items = []
    for name in dict.fromkeys(selected):
        cols = [
            i
            for i, s in enumerate(ids)
            if mapping["by_sensor"].get(s, {}).get("name") == name
        ]
        if not cols or rows[name]["mapped_sites"] != len(cols):
            raise ValueError("mapping")
        stat = _summary(means[..., cols], counts[..., cols])
        sensors = [ids[i] for i in cols if counts[0, ..., i].any()]
        daily = _daily(list(zip(calendar["previous_dates"], calendar["current_dates"])),
                       means[..., cols], counts[..., cols])
        items.append(dict(name=name, sensors=sensors, **stat, days_total=len(daily),
                          days_down=sum(row["drop"] > 0 for row in daily)))
    return calendar, items


def inspection_parent(result, inspection):
    """Recover recurrence only at the inspected grain, never a different hour.

    Reuse the same calendar and revision checks as a typed relation. Check the
    subset against the materialized day series before exposing any parent count.
    """
    from math import isclose

    subjects = [row["name"] for row in result["items"]]
    try:
        link = road_state._relation(result, inspection, subjects)
        pairs = {tuple(p) for p in link["child_pairs"]}
        if not pairs or set(link["parents"]) != set(subjects):
            return None
        for row in result["items"]:
            name = row["name"]
            parent = link["parents"][name]
            source = row["peak"] if parent["basis"] == "peak" else row
            series = source["daily"]
            keys = {(d["previous_date"], d["current_date"]) for d in series}
            if (len(keys) != len(series) or len(series) != parent["days_total"]
                    or sum(d["drop"] > 0 for d in series) != parent["days_down"]
                    or sum(d["drop"] < 0 for d in series) != parent["days_up"]
                    or not keys.issubset(zip(result["previous_dates"], result["current_dates"]))):
                return None
            days = [d for d in series
                    if (d["previous_date"], d["current_date"]) in pairs]
            child = inspection["observations"][name]
            count = sum(d["pairs"] for d in days)
            if (not count or count != child["pairs"]
                    or len(pairs) * row["mapped_sites"] * (parent["hours"][1] - parent["hours"][0])
                    != child["expected_pairs"]
                    or len(days) != child["days_total"]
                    or sum(d["drop"] > 0 for d in days) != child["days_down"]):
                return None
            for key in ("previous", "current", "drop"):
                mean = sum(d[key] * d["pairs"] for d in days) / count
                if not isclose(mean, child[key], abs_tol=1e-9):
                    return None
        return link
    except (ValueError, TypeError, KeyError, IndexError):
        return None


def point_context(state, result, trace):
    """Bind a single verified level to an independently selected weekly card.

    Both orders use the same closed-ledger checks as read-only interpretation.
    Never use the transcript, an older arbitrary snapshot or a fresh query.
    """
    from math import isfinite
    from engine.turn_plan import Turn
    from engine.turn_state import interpretation_pair
    from engine.turns import lookup

    last = state["last"]
    if (trace.get("query_executed") or result.get("preview")
            or any(last.get(k) for k in ("pending_scope", "pending_map", "pending_day",
                                         "speed_draft", "road_search"))):
        return None
    weekly = last.get("tool") == "weekly_diagnosis"
    card = last if weekly else last.get("suspended_road") or {}
    source = card.get("result") or {}
    context = getattr(getattr(state["agent"], "_local", None), "action_context", None) or {}
    if (not card.get("result_id") or trace.get("source_result_id") != card["result_id"]
            or context.get("invalid_reference")
            or context.get("result_id") not in (None, last.get("result_id"))
            or not source.get("road_revision")
            or any(source.get(k) != result.get(k) for k in
                   ("road_revision", "version", "start_hour", "end_hour", "previous_dates", "current_dates"))):
        return None
    try:
        bound = interpretation_pair(state, Turn(op="info", info="interpretation"))
        if not bound:
            return None
        scope, _, overlap, _ = bound
        if weekly:
            snap = last["observation_anchor"]
        else:
            snap = lookup(state, last.get("displayed_result_id") or "active")
            if snap["id"] != last.get("result_id"):
                return None
        row = snap["rows"][0]
        start, end = scope.get("hours") or (0, 24)
        if (row["day"] != scope["day"] or row["count"] <= 0
                or row["hours"] != f"{start:02d}:00–{end:02d}:00"
                or not isfinite(row["speed"]) or row["speed"] <= 0):
            return None
        return dict(sensor=row["sensor"], day=row["day"], hours=[start, end],
                    level_mph=row["speed"], in_weekly_calendar=overlap,
                    member_of=[r["name"] for r in result["items"] if row["sensor"] in r["site_ids"]])
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None


@dataclass(frozen=True)
class ClaimRow:
    """One citable population. A relation never adds values to another row."""

    road: str
    basis: str
    hours: tuple
    dates: tuple = ()
    before: float | None = None
    after: float | None = None
    drop: float | None = None
    slower: int | None = None
    total: int | None = None
    pairs: tuple = ()
    faster: int | None = None
    hour_counts: tuple = ()
    day_sets: tuple = ()

    def matches(self, value, role):
        """Loss is before minus after. Only a named direction takes a magnitude."""
        if role == "slower":
            expected = (self.drop,) if self.drop and self.drop > 0 else ()
        elif role == "faster":
            expected = (-self.drop,) if self.drop and self.drop < 0 else ()
        elif role == "level":
            expected = (self.before, self.after)
        elif role == "unsigned":
            expected = (self.before, self.after, self.drop)
        elif role == "magnitude":
            expected = (abs(self.drop),) if self.drop is not None else ()
        elif role == "change":
            expected = (-self.drop,) if self.drop is not None else ()
        else:
            expected = (getattr(self, role),)
        places = -value.as_tuple().exponent
        for raw in expected:
            if raw is None:
                continue
            exact = Decimal(str(raw))
            if exact == value or (1 <= places <= 9 and round(exact, places) == value):
                return True
        return False


def _claim_row(road, basis, hours, source, dates=()):
    pairs = source.get("pairs")
    if isinstance(pairs, str):
        pairs = tuple(map(int, pairs.split("/")))
    elif pairs is not None:
        pairs = (pairs, source.get("expected_pairs"))
    daily = source.get("daily")
    return ClaimRow(
        road, basis, hours, tuple(dates),
        source.get("before"), source.get("after"), source.get("drop"),
        source.get("days_down", source.get("slower", source.get("days_slower"))),
        source.get("days_total", source.get("comparable", source.get("comparable_days"))),
        pairs or (), source.get("days_up", sum(d["drop"] < 0 for d in daily) if daily else None),
        (source["eligible_declining_hours"], source["eligible_hours"])
        if "eligible_declining_hours" in source and "eligible_hours" in source else (),
        tuple((role, frozenset(d["dates"][-1] for d in daily if predicate(d["drop"])))
              for role, predicate in (("slower", lambda x: x > 0), ("faster", lambda x: x < 0),
                                      ("total", lambda x: True))) if daily else (),
    )


def record_subjects(book):
    """Current observations only. A preview may retain former ranked identities."""
    allowed = set(book.get("window", {}).get("selected") or ())
    outside = set(book.get("outside_subjects") or ())

    def visible(name):
        return name not in outside and (not allowed or name in allowed)

    rows = {r["road"]: r for r in book.get("selected", ()) if visible(r["road"])}
    previous = book.get("previous_ranks")
    if previous is None:
        previous = {r["road"]: r.get("rank") for r in book.get("prior", ())}
    if book.get("focus_basis") != "peak":
        for row in book.get("prior_roads_now", ()):
            name = row["road"]
            if visible(name) and name in previous:
                # Prefer the richer selected projection when the road stayed.
                rows.setdefault(name, row)
    return [(row, previous.get(name)) for name, row in rows.items()]


def record_days(book, row):
    """Retained date pairs for one grain, including explicit zero-pair days."""
    calendar = {tuple(pair) for pair in book.get("calendar", ())}
    excluded = {tuple(pair) for pair in book.get("excluded_pairs", ())}
    days = {}
    for day in row.get("calendar_evidence") or row.get("daily") or ():
        pair = tuple(day["dates"])
        if len(pair) != 2 or pair in excluded or (calendar and pair not in calendar):
            continue
        days.setdefault(pair, day)
    return list(days.values())


def record_day_groups(book, row, days):
    """A null day marks a missing pair. Date-only evidence supplies no speed."""
    groups = {}
    for day in days:
        value = day.get("drop")
        if value is None:
            direction = "missing"
        elif value == 0:
            direction = "equal"
        else:
            direction = "slower" if value > 0 else "faster"
        groups.setdefault(direction, []).append(day["dates"][1])
    if row.get("calendar_evidence") or row.get("daily"):
        return groups
    calendar = {b for _, b in book.get("calendar", ())}
    excluded = {b for _, b in book.get("excluded_pairs", ())}
    for direction in ("slower", "faster", "equal"):
        dates = dict.fromkeys(row.get(direction + "_dates") or ())
        visible = [d for d in dates if d not in excluded and (not calendar or d in calendar)]
        if visible:
            groups[direction] = visible
    return groups


def claim_rows(book):
    """Compile the writer's projection, never the original unrestricted result."""
    window = tuple(book.get("window", {}).get("hours", ()))
    for row in book.get("selected", ()):
        road = row["road"]
        if book.get("basis") == "inspection":
            yield _claim_row(road, "inspection", window, row)
            continue
        peak = row.get("peak")
        for src, basis in ((row, "window"), (peak, "peak")):
            if not src:
                continue
            hours = window if src is row else (src["hour"], src["hour"] + 1)
            if "peak" not in row or src is peak or "drop" in src:
                yield _claim_row(road, basis, hours, src)
            for day in src.get("daily", ()):
                yield _claim_row(road, basis, hours, day, day["dates"])
        for h, loss, _, pairs, *_ in row.get("hourly", ()):
            if not peak or h != peak["hour"]:
                yield _claim_row(road, "hour", (h, h + 1), dict(drop=loss, pairs=pairs))
        for removal in row.get("reversals", ()):
            for key in ("window_mean", "same_hour"):
                src = removal.get(key)
                if src and src.get("pairs"):
                    h = src.get("hour")
                    hours = window if h is None else (h, h + 1)
                    sign = -1 if src["direction"] == "faster" else 1
                    yield _claim_row(road, "omission", hours,
                                     dict(src, drop=sign * src["change_mph"]),
                                     removal["removed_date_pair"])
    # Excluded roads supply only their own sample sizes. They are never
    # candidates for a speed, a recurrence or an unnamed comparison.
    for row in book.get("coverage_exclusions", ()):
        yield _claim_row(row["road"], "coverage", window, {"pairs": row["pairs"]})
    for name, parent in book.get("parent_recurrence", {}).get("parents", {}).items():
        yield _claim_row(name, "parent", tuple(parent["hours"]), parent)
    if child := book.get("inspection"):
        yield from claim_rows(dict(child, basis="inspection"))
    for row in book.get("prior_roads_now", ()):
        yield _claim_row(row["road"], "window", window, row)
    for row in book.get("prior", ()):
        yield _claim_row(row["road"], "prior", tuple(book.get("prior_window") or ()), row)
    if row := book.get("slowest"):
        yield _claim_row(row["road"], "window", window, row)
    if "first_two_drop_gap" in book:
        yield ClaimRow("", "gap", window, drop=book["first_two_drop_gap"])


def inspection_fields(result, scope, rules, lang):
    """Reuse the audit projection on retained readings, without a measurement."""
    try:
        rows = [dict(scope["observations"][r["name"]], name=r["name"]) for r in result["items"]]
        start, end = scope["hours"]
        calendar = road_state.paired_calendar(*(scope.get(k, ()) for k in road_state.CALENDAR))
        period = ", ".join(f"{a} → {b}" for a, b in zip(
            calendar["previous_dates"], calendar["current_dates"], strict=True))
        return _fields(rules, rows, lang, period, f"{start:02}:00–{end:02}:00")
    except (KeyError, TypeError, ValueError):
        return None
