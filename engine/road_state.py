"""Bind a typed change to a verified weekly result. No natural-language routing."""

from dataclasses import dataclass, replace
import re
from json import JSONDecodeError

from engine import road_priority
from engine.weekly_diagnosis import _calendar, _stats, weekly_diagnosis

CALENDAR = ("weekdays", "exclude_dates", "include_dates")
VERSION = 3


class Unavailable(ValueError):
    """Reason codes are presented outside the resolver."""

    excluded_coverage: tuple[str, ...] = ()
    query_executed = False


def bind_calendar(plan, question):
    """Do not let a date's weekday become a second, ungrounded predicate."""
    dates = (plan.exclude_dates or ()) + (plan.include_dates or ())
    if not (dates and plan.weekdays):
        return plan
    from engine.query_scope import weekday_filter
    from unicodedata import normalize

    quote = plan.weekday_quote
    if quote and (not quote.strip() or quote not in question):
        raise Unavailable("calendar_binding")
    parsed = weekday_filter(normalize("NFKC", quote or question).casefold())
    if quote:
        # An independently sourced filter still applies when the intersection
        # is empty. Preserve the quoted fallback for unsupported languages.
        if parsed == () or (parsed and set(parsed) == set(plan.weekdays)):
            return plan
        raise Unavailable("calendar_binding")
    if parsed:
        # Resolve labels on either side of a pair against the same data axis.
        # Omission (None) inherits the parent's weekday restriction. An empty
        # list or a freshly derived complement would replace it.
        mentioned = paired_calendar(weekdays=parsed)["current_dates"]
        labels = [d.isoformat() for d in dates]
        if (mentioned == paired_calendar(include_dates=labels)["current_dates"]
                or (plan.exclude_dates and mentioned == paired_calendar(
                    exclude_dates=[d.isoformat() for d in plan.exclude_dates])["current_dates"])):
            return plan.model_copy(update={"weekdays": None})
    raise Unavailable("calendar_binding")


def paired_calendar(weekdays=(), exclude_dates=(), include_dates=()):
    """Resolve both sides against the data axis, never a wall-clock date."""
    try:
        first = _stats()[0]
    except (OSError, KeyError, ValueError) as exc:
        raise Unavailable("storage") from exc
    try:
        return _calendar(first, weekdays, exclude_dates, include_dates)[1]
    except ValueError as exc:
        raise Unavailable("calendar") from exc


def sensitivity_preview(plan, window):
    """A one-pair leave-out explanation is temporary unless explicitly committed."""
    return bool(
        plan.exclude_dates and len(window["exclude_dates"]) == 1
        and "explain" in plan.sections and set(plan.sections) <= {"ranking", "explain"}
        and not plan.priority and not plan.limit and not plan.hours
        and plan.weekdays is None and plan.include_dates is None
        and plan.reference == "active" and plan.view != "scope_compare"
    )


@dataclass(frozen=True)
class Window:
    hours: tuple = (0, 24)
    weekdays: tuple = ()
    exclude_dates: tuple = ()
    include_dates: tuple = ()

    @classmethod
    def load(cls, context):
        return cls(
            tuple(context.get("hours") or (0, 24)),
            *(tuple(context.get(k) or ()) for k in CALENDAR),
        )

    def apply(self, request):
        change = request.model_dump(mode="json", exclude_none=True)
        filters = {k: tuple(sorted(set(change.get(k, getattr(self, k))))) for k in CALENDAR}
        hours = request.hours or self.hours
        audit = request.operation == "audit"
        if audit and (request.reset_hours or not self.hours[0] <= hours[0] < hours[1] <= self.hours[1]):
            raise Unavailable("time")
        check_calendar = audit and any(k in change for k in CALENDAR)
        # Clearing a parent condition is a ranking edit even when another
        # filter would happen to hide the difference in this inspection.
        if check_calendar and any(getattr(self, k) and not filters[k] for k in CALENDAR):
            raise Unavailable("calendar")
        if filters["exclude_dates"] or filters["include_dates"] or check_calendar:
            # Normalize both sides of each pair before comparing windows or
            # persisting the checkpoint. The dataset defines the date axis.
            calendar = paired_calendar(**filters)
            filters = {k: tuple(calendar[k]) for k in CALENDAR}
            if check_calendar:
                # A replaced mask must not widen the ranking. Check explicit
                # pairs too, before intersection can hide an out-of-scope day.
                parent = paired_calendar(self.weekdays, self.exclude_dates, self.include_dates)
                allowed = set(parent["current_dates"])
                if (not allowed.issuperset(calendar["current_dates"])
                        or (request.include_dates and not allowed.issuperset(filters["include_dates"]))):
                    raise Unavailable("calendar")
        return Window(hours, **filters)

    def fields(self):
        return {k: list(v) for k, v in vars(self).items()}

    def calculate(self):
        try:
            report = weekly_diagnosis(
                start_hour=self.hours[0],
                end_hour=self.hours[1],
                **{k: getattr(self, k) for k in CALENDAR if getattr(self, k)},
            )
            roads = report.pop("roads")
        except (OSError, KeyError, JSONDecodeError, UnicodeError) as exc:
            raise Unavailable("storage") from exc
        except ValueError as exc:
            # With a validated whole-hour window and no day filters, a bad
            # time axis or mapping is a data failure, not a user correction.
            filtered = any(getattr(self, k) for k in CALENDAR)
            raise Unavailable("calendar" if filtered else "storage") from exc
        declines = [r for r in roads if r["drop"] > 0]
        # Keep the complete cohort, never only the rows visible after projection.
        # Store non-declines separately for sensitivity analysis and speed comparisons.
        return dict(
            report,
            eligible=len(roads),
            declining=len(declines),
            ranking=declines,
            other_roads=roads[len(declines) :],
        )


def _matches(term, candidates):
    exact = [s for s in candidates if s.casefold() == term.casefold()]
    return exact or [
        s for s in candidates if s.casefold().startswith(term.casefold() + " ")
    ]


def _name(term, candidates):
    matches = _matches(term, candidates)
    if len(matches) != 1:
        raise Unavailable("name")
    return matches[0]


def bind_road_mentions(plan, question, catalog, prior):
    """Resolve a mention once, before checking the remaining geography.

    A quoted road may have the same surface form as a city. Only an exact
    name, or a unique quoted prefix in the available labels, binds a road.
    Keep unbound words for the region validator.
    """
    import unicodedata

    def normalized(value):
        return unicodedata.normalize("NFKC", value).casefold()

    remaining = normalized(question)
    known = [name for name in catalog if not name.isnumeric()]
    for name in sorted(known, key=len, reverse=True):
        remaining = remaining.replace(normalized(name), " ")
    if plan.mode == "follow":
        # The implicit row resolver searches the ranking's peak-day records.
        # A unique match there still has to belong to the active inspection.
        audit = (prior.get("road_context") or {}).get("audit")
        if (audit and plan.reference == "active" and plan.operation == "audit"
                and plan.audit_detail and plan.snapshot_only):
            child, _ = _inspection_window(prior, audit, plan.names)
            child.apply(plan)
        # A quoted literal in an existing road table identifies a label even
        # if it is numeric. Unquoted numbers remain available as ranks/counts.
        literals = re.findall(
            r"""[“‘「『"']([^“”‘’「」『』"']+)[”’」』"']""", remaining
        )
        labels = {normalized(name): name for name in catalog}
        bound = tuple(
            dict.fromkeys(labels[x.strip()] for x in literals if x.strip() in labels)
        )
        if plan.purpose is None and bound and not plan.names and plan.operation == "inspect":
            plan = plan.model_copy(update={"names": bound, "selection_quote": bound[0]})
        visible = [
            row["name"] for row in prior.get("items", []) if row.get("name") in known
        ]
        quote = plan.selection_quote
        if quote and normalized(quote) in remaining and _matches(quote, known):
            resolved = _name(quote, known)
            if plan.purpose is None and not plan.names and not plan.ranks and not plan.limit:
                plan = plan.model_copy(update={"names": (resolved,)})
            if resolved in visible or resolved in plan.names:
                remaining = remaining.replace(normalized(quote), " ")
        # The planner may identify the road by rank or canonical name and omit
        # a quote. Only resolve a prefix of a verified in-context entity.
        selected = [name for name in plan.names if name in known]
        if plan.operation == "inspect":
            selected.extend(visible)
        for name in selected:
            parts = name.split()
            for size in range(len(parts) - 1, 0, -1):
                prefix = " ".join(parts[:size])
                if _matches(prefix, known) == [name]:
                    remaining = remaining.replace(normalized(prefix), " ")
    return plan, remaining


def _upgrade(context, report, items):
    """Recover a v2 focus by real rank. Its names may be a one-row projection."""
    names = [row["name"] for row in report["ranking"]]
    ranks = context.get("ranks") or []
    if any(type(i) is not int or not 1 <= i <= len(names) for i in ranks):
        raise Unavailable("missing_parent")
    selected = [names[i - 1] for i in ranks]
    if ranks:
        if items is None:
            # Old history entries only retained the projected labels.
            if not set(selected).issubset(context.get("names", [])):
                raise Unavailable("missing_parent")
        else:
            shown = [(r.get("rank"), r.get("name")) for r in items]
            if shown != list(zip(ranks, selected)):
                raise Unavailable("missing_parent")
    return dict(context, schema=VERSION, names=names, selected=selected)


def _hour_candidate(state):
    """Use the parsed slot and the same all-day marker as other dialogue edits."""
    from engine.dialogue import ALL_DAY

    scope = state.get("scope")
    if scope and scope.issue == "time":
        return None
    if scope and scope.hours:
        return tuple(scope.hours)
    return Window.hours if ALL_DAY.search(state["question"]) else None


def _priority_subjects(plan, base, parent, source, report):
    """Lock identities before sorting. Never replace a filtered-out road."""
    if plan.priority.scope in ("eligible", "declining"):
        return []
    if plan.priority.scope == "displayed":
        visible = base.get("displayed")
        if visible is None and plan.reference == "active":
            visible = parent.get("items")
        if visible is None:
            raise Unavailable("missing_parent")
        return [r["name"] for r in visible]
    if plan.names:
        catalog = [row["name"] for key in ("ranking", "other_roads", "excluded_roads")
                   for row in report[key]]
        return [_name(n, catalog) for n in plan.names]
    if any(i > len(source) for i in plan.ranks):
        raise Unavailable("rank")
    return [source[i - 1] for i in plan.ranks]


def _inspection_window(parent, audit, subjects):
    """Validate the same checkpoint for a child read and a parent comparison."""
    if (not audit or not subjects or not set(subjects) <= set(audit.get("observations", {}))
            or ("roads" in audit and not set(subjects) <= set(audit["roads"]))):
        raise Unavailable("missing_parent")
    if not parent.get("road_revision") or audit.get("revision") != parent["road_revision"]:
        raise Unavailable("missing_parent")
    # The data revision is shared by rankings over different windows.
    if ("parent_window" in audit
            and audit["parent_window"] != Window.load(parent["road_context"]).fields()):
        raise Unavailable("missing_parent")
    child = Window.load(audit)
    parent_hours = (parent["start_hour"], parent["end_hour"])
    if not parent_hours[0] <= child.hours[0] < child.hours[1] <= parent_hours[1]:
        raise Unavailable("time")
    days = paired_calendar(child.weekdays, child.exclude_dates, child.include_dates)
    pairs = list(zip(days["previous_dates"], days["current_dates"]))
    if not set(pairs).issubset(zip(parent["previous_dates"], parent["current_dates"])):
        raise Unavailable("calendar")
    return child, pairs


def _relation(parent, audit, subjects):
    """Only materialized window and peak-day series can supply the denominator."""
    child, pairs = _inspection_window(parent, audit, subjects)
    parent_hours = (parent["start_hour"], parent["end_hour"])
    parents = {}
    for row in parent["ranking"] + parent["other_roads"]:
        name = row["name"]
        if name not in subjects:
            continue
        peak = row["peak"]
        if child.hours == (peak["hour"], peak["hour"] + 1):
            basis = "peak"
            daily = peak["daily"]
        elif child.hours == parent_hours:
            basis = "window"
            daily = row["daily"]
        else:
            # Do not pass off counts from another interval as comparable.
            continue
        parents[name] = dict(basis=basis, hours=list(child.hours), days_total=len(daily),
                             days_down=sum(day["drop"] > 0 for day in daily),
                             days_up=sum(day["drop"] < 0 for day in daily))
    return dict(child_pairs=[list(pair) for pair in pairs], parents=parents)


def resolve(state, plan, *, checkpoint=None):
    priority = plan.priority
    purpose = plan.purpose
    last = state["last"]
    agent = state["agent"]
    ctx = getattr(agent._local, "action_context", None) or {}
    follow = plan.mode == "follow"
    parent = (last.get("result") or {}) if follow else {}
    active_id = last.get("active_result_id") or last.get("result_id")
    if follow and (
        last.get("tool") != "weekly_diagnosis"
        or not parent.get("road_context")
        or not active_id
        or ctx.get("invalid_reference")
        or parent.get("version") != agent.ds.version
        or ctx.get("result_id")
        and ctx["result_id"] not in (active_id, last.get("displayed_result_id"))
    ):
        raise Unavailable("missing_parent")
    current = parent.get("road_context", {})
    if purpose == "relation" and (
        checkpoint is not None or plan.reference != "active" or plan.operation != "inspect"
        or current.get("schema") != VERSION or not current.get("audit")
        or plan.reset_hours or priority or plan.limit or plan.focus == "all"
        or (plan.names and plan.ranks)
    ):
        raise Unavailable("missing_parent")
    trail = list(parent.get("road_history", []))
    old = Window.load(current)
    rebuilt = None
    if follow and current.get("schema") != VERSION:
        if current.get("schema") != 2:
            raise Unavailable("missing_parent")
        rebuilt = old.calculate()
        current = _upgrade(current, rebuilt, parent.get("items", []))
    base = current
    if purpose and plan.reference == "previous" and not trail:
        raise Unavailable("missing_parent")
    if checkpoint is not None or (plan.reference != "active" and trail):
        index = checkpoint if checkpoint is not None else (0 if plan.reference == "original" else -1)
        if not -len(trail) <= index < len(trail):
            raise Unavailable("missing_parent")
        base = trail[index]
        if base.get("schema") == 2:
            base = _upgrade(base, Window.load(base).calculate(), None)
            trail[index] = base
        elif base.get("schema") != VERSION:
            raise Unavailable("missing_parent")
    # The verified snapshot already has the canonical dates and omitted pairs.
    source_window = Window.load(base)
    window = old if plan.operation == "inspect" and source_window == old else source_window.apply(plan)
    preview = plan.preview or plan.operation == "preview"
    bound = base.get("selected", [])
    if (base is not current and (preview or plan.exclude_dates)
            and plan.focus != "all" and not (plan.names or plan.ranks or plan.limit or priority)):
        # A historical read projects rows without changing the saved ranking.
        # Resolve the displayed positions in that ranking before filtering.
        shown = last.get("displayed_effective_params") or {}
        if (last.get("displayed_result_id") and shown.get("selected")
                and Window.load(shown) == source_window):
            from engine.task_control import road_subjects

            bound = shown["selected"]
            if (road_subjects({"ranks": shown.get("ranks")}, base) != tuple(bound)
                    or [r["name"] for r in shown.get("displayed", [])] != bound):
                raise Unavailable("missing_parent")
        if plan.focus == "selected" and not bound:
            raise Unavailable("missing_parent")
    if (
        follow
        and old.hours != Window.hours
        and plan.reference == "active"
        and plan.hours is None
        and not plan.preview
        and plan.operation != "preview"
        and (
            plan.reset_hours
            or (purpose is None and plan.reset_hours is None and plan.operation == "calculate")
        )
        and _hour_candidate(state) == Window.hours
    ):
        window = replace(window, hours=Window.hours)
    if priority:
        # A comparison needs its own verified window. A detail label or a
        # quoted subinterval must never silently score the complete parent.
        observed = state.get("scope")
        if observed and observed.issue == "time":
            raise Unavailable("time")
        requested = _hour_candidate(state)
        if not requested and state.get("question"):
            # The generic parser leaves a lone clock unbound in a follow-up
            # without an explicit speed metric. Use it for validation only.
            from engine.query_scope import extract, has_clock

            if has_clock(state["question"]):
                clock = extract(state["question"], bind_clock=True)
                if clock.issue or not clock.hours:
                    raise Unavailable("priority_window")
                requested = clock.hours
        if requested and requested != window.hours:
            raise Unavailable("priority_window")
    resumed = old.hours != Window.hours and window.hours == Window.hours
    changed = not follow or window != old
    fresh = changed or rebuilt is not None
    if changed:
        report = window.calculate()
    elif rebuilt is not None:
        report = rebuilt
    else:
        # Rebuild the presentation from the analytical snapshot only.
        derived = {
            "road_history",
            "road_context",
            "items",
            "version",
            "answer",
            "_trace",
            "advice",
            "sources",
            "citations",
            "kind",
            "source_result_id",
            "projection",
            "priority",
            "analysis",
        }
        report = {k: v for k, v in parent.items() if k not in derived}
    ranking = report["ranking"]
    names = [row["name"] for row in ranking]
    rows = {r["name"]: r for r in ranking + report["other_roads"]}
    pair_coverage = {
        r["name"]: f"{r['pairs']}/{r['expected_pairs']} ({r['coverage']:.2%})"
        for r in list(rows.values()) + report.get("excluded_roads", [])
        if {"pairs", "expected_pairs", "coverage"} <= r.keys()
    }
    # A new window does not by itself change the identity of an ordinal.
    # An explicit historical reference first chooses the source checkpoint.
    new_order = plan.rank_source == "new"
    source = names if new_order or not follow else base["names"]
    select = list(plan.ranks)
    anchor = plan.selection_quote and plan.selection_quote in state["question"]
    if anchor and not plan.ranks and not plan.names and not priority:
        count = plan.quoted_quantity()
        if count is not None:
            # A cardinal describes projection size. It cannot select named
            # objects from a previous cohort, including on a window reset.
            projection = plan.model_copy(
                update={"limit": count, "limit_quote": plan.selection_quote}
            )
            if projection.has_limit_evidence(state["question"]):
                if plan.limit and plan.limit != count:
                    raise Unavailable("cohort")
                anchor = False
                plan = projection
    sections = list(
        plan.sections
        or (["ranking"] if plan.limit or changed else base.get("sections"))
        or ["ranking"]
    )
    rerank = "ranking" in sections and changed and not anchor
    compare = plan.measure in ("window_gap", "peak_gap")
    if (
        rerank
        and purpose is None
        and not new_order
        and plan.focus != "selected"
        and select == base.get("ranks")
        and plan.reference == "active"
    ):
        select = []
    selected = []
    # A model may repeat names from the preceding display. A new ranking
    # carries identities only when the user anchored them, not when an old
    # suggestion conflicts with an explicit cohort reset.
    requested_names = plan.names
    if (
        rerank
        and (
            (purpose is None and (resumed or plan.focus == "all"))
            or (purpose == "rank" and follow and plan.operation == "calculate" and plan.focus == "all")
        )
        and not all(n.casefold() in state["question"].casefold() for n in plan.names)
    ):
        requested_names = ()
    if priority:
        try:
            subjects = _priority_subjects(plan, base, parent, source, report)
            projection = road_priority.compare(report, priority, subjects=subjects)
        except Unavailable:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise Unavailable("missing_parent") from exc
        report["priority"] = projection
        selected = [r["name"] for r in projection["rows"]]
    elif requested_names:
        # Resolve an omitted road against the original cohort too. The
        # membership check below still excludes it from the new ranking.
        catalog = rows.keys() | base.get("names", []) if plan.exclude_dates else rows
        selected = [_name(n, catalog) for n in requested_names]
    elif select:
        if any(i > len(source) for i in select):
            raise Unavailable("rank")
        selected = [source[i - 1] for i in select]
    elif (
        not plan.limit
        and (not rerank or plan.focus == "selected" or plan.exclude_dates)
        and not compare
        and plan.focus != "all"
        and (not resumed or anchor or plan.reference != "active")
    ):
        selected = list(bound)
    if (
        not priority
        and follow
        and (plan.exclude_dates or preview)
        and not selected
        and plan.focus != "all"
    ):
        visible = parent["items"] if base is current else base.get("displayed", [])
        selected = [r["name"] for r in visible if r["name"] in rows]
    # A read of the last inspection and a read of the parent ranking
    # share identity but not the statistical population.
    audit = current.get("audit")
    relation = None
    # Resolve explicit ordinals against the ranking before testing membership.
    subjects = selected if requested_names or select else list((audit or {}).get("roads", ()))
    read_inspection = (
        audit and purpose in (None, "explain", "rewrite") and not priority
        and base is current and plan.reference == "active" and not changed
        and plan.operation == "inspect" and plan.focus != "all" and not plan.limit
        and "ranking" not in sections and set(subjects) <= set(audit.get("roads", ()))
    )
    if purpose == "relation" or read_inspection:
        selected = subjects
        if purpose == "relation":
            relation = _relation(parent, audit, selected)
        else:
            _inspection_window(parent, audit, selected)
        audit = dict(audit, roads=selected, observations={
            n: audit["observations"][n] for n in selected
        })
    else:
        audit = None
    if any(n not in rows for n in selected):
        error = Unavailable("cohort")
        error.query_executed = fresh
        error.excluded_coverage = tuple(
            f"{name} · {pair_coverage[name]} < {report['coverage_threshold']:.0%}"
            for name in selected if name not in rows and name in pair_coverage
        )
        raise error
    limit = plan.limit or base.get("limit", 3)
    # Refocusing the current ranking on all entries is itself a projection
    # change. Do not let the previous top-K hide the rest of the cohort.
    if (
        plan.focus == "all"
        and not changed
        and "ranking" in sections
        and not selected
        and not plan.limit
    ):
        limit = max(1, len(names))
    # Full-list display follows the set of eligible roads, not yesterday's
    # count. A new user-specified top-N takes precedence.
    if (
        rerank
        and base.get("show_all")
        and not plan.has_limit_evidence(state["question"])
    ):
        limit = max(1, len(names))
    if compare and not selected:
        limit = 2
    if selected and changed and "ranking" in sections and not priority:
        selected.sort(key=lambda n: rows[n]["rank"])
    if selected or priority:
        items = [rows[n] for n in dict.fromkeys(selected)]
    else:
        items = ranking[:limit]
    if current and old != window:
        trail.append(current)
        trail = trail[:1] + trail[-4:] if len(trail) > 5 else trail
    context = dict(
        schema=VERSION,
        **window.fields(),
        names=names,
        pair_coverage=pair_coverage,
        show_all=bool(
            names
            and (
                len(names) == limit
                or len(names) == len(items)
                and plan.limit is None
                or base.get("show_all")
                and not changed
                and not plan.limit
            )
        ),
        displayed=[
            dict(
                name=x["name"],
                peak_hour=x["peak"]["hour"] if x["peak"]["drop"] > 0 else None,
            )
            for x in items
        ],
        selected=[r["name"] for r in items] if selected else [],
        ranks=[r["rank"] for r in items if r["drop"] > 0] if selected else [],
        sections=sections,
        limit=limit,
        style=plan.style,
        delivery=plan.delivery.model_dump(mode="json", exclude_defaults=True),
        options=plan.options,
        hour_limit=plan.hour_limit or 1,
    )
    if purpose:
        context["purpose"] = purpose
    if not fresh and window.exclude_dates and base.get("excluded_pairs"):
        context["excluded_pairs"] = base["excluded_pairs"]
    elif window.exclude_dates:
        # Canonical filters keep only the later date. Preserve both labels
        # as evidence, separately from the retained statistical calendar.
        omitted = paired_calendar(include_dates=window.exclude_dates)
        context["excluded_pairs"] = [list(pair) for pair in
                                     zip(omitted["previous_dates"], omitted["current_dates"])]
    if audit:
        context["audit"] = audit
    if relation:
        context["relation"] = relation
    if priority:
        context["priority"] = priority.model_dump(mode="json")
        # A metric-specific exclusion is still a visible comparison subject.
        # Keep it available for a later change of criterion without adding
        # an unqualified row to items or altering the original ranking.
        context["priority_candidates"] = list(projection["candidates"])
        if plan.delivery.fields == ("road",):
            context["displayed"] = [
                r for r in context["displayed"] if r["name"] in projection["leaders"]
            ]
        else:
            context["displayed"].extend(
                {"name": name, "peak_hour": None} for name in projection["excluded"]
            )
    result = dict(
        report,
        items=items,
        road_context=context,
        road_history=trail,
        version=agent.ds.version,
    )
    return result, fresh
