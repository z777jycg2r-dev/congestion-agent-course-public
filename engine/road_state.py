"""Bind a typed change to a verified weekly result. No natural-language routing."""

from dataclasses import dataclass, replace
import re
from json import JSONDecodeError

from engine.weekly_diagnosis import weekly_diagnosis

CALENDAR = ("weekdays", "exclude_dates", "include_dates")
VERSION = 3


class Unavailable(ValueError):
    """Reason codes are presented outside the resolver."""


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
        return Window(
            request.hours or self.hours,
            *(tuple(sorted(set(change.get(k, getattr(self, k))))) for k in CALENDAR),
        )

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
        # A quoted literal in an existing road table identifies a label even
        # if it is numeric. Unquoted numbers remain available as ranks/counts.
        literals = re.findall(
            r"""[“‘「『"']([^“”‘’「」『』"']+)[”’」』"']""", remaining
        )
        labels = {normalized(name): name for name in catalog}
        bound = tuple(
            dict.fromkeys(labels[x.strip()] for x in literals if x.strip() in labels)
        )
        if bound and not plan.names and plan.operation == "inspect":
            plan = plan.model_copy(update={"names": bound, "selection_quote": bound[0]})
        visible = [
            row["name"] for row in prior.get("items", []) if row.get("name") in known
        ]
        quote = plan.selection_quote
        if quote and normalized(quote) in remaining and _matches(quote, known):
            resolved = _name(quote, known)
            if not plan.names and not plan.ranks and not plan.limit:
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


def resolve(state, plan):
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
    trail = list(parent.get("road_history", []))
    old = Window.load(current)
    rebuilt = None
    if follow and current.get("schema") != VERSION:
        if current.get("schema") != 2:
            raise Unavailable("missing_parent")
        rebuilt = old.calculate()
        current = _upgrade(current, rebuilt, parent.get("items", []))
    base = current
    if plan.reference != "active" and trail:
        index = 0 if plan.reference == "original" else -1
        base = trail[index]
        if base.get("schema") == 2:
            base = _upgrade(base, Window.load(base).calculate(), None)
            trail[index] = base
        elif base.get("schema") != VERSION:
            raise Unavailable("missing_parent")
    window = Window.load(base).apply(plan)
    if (
        follow
        and old.hours != Window.hours
        and plan.reference == "active"
        and plan.hours is None
        and not plan.preview
        and plan.operation != "preview"
        and (
            plan.reset_hours
            or (plan.reset_hours is None and plan.operation == "calculate")
        )
        and _hour_candidate(state) == Window.hours
    ):
        window = replace(window, hours=Window.hours)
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
            "analysis",
        }
        report = {k: v for k, v in parent.items() if k not in derived}
    ranking = report["ranking"]
    names = [row["name"] for row in ranking]
    rows = {r["name"]: r for r in ranking + report["other_roads"]}
    # A new window does not by itself change the identity of an ordinal.
    # An explicit historical reference first chooses the source checkpoint.
    new_order = plan.rank_source == "new"
    source = names if new_order or not follow else base["names"]
    select = list(plan.ranks)
    anchor = plan.selection_quote and plan.selection_quote in state["question"]
    if anchor and not plan.ranks:
        count = plan.quoted_quantity()
        if count is not None:
            # A cardinal describes projection size. It cannot select named
            # objects from a previous cohort, including on a window reset.
            anchor = False
            if plan.limit is None:
                plan = plan.model_copy(
                    update={"limit": count, "limit_quote": plan.selection_quote}
                )
    sections = list(
        plan.sections
        or (["ranking"] if plan.limit or changed else base.get("sections"))
        or ["ranking"]
    )
    rerank = "ranking" in sections and changed and not anchor
    compare = plan.measure in ("window_gap", "peak_gap")
    if (
        rerank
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
        and (resumed or plan.focus == "all")
        and not all(n.casefold() in state["question"].casefold() for n in plan.names)
    ):
        requested_names = ()
    if requested_names:
        selected = [_name(n, rows) for n in requested_names]
    elif select:
        if any(i > len(source) for i in select):
            raise Unavailable("rank")
        selected = [source[i - 1] for i in select]
    elif (
        not plan.limit
        and not rerank
        and not compare
        and plan.focus != "all"
        and (not resumed or anchor or plan.reference != "active")
    ):
        selected = list(base.get("selected", []))
    if (
        follow
        and (plan.exclude_dates or plan.preview or plan.operation == "preview")
        and not selected
        and plan.focus != "all"
    ):
        selected = [r["name"] for r in parent["items"] if r["name"] in rows]
    if any(n not in rows for n in selected):
        raise Unavailable("cohort")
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
    if selected and changed and "ranking" in sections:
        selected.sort(key=lambda n: rows[n]["rank"])
    if selected:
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
        hour_limit=plan.hour_limit
        or (3 if sections == ["hours"] and len(items) == 1 else 1),
    )
    result = dict(
        report,
        items=items,
        road_context=context,
        road_history=trail,
        version=agent.ds.version,
    )
    return result, fresh
