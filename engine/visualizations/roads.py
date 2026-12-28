"""Project trusted METR-LA road evidence. No writes, actions or rank queries."""

from engine.weekly_diagnosis import ROAD_ALGORITHM, coverage_status as _status, road_cohort, road_detail

_STATS = (
    "previous",
    "current",
    "drop",
    "pairs",
    "expected_pairs",
    "coverage",
    "reason",
)
_DATES = ("previous_date", "current_date")
_DIRECTION = "previous_minus_current"


def suppress_view(trace, requested):
    """Only the output copy is narrowed. The bound task stays unchanged."""
    intent = trace["intent_plan"]
    trace["requested_view"] = requested
    trace["intent_plan"] = dict(intent, road=dict(intent["road"], view="none"))


def bind_view(trace, result, plan, rules):
    """Analytical views share the body budget. Advice also needs a verified path."""
    from engine.road_delivery import allows_card

    if "advice" in result["road_context"]["sections"] and plan.view in ("auto", "advice_path"):
        return  # bind_advice_view owns this projection.
    if (result["road_context"].get("advice_scope") not in (None, "full")
            or plan.view == "advice_path" or not allows_card(trace, result, plan, rules)):
        suppress_view(trace, plan.view)


def _fields(row, fields):
    return {k: row[k] for k in fields}


def _range(result):
    return {
        "hours": [result["start_hour"], result["end_hour"]],
        **{
            k: list(result[k])
            for k in (
                "weekdays",
                "include_dates",
                "exclude_dates",
                "previous_dates",
                "current_dates",
            )
        },
        **_fields(
            result,
            ("coverage_threshold", "min_samples_per_hour", "expected_samples_per_hour"),
        ),
        "unit": "mph",
        "direction": _DIRECTION,
    }


def _select(result, road):
    cohort = road_cohort(result)
    visible = result.get("items", result.get("ranking", result.get("roads", [])))
    if road is None:
        selected = result.get("road_context", {}).get("selected") or []
        if len(selected) == 1:
            road = selected[0]
        elif visible and ("items" in result or visible[0]["drop"] > 0):
            road = visible[0]["name"]
    if not isinstance(road, str) or road not in cohort:
        raise ValueError("Select a road from the current cohort")
    if "items" in result and road not in {row["name"] for row in visible}:
        raise ValueError("Road outside the displayed selection")
    return cohort[road]


def _grid(result, road, coverage, sensor=None):
    row = _select(result, road)
    name = row["name"]
    scope = dict(entity_type="road", entity_id=name, **_range(result))
    if coverage and sensor is None:
        sensor = next(iter(row["site_ids"]), None)
    data = road_detail(result, name, sensor=sensor)
    if coverage and sensor is None:
        # A completely unpaired group still has stations to audit.
        sensor = data["sensors"][0]["sensor"]
        data = road_detail(result, name, sensor=sensor)
    datasets = {
        "cells": [
            _fields(
                c, _DATES + ("hour", "previous_qualified", "current_qualified") + _STATS
            )
            for c in data["cells"]
        ],
        "hourly": [
            _fields(h, ("hour", "eligible", "days_down", "days_total") + _STATS)
            for h in data["hourly"]
        ],
        "daily": [_fields(d, _DATES + _STATS) for d in data["daily"]],
        "sensors": data["sensors"],
    }
    if coverage:
        scope["sensor"] = sensor
        datasets["stations"] = data["stations"]
    reason = _status(row, result["coverage_threshold"])
    peak = row.get("peak")
    has_peak = not reason and peak and peak["eligible"] and peak["drop"] > 0
    summary = dict(
        **_fields(row, _STATS[:-1]),
        mapped_sites=row["mapped_sites"],
        reason=reason,
        eligible=not reason,
        rank=row["rank"] if not reason and row["drop"] > 0 else None,
        peak_hour=peak["hour"] if has_peak else None,
        peak_reason=None if has_peak else reason or "no_eligible_decline",
        days_down=peak["days_down"] if has_peak else None,
        days_total=peak["days_total"] if has_peak else None,
    )
    return {
        "kind": "road_coverage" if coverage else "road_hour_grid",
        "scope": scope,
        "datasets": datasets,
        "summary": summary,
        "algorithm": ROAD_ALGORITHM,
    }


def road_hour_grid(result, road=None):
    return _grid(result, road, False)


def road_coverage(result, road=None, *, sensor=None):
    return _grid(result, road, True, sensor)


def road_snapshot(result):
    """Keep the complete cohort, including non-declines and coverage failures."""
    if result.get("kind") == "road_snapshot":
        return result
    rows = []
    for row in road_cohort(result).values():
        reason = _status(row, result["coverage_threshold"])
        ranked = not reason and row["drop"] > 0
        rows.append(
            dict(
                name=row["name"],
                rank=row["rank"] if ranked else None,
                drop=None if reason else row["drop"],
                reason=reason,
                **_fields(row, ("pairs", "expected_pairs", "coverage")),
            )
        )
    return {
        "kind": "road_snapshot",
        "scope": _range(result),
        "roads": rows,
        "version": result.get("version"),
        "road_revision": result["road_revision"],
        "road_algorithm": ROAD_ALGORITHM,
    }


def scope_compare(before, after):
    """Join endpoints by exact road label under identical data and mapping."""
    a, b = road_snapshot(before), road_snapshot(after)
    if (
        not a.get("road_revision")
        or a.get("road_algorithm") != ROAD_ALGORITHM
        or any(
            a.get(k) != b.get(k) for k in ("version", "road_revision", "road_algorithm")
        )
        or any(
            a["scope"][k] != b["scope"][k]
            for k in (
                "unit",
                "direction",
                "min_samples_per_hour",
                "expected_samples_per_hour",
                "coverage_threshold",
            )
        )
    ):
        raise ValueError("Incompatible road snapshots")
    left, right = ({r["name"]: r for r in s["roads"]} for s in (a, b))
    if (
        not left
        or left.keys() != right.keys()
        or len(left) != len(a["roads"])
        or len(right) != len(b["roads"])
    ):
        raise ValueError("Different road cohorts")
    leaders = [
        next((name for name, r in side.items() if r["rank"] == 1), None)
        for side in (left, right)
    ]
    rows = []
    for name in left:
        point = {"name": name, "featured": name in leaders}
        for prefix, side in (("before", left), ("after", right)):
            for k in ("rank", "drop", "pairs", "expected_pairs", "coverage", "reason"):
                point[prefix + "_" + k] = side[name][k]
        rows.append(point)
    return {
        "kind": "scope_compare",
        "algorithm": ROAD_ALGORITHM,
        "scope": {
            "entity_type": "network",
            "entity_id": "METR-LA",
            "unit": "mph",
            "direction": _DIRECTION,
            "before": a["scope"],
            "after": b["scope"],
        },
        "summary": {"before_leader": leaders[0], "after_leader": leaders[1]},
        "datasets": {"roads": rows},
    }


def _case(result, road, hour):
    if "basis" in result:
        case = result
    elif (
        len(result.get("advice", [])) == 1
        and result["advice"][0].get("basis") == "scenario"
    ):
        case = result["advice"][0]
    else:
        row = _select(result, road)
        peak = row.get("peak")
        cases = [c for c in result.get("advice", []) if c.get("road") == row["name"]]
        if not peak or peak["drop"] <= 0 or len(cases) != 1:
            raise ValueError("No advice for this road and window")
        case = cases[0]
        if (
            case.get("basis") != "matched_days"
            or any(case.get(k) != peak[k] for k in ("hour", "days_down", "days_total"))
            or hour is not None
            and (type(hour) is not int or hour != peak["hour"])
        ):
            raise ValueError("Advice outside the observed peak")
        return case, dict(
            entity_type="road",
            entity_id=row["name"],
            hour=peak["hour"],
            **_range(result),
        )
    if road is not None or hour is not None:
        raise ValueError("A standalone case cannot be attached to a road")
    return case, {"entity_type": "observation", "entity_id": case["pattern"]}


def advice_path(result, road=None, *, hour=None):
    """Read-only paths. Never attach links or extrapolate an option to another hour."""
    from engine.diagnostic_advice import OPTIONS, POLICIES, requirements_for_options

    case, scope = _case(result, road, hour)
    pattern = case["pattern"]
    if pattern not in POLICIES or case["basis"] not in ("matched_days", "scenario"):
        raise ValueError("Unknown advice basis")
    context = result.get("road_context", {})
    publication = context.get("advice_publication")
    projection = context.get("presented_options")
    if result.get("kind") == "road_week":
        if not publication or publication["road"] != case.get("road"):
            raise ValueError("Unbound advice projection")
        phase = context.get("advice_scope")
        if phase not in (None, "full") and publication["phase"] != phase:
            raise ValueError("Changed advice phase")
        if not projection or publication["ids"] != projection.get(case["road"]):
            raise ValueError("Changed advice selection")
    datasets = {"paths": [], "options": [], "requirements": [], "citations": []}
    inputs = requirements_for_options()
    for path, opt, card in zip(
        case["paths"], case["options"], case["citations"], strict=True
    ):
        key = opt["id"]
        if (
            key not in POLICIES[pattern]
            or opt["actionable"] is not False
            or opt["card"] != OPTIONS[key][0]
            or card["id"] != opt["card"]
            or set(opt["missing"]) != set(inputs[key])
            or path
            != ["observation:" + pattern, "measure:" + key, "card:" + card["id"]]
        ):
            raise ValueError("Inconsistent knowledge path")
        if projection is not None and key not in projection.get(case.get("road"), ()):
            continue
        visible = _fields(opt, ("id", "card", "text", "actionable"))
        if publication:
            from engine.knowledge import NOTES
            from engine.road_delivery import check_text
            from engine.turn_view import local

            lang = publication["lang"]
            title, _, source = NOTES[card["id"]]["i18n"][lang]
            if (visible["text"] != local(lang, *OPTIONS[key][1:])
                    or card["title"] != title or card["source"] != source):
                raise ValueError("Unverified advice content")
            if publication["phase"] == "check":
                text = check_text(case["road"], case["hour"], opt, lang)
                if not text:
                    raise ValueError("Unverified prerequisites")
                visible["text"] = text
            elif publication["phase"] != "full":
                raise ValueError("Unbound advice phase")
        datasets["paths"].append(
            {"observation": path[0], "measure": path[1], "card": path[2]}
        )
        datasets["options"].append(visible)
        datasets["requirements"].extend(
            {"id": key, "missing": m} for m in opt["missing"]
        )
        datasets["citations"].append(_fields(card, ("id", "title", "source")))
    if publication and [opt["id"] for opt in datasets["options"]] != publication["ids"]:
        raise ValueError("Incomplete advice projection")
    summary = dict(
        **_fields(case, ("basis", "pattern", "days_down", "days_total")),
        actionable=False,
        reason=None if datasets["paths"] else "no_evidence",
    )
    return {
        "kind": "advice_path",
        "algorithm": "road_advice_v1",
        "scope": scope,
        "datasets": datasets,
        "summary": summary,
    }
