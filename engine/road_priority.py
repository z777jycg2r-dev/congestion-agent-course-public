"""A comparison is a projection of one verified road window, not a new decline rank."""

from fractions import Fraction
from math import isfinite
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict

Metric = Literal[
    "recurrence", "window_recurrence", "peak_drop", "window_drop", "coverage"
]
Direction = Literal["max", "min"]
Scope = Literal["displayed", "selected", "declining", "eligible"]


class PrioritySpec(BaseModel):
    """Planner-owned criterion only. The executor binds candidates and computes outcomes."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    metric: Metric
    direction: Direction
    scope: Scope


class PriorityRow(TypedDict):
    name: str
    rank: int
    value: float
    hour: int | None
    days_down: int | None
    days_total: int | None
    pairs: int
    expected_pairs: int


class Projection(TypedDict):
    metric: Metric
    direction: Direction
    scope: Scope
    hours: list[int]
    previous_dates: list[str]
    current_dates: list[str]
    coverage_threshold: float
    status: Literal["decided", "tie", "insufficient"]
    leaders: list[str]
    candidates: list[str]
    rows: list[PriorityRow]
    excluded: dict[str, str]


def _coverage(record):
    n, total = record.get("pairs"), record.get("expected_pairs")
    if type(n) is not int or type(total) is not int or not 0 < n <= total:
        return None
    return Fraction(n, total)


def compare(report, spec: PrioritySpec, *, subjects=()) -> Projection:
    """Rank exact fractions or unrounded losses. Never widen an explicit comparison.

    subjects are already bound by road_state to a selection or a displayed
    checkpoint. Neither the planner nor the writer supplies measured values.
    """
    from engine.weekly_diagnosis import road_cohort

    cohort = road_cohort(report)
    if spec.scope in ("declining", "eligible"):
        if subjects:
            raise ValueError("A network comparison cannot also select roads")
        names = [r["name"] for r in report["ranking"]]
        if spec.scope == "eligible":
            names.extend(r["name"] for r in report["other_roads"])
    else:
        names = list(dict.fromkeys(subjects))
    threshold = report["coverage_threshold"]
    start, end = report["start_hour"], report["end_hour"]
    dates = set(zip(report["previous_dates"], report["current_dates"], strict=True))
    excluded = {}
    scores = {}
    rows = []
    for name in names:
        road = cohort[name]
        coverage = _coverage(road)
        if not coverage or coverage < threshold:
            excluded[name] = "road_coverage"
            continue
        row, hour = road, None
        if spec.metric in ("recurrence", "peak_drop"):
            row = road.get("peak") or {}
            hour = row.get("hour")
            if (
                type(hour) is not int
                or not start <= hour < end
                or not row.get("eligible")
                or (_coverage(row) or 0) < threshold
                or not isfinite(row["drop"])
                or row["drop"] <= 0
            ):
                excluded[name] = "no_eligible_declining_hour"
                continue
        down = total = None
        if spec.metric in ("recurrence", "window_recurrence"):
            daily = [d for d in row["daily"] if d["pairs"] > 0]
            paired = {(d["previous_date"], d["current_date"]) for d in daily}
            if (
                not daily
                or len(paired) != len(daily)
                or not paired <= dates
                or sum(d["pairs"] for d in daily) != row["pairs"]
                or not all(isfinite(d["drop"]) for d in daily)
            ):
                excluded[name] = "incomplete_day_evidence"
                continue
            total = len(daily)
            down = sum(d["drop"] > 0 for d in daily)
            scores[name] = Fraction(down, total)
        elif spec.metric == "coverage":
            scores[name] = coverage
        else:
            if not isfinite(row["drop"]):
                raise ValueError("Invalid speed loss")
            scores[name] = row["drop"]
        rows.append(
            PriorityRow(
                name=name,
                rank=0,
                value=float(scores[name]),
                hour=hour,
                days_down=down,
                days_total=total,
                pairs=row["pairs"],
                expected_pairs=row["expected_pairs"],
            )
        )

    # Stable ordering for equal values is for display only, never a tiebreak.
    sign = -1 if spec.direction == "max" else 1
    rows.sort(key=lambda r: (sign * scores[r["name"]], r["name"]))
    for pos, row in enumerate(rows):
        if pos and scores[row["name"]] == scores[rows[pos - 1]["name"]]:
            row["rank"] = rows[pos - 1]["rank"]
        else:
            row["rank"] = pos + 1
    leaders = [r["name"] for r in rows if r["rank"] == 1] if len(rows) >= 2 else []
    return Projection(
        metric=spec.metric,
        direction=spec.direction,
        scope=spec.scope,
        hours=[start, end],
        previous_dates=list(report["previous_dates"]),
        current_dates=list(report["current_dates"]),
        coverage_threshold=threshold,
        rows=rows,
        candidates=names,
        excluded=excluded,
        leaders=leaders,
        status="insufficient"
        if not leaders
        else "tie"
        if len(leaders) > 1
        else "decided",
    )


_LABEL = {
    "recurrence": (
        "各路降幅最大小时的降速日占比",
        "Slower-day share at each road’s peak loss hour",
        "Tỷ lệ ngày chậm ở giờ giảm mạnh nhất của từng đường",
    ),
    "window_recurrence": (
        "整段降速日占比",
        "Window slower-day share",
        "Tỷ lệ ngày chậm trong cả khung giờ",
    ),
    "peak_drop": ("最大小时降幅", "Peak hourly loss", "Mức giảm giờ cao nhất"),
    "window_drop": (
        "整段均速降幅",
        "Window speed loss",
        "Mức giảm tốc độ cả khung giờ",
    ),
    "coverage": ("整段配对覆盖率", "Window pair coverage", "Độ phủ cặp cả khung giờ"),
}


def render(priority: Projection, lang: str, delivery=None) -> str:
    """Trusted comparison block. All subjects, positions and units come from the tool."""
    from functools import partial

    from engine.turn_view import local

    t = partial(local, lang)
    heading = t(*_LABEL[priority["metric"]])
    direction = (
        t("最高", "highest", "cao nhất")
        if priority["direction"] == "max"
        else t("最低", "lowest", "thấp nhất")
    )
    status = priority["status"]
    if status == "insufficient":
        verdict = t(
            "可比道路不足两条，无法比较",
            "Fewer than two comparable roads",
            "Không đủ hai đường để so sánh",
        )
    else:
        tie = t("并列", "tie ", "đồng hạng ") if status == "tie" else ""
        verdict = tie + direction + " · " + " / ".join(priority["leaders"])
    if delivery and delivery.fields == ("road",):
        # Never choose the first row to satisfy a singular layout on a tie.
        return " / ".join(priority["leaders"]) or verdict
    lines = [heading + " · " + verdict]
    for row in priority["rows"]:
        hour = row["hour"]
        when = "" if hour is None else f" {hour:02d}:00–{hour + 1:02d}:00"
        if row["days_total"] is not None:
            value = f"{row['days_down']}/{row['days_total']} ({row['value']:.1%})"
        elif priority["metric"] == "coverage":
            value = f"{row['pairs']}/{row['expected_pairs']} ({row['value']:.1%})"
        else:
            value = f"{row['value']:.2f} mph"
        lines.append(f"{row['name']}{when} · {value}")
    for name, reason in priority["excluded"].items():
        label = {
            "road_coverage": ("配对覆盖不足", "Insufficient coverage", "Thiếu độ phủ"),
            "no_eligible_declining_hour": (
                "无合格降速小时",
                "No qualifying slower hour",
                "Không có giờ giảm tốc đủ dữ liệu",
            ),
            "incomplete_day_evidence": (
                "可比日证据不足",
                "Insufficient day evidence",
                "Thiếu dữ liệu ngày",
            ),
        }
        lines.append(f"{name} · {t(*label[reason])}")
    single = delivery and (delivery.form == "line" or delivery.lines == 1)
    return (" · " if single else "\n").join(lines)
