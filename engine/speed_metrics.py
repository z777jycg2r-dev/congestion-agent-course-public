"""Shared daily METR-LA plans. No conversation state or model calls."""

import re
from dataclasses import dataclass
from datetime import date
from enum import Enum

from engine import evidence, hourly_speed

PROFILE = re.compile(
    r"速度曲线|车速曲线|速度变化|速度趋势|均速|平均速度|平均车速|几点最慢|哪个小时最慢|逐小时|每小时速度|speed (?:curve|profile)|average speed|tốc độ trung bình",
    re.I,
)


class Metric(str, Enum):
    SLOWEST = "daily_slowest_sensor"
    PROFILE = "observed_speed"


# The lowest sensor-hour and the lowest pooled hour are distinct metrics.
CATALOG = {
    Metric.SLOWEST: (
        "sensor,hour",
        "MIN(AVG(valid speed) by sensor and hour)",
        "METR-LA.h5",
    ),
    Metric.PROFILE: (
        "hour",
        "SUM(valid speed) / COUNT(valid speed)",
        "evidence.sqlite / METR-LA.h5",
    ),
}


@dataclass(frozen=True)
class SpeedPlan:
    metric: Metric
    day: str
    road: str | None = None
    sensor: str | None = None
    hour: int | None = None
    show_map: bool = True
    hours: tuple[int, int] | None = None

    def __post_init__(self):
        if self.hours and (self.metric != Metric.PROFILE or not 0 <= self.hours[0] < self.hours[1] <= 24):
            raise ValueError("Expected a half-open hourly interval")
        if not isinstance(self.metric, Metric):
            raise ValueError("Unknown speed metric")
        if self.sensor is not None and (
            self.road is not None or not re.fullmatch(r"[0-9]{6}", self.sensor)
        ):
            raise ValueError("Choose one sensor or road")
        if self.road is not None and self.road not in hourly_speed.road_groups():
            raise ValueError("Unknown road")
        if self.hour is not None and self.metric == Metric.PROFILE:
            raise ValueError("A daily curve cannot have an hour filter")

    def run(self, ds, lang):
        if ds.source != "METR-LA":
            raise ValueError("METR-LA required")
        params = {
            k: v
            for k, v in dict(
                date=self.day, road=self.road, sensor_id=self.sensor, hour=self.hour
            ).items()
            if v is not None
        }
        grain, aggregation, source = CATALOG[self.metric]
        trace = dict(
            tool=self.metric.value,
            params=params,
            aggregation=aggregation,
            grain=grain,
            data_source=ds.source,
            data_version=ds.version,
            source=source,
            scope="road" if self.road else "sensor" if self.sensor else "all_sensors",
            unit="mph",
            valid="finite positive speed",
            query_executed=False,
        )
        if self.metric == Metric.PROFILE:
            first, last = [x[:10] for x in ds.meta["raw_time_range"]]
            try:
                date.fromisoformat(self.day)
            except ValueError:
                return clarify("日期无效，请核对年月日。")
            if not first <= self.day <= last:
                return clarify(
                    f"{self.day} 超出 METR-LA 观测范围（{first} 至 {last}）。"
                )
            return _summary(self.day, self.road, self.sensor, lang, trace, self.hours)
        result = hourly_speed.slowest(
            ds, self.day, road=self.road, sensor=self.sensor, requested_hour=self.hour
        )
        trace["query_executed"] = result.get("reason") not in (
            "invalid_date",
            "invalid_hour",
            "out_of_range",
        )
        result.update(
            show_map=bool(self.show_map and result["available"]), _trace=trace
        )
        answer = (self.road + " · " if self.road else "") + hourly_speed.describe(
            result, lang or "zh"
        )
        return dict(
            answer=answer,
            tool=self.metric.value,
            trace=trace,
            result=result,
            params=params,
            via="deterministic",
            synth_via="deterministic",
            route=dict(tool=self.metric.value, params=params, via="deterministic"),
        )


def clarify(text, pending_day=None):
    return {
        "tool": "general",
        "via": "observation-scope",
        "answer": text,
        "result": {
            "kind": "intent_clarify",
            "needs_user": True,
            "pending_day": pending_day,
        },
        "trace": {"query_executed": False},
        "synth_via": "deterministic",
    }


def _summary(day, road, sensor, lang, trace, hours=None):
    members = hourly_speed.road_groups().get(road) if road else None
    if road and not members:
        return clarify("请重新选择道路。")
    rows = evidence.hourly_summary(day, members, sensor)
    if not rows:
        return clarify(f"METR-LA 未找到传感器 {sensor}，请核对编号。", day)
    if hours:
        trace["params"]["hours"] = list(hours)
        rows = [row for row in rows if hours[0] <= row["hour"] < hours[1]]
    valid = [row for row in rows if row["n_valid"]]
    if not valid:
        out = clarify(f"{day} 在所选范围内没有有效观测。", day)
        out["result"].update(date=day, hours_filter=hours, sensor_id=sensor, road=road,
                             available=False, hourly=rows, n_valid=0)
        out["trace"] = dict(trace, query_executed=True)
        return out
    n = sum(r["n_valid"] for r in valid)
    mean = sum(r["total"] for r in valid) / n
    low = min(valid, key=lambda r: r["mean"])
    labels = {
        "zh": ("全网", "传感器", "日均速度", "最低小时均速", "条有效观测"),
        "en": (
            "Network",
            "sensors",
            "Daily mean",
            "Lowest hourly mean",
            "valid readings",
        ),
        "vi": (
            "Toàn mạng",
            "cảm biến",
            "Trung bình ngày",
            "Trung bình giờ thấp nhất",
            "mẫu hợp lệ",
        ),
    }
    network, points, avg, slow, count = labels.get(lang, labels["zh"])
    scope = road or sensor or network
    if hours:
        scope += f" · [{hours[0]:02}:00, {hours[1]:02}:00)"
        avg = {"en":"Interval mean","vi":"Trung bình khoảng giờ"}.get(lang, "时段均速")
    size = rows[0]["sensors"]
    size_label = f"{size} 个{points}" if lang == "zh" else f"{size} {points}"
    answer = (
        f"{day} · {scope} · {size_label}\n\n{avg} {mean:.2f} mph，{n:,} {count}。"
        f"\n\n{slow} {low['hour']:02}:00–{low['hour']:02}:59 · {low['mean']:.2f} mph。"
    )
    if len(valid) < len(rows):
        missing = ", ".join(f"{row['hour']:02d}:00" for row in rows if not row["n_valid"])
        note = {"zh": "仅比较有读数的小时。缺测小时",
                "en": "Only observed hours were compared. Missing hours",
                "vi": "Chỉ so sánh các giờ có số liệu. Giờ thiếu dữ liệu"}[lang]
        answer += f"\n\n{note} · {missing}"
    trace["query_executed"] = True
    result = dict(
        date=day,
        road=road,
        sensor_id=sensor,
        hourly=rows, hours_filter=hours,
        mean_mph=mean,
        n_valid=n,
        sensors=size,
        scope_label=scope,
        kind="observed_speed",
        _trace=trace,
    )
    return {
        "answer": answer,
        "via": "observations",
        "synth_via": "deterministic",
        "params": trace["params"],
        "result": result,
        "tool": "observed_speed",
        "trace": trace,
    }


from typing import Annotated, Literal

import jmespath
from langchain.tools import ToolRuntime, tool
from pydantic import ConfigDict, Field, create_model

from engine import dashboard_data
from engine.turn_view import local

# Publish the same read-only catalog to the model and Pydantic. Without
# geographic data the tool can still take a date and a sensor or network scope.
_RoadLabel = Annotated[Literal[tuple(hourly_speed.road_groups()) or (None,)], Field(
    description="Optional exact nearest-road label selected by the user in this query or its context. These are sensor groups, not routes or destination matches.",
)]

_HOURLY_INTERVAL = "[hour:00, hour:59] inclusive, whole buckets only. A null mean indicates missing observations, exact outage boundaries unknown"

_COUNT_UNIT = (
    "一个样本是一个测点的一条五分钟读数。覆盖率按样本计算，同一测点可同时有有效和缺失样本。",
    "one sensor × one 5-minute sample. Coverage is a fraction of samples. A sensor can have both valid and missing samples.",
    "Một mẫu là một lần đo trong 5 phút tại một trạm. Độ phủ là tỷ lệ mẫu hợp lệ. Cùng một trạm có thể có cả mẫu hợp lệ và mẫu bị thiếu.",
)


@tool(response_format="content_and_artifact")
def day_rank(
    date: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    select_n: int = 3,
    order: Literal["asc", "desc"] = "asc",
    weekdays: tuple[int, ...] = (),
    runtime: ToolRuntime[dict] = None,
):
    """Rank independent METR-LA days by network mean mph (asc slowest, desc fastest).

    Ranking retains partial days. Daily means include reading coverage, the dashboard
    display value (mean) and the value for arithmetic (mean_unrounded).
    Use date (YYYY-MM-DD) for a single day's coverage fraction, valid and expected
    counts, or an inclusive date_from/date_to range. Weekdays run Monday=0 to Sunday=6.
    """
    result = dashboard_data.query(
        metric="day_rank", date=date, date_from=date_from, date_to=date_to,
        select_n=select_n, order=order, weekdays=weekdays,
    )
    facts = {key: result.get(key) for key in (
        "date_from", "date_to", "weekdays", "order", "ranking_days", "ranked_days", "error",
        "available_from", "available_to",
    )}
    # Shared evidence rows: display the dashboard mean, compare from full readings.
    for row in result.get("ranked_days", ()):
        if row["n_valid"]:
            row["mean_unrounded"] = sum(h["total"] for h in evidence.hourly_summary(row["date"])) / row["n_valid"]
    facts["count_unit"] = local(getattr(runtime, "context", {}).get("lang", "en"), *_COUNT_UNIT)
    return facts, {"tool": "dashboard_stats", "result": result, "trace": result.get("_trace", {"query_executed": False})}


@tool(response_format="content_and_artifact")
def dashboard_stats(
    metric: Literal["overview", "window", "daily", "hourly", "top_lowest"] = "overview",
    date: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    top_n: int = 10,
    pick: Literal["lowest"] | None = None,
    window_days: int | None = None,
    runtime: ToolRuntime[dict] = None,
):
    """Read METR-LA dashboard statistics for one ISO date or an inclusive date range.

    Overview includes network data_completeness. Window adds daily trends and slow
    sensors. Use pick='lowest' with window_days for the slowest consecutive window.
    Daily and hourly give mean mph by bucket. Top_lowest ranks sensors by mean mph.
    """
    result = dashboard_data.query(
        metric=metric, date=date, date_from=date_from, date_to=date_to,
        top_n=top_n, pick=pick, window_days=window_days,
    )
    facts = {key: result.get(key) for key in (
        "metric", "date_from", "date_to", "n_days", "window_pick", "kpi", "daily",
        "hourly", "top10", "coverage_threshold", "sensor_id", "sensor", "error",
        "available_from", "available_to",
    )}
    facts["hourly_interval"] = _HOURLY_INTERVAL
    facts["missing_hour_labels"] = jmespath.search("hourly[?mean == `null`].hour", result)
    facts["count_unit"] = local(getattr(runtime, "context", {}).get("lang", "en"), *_COUNT_UNIT)
    return facts, {"tool": "dashboard_stats", "result": result, "trace": result.get("_trace", {"query_executed": False})}


@tool(response_format="content_and_artifact")
def daily_slowest_sensor(
    runtime: ToolRuntime[dict],
    date: str,
    road: _RoadLabel | None = None,
    sensor_id: str | None = None,
    hour: int | None = None,
    show_map: bool = False,
):
    """Display a historical day map INLINE in chat using show_map=true, without leaving the conversation.
    Returns the minimum sensor-hour mean mph and all ties on that ISO date.
    evidence.eligible_groups counts sensor-hours with valid readings, not unique sensors over a day.
    Use the date from day_rank for a requested ranked day. A read-only observation needs no map.

    Optionally restrict to one road or six-digit sensor_id and a clock hour (0–23).
    """
    out = SpeedPlan(
        Metric.SLOWEST, date, road=road, sensor=sensor_id, hour=hour, show_map=show_map,
    ).run(runtime.context["agent"].ds, runtime.context["lang"])
    result = out["result"]
    facts = {key: result.get(key) for key in (
        "date", "road", "sensor_id", "requested_hour", "available", "show_map", "reason",
        "mean_mph", "evidence", "matches", "expected_per_hour",
    )}
    facts["inline_map"] = dict(requested=result.get("show_map"), placement="below_answer", rendered_by="browser")
    return facts, {"tool": out["tool"], "result": result, "trace": out["trace"]}


@tool(response_format="content_and_artifact")
def observed_speed(
    runtime: ToolRuntime[dict],
    date: str,
    road: _RoadLabel | None = None,
    sensor_id: str | None = None,
    hours: tuple[int, int] | None = None,
    view: Literal["value", "none", "hourly"] = "none",
):
    """Read pooled mean mph, valid counts and hourly readings for one ISO date.
    For observations of a named sensor group, the user supplies that group in the conversation.
    A destination alone gives no matching sensor group or route.

    Use view=value for just the mean with unit, none for textual details, hourly for a chart or trend.
    Each hourly row h covers h:00 through h:59 inclusive. Scope is the network, one road or one six-digit sensor_id. Hours are [start, end)
    on the source clock, e.g. [8, 9] for the hour starting at 08:00.
    """
    out = SpeedPlan(
        Metric.PROFILE, date, road=road, sensor=sensor_id, hours=hours,
    ).run(runtime.context["agent"].ds, runtime.context["lang"])
    result = out["result"]
    if hours is None and result.get("hourly"):
        per_hour = 60 // runtime.context["agent"].ds.meta["raw_step_minutes"]
        expected = sum(row["sensors"] for row in result["hourly"]) * per_hour
        result.update(n_expected=expected, coverage=result["n_valid"] / expected)
    facts = {key: result.get(key) for key in (
        "date", "road", "sensor_id", "hours_filter", "mean_mph", "n_valid",
    )}
    facts.update({key: result[key] for key in ("n_expected", "coverage") if key in result})
    facts["hourly"] = [
        dict(hour=row["hour"], mean_mph=row["mean"], n_valid=row["n_valid"],
             sensors_with_valid_readings=row["reporting_sensors"],
             sensors_in_scope_including_missing=row["sensors"])
        for row in result.get("hourly", [])
    ]
    out["trace"]["view"] = view
    facts["sample_unit"] = "one 5-minute reading at one sensor"
    facts["hourly_interval"] = _HOURLY_INTERVAL
    facts["missing_hour_labels"] = jmespath.search("hourly[?mean == `null`].hour", result)
    facts["available"] = bool(result.get("n_valid"))
    presentation = {"value": {"mean_mph": facts["mean_mph"], "available": facts["available"]},
                    "none": facts, "hourly": facts}
    return presentation[view], {"tool": out["tool"], "result": result, "trace": out["trace"]}


@tool(response_format="content_and_artifact")
def sensor_summary(sensor_id: str):
    """Full-period statistics for one METR-LA sensor. For a date or hours use observed_speed."""
    result = dashboard_data.query(metric="sensor", sensor_id=sensor_id)
    return result, dict(tool="dashboard_stats", result=result, trace=result["_trace"])


OBSERVATION_TOOLS = [day_rank, dashboard_stats, daily_slowest_sensor, observed_speed, sensor_summary]

# Preserve LangChain's injected runtime and inferred types. A misspelled
# scope argument must not disappear before the speed tools see it.
for _tool in OBSERVATION_TOOLS:
    _tool.args_schema = create_model(
        _tool.name, __base__=_tool.args_schema, __config__=ConfigDict(extra="forbid")
    )
