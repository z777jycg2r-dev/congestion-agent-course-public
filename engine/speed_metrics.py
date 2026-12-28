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
        return clarify(f"{day} 在所选范围内没有有效观测。")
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
