"""Publication boundary for computed data only. This schema is not an LLM tool."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

KINDS = {
    "weekly_rank": ("ranking",),
    "weekly_profile": ("hourly", "daily", "speed_hourly", "speed_daily"),
    "score_pairs": ("slots", "curve"),
    "forecast_trace": ("points", "metrics", "splits"),
    "forecast_metrics": ("metrics", "splits"),
    "road_hour_grid": ("cells", "hourly", "daily", "sensors"),
    "road_coverage": ("cells", "hourly", "daily", "sensors", "stations"),
    "advice_path": ("paths", "options", "requirements", "citations"),
    "scope_compare": ("roads",),
}
FIELDS = set(
    """
entity_type entity_id slot_min hours weekdays sensors w0 w1 date_pairs unit direction
metric order limit complete_pairs min_coverage horizon_min calibration historical_backtest
start_time end_time previous_dates current_dates include_dates exclude_dates coverage_threshold
min_samples_per_hour expected_samples_per_hour before after sensor hour
rank paired_w0 paired_w1 delta pairs possible missing eligible reason delta_eligible
expected date0 date1 speed0 speed1 n0 n1 drop_pct weekday slot raw0 raw1 speed score
phase slots method mae rmse n common_n same_sample target_time origin_time observed
persistent hist_mean persistent_abs_error hist_mean_abs_error train_n observed_reason
persistent_reason hist_mean_reason previous current drop expected_pairs coverage
previous_date current_date previous_qualified current_qualified days_down days_total
previous_count current_count observation measure card id text actionable title source
name featured increased total leader peak_hour largest_increase_hour v_jam v_free
valid_readings raw_step_min n_train n_val n_test mapped_sites peak_reason basis pattern
before_leader after_leader
""".split()
) | {
    f"{side}_{field}"
    for side in ("before", "after")
    for field in ("rank", "drop", "pairs", "expected_pairs", "coverage", "reason")
}
ALGORITHMS = {
    "weekday_slot_v1",
    "weekday_slot_backtest_v1",
    "road_paired_hours_v1",
    "road_advice_v1",
}
SOURCE = Path(__file__).resolve().parents[2] / "data" / "METR-LA.h5"


@lru_cache(maxsize=2)
def _revision(size, stamp):
    with SOURCE.open("rb") as f:
        digest = sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()[:12]


def revision():
    stat = SOURCE.stat()
    return _revision(stat.st_size, stat.st_mtime_ns)


def validate(value, depth=0):
    if depth > 6:
        raise ValueError("nesting")
    if isinstance(value, dict):
        if value.keys() - FIELDS:
            raise ValueError("unknown fields", value.keys() - FIELDS)
        for key, item in value.items():
            if (
                key == "hour"
                and item is not None
                and (type(item) != int or not 0 <= item < 24)
            ):
                raise ValueError("hour")
            if key == "hours" and not (
                isinstance(item, (tuple, list))
                and len(item) == 2
                and all(type(i) == int for i in item)
                and 0 <= item[0] < item[1] <= 24
            ):
                raise ValueError("window")
            if (
                key == "sensor"
                and item is not None
                and not re.fullmatch("[0-9]{6}", str(item))
            ):
                raise ValueError("sensor")
            validate(item, depth + 1)
    elif isinstance(value, (tuple, list)):
        if len(value) > 2016:
            raise ValueError("array size")
        for item in value:
            validate(item, depth + 1)
    elif isinstance(value, str):
        if len(value) > 1024 or re.search(r"<[!/?a-z]|://|javascript:", value, re.I):
            raise ValueError("unsafe content")


def publish(view, ids):
    kind = view["kind"]
    names = KINDS[kind]
    sets = view["datasets"]
    if (
        not ids
        or len(ids) != (2 if kind == "scope_compare" else 1)
        or any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)
    ):
        raise ValueError("source")
    if (
        view["algorithm"] not in ALGORITHMS
        or names[0] not in sets
        or sets.keys() - set(names)
    ):
        raise ValueError("contract")
    if not all(
        isinstance(rows, list) and all(isinstance(r, dict) for r in rows)
        for rows in sets.values()
    ):
        raise ValueError("records")
    scope = view["scope"]
    if scope["entity_type"] == "sensor" and not re.fullmatch(
        "[0-9]{6}", scope["entity_id"]
    ):
        raise ValueError("entity")
    for value in (scope, view["summary"], *sets.values()):
        validate(value)
    source = dict(
        dataset="METR-LA",
        data_revision=revision(),
        result_ids=ids,
        algorithm=view["algorithm"],
        clock="source_wall_time",
    )
    actions = ["view_table", "export_csv", "export_json", "export_png"]
    if kind == "weekly_rank":
        actions += ["profile", "locate", "pairs"]
    elif kind == "weekly_profile":
        actions += ["pairs"]
    elif kind == "road_coverage":
        actions += ["station"]
    elif kind.startswith("forecast_"):
        actions += ["horizon"]
    result = dict(
        version="viz.v1",
        kind=kind,
        source=source,
        scope=scope,
        datasets=sets,
        summary=view["summary"],
        actions=actions,
    )
    raw = json.dumps(
        result, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode()
    result["id"] = ids[-1] + "/" + kind + "/" + sha256(raw).hexdigest()[:12]
    return result
