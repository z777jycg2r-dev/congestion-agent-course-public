"""Locate the slowest observed sensor-hour on one raw METR-LA clock date."""
import json
import re
from datetime import date
from functools import lru_cache
from pathlib import Path

from engine.geo import load_network

_DATE = re.compile(r"(?<!\d)(20\d\d)[年/-](\d{1,2})[月/-](\d{1,2})(?:日|号)?(?!\d)")


def query_date(question):
    """Recognize a joint search for a sensor and an unknown hour on one day."""
    dates = _DATE.findall(question)
    if len(dates) != 1:
        return None
    if not (re.search(r"哪(?:一?[个段]|些)?(?:时间段?|时段|小时)|几点|什么时候|何时", question)
            and re.search(r"哪(?:一)?(?:条路|条道路|段路|个?路段|个传感器|个监测点)", question)
            and re.search(r"最(?:慢|堵|拥堵)|速度最低|均速最低", question)):
        return None
    # Leave restricted comparisons to the ordinary planner.
    remaining = _DATE.sub("", question)
    limited = (r"早高峰|晚高峰|上午|下午|晚上|凌晨|早上|工作日|周末|"
               r"(?:\d|[零一二三四五六七八九十])\s*(?:点|时至)|\d:\d|\d{6}|"
               r"昨天|前一天|第二天|相比|之间|[到至]\s*\d+月|附近|范围内|公里内|"
               r"事故|天气|施工|封路|原因|指数|车流量|预测")
    if re.search(limited, remaining):
        return None
    y, m, d = map(int, dates[0])
    return f"{y:04}-{m:02}-{d:02}"


@lru_cache(maxsize=1)
def _locations():
    roads = Path(__file__).resolve().parents[1] / "data/metr_la_tsl/nearest_roads.json"
    try:
        with roads.open(encoding="utf-8") as f:
            names = json.load(f)["by_sensor"]
    except FileNotFoundError:
        names = {}
    try:
        nodes = load_network()["nodes"]
    except FileNotFoundError:
        return {}
    return {n["id"]: {"lat": n["lat"], "lon": n["lon"], "nearest_road": names.get(n["id"])}
            for n in nodes}


def slowest(ds, day):
    import h5py
    import numpy as np

    result = {"date": day, "source": ds.source, "available": False}
    try:
        date.fromisoformat(day)
    except ValueError:
        return dict(result, reason="invalid_date")
    meta = ds.meta
    first, last = [v[:10] for v in meta["raw_time_range"]]
    result["coverage"] = [first, last]
    if not first <= day <= last:
        return dict(result, reason="out_of_range")
    unit = meta["time_unit"]
    start = np.datetime64(day, unit).astype("int64")
    hour_ticks = int(np.timedelta64(1, "h") / np.timedelta64(1, unit))
    with h5py.File(meta["file"], "r") as f:
        group = f[meta["h5_group"]]
        clock = group[meta["time_axis"]][:]
        lo, hi = np.searchsorted(clock, [start, start + 24 * hour_ticks])
        values = group["block0_values"][lo:hi]
        labels = group["block0_items"] if "block0_items" in group else group["axis0"]
        ids = [v.decode() if isinstance(v, bytes) else str(v) for v in labels[:]]
    hours = (clock[lo:hi] - start) // hour_ticks
    best = float("inf")
    matches = []
    for hour in range(24):
        samples = values[hours == hour]
        valid = np.isfinite(samples) & (samples > 0)
        counts = valid.sum(axis=0)
        means = np.full(len(ids), np.inf)
        np.divide(np.where(valid, samples, 0).sum(axis=0, dtype=np.float64), counts,
                  out=means, where=counts > 0)
        minimum = float(means.min())
        if not np.isfinite(minimum) or minimum > best:
            continue
        if minimum < best:
            matches.clear()
            best = minimum
        for i in np.flatnonzero(means == minimum):
            matches.append({"sensor_id": ids[i], "hour": hour, "samples": int(counts[i])})
    if not matches:
        return dict(result, reason="no_samples")
    # Hour, then sensor ID determines which tied observation the map opens first.
    matches.sort(key=lambda x: (x["hour"], x["sensor_id"]))
    for observation in matches:
        observation.update(_locations().get(observation["sensor_id"], {}))
    return dict(result, available=True, mean_mph=best, matches=matches, sensors=len(ids),
                expected_per_hour=60 // meta["raw_step_minutes"])


def describe(result, lang):
    day = result["date"]
    if not result["available"]:
        coverage = " – ".join(result.get("coverage", []))
        notes = {
            "invalid_date": ("日期无效。", "Invalid date.", "Ngày không hợp lệ."),
            "out_of_range": (f"已接入的日期范围为 {coverage}。", f"Available dates: {coverage}.",
                             f"Khoảng ngày có dữ liệu: {coverage}."),
            "no_samples": ("当天没有有效速度样本。", "No valid speeds on this day.",
                           "Không có mẫu tốc độ hợp lệ trong ngày này.")}
        return day + " · " + notes[result["reason"]][{"en": 1, "vi": 2}.get(lang, 0)]
    point = result["matches"][0]
    hour = point["hour"]
    period = f"{hour:02}:00–{hour:02}:59"
    road = point.get("nearest_road") or {}
    sid = point["sensor_id"]
    speed = f'{result["mean_mph"]:.2f} mph'
    count = f'{point["samples"]}/{result["expected_per_hour"]}'
    n = result["sensors"]
    ties = len(result["matches"])
    if lang == "en":
        nearby = f' (nearest mapped road: {road["name"]}, {road["d_m"]} m)' if road else ""
        text = f"On {day}, the lowest hourly mean speed across {n} sensors was {speed} at sensor {sid}{nearby}, {period}. Valid samples: {count}. Times use the source clock; timezone unverified."
        return text + (f" {ties} sensor-hours shared this minimum." if ties > 1 else "")
    if lang == "vi":
        nearby = f' (đường gần nhất: {road["name"]}, {road["d_m"]} m)' if road else ""
        text = f"Ngày {day}, trong {n} cảm biến, tốc độ trung bình theo giờ thấp nhất là {speed} tại cảm biến {sid}{nearby}, lúc {period}. Số mẫu hợp lệ: {count}. Giờ theo dữ liệu gốc, múi giờ chưa xác minh."
        return text + (f" Có {ties} cặp cảm biến–giờ cùng đạt mức này." if ties > 1 else "")
    nearby = f'（距地图上最近的 {road["name"]} 约 {road["d_m"]} 米）' if road else ""
    text = (f"{day}，{n} 个传感器中小时平均速度最低的是 {sid}{nearby}。"
            f"时段为 {period}，平均速度 {speed}，有效样本 {count}。时间按原始记录的钟面读取，时区待核实。")
    return text + (f"共有 {ties} 个传感器与时段组合并列最低。" if ties > 1 else "")
