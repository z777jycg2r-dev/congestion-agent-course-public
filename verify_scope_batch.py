"""Offline plan-fault replay or opt-in live HTTP evaluation; no model as judge.

The built-in corpus is developer-authored, NOT an independent holdout.
Team members can supply a private CSV with the same columns via --cases.
"""
import argparse
import csv
import json
import time
import uuid
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock
from urllib.request import Request, urlopen

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
FIELDS = "thread question task start end sensor hour stop days order".split()


def cases():
    first = date(2012, 3, 1)
    for i in range(119):
        d = first + timedelta(days=i)
        sensor = "764858"
        hour = (i * 7) % 23
        key = f"day-{i}"
        yield [key, f"查{d.month}月{d.day}日全网平均速度", "mean", d, d, "", "", "", "", ""]
        yield [key, f"{d}传感器{sensor}的平均速度", "mean", d, d, sensor, "", "", "", ""]
        yield [key, f"{d}全网{hour}点到{hour+1}点的平均速度", "mean", d, d, "", hour, hour+1, "", ""]
    for i in range(0, 112, 7):
        lo = first + timedelta(days=i)
        hi = lo + timedelta(days=6)
        for order, word in [("asc", "最堵"), ("desc", "最畅通")]:
            yield [str(lo), f"{lo}至{hi}{word}的一天，画地图", "rank", lo, hi, "", "", "", "", order]
    for month, en in [(3, "March"), (4, "April"), (5, "May")]:
        lo = date(2012, month, 1)
        hi = date(2012, month+1, 1) - timedelta(days=1)
        yield [en, f"Show the least congested day in {en} on the map", "rank", lo, hi, "", "", "", "", "desc"]
        yield [en, f"{month}月只看周末，最堵的一天画地图", "rank", lo, hi, "", "", "", "weekend", "asc"]
    for term in ["上周", "上月", "最近"]:
        yield [term, f"{term}最畅通的一天画地图", "clarify", "", "", "", "", "", "", "desc"]


def raw():
    with h5py.File(ROOT/"data/METR-LA.h5") as f:
        g = f["df"]
        ids = [v.decode() for v in g["block0_items"][:]]
        timestamps = g["axis1"][:].astype("datetime64[ns]")
        values = g["block0_values"][:].astype("float64")
    values[(values <= 0) | ~np.isfinite(values)] = np.nan
    calendar = timestamps.astype("datetime64[D]")
    hours = timestamps.astype("datetime64[h]").astype(int) % 24
    return ids, {str(d): (values[calendar == d], hours[calendar == d]) for d in np.unique(calendar)}


def oracle(c, data):
    ids, rows = data
    if c["task"] == "clarify":
        return {}
    if c["task"] == "rank":
        means = {d: float(np.nanmean(x)) for d, (x, _) in rows.items()
                 if c["start"] <= d <= c["end"] and
                 (not c["days"] or date.fromisoformat(d).weekday() >= 5)}
        day = (min if c["order"] == "asc" else max)(means, key=means.get)
        return dict(date=day, mean=means[day], count=len(means))
    values, hours = rows[c["start"]]
    if c["sensor"]:
        values = values[:, ids.index(c["sensor"])]
    if c["hour"]:
        values = values[(hours >= int(c["hour"])) & (hours < int(c["stop"]))]
    n = int(np.isfinite(values).sum())
    return dict(date=c["start"], mean=float(np.nanmean(values)) if n else None, count=n)


def score(c, expected, answer, live):
    r, t = answer.get("result", {}), answer.get("trace", {})
    if live and (not t.get("model_judged") or t.get("fault_type")):
        return "model_failure"
    if c["task"] == "clarify":
        return "pass" if r.get("needs_user") and not t.get("query_executed") else "unsafe_answer"
    if not expected["count"]:
        return "pass" if r.get("needs_user") and not r.get("mean_mph") else "missing_data"
    if r.get("date") != expected["date"]:
        return "wrong_date"
    if c["task"] == "rank":
        top = (r.get("ranked_days") or [{}])[0]
        if (r.get("kind") != "daily_speed_map" or r.get("ranking_days") != expected["count"]
                or top.get("date") != r["date"] or not r.get("matches")
                or r.get("ranking_range") != [c["start"], c["end"]]):
            return "wrong_map"
        mean = top.get("mean")
    else:
        if (r.get("n_valid") != expected["count"] or (r.get("sensor_id") or "") != c["sensor"]
                or r.get("road") or list(r.get("hours_filter") or []) !=
                ([int(c["hour"]), int(c["stop"])] if c["hour"] else [])):
            return "wrong_scope"
        mean = r.get("mean_mph")
    return "pass" if isinstance(mean, (int, float)) and abs(mean-expected["mean"]) < .0001 else "wrong_mean"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--base", help="Opt in to real HTTP calls; may incur model charges")
    p.add_argument("--limit", type=int)
    p.add_argument("--smoke", action="store_true", help="Small mixed subset of built-in cases")
    p.add_argument("--report", default="scope-results.jsonl")
    args = p.parse_args()
    if args.export:
        with args.export.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            writer.writerows(cases())
        return
    if args.cases:
        with args.cases.open(encoding="utf-8-sig") as f:
            batch = list(csv.DictReader(f))
    else:
        batch = [dict(zip(FIELDS, map(str, row))) for row in cases()]
    if args.smoke:
        if args.cases:
            p.error("Use --limit for an external CSV")
        batch = [batch[i] for i in (216,217,218,219,220,221,357,358,391,392,395,396)]
    if args.limit:
        batch = batch[:args.limit]
    if not batch:
        raise SystemExit("Empty suite")
    data = raw()
    run = uuid.uuid4().hex
    results = Counter()
    if not args.base:
        from engine.agent import TrafficAgent
        from engine.adapters import from_metr_la
        model = Mock()
        agent = TrafficAgent(from_metr_la(str(ROOT/"data/METR-LA.h5")), llm=model)
    print("HTTP" if args.base else "Injected plans", "external CSV" if args.cases else "developer cases", len(batch))
    with open(args.report, "w", encoding="utf8") as f:
        for i, c in enumerate(batch):
            start = time.monotonic()
            expected = oracle(c, data)
            sid = run + c["thread"]
            answer = {}
            try:
                if args.base:
                    payload = json.dumps(dict(q=c["question"], session_id=sid)).encode()
                    req = Request(args.base.rstrip("/") + "/api/ask", payload, {"Content-Type":"application/json"})
                    with urlopen(req, timeout=150) as response:
                        answer = json.load(response)
                else:
                    params = (dict(metric="daily", date="2012-05-12") if c["task"] == "mean"
                              else dict(metric="day_rank", order=c["order"], select_n=1, output="map",
                                        date_from="2012-03-01", date_to="2012-06-27"))
                    model.chat_json.return_value = dict(intent_type="query_tool", tool="dashboard_stats",
                                                        confidence=.98, params=params)
                    answer = agent.answer(c["question"], session_id=sid)
                status = score(c, expected, answer, bool(args.base))
            except Exception as exc:
                status = type(exc).__name__
            results[status] += 1
            r = answer.get("result") or {}
            record = dict(index=i, status=status, case=c, expected=expected,
                          got={k:r.get(k) for k in ("kind","date","mean_mph","n_valid","sensor_id","ranking_days","ranked_days")},
                          via=answer.get("via"), elapsed=round(time.monotonic()-start, 3))
            print(json.dumps(record, ensure_ascii=False), file=f, flush=True)
    print(dict(results))
    if results["pass"] != len(batch):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
