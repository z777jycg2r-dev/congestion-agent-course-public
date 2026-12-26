"""Opt-in live HTTP replay. Uses server results and independent HDF5 checks; no model judge."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
from verify_scope_batch import oracle, raw


def dialogues(data):
    def observed(day, sensor="", hours=()):
        c = dict(task="mean", start=day, sensor=sensor,
                 hour=str(hours[0]) if hours else "", stop=str(hours[1]) if hours else "")
        expected = oracle(c, data)
        def check(d, first):
            r = d["result"]
            return (r["date"] == day and (r.get("sensor_id") or "") == sensor
                    and list(r.get("hours_filter") or []) == list(hours)
                    and r["n_valid"] == expected["count"]
                    and abs(r["mean_mph"] - expected["mean"]) < 1e-5
                    and f'{expected["mean"]:.2f}' in d["answer"])
        return check

    def read(op, view, positions=(), gap=None):
        def check(d, first):
            r = d["result"]
            ok = (r["kind"] == "result_analysis" and r["op"] == op and r["view"] == view
                  and r["source_result_id"] == first["result_id"] and bool(first["result_id"])
                  and sorted(r["positions"]) == list(positions) and not d["trace"]["query_executed"])
            if gap is not None:
                ok = ok and abs(r["gap"]-gap) < .0001 and f"{gap:.4f}" in d["answer"]
            return ok
        return check

    def weekly(d, first):
        return d["tool"] == "compare_periods" and len(d["result"]["ranking_top"]) == 12

    def dates(month):
        rows = data[1]
        days = sorted((day for day in rows if day.startswith(month)),
                      key=lambda day: np.nanmean(rows[day][0]))[:3]
        return [(day,float(np.nanmean(rows[day][0]))) for day in days]

    may, april = dates("2012-05"), dates("2012-04")
    def ordered(expected):
        return lambda d, first: [x["date"] for x in d["result"]["ranked_days"]] == [x[0] for x in expected]

    x, hours = data[1]["2012-05-13"]
    means = [np.nanmean(x[hours == h]) for h in range(24)]
    def combined(view, op, gap=None):
        def check(d, first):
            a = d["result"]["analysis"]
            return (a["view"] == view and a["op"] == op and
                    d["trace"]["query_executed"] and d["trace"]["analysis_status"]=="success"
                    and (gap is None or (abs(a["gap"]-gap)<1e-5 and f"{gap:.4f}" in d["answer"])))
        return check

    return {
        "weekly": [
            ("哪条路这周恶化最严重", weekly),
            ("说人话，只说第一名，别给公式", read("pick","change",[1])),
            ("第二名和第一名差了多少？", read("gap","change",[1,2],.2090)),
            ("恶化最严重的就是最堵的吗？", read("leaders","change")),
            ("把第3和第5的差距也算一下", read("gap","change",[3,5],.1730)),
            ("所有测点里有几个改善了", read("counts","change")),
            ("那绝对最拥堵的三个呢", read("pick","level",[1,2,3])),
            ("再说说这个指标是什么意思", read("basis","level")),
            ("导出本次对话的json",lambda d,f: d["via"]=="meta-export" and not d.get("actions")),
            ("给我上一张卡的csv",lambda d,f: d["actions"][0]["result_id"]==f["result_id"] and d["actions"][0]["format"]=="csv"),
            ("如何导出本次会话？",lambda d,f: d["via"]=="export-help" and not d.get("actions"))],
        "profile":[
            ("5月13日全网平均速度是多少",observed("2012-05-13")),
            ("最快的时段呢？",read("max","hours")),
            ("最快和最慢相差多少",read("spread","hours",gap=max(means)-min(means))),
            ("那14号呢",observed("2012-05-14")),
            ("换成传感器764858",observed("2012-05-14","764858")),
            ("只看早上8点到10点",observed("2012-05-14","764858",(8,10))),
            ("改回全网",observed("2012-05-14",hours=(8,10))),
            ("昨天呢？",lambda d,f: d["result"]["needs_user"] and not d["trace"]["query_executed"])],
        "ranking":[
            ("5月均速最低的3天是哪几天",ordered(may)),
            ("第三名是哪天？",read("pick","days",[3])),
            ("第一和第三的均速差呢",read("gap","days",[1,3],round(may[2][1],4)-round(may[0][1],4))),
            ("换成4月，其他不变",ordered(april)),
            ("能把第二名画出来吗",lambda d,f: d["result"]["date"]==april[1][0] and d["result"]["show_map"])],
        "sensors":[
            ("2012年5月12日最慢的五个传感器",lambda d,f: len(d["result"]["top10"])==5),
            ("第二跟第四差多少",read("gap","sensors",[2,4],4.6697)),
            ("现在给我看实时路况",lambda d,f: d["result"]["kind"]=="realtime_unavailable")],
        "en":[
            ("Which road deteriorated the most this week?",weekly),
            ("Which one came third?",read("pick","change",[3])),
            ("How big is the gap between the top two?",read("gap","change",[1,2],.2090))],
        "combined-weekly":[
            ("请查周度拥堵变化，前两名的增幅差多少？",combined("change","gap",.2090)),
            ("换成第四和第五名呢？",read("gap","change",[4,5],.1322))],
        "combined-sensors":[
            ("请查2012年5月12日最慢的5个传感器，比较第二名和第四名的均速差",combined("sensors","gap",4.6697)),
            ("那第一名和最后一名呢？",read("gap","sensors",[1,5],8.2059))],
        "combined-dates":[
            ("查5月均速最低的3天，并算出第1名与第3名差几迈",combined("days","gap",.5938)),
            ("如果换成4月呢？",combined("days","gap",round(april[2][1],4)-round(april[0][1],4)))],
        "combined-count":[
            ("帮我对比一下两周，看看有几个测点改善了",combined("change","counts")),
            ("那恶化的呢？",read("counts","change"))]
    }


def replay(base, name, turns):
    sid = uuid4().hex
    first, ctx = None, None
    for q, check in turns:
        row = dict(thread=name, question=q, passed=False)
        try:
            body = json.dumps(dict(q=q, context=ctx, lang="en" if name=="en" else "zh",
                                   session_id=sid)).encode()
            req = Request(base+"/api/ask",body,{"Content-Type":"application/json"})
            with urlopen(req,timeout=120) as response:
                d = json.load(response)
            if first is None:
                first = d
            if d.get("result_id"):
                ctx = dict(result_id=d["result_id"])
            t = d["trace"]
            row.update(answer=d["answer"], via=d["via"], tool=t.get("tool") or d["tool"],
                       model_judged=t.get("model_judged"), fault=t.get("fault_type"), steps=t.get("steps"))
            row["passed"] = bool(row["model_judged"] and not row["fault"] and check(d,first))
        except Exception as exc:
            row["error"] = type(exc).__name__
        print(name, "PASS" if row["passed"] else "FAIL", q, flush=True)
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, help="Live calls incur model charges")
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    base = args.base.rstrip("/")
    cases = dialogues(raw())
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda name:list(replay(base,name,cases[name])),cases))
    rows = [r for group in results for r in group]
    args.report.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    print(sum(r["passed"] for r in rows),"/",len(rows))
    if not all(r["passed"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
