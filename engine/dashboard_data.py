# -*- coding: utf-8 -*-
"""Analytics Dashboard 共用数据层：看板接口与智能体工具读同一份数据。

设计边界（2026-11-23）：
- 服务端只有这里读 data/dashboard_stats.json 与 data/dashboard_daily.json，
  数字一律来自磁盘上的预计算产物，不重算、不补数、不让模型产数。
- 所有返回都带 provenance：源文件 MD5、日期范围、传感器范围、有效值口径。
- 看板观测速度、固定窗口的测点拥堵指数、末周按最近路名分组的配对均速分别统计。
- 按日 × 传感器 的 sum/cnt 支持「某天低速 Top10」；缺测用 cnt=0，NA 不是 0。
"""
from datetime import date as calendar_date
import hashlib
import json
import os
import threading

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STATS = os.path.join(_ROOT, "data", "dashboard_stats.json")
_DAILY = os.path.join(_ROOT, "data", "dashboard_daily.json")
_LOCK = threading.Lock()
_CACHE = {}


def _load(path, key):
    """按文件 mtime + MD5 缓存，避免每次调用重复解析 390KB JSON。"""
    with _LOCK:
        try:
            st = os.stat(path)
            hit = _CACHE.get(key)
            if hit and hit[0] == (st.st_mtime_ns, st.st_size):
                return hit[1]
            with open(path, "rb") as stream:
                raw = stream.read()
            d = json.loads(raw.decode("utf-8"))
            _CACHE[key] = ((st.st_mtime_ns, st.st_size), d)
            return d
        except (OSError, ValueError):
            return None


def stats():
    """全期看板统计（原 /api/dashboard 的返回体，一字不改）。"""
    return _load(_STATS, "stats")


def daily():
    """按日 × 传感器 统计（原 /api/dashboard_daily 的返回体）。"""
    return _load(_DAILY, "daily")


def raw_bytes(path, key):
    """给 HTTP 接口直接吐原始字节（与看板页面此前读到的一致）。"""
    with _LOCK:
        try:
            st = os.stat(path)
            hit = _CACHE.get(key + "_raw")
            if hit and hit[0] == (st.st_mtime_ns, st.st_size):
                return hit[1]
            with open(path, "rb") as stream:
                raw = stream.read()
            _CACHE[key + "_raw"] = ((st.st_mtime_ns, st.st_size), raw)
            return raw
        except OSError:
            return None


def stats_bytes():
    return raw_bytes(_STATS, "stats")


def daily_bytes():
    return raw_bytes(_DAILY, "daily")


def provenance(d):
    """统一口径标注，供看板与智能体回答共用。"""
    d = d or {}
    s = d.get("scope") or {}
    return {
        "source_file": d.get("source_file"),
        "source_md5": d.get("source_md5"),
        "md5_short": (d.get("source_md5") or "")[:12],
        "generated_at": d.get("generated_at"),
        "date_from": s.get("date_from"),
        "date_to": s.get("date_to"),
        "sensors": len((daily() or {}).get("sensors") or []) or 207,
        "sensor_scope": s.get("sensors") or "全量 207 个测点（axis0 全取）",
        "valid_rule": s.get("valid_rule") or "finite 且 v>0；0 与 NaN 为缺测，不插值",
        "speed_unit": s.get("speed_unit") or "原始文件未声明；项目工作口径按 mph 处理，单位未核实",
        "not_comparable_with": s.get("not_comparable_with") or
            "看板统计有效观测速度。固定窗口按测点计算 1–10 分拥堵指数，末周道路对比按最近路名分组计算配对小时均速，三者不可混算。",
    }


# ---------- 智能体查询 ----------
COV_MIN = 0.25  # 入榜覆盖门槛，与看板一致


def _rank(dy, i0, i1):
    """按窗口 [i0,i1] 重算每传感器均速并给低速 Top10。"""
    n_s = dy["n_sensors"]
    spd = dy["slots_per_day"]
    n_days = i1 - i0 + 1
    per_expected = spd * n_days
    p_sum = [0.0] * n_s
    p_cnt = [0] * n_s
    total_sum = 0.0
    total_cnt = 0
    for i in range(i0, i1 + 1):
        day = dy["daily"][i]
        for j in range(n_s):
            p_sum[j] += day["s"][j]
            p_cnt[j] += day["c"][j]
        total_sum += sum(day["s"])
        total_cnt += sum(day["c"])
    expected = n_s * spd * n_days
    ranked = []
    excluded = 0
    for j in range(n_s):
        cov = p_cnt[j] / per_expected if per_expected else 0
        if not p_cnt[j] or cov < COV_MIN:
            excluded += 1
            continue
        ranked.append({"sensor_id": dy["sensors"][j],
                       "mean": round(p_sum[j] / p_cnt[j], 4),
                       "n_valid": p_cnt[j],
                       "coverage": round(cov, 4)})
    ranked.sort(key=lambda x: (x["mean"], x["sensor_id"]))
    return {
        "kpi": {
            "total_sensors": n_s,
            "average_observed_speed": round(total_sum / total_cnt, 4) if total_cnt else None,
            "total_valid_observations": total_cnt,
            "expected_slots": expected,
            "data_completeness": round(total_cnt / expected, 6) if expected else None,
        },
        "top10": ranked[:10],
        "eligible": len(ranked),
        "excluded_below_threshold": excluded,
        "coverage_threshold": COV_MIN,
        "n_days": n_days,
    }


def query(question="", *, metric="overview", date=None, date_from=None,
          date_to=None, sensor_id=None, top_n=10, pick=None, window_days=None,
          select_n=None, order=None, weekdays=()):
    """智能体唯一入口。pick="lowest" 时在 119 天里按观测速度找最低的连续 N 天窗口。

    metric 取值：

    overview   全期四 KPI

    overview   全期四 KPI
    window     指定窗口汇总（KPI + 按日趋势 + 低速 Top10 + 站内深链接）
    daily      按日趋势（可给 date 取单日）
    hourly     日内曲线（全期）
    top_lowest 低速 Top10（全期、单日或日期区间）
    sensor     单传感器全期统计

    date 为单日；date_from/date_to 为闭区间。返回统一带 _trace。
    """
    st, dy = stats(), daily()
    if not st or not dy:
        return {"error": "看板统计不可用", "_trace": {"tool": "dashboard_stats"}}
    days = dy["days"]
    bad = None
    if date and date not in days:
        bad = date
    for d2 in (date_from, date_to):
        if d2 and d2 not in days:
            bad = bad or d2
    if bad:
        # 按看板的观测日期提示，独立于指数的固定窗口。
        return {"error": "日期不在 Analytics Dashboard 可查范围内",
                "kind": "dashboard_date_out_of_range",
                "asked_date": bad, "metric": metric,
                "available_from": days[0], "available_to": days[-1],
                "n_days": len(days),
                "dataset": "METR-LA 全量 207 个测点（axis0 全取，2012-03-01 ~ 2012-06-27，119 天）",
                "not_this": "测点拥堵指数的固定窗口是 2012-04-16 ~ 2012-05-13（28 天），看板另按所选日期统计观测速度",
                "example": "查看板 2012-05-07 的低速排名",
                "example2": "2012-03-01 当天低速 Top10 是哪些传感器",
                "source_md5": st.get("source_md5"),
                "_trace": {"tool": "dashboard_stats", "metric": metric,
                           "asked_date": bad,
                           "available_from": days[0], "available_to": days[-1]}}
    if date:
        i0 = i1 = days.index(date)
    else:
        i0 = days.index(date_from) if date_from else 0
        i1 = days.index(date_to) if date_to else len(days) - 1
    if i0 > i1:
        return {"error": "起始日期晚于结束日期", "date_from": days[i0],
                "date_to": days[i1], "_trace": {"tool": "dashboard_stats"}}
    window_pick = None
    if pick == "lowest":
        # 「连续最堵 N 天」：按窗口内有效观测算术均值找最低的一段。
        # 速度是原始数据实测，不是拥堵指数；口径见返回里的 caliber_note。
        n = int(window_days) if window_days else (i1 - i0 + 1)
        if n > i1-i0+1:
            return {"error":"指定范围不足所需天数"}
        n = max(n, 1)
        if 1 <= n <= len(days):
            best, best_i = None, None
            for s in range(i0, i1 - n + 2):
                seg = dy["daily"][s:s + n]
                tot = sum(sum(d["c"]) for d in seg)
                if not tot:
                    continue
                avg = sum(sum(d["s"]) for d in seg) / tot
                if best is None or avg < best:
                    best, best_i = avg, s
            if best_i is not None:
                i0, i1 = best_i, best_i + n - 1
                window_pick = {"mode": "lowest", "n_days": n,
                               "window_mean": round(best, 4),
                               "selected_because": "窗口中有效观测算术均值最低"}
    is_all = (i0 == 0 and i1 == len(days) - 1)
    is_single = (i0 == i1)
    n_days = i1 - i0 + 1
    scope_label = ("全期" if is_all else
                   ("单日 " + days[i0] if is_single else
                    "区间 %s ~ %s（%d 天）" % (days[i0], days[i1], n_days)))
    qp = "" if is_all else ("?date_from=%s&date_to=%s" % (days[i0], days[i1]))
    out = {"kind": "dashboard_stats", "metric": metric,
           "scope_label": scope_label,
           "date_from": days[i0], "date_to": days[i1], "n_days": n_days,
           "window_pick": window_pick,
           "caliber_note": ("看板只有原始观测速度，没有拥堵指数；"
                            "『最堵』按窗口内有效观测算术均值最低来理解，"
                            "仅作拥堵参考。固定窗口的测点指数与末周按最近路名分组的配对均速另算。"),
           "links": {"dashboard": "/dashboard" + qp,
                     "la_map": "/la-map",
                     "chicago": "/chicago",
                     "recurrence": "/recurrence"},
           "provenance": provenance(st)}
    if metric == "overview":
        # 带日期/区间时必须按窗口重算 KPI，不能拿全期 KPI 冒充窗口
        # （实测「全量看板 2012-03-01 的有效观测数」曾答成全期 6,519,002）。
        out["kpi"] = _rank(dy, i0, i1)["kpi"] if not is_all else st["kpi"]
    elif metric == "window":
        # 「任选连续 N 天看情况」：同一窗口的 KPI + 按日趋势 + 低速 Top10。
        r = _rank(dy, i0, i1)
        out["kpi"] = r["kpi"]
        out["daily"] = [x for x in st["daily"]
                        if days[i0] <= x["label"] <= days[i1]]
        out["n_buckets"] = len(out["daily"])
        out["top10"] = r["top10"][:min(int(top_n or 10), 10)]
        out["excluded_below_threshold"] = r["excluded_below_threshold"]
        out["coverage_threshold"] = r["coverage_threshold"]
        if out["top10"]:
            out["sensor_id"] = out["top10"][0]["sensor_id"]
    elif metric == "day_rank":
        # 「最拥堵三天 / 哪三天最堵」：按每日有效观测均速升序挑 N 个独立日期，
        # 允许不相邻；限定 date_from/date_to 时只在该区间内排名。
        # 低覆盖日期**保留不剔除**，覆盖率随结果返回并在图上露出；
        # 不另加覆盖门槛，避免把 6/1（56.7%）悄悄藏掉。
        k = min(max(int(select_n or 3), 1), len(days))
        cand = []
        for i in range(i0, i1 + 1):
            if weekdays and calendar_date.fromisoformat(days[i]).weekday() not in weekdays:
                continue
            x = st["daily"][i]
            exp = x.get("n_expected") or 0
            counts = dy["daily"][i]["c"]
            cand.append({"date": days[i], "mean": x.get("mean"),
                         "sensors_in_scope": dy["n_sensors"],
                         "sensors_with_valid_readings": int(np.count_nonzero(counts)),
                         "sensors_with_missing_readings": int(np.count_nonzero(np.less(counts, dy["slots_per_day"]))),
                         "n_valid": x.get("n_valid"),
                         "n_expected": exp,
                         "coverage": round(x["n_valid"] / exp, 4) if exp else None})
        # 2026-12-13：order=asc(默认,最堵/均速最低) / desc(最不堵/均速最高)。
        # 修复"最堵"与"最不堵"返回同一批日期的语义错误。
        _order = str(order or "asc").lower()
        if _order not in ("asc", "desc"):
            _order = "asc"
        if _order == "asc":
            cand.sort(key=lambda z: (z["mean"] if z["mean"] is not None else 1e9,
                                     z["date"]))
        else:
            cand.sort(key=lambda z: (-(z["mean"] if z["mean"] is not None else -1e9),
                                     z["date"]))
        if not cand:
            return {"error": "所选日期范围内没有匹配的日期"}
        out["ranking_days"] = len(cand)
        if weekdays:
            out["weekdays"] = list(weekdays)
        out["ranked_days"] = cand[:k]
        out["select_n"] = len(out["ranked_days"])
        out["order"] = _order
        out["coverage_threshold"] = None
        out["coverage_note"] = ("未按覆盖率剔除任何日期；覆盖率 = 当日有效观测数 / 当日预期槽数，"
                               "低覆盖日期可能受缺测影响，已在结果与趋势图中露出。")
        out["ranked_by"] = ("按每日有效观测均速%s（速度代理量，不等于拥堵结论）"
                            % ("升序：越低越接近拥堵" if _order == "asc" else "降序：越高越接近畅通"))
        out["scope_label"] = "独立日期排名（%d 个日期，可不相邻）" % len(out["ranked_days"])
        out["caliber_note"] = ("看板只有原始观测速度，没有拥堵指数；"
                              "『最堵』按每日有效观测均速最低来理解，是速度代理量，"
                              "仅作拥堵参考。固定窗口的测点指数与末周按最近路名分组的配对均速另算。")
        # 同时带区间与高亮：看板 KPI/趋势/传感器统计与问答用同一时间范围。
        # 未给显式区间时，取覆盖所选独立日期的最小连续区间，不用全期顶包。
        _sel = [x["date"] for x in out["ranked_days"]]
        # 用户给了显式区间 → 用该区间；否则只取覆盖所选独立日期的最小连续区间，
        # 不把全期 2012-03-01~06-27 塞进链接。
        if date_from or date_to:
            _lo, _hi = days[i0], days[i1]
        else:
            _lo, _hi = min(_sel), max(_sel)
        out["scope_from"], out["scope_to"] = _lo, _hi
        out["links"]["dashboard"] = (
            "/dashboard?date_from=" + _lo + "&date_to=" + _hi +
            "&highlight=" + ",".join(_sel))
    elif metric == "daily":
        out["daily"] = st["daily"] if is_all else [
            x for x in st["daily"] if days[i0] <= x["label"] <= days[i1]]
        out["n_buckets"] = len(out["daily"])
    elif metric == "hourly":
        from engine.evidence import profile
        rows = profile(days[i0], days[i1], sensor_id)
        if not rows:
            return {"error":"未找到该传感器","sensor_id":sensor_id,"_trace":{"tool":"dashboard_stats"}}
        out.update(hourly=rows, n_buckets=len(rows), sensor_id=sensor_id,
                   hourly_scope="all_period" if is_all and sensor_id is None else "filtered",
                   hourly_caliber="原始钟面小时，所选范围内有限正速度之和除以有效观测数，mph。空桶为 null。")
    elif metric == "top_lowest":
        r = _rank(dy, i0, i1) if not is_all else {
            # 全期产物用键 sensor，_rank 用 sensor_id → 统一为 sensor_id
            "top10": [{"sensor_id": x["sensor"],
                       "mean": x["mean"], "n_valid": x["n_valid"],
                       "coverage": x["coverage"]}
                      for x in st["lowest_avg_speed_top10"]],
            "excluded_below_threshold": None,
            "coverage_threshold": None,
            "n_days": len(days)}
        out.update(r)
        out["top_n"] = min(int(top_n or 10), len(out["top10"]))
        out["top10"] = out["top10"][:out["top_n"]]
        # 供「在地图上标出来」追问沿用同一份结果的传感器 ID
        if out["top10"]:
            out["sensor_id"] = out["top10"][0]["sensor_id"]
    elif metric == "sensor":
        sid = str(sensor_id or "")
        per = next((x for x in st["per_sensor"] if x["id"] == sid), None)
        if not per:
            return {"error": "未找到该传感器", "sensor_id": sid,
                    "_trace": {"tool": "dashboard_stats", "metric": metric}}
        out["sensor"] = per
        out["sensor_id"] = sid
    else:
        return {"error": "不支持的看板指标", "metric": metric,
                "supported": ["overview", "window", "daily", "hourly",
                              "top_lowest", "sensor"],
                "_trace": {"tool": "dashboard_stats"}}
    out["_trace"] = {
        "tool": "dashboard_stats",
        "metric": metric,
        # 2026-12-13：记录实际执行参数（含意图层补全后的值），不是原始默认值。
        "params": {"date": date, "date_from": date_from, "date_to": date_to,
                   "sensor_id": sensor_id, "top_n": top_n,
                   "metric": metric, "select_n": select_n, "order": order,
                   "pick": pick, "window_days": window_days},
        "effective_params": {"metric": metric, "select_n": out.get("select_n", select_n), "weekdays": list(weekdays),
                             "order": order, "date_from": days[i0],
                             "date_to": days[i1], "n_days": n_days},
        "data_version": (st.get("source_md5") or "")[:12],
        "source_md5": st.get("source_md5"),
        "date_from": days[i0], "date_to": days[i1], "n_days": n_days,
        "sensor_scope": provenance(st)["sensor_scope"],
        "valid_rule": provenance(st)["valid_rule"],
        "not_comparable_with": provenance(st)["not_comparable_with"],
        "computed_from": "预计算产物 dashboard_stats.json / dashboard_daily.json，未重算原始数据",
    }
    return out
