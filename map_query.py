r"""Deterministic map-context query backend.

NO LLM call. Every number is computed from the real CSV files registered in
data/catalog.json, and every reply carries a trace (dataset, filters,
effective row count, source md5, query id). This makes the six end-to-end
acceptance cases reproducible even when the model endpoint is unavailable.

The LA branch receives recurrence_answer() by injection to avoid importing
agent_web.py (which imports this module).
"""
import calendar
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
CLAW = os.path.dirname(HERE)

# 可选的受约束语义理解客户端：由 Web 层启动时注入（本机/校内网有交大 API 时）。
# 只在确定性词表未命中时用于"口语→真实枚举"的白名单内映射；公网规则版不注入。
# 注意：所有数字仍由本模块确定性计算，LLM 只做条件理解，不碰数据、不生成数字。
_LLM = None


def set_llm(client):
    global _LLM
    _LLM = client
CATALOG_PATH = os.path.join(HERE, "data", "catalog.json")
# 芝加哥 CSV 的两种布局都要支持：
#   本机/校内网：项目上一级 芝加哥拥堵成因_试点/data/
#   公网托管包：ZIP 内随包携带，放在项目内 data/chicago/ 下（自包含，不依赖上级目录）
# 优先用存在的文件，避免换部署位置时旁路静默失效。
CHI_DATA = os.path.join(CLAW, "芝加哥拥堵成因_试点", "data")
CHI_DATA_BUNDLED = os.path.join(HERE, "data", "chicago")


def _chi_path(name):
    bundled = os.path.join(CHI_DATA_BUNDLED, name)
    if os.path.isfile(bundled):
        return bundled
    return os.path.join(CHI_DATA, name)


CSV_PATH = {
    "chicago_crashes": _chi_path("crashes.csv"),
    "chicago_permits": _chi_path("permits.csv"),
    "chicago_speed": _chi_path("congestion_2018_2023.csv"),
}
CITY_OF = {"metr_la": "la", "chicago_crashes": "chicago",
           "chicago_permits": "chicago", "chicago_speed": "chicago"}
CITY_WORDS = {
    "la": ("洛杉矶", "metr-la", "metr_la"),
    "chicago": ("芝加哥", "chicago", "michigan ave", "western ave"),
}
# 事故 CSV 实际覆盖年份（回源核查 2026-11-17，见 Chicago数据事实核查_20261117.md）。
# 用于把"数据不覆盖该年份"与"当前样本匹配 0 条"严格区分——两者含义不同。
CRASH_YEARS_COVERED = set(range(2015, 2027))
SPEED_DATE_COVERED = "2023-06-13"
_CACHE = {}


def _catalog():
    with open(CATALOG_PATH, encoding="utf-8") as f:
        return json.load(f)


def _rows(dataset_id):
    path = CSV_PATH[dataset_id]
    stat = os.stat(path)
    key = (dataset_id, stat.st_mtime_ns, stat.st_size)
    if _CACHE.get("key") != key:
        with open(path, encoding="utf-8-sig", newline="") as f:
            _CACHE["rows"] = list(csv.DictReader(f))
        _CACHE["key"] = key
    return _CACHE["rows"]


def _date(v):
    v = (v or "").strip()
    return v[:10] if re.match(r"^\d{4}-\d{2}-\d{2}", v) else None


def _hour(v):
    try:
        h = int(float((v or "").strip()))
        return h if 0 <= h <= 23 else None
    except (ValueError, TypeError):
        return None


def _num(v):
    # bbox 可能来自 JSON number 而不是字符串；字符串路径保留 CSV 用法。
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if f == f and abs(f) != float("inf") else None
    try:
        return float((v or "").strip())
    except (ValueError, TypeError, AttributeError):
        return None


def _in_bbox(row, bbox):
    if not bbox:
        return True
    lat, lon = _num(row.get("latitude")), _num(row.get("longitude"))
    if lat is None or lon is None:
        return False
    return bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]


def _city_in_question(q):
    low = (q or "").lower()
    for city, words in CITY_WORDS.items():
        if any(w in low for w in words):
            return city
    return None


def _base_trace(cat, dataset_id, ctx, computed_at, query_id):
    d = cat["datasets"][dataset_id]
    return {
        "dataset_id": dataset_id,
        "filter": {k: ctx.get(k) for k in
                   ("date_from", "date_to", "hour_from", "hour_to",
                    "street", "bbox", "selected_feature_id", "cause_exclude",
                    "cause_exclude_label", "cause_include", "cause_include_label",
                    "crash_type", "crash_type_label", "weather_condition",
                    "weather_condition_label", "cause_evidence", "needs_clarify",
                    "condition_via_llm", "condition_ledger", "parse_audit",
                    "llm_steps", "unresolved")},
        "source_file": d.get("file"),
        "source_md5": d.get("file_md5"),
        "catalog_generated_at": cat.get("generated_at"),
        "computed_at": computed_at,
        "query_id": query_id,
        "via": "deterministic",
        "llm_used": False,
        "is_slice": d.get("is_slice"),
        "slice_warning": d.get("slice_note"),
        "timezone_status": d.get("timezone_status"),
        "speed_unit": d.get("speed_unit"),
    }


def _reply(cat, ctx, dataset_id, status, tool, answer, result=None,
           extra_trace=None):
    computed_at = datetime.now().isoformat(timespec="seconds")
    qid = hashlib.md5(("%s|%s|%s" % (
        ctx.get("q", ""), json.dumps(ctx, sort_keys=True, ensure_ascii=False),
        computed_at)).encode("utf-8")).hexdigest()[:12]
    tr = _base_trace(cat, dataset_id, ctx, computed_at, qid)
    if extra_trace:
        tr.update(extra_trace)
    return {
        "answer": answer, "tool": tool, "via": "deterministic",
        "status": status,         "context_echo": {
            k: ctx.get(k) for k in
            ("dataset_id", "date_from", "date_to", "hour_from",
             "hour_to", "street", "bbox", "selected_feature_id", "cause_exclude",
                    "cause_exclude_label", "cause_include", "cause_include_label",
                    "crash_type", "crash_type_label", "weather_condition",
                    "weather_condition_label", "cause_evidence", "needs_clarify",
                    "condition_via_llm", "condition_ledger", "parse_audit",
                    "llm_steps", "unresolved")},
        "result": result or {}, "trace": tr,
    }


def _validate(ctx, cat):
    ds = ctx.get("dataset_id")
    if ds not in cat["datasets"]:
        return "unknown_dataset", "未知数据集 %r；可用：%s" % (
            ds, ", ".join(sorted(cat["datasets"])))
    d = cat["datasets"][ds]
    df, dt = ctx.get("date_from"), ctx.get("date_to")
    for v in (df, dt):
        if v and not re.match(r"^\d{4}-\d{2}-\d{2}$", str(v)):
            return "bad_filter", "日期必须是 YYYY-MM-DD：%r" % v
    if df and dt and df > dt:
        return "bad_filter", "date_from 晚于 date_to"
    rng = d.get("trusted_date_range") or d.get("date_range") or {}
    lo, hi = rng.get("from"), rng.get("to")
    if lo and df and df < lo:
        return "range_insufficient", (
            "请求起始 %s 早于样本可信范围 %s，不生成数字。" % (df, lo))
    if hi and df and df > hi:
        return "range_insufficient", (
            "请求起始 %s 已晚于样本可信范围上界 %s，不生成数字。" % (df, hi))
    if hi and dt and dt > hi:
        return "range_insufficient", (
            "请求结束 %s 超出样本可信范围 %s，不生成数字。" % (dt, hi))
    if lo and dt and dt < lo:
        return "range_insufficient", (
            "请求结束 %s 早于样本可信范围下界 %s，不生成数字。" % (dt, lo))
    hf, ht = ctx.get("hour_from"), ctx.get("hour_to")
    for v in (hf, ht):
        if v is not None and (not isinstance(v, int) or not 0 <= v <= 23):
            return "bad_filter", "hour_from / hour_to 必须是 0-23 的整数"
    if hf is not None and ht is not None and hf > ht:
        return "bad_filter", "hour_from 晚于 hour_to"
    bbox = ctx.get("bbox")
    if bbox is not None:
        if (not isinstance(bbox, list) or len(bbox) != 4
                or any(_num(x) is None for x in bbox)):
            return "bad_filter", "bbox 必须是 [lon_min, lat_min, lon_max, lat_max]"
        bbox = [_num(x) for x in bbox]
        if not (-180 <= bbox[0] < bbox[2] <= 180
                and -90 <= bbox[1] < bbox[3] <= 90):
            return "bad_filter", "bbox 数值越界或顺序错误"
        ctx["bbox"] = bbox
    return None, None


def _crash_stats(rows, ctx):
    df, dt = ctx.get("date_from"), ctx.get("date_to")
    hf, ht = ctx.get("hour_from"), ctx.get("hour_to")
    street = (ctx.get("street") or "").strip().lower()
    hours, years, streets, samples = Counter(), Counter(), Counter(), []
    matched_points = []   # 明细点（限量，仅用于局部查看/点击详情）
    grid = {}             # 全量网格计数：不截断，覆盖全部有坐标记录
    grid_ids = {}         # 每格前若干个真实记录 ID（供局部明细与验收对照）
    grid_hours = {}       # 每格按小时分桶（播放时段联动，GPT 第六轮）
    GRID_STEP = 0.01      # ~1km 网格
    matched = coord = 0
    focus = {}
    for r in rows:
        d = _date(r.get("crash_date"))
        if df and (not d or d < df):
            continue
        if dt and (not d or d > dt):
            continue
        h = _hour(r.get("crash_hour"))
        if hf is not None and (h is None or h < hf):
            continue
        if ht is not None and (h is None or h > ht):
            continue
        st = (r.get("street_name") or "").strip()
        if street and street not in st.lower():
            continue
        if not _in_bbox(r, ctx.get("bbox")):
            continue
        # 排除语义：主因与次因两个字段都要剔除（如"没有因让行出的事故"
        # 应同时排除 prim 与 sec 里的 YIELD 记录），否则会漏掉次因里的一类。
        excl = ctx.get("cause_exclude") or []
        prim = (r.get("prim_contributory_cause") or "").strip()
        sec = (r.get("sec_contributory_cause") or "").strip()
        if excl and (prim in excl or sec in excl):
            continue
        # 正向成因筛选：只保留主因或次因属于目标类别的事故
        incl = ctx.get("cause_include") or []
        if incl and not (prim in incl or sec in incl):
            continue
        # 碰撞类型筛选（first_crash_type）——与成因字段分开，不能用"有没有"判断
        ctype = ctx.get("crash_type") or []
        if ctype and (r.get("first_crash_type") or "").strip() not in ctype:
            continue
        # 2026-12-15：排除类碰撞类型（「排除追尾」）。原来只认包含，
        # 「下雨天排除追尾」被当成「下雨天追尾」，条数与正文都反向。
        ctex = ctx.get("crash_type_exclude") or []
        if ctex and (r.get("first_crash_type") or "").strip() in ctex:
            continue
        # 事故时天气状况 weather_condition（与成因字段 WEATHER 严格分开）
        wcond = ctx.get("weather_condition") or []
        if wcond and (r.get("weather_condition") or "").strip() not in wcond:
            continue
        matched += 1
        if h is not None:
            hours[h] += 1
        if d:
            years[d[:4]] += 1
        if st:
            streets[st] += 1
        lat, lon = _num(r.get("latitude")), _num(r.get("longitude"))
        if lat is not None and lon is not None:
            coord += 1
            if st and st not in focus:
                focus[st] = [round(lon, 5), round(lat, 5)]
            # 全量参与空间聚合：网格计数不受明细上限影响（GPT 第四轮）。
            gx = int(math.floor(lon / GRID_STEP))
            gy = int(math.floor(lat / GRID_STEP))
            key = "%d,%d" % (gx, gy)
            if key not in grid:
                grid[key] = [gx * GRID_STEP, gy * GRID_STEP, 0]
                grid_ids[key] = []
                grid_hours[key] = [0] * 24
            grid[key][2] += 1
            if h is not None and 0 <= h <= 23:
                grid_hours[key][h] += 1
            if len(grid_ids[key]) < 8:
                grid_ids[key].append((r.get("crash_record_id") or "").strip())
            # 明细点仍限量，但只用于放大后看局部，不代表总体分布。
            if len(matched_points) < 2000:
                matched_points.append({
                    "id": (r.get("crash_record_id") or "").strip(),
                    "lon": round(lon, 5), "lat": round(lat, 5),
                    "street": st, "cause": prim, "hour": h,
                })
        if len(samples) < 3:
            samples.append({
                "id": (r.get("crash_record_id") or "").strip(),
                "date": r.get("crash_date"), "hour": h, "street": st,
                "cause": (r.get("prim_contributory_cause") or "").strip(),
                "weather": (r.get("weather_condition") or "").strip(),
                "injuries": (r.get("injuries_total") or "").strip(),
                "lon": round(lon, 5) if lon is not None else None,
                "lat": round(lat, 5) if lat is not None else None,
            })
    return {
        "matched_rows": matched, "total_sample_rows": len(rows),
        "coord_rows": coord,
        "hour_distribution": {str(k): hours[k] for k in range(24)},
        "year_distribution": dict(sorted(years.items())),
        "top_streets": streets.most_common(8),
        "samples": samples,
        "focus_points": [{"street": k, "lonlat": v}
                         for k, v in list(focus.items())[:5]],
        "matched_points": matched_points,
        "matched_points_truncated": coord > len(matched_points),
        "grid": [{"lon": v[0], "lat": v[1], "n": v[2], "ids": grid_ids[k],
                  "by_hour": grid_hours[k]}
                 for k, v in sorted(grid.items(), key=lambda x: -x[1][2])],
        "grid_cells": len(grid),
        "grid_total_points": sum(v[2] for v in grid.values()),
        "grid_step": GRID_STEP,
        "grid_note": "全量有坐标记录参与网格计数；明细点限量仅用于局部查看",
    }


def _speed_stats(rows, ctx):
    """2023-06-13 单日速度切片的低速排名（严格口径）。

    -1 是缺测哨兵（实测 56,969 / 135,063 = 42.2%），不得当 0 或真实速度。
    speed=0 的含义未核实——不能称"真实 0"，也不擅自排除：两版都算
    （exclude_zero / include_zero），让用户看差异；排名默认用 include_zero
    （0 是合法速度数值且非哨兵），但两版都随结果返回。
    覆盖率按"预期槽数"算：采样间隔实测中位 614 秒（~10.2 分钟），
    1 小时预期约 6 槽；预期/已取得/有效/覆盖率/时间跨度都返回。
    覆盖率 <50% 是项目原型筛选规则（非官方），标注且不参与排名；
    比较更高门槛下排名是否明显变化见 verify_speed_zero.py。
    只做"低速排名"，不称"拥堵最严重"（无可靠基准速度）。
    """
    hf, ht = ctx.get("hour_from"), ctx.get("hour_to")
    # 采样间隔（回源实测）：单路段全天 129 槽 / 23.67h，中位 614 秒。
    SAMPLE_SEC = 614.0
    by_seg = {}
    for r in rows:
        # 速度 CSV 的时间是 ISO（2023-06-13T00:10:15.000），_hour 只认纯数字小时，
        # 这里单独解析 T 后的小时；也兼容纯数字 hour 字段。
        tv = str(r.get("time") or "").strip()
        mh = re.search(r"T(\d{1,2}):", tv)
        hh = int(mh.group(1)) if mh else _hour(r.get("hour"))
        if hf is not None and (hh is None or hh < hf):
            continue
        if ht is not None and (hh is None or hh > ht):
            continue
        sid = str(r.get("segment_id") or "").strip()
        if not sid:
            continue
        d = by_seg.setdefault(sid, {"n_total": 0, "n_valid": 0, "n_missing": 0,
                                    "n_zero": 0, "sum_pos": 0.0, "n_pos": 0,
                                    "street": (r.get("street") or "").strip(),
                                    "first_t": tv, "last_t": tv})
        d["n_total"] += 1
        if tv < d["first_t"]:
            d["first_t"] = tv
        if tv > d["last_t"]:
            d["last_t"] = tv
        v = _num(r.get("speed"))
        if v is None or v < 0:
            d["n_missing"] += 1             # -1 哨兵，不当 0
        elif v == 0:
            d["n_zero"] += 1                # 含义待核实，两版都算
        else:
            d["n_pos"] += 1
            d["sum_pos"] += v
    # 预期槽数：查询窗口时长 / 采样间隔（单段全天 129 槽 / 23.67h 实测）
    if hf is not None and ht is not None:
        span_sec = (ht - hf + 1) * 3600.0
    else:
        span_sec = 23.67 * 3600.0
    expected = max(1, int(round(span_sec / SAMPLE_SEC)))
    out = []
    for sid, d in by_seg.items():
        n_valid_inc = d["n_pos"] + d["n_zero"]   # 纳入 0 的有效数
        n_valid_exc = d["n_pos"]                 # 排除 0 的有效数
        cov_inc = 100.0 * n_valid_inc / expected if expected else 0.0
        mean_inc = ((d["sum_pos"] + 0.0) / n_valid_inc) if n_valid_inc else None
        mean_exc = (d["sum_pos"] / n_valid_exc) if n_valid_exc else None
        out.append({
            "segment_id": sid, "street": d["street"],
            "mean_speed": round(mean_inc, 2) if mean_inc is not None else None,   # 默认含 0
            "mean_exclude_zero": round(mean_exc, 2) if mean_exc is not None else None,
            "mean_include_zero": round(mean_inc, 2) if mean_inc is not None else None,
            "expected_slots": expected, "observed_slots": d["n_total"],
            "n_pos": d["n_pos"], "n_zero": d["n_zero"], "n_missing": d["n_missing"],
            "n_valid": n_valid_inc,
            "coverage_pct": round(cov_inc, 1),
            "coverage_exclude_zero_pct": round(100.0 * n_valid_exc / expected, 1) if expected else 0.0,
            "first_seen": d["first_t"], "last_seen": d["last_t"],
            "low_coverage": cov_inc < 50,
        })
    ranked = sorted([x for x in out if x["mean_speed"] is not None and not x["low_coverage"]],
                    key=lambda x: x["mean_speed"])
    low = [x for x in out if x["low_coverage"]]
    return {"ranked": ranked, "low_coverage": low, "n_segments": len(out),
            "n_ranked": len(ranked), "hour_from": hf, "hour_to": ht,
            "expected_slots": expected, "sample_interval_sec": SAMPLE_SEC,
            "zero_speed_status": "UNVERIFIED（162 条 speed=0 含义未核实，排名默认纳入 0 并同时给出排除版）",
            "coverage_rule": "项目原型规则：有效槽/预期槽<50% 不参与排名（非官方阈值）"}


def _cause_stats(rows, ctx):
    """事故成因类型分布（真实 CSV 实算，不翻译、不改名）。
    用于回答"能否按某类事故在地图上标出"这类能力问句。"""
    causes = Counter()
    with_coord = Counter()
    total = 0
    for r in rows:
        # 与 _crash_stats 同口径：日期 / 小时 / 街道 / bbox 过滤
        d = _date(r.get("crash_date"))
        df, dt = ctx.get("date_from"), ctx.get("date_to")
        if df and (not d or d < df):
            continue
        if dt and (not d or d > dt):
            continue
        h = _hour(r.get("crash_hour"))
        hf, ht = ctx.get("hour_from"), ctx.get("hour_to")
        if hf is not None and (h is None or h < hf):
            continue
        if ht is not None and (h is None or h > ht):
            continue
        st = (r.get("street_name") or "").strip()
        street = (ctx.get("street") or "").strip().lower()
        if street and street not in st.lower():
            continue
        if not _in_bbox(r, ctx.get("bbox")):
            continue
        cause = (r.get("prim_contributory_cause") or "").strip()
        if not cause:
            continue
        # 排除语义（如"没有因为让行出的事故"）：主因+次因都按真实枚举剔除，
        # 只认精确匹配，不做模糊替换，避免误伤其它成因。
        excl = ctx.get("cause_exclude") or []
        sec = (r.get("sec_contributory_cause") or "").strip()
        if excl and (cause in excl or sec in excl):
            continue
        incl = ctx.get("cause_include") or []
        if incl and not (cause in incl or sec in incl):
            continue
        total += 1
        causes[cause] += 1
        lat, lon = _num(r.get("latitude")), _num(r.get("longitude"))
        if lat is not None and lon is not None:
            with_coord[cause] += 1
    return {"causes": causes.most_common(12), "total": total,
            "with_coord": dict(with_coord)}


def _permit_stats(rows, ctx):
    df, dt = ctx.get("date_from"), ctx.get("date_to")
    st_filter = (ctx.get("street") or "").strip().lower()
    status_filter = (ctx.get("status") or "").strip().lower()
    statuses, types, samples = Counter(), Counter(), []
    matched = coord = 0
    for r in rows:
        d = _date(r.get("applicationstartdate"))
        # 脏日期（1717 / 2115 / 0001）不参与日期筛选结果
        if not d or d < "1990-01-01" or d > "2030-12-31":
            continue
        if df and d < df:
            continue
        if dt and d > dt:
            continue
        status = (r.get("applicationstatus") or "").strip()
        wt = (r.get("worktypedescription") or "").strip()
        # permits.csv 的街道字段是 streetname；worktypedescription 是工程类型，
        # 拿它当街道过滤会把所有正常街道查询误判为 0 条。
        st = (r.get("streetname") or "").strip()
        if status_filter and status_filter not in status.lower():
            continue
        if st_filter and st_filter not in st.lower():
            continue
        if not _in_bbox(r, ctx.get("bbox")):
            continue
        matched += 1
        statuses[status or "未填写"] += 1
        types[wt or "未填写"] += 1
        lat, lon = _num(r.get("latitude")), _num(r.get("longitude"))
        if lat is not None and lon is not None:
            coord += 1
        if len(samples) < 3:
            samples.append({
                "id": (r.get("uniquekey") or "").strip(),
                "number": (r.get("applicationnumber") or "").strip(),
                "status": status, "start": r.get("applicationstartdate"),
                "end": r.get("applicationenddate"),
                "worktype": wt, "street": st,
                "lon": round(lon, 5) if lon is not None else None,
                "lat": round(lat, 5) if lat is not None else None,
            })
    return {
        "matched_rows": matched, "total_sample_rows": len(rows),
        "coord_rows": coord,
        "status_distribution": dict(statuses),
        "worktype_top": types.most_common(8),
        "samples": samples,
        "hour_filter_ignored": (
            ctx.get("hour_from") is not None or ctx.get("hour_to") is not None),
        "hour_note": "许可起始日小时全为 00:00，无日内粒度；时段条件已明确忽略",
    }


SCOPE_WORDS = ("范围", "覆盖", "什么时间", "多少条", "完整", "数据说明", "哪一年")
NEARBY_WORDS = ("附近", "周边", "共现", "同期存在")


def _is_scope_question(q):
    return any(w in (q or "") for w in SCOPE_WORDS)


def _scope_reply(cat, ctx, ds):
    """数据范围查询：即使数据集未开放数值查询，范围与缺口仍应如实可查。"""
    d = cat["datasets"][ds]
    rng = d.get("trusted_date_range") or d.get("date_range") or {}
    # trace/result 保留技术原始口径；普通用户正文不暴露 Socrata 的 $limit 参数。
    public_slice_note = str(d.get("slice_note") or "")
    public_slice_note = public_slice_note.replace(
        "$limit=50000 导出", "本地保存的 5 万条导出切片").replace(
        "$limit=50000", "本地保存的 5 万条导出切片")
    public_slice_note = re.sub(r"\$limit=(\d+)",
                               r"本地导出切片（\1 条）", public_slice_note)
    ans = ("%s｜%s：可信日期范围 %s ~ %s；原始 %s 条、有效 %s 条；%s。"
           "时间字段：%s。时区：%s。速度单位：%s。"
           "可答：%s。不能答：%s。" % (
               ds, d.get("city"), rng.get("from"), rng.get("to"),
               d.get("raw_rows"), d.get("effective_rows"),
               public_slice_note, d.get("time_field"),
               d.get("timezone_status"), d.get("speed_unit"),
               "、".join(d.get("supports", [])),
               "、".join(d.get("missing", []))))
    result = {
        "dataset_id": ds, "city": d.get("city"),
        "trusted_date_range": rng, "raw_rows": d.get("raw_rows"),
        "effective_rows": d.get("effective_rows"),
        "is_slice": d.get("is_slice"), "slice_note": d.get("slice_note"),
        "supports": d.get("supports", []), "missing": d.get("missing", []),
        "enabled_for_query": d.get("enabled_for_query", True),
    }
    return _reply(cat, ctx, ds, "ok", "data_scope", ans, result,
                  {"effective_rows": d.get("effective_rows")})


def _nearby_reply(cat, ctx):
    """同城同期附近记录：只做共现线索，绝不生成因果结论。"""
    cr = _crash_stats(_rows("chicago_crashes"), ctx)
    pm = _permit_stats(_rows("chicago_permits"), ctx)
    ans = ("所选区域与日期范围内：事故记录 %d 条、施工许可 %d 条"
           "（两份数据均为本地保存的 5 万条导出切片，非全量、非随机样本）。"
           "这些只是**时空共现线索**：许可不等于正在施工，事故多也不等于堵车严重；"
           "本数据缺少连续多日速度序列，**原因未确定 / UNAVAILABLE**，不生成因果结论。"
           % (cr["matched_rows"], pm["matched_rows"]))
    result = {
        "crashes": cr, "permits": pm,
        "focus_points": cr.get("focus_points", []),
        "causal_verdict": "UNAVAILABLE",
        "causal_note": "无同期速度序列与外部证据，不能判定事故/施工造成拥堵",
        "hour_filter_ignored_for_permits": pm.get("hour_filter_ignored"),
    }
    return _reply(cat, ctx, "chicago_crashes", "ok", "nearby_events", ans,
                  result, {"effective_rows": cr["matched_rows"]})


# 问句里自带的筛选条件：右栏问答用户常直接说"2021 年哪些街道事故最多"，
# 旧版只认前端下拉框 context，问句里的年份/时段被当成全量，答非所问。
# 规则：前端显式条件优先（下拉框选了就用它），问句只补 ctx 里为空的字段。
# 与首页 agent 的 _chicago_context 同口径，但这里独立实现避免循环 import。
_Q_CAUSE_MAP = {
    "让行": ("FAILING TO YIELD RIGHT-OF-WAY", "DISREGARDING YIELD SIGN"),
    "未让行": ("FAILING TO YIELD RIGHT-OF-WAY", "DISREGARDING YIELD SIGN"),
    "没有让行": ("FAILING TO YIELD RIGHT-OF-WAY", "DISREGARDING YIELD SIGN"),
    "没让行": ("FAILING TO YIELD RIGHT-OF-WAY", "DISREGARDING YIELD SIGN"),
    "跟车太近": ("FOLLOWING TOO CLOSELY",),
    # "追尾"是 first_crash_type(REAR END) 碰撞形态，不是成因字段，不映射。
    "超速": ("FAILING TO REDUCE SPEED TO AVOID CRASH",),
    "闯红灯": ("DISREGARDING TRAFFIC SIGNALS",), "天气": ("WEATHER",),
}

def parse_time_scope(q):
    """从问句抽取日期/时段范围。agent 与 map_query 共用这一份实现。

    2026-12-15：这条解析原来两边各写一套。map_query 这份已按三种严格形态改写，
    但 engine/agent.py 的 _chicago_context 仍是旧正则（月份单位可选），于是
    「2025 年 7 月」被读成 07-01 单日、「7 点到 9 点」被压成 7~7；而
    _enrich_ctx_from_question 只在字段为空时才补，agent 已填的错值永远纠正不过来
    （线上 e73a3bb7bc9c：「2025 年 7 月下雨天的事故」回 0 条）。
    抽成唯一实现后两边都调这里，杜绝再次漂移。

    只返回真正识别到的键：date_from/date_to/hour_from/hour_to。
    """
    out = {}
    q = q or ""
    # 年份：整年 2025 年 / 具体 2025-07-09 / 年月 2025 年 7 月
    # 单位必须写出来：① 完整日期（月后必须是 月/-/）② 年月（整月到最后一天）③ 只有年。
    m = re.search(r"((?:19|20)\d{2})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})", q)
    m2 = None
    if not m:
        m2 = re.search(r"((?:19|20)\d{2})\s*(?:年\s*(\d{1,2})\s*月"
                       r"|[-/](\d{1,2})(?![\d-]))", q)
    if m:
        out["date_from"] = "%s-%02d-%02d" % (m.group(1), int(m.group(2)), int(m.group(3)))
        out["date_to"] = out["date_from"]
    elif m2:
        _y, _mo = m2.group(1), int(m2.group(2) or m2.group(3))
        if 1 <= _mo <= 12:
            out["date_from"] = "%s-%02d-01" % (_y, _mo)
            out["date_to"] = "%s-%02d-%02d" % (
                _y, _mo, calendar.monthrange(int(_y), _mo)[1])
    else:
        y = re.search(r"((?:19|20)\d{2})\s*年", q)
        if not y:
            # 英文/无"年"字问法："in 2024"、"crashes 2023"
            y = re.search(r"\b((?:19|20)\d{2})\b", q)
        if y:
            out["date_from"], out["date_to"] = y.group(1) + "-01-01", y.group(1) + "-12-31"
    # 时段：N 点到 M 点 / 几点 / N 时。先认区间，再退回单个小时。
    # 旧版只取一个"点"，「7 点到 9 点」被压成 7~7（只算 7 点那一小时）→ 回 0 条。
    # 下午/晚上统一 +12，不做跨日推断（跨日另说）。
    hr = re.search(r"(?:(上午|下午|早上|晚上|夜里)\s*)?(\d{1,2})\s*[点时]"
                   r"\s*(?:到|至|-|~|—|–)\s*(\d{1,2})\s*[点时]?", q)
    if hr:
        h1, h2 = int(hr.group(2)), int(hr.group(3))
        if hr.group(1) in ("下午", "晚上", "夜里"):
            if h1 < 12:
                h1 += 12
            if h2 < 12:
                h2 += 12
        if 0 <= h1 <= 23 and 0 <= h2 <= 23:
            out["hour_from"], out["hour_to"] = min(h1, h2), max(h1, h2)
    else:
        hm = re.search(r"(?:(上午|下午|早上|晚上)\s*)?(\d{1,2})\s*[点时]", q)
        if hm:
            h = int(hm.group(2))
            if hm.group(1) in ("下午", "晚上") and h < 12:
                h += 12
            if 0 <= h <= 23:
                out["hour_from"] = out["hour_to"] = h
    return out


def _condition_parts(ctx):
    """把 ctx 里**确实生效**的日期/时段/街道写成可核对的短语（不带"当前条件"前缀）。

    2026-12-15：这段描述原来三处各写一套，两处是错的：
      · 事故分支根本不写年份 —— 线上「2025 年下雨天的事故」314 条、
        「2019 年」479 条、不带年份 4101 条，正文除了数字一模一样，
        用户无法判断 314 是不是 2025 年的（差一个年份差十倍）；
      · 成因分支 `a[:4]==b[:4]` 只写「2025」，明明按 7 月筛了也不说；
      · 单小时被渲染成「7–7 点」。
    统一到这里，谁渲染谁调。只读 ctx 已解析出的值，**不在这里重算任何数字**。
    """
    parts = []
    df = str(ctx.get("date_from") or "")
    dt = str(ctx.get("date_to") or "")
    if df or dt:
        _same_year = (df[4:] == "-01-01" and dt[4:] == "-12-31" and
                      df[:4].isdigit() and df[:4] == dt[:4])
        _whole_month = False
        if not _same_year and len(df) == 10 and df == dt[:7] + "-01":
            try:
                _whole_month = (dt[8:] == "%02d" % calendar.monthrange(
                    int(df[:4]), int(df[5:7]))[1])
            except Exception:
                _whole_month = False
        if _same_year:
            parts.append("年份 %s 年" % df[:4])
        elif _whole_month:
            parts.append("月份 %s 年 %s 月（整月）" % (df[:4], df[5:7]))
        else:
            parts.append("日期 %s 至 %s" % (df or "不限", dt or "不限"))
    hf, ht = ctx.get("hour_from"), ctx.get("hour_to")
    if hf is not None or ht is not None:
        if hf is not None and hf == ht:
            parts.append("时段 %s 点" % hf)
        else:
            parts.append("时段 %s–%s 点" % (hf if hf is not None else "不限",
                                          ht if ht is not None else "不限"))
    if (ctx.get("street") or "").strip():
        parts.append("街道 %s" % ctx["street"].strip())
    return parts


def condition_note(ctx):
    """带前缀的条件句；没有任何条件时返回空串（调用方自己决定写不写"未加条件"）。"""
    _p = _condition_parts(ctx)
    return ("当前条件：" + "；".join(_p) + "；") if _p else ""


def _enrich_ctx_from_question(ctx):
    q = ctx.get("q") or ""
    # 日期/时段：与 agent._chicago_context 共用 parse_time_scope（唯一实现）。
    # 2026-12-15：原来这段正则只活在这里，agent 侧另有一份旧的，改一边不生效。
    _ts = parse_time_scope(q)
    if not ctx.get("date_from"):
        for _k in ("date_from", "date_to"):
            if _ts.get(_k):
                ctx[_k] = _ts[_k]
    if ctx.get("hour_from") is None and _ts.get("hour_from") is not None:
        ctx["hour_from"] = _ts["hour_from"]
        ctx["hour_to"] = _ts["hour_to"]
    # 英文街道名（与 agent 侧同口径，避免"哪些街道"被当街道名）
    if not ctx.get("street"):
        sm = re.search(r"\b([A-Za-z][A-Za-z .'\-]{1,38}?)\s+(?:ave|avenue|st|street|rd|road|blvd|boulevard|dr|drive)\b", q, re.I)
        if sm and sm.group(1).strip().lower() not in ("which", "what", "the", "top", "most"):
            ctx["street"] = sm.group(1).strip()
    # 成因筛选：统一用 condition_parser（与 agent.py 同一逻辑，不再两边各写一套）
    try:
        import condition_parser as _cp
        cp = _cp.parse_cause_condition(q, llm=_LLM)
    except Exception:
        cp = {"status": "none", "mode": None, "values": [], "conditions": [],
              "candidates": [], "reason": "解析器不可用"}
    ctx["condition_parse"] = cp
    # via_llm 由完整审计链派生（GPT 第四轮：修掉"只保留最后一个布尔值"漏报）
    ctx["condition_via_llm"] = bool(cp.get("llm_steps") or cp.get("via_llm"))
    ctx["condition_ledger"] = cp.get("condition_ledger") or []
    ctx["parse_audit"] = cp.get("parse_audit") or []
    ctx["llm_steps"] = cp.get("llm_steps") or []
    ctx["unresolved"] = cp.get("unresolved") or []
    # 清掉上游（agent 确定性解析）留下的旧澄清标记——以本次带 LLM 的解析为准，
    # 否则模型已理解出来却仍被旧 needs_clarify 拦成澄清卡。
    # 注意：cause_include/exclude 若来自前端显式条件（地图面板选定），不能清空；
    # 只有当问句自身带成因意图（cp 有结果或 needs_clarify）时才以本次为准。
    ctx.pop("needs_clarify", None)
    ctx.pop("clarify_candidates", None)
    _q_has_cause_intent = cp["status"] in ("ok", "crash_type", "needs_clarify",
                                           "unparsed_condition")
    if _q_has_cause_intent:
        ctx.pop("cause_include", None)
        ctx.pop("cause_exclude", None)
    if cp["status"] == "ok" and cp.get("weather_condition"):
        # 天气状况是独立字段，绝不能把它的枚举写进 cause_include（会造成
        # RAIN/SNOW 当成因过滤 → 0 条）。只按 weather_condition 过滤。
        ctx["weather_condition"] = cp["weather_condition"]
        ctx["weather_condition_label"] = "、".join(
            c["label"] for c in cp["conditions"] if c["field"] == "weather_condition")
        ctx["cause_evidence"] = [c["evidence"] for c in cp["conditions"]]
        # 2026-12-15：天气分支原来不带走 crash_type_values / cause_values，
        # 「下雨天追尾」「下雨天跟车太近」里的第二条件到这一层就没了
        # （数字与不提它时一字不差）。三个条件可以同时成立，凡是解析出来的都得用上。
        if cp.get("crash_type_values"):
            # 2026-12-15：「排除追尾」不能当「追尾」执行（条数与正文都会反向）。
            if (cp.get("crash_type_mode") or "include") == "exclude":
                ctx["crash_type_exclude"] = cp["crash_type_values"]
                ctx["crash_type_exclude_label"] = "、".join(
                    c["label"] for c in cp["conditions"]
                    if c["field"] == "first_crash_type")
            else:
                ctx["crash_type"] = cp["crash_type_values"]
                ctx["crash_type_label"] = "、".join(
                    c["label"] for c in cp["conditions"]
                    if c["field"] == "first_crash_type")
        if cp.get("cause_values"):
            if cp.get("cause_mode") == "exclude":
                ctx["cause_exclude"] = cp["cause_values"]
                ctx["cause_exclude_label"] = "、".join(
                    c["label"] for c in cp["conditions"]
                    if c["field"] == "prim/sec_contributory_cause")
            else:
                ctx["cause_include"] = cp["cause_values"]
                ctx["cause_include_label"] = "、".join(
                    c["label"] for c in cp["conditions"]
                    if c["field"] == "prim/sec_contributory_cause")
    elif cp["status"] == "ok":
        ctx["cause_evidence"] = [c["evidence"] for c in cp["conditions"]]
        if cp["mode"] == "include":
            ctx["cause_include"] = cp["values"]
            ctx["cause_include_label"] = "、".join(c["label"] for c in cp["conditions"])
        else:
            ctx["cause_exclude"] = cp["values"]
            ctx["cause_exclude_label"] = "、".join(c["label"] for c in cp["conditions"])
        # 跨字段组合：碰撞类型与成因同时执行，不丢任一条件
        if cp.get("crash_type_values"):
            ctx["crash_type"] = cp["crash_type_values"]
    elif cp["status"] == "crash_type":
        # 2026-12-15：「排除追尾的事故」原来按包含执行，条数与正文都反向。
        _ctv = cp.get("crash_type_values") or cp["values"]
        if (cp.get("crash_type_mode") or "include") == "exclude":
            ctx["crash_type_exclude"] = _ctv
            ctx["crash_type_exclude_label"] = "、".join(
                c["label"] for c in cp["conditions"]
                if c["field"] == "first_crash_type")
        else:
            ctx["crash_type"] = _ctv
    elif cp["status"] == "unparsed_condition":
        # 显式条件（前端控件/探针给的年份、街道、bbox 等）已经表达了用户意图，
        # 此时问句里的名词只是修饰，不应拦住查询；只有"ctx 没有任何显式筛选"
        # 才说明用户确实提了一个系统不支持的条件 → 澄清，绝不静默全量。
        _explicit = any(ctx.get(k) not in (None, "", []) for k in
                        ("date_from", "date_to", "hour_from", "hour_to",
                         "street", "bbox", "selected_feature_id", "crash_type",
                         "crash_type_exclude",
                         "cause_include", "cause_exclude", "weather_condition"))
        if not _explicit:
            ctx["needs_clarify"] = True
            ctx["clarify_candidates"] = cp["candidates"]
    elif cp["status"] == "needs_clarify":
        ctx["needs_clarify"] = True
        ctx["clarify_candidates"] = cp["candidates"]
    return ctx


def query(q, context=None, la_recurrence_fn=None):
    """Return a deterministic answer dict. Never raises on user input."""
    cat = _catalog()
    ctx = dict(context or {})
    ctx["q"] = str(q or "")
    # 外部 JSON 的字段类型不可信：先归一，保证「用户输入不抛异常」。
    # 文本类字段一律转 str：数字 / bool / 列表进来时，下游 .strip() 会抛异常，
    # 违反「用户输入不抛异常」。hour_* 与 bbox 保持原类型由 _validate 处理。
    for _k in ("dataset_id", "date_from", "date_to", "street", "status",
               "selected_feature_id", "sensor"):
        _v = ctx.get(_k)
        if _v is not None and not isinstance(_v, str):
            ctx[_k] = str(_v)
    if not isinstance(ctx.get("dataset_id"), str):
        ctx["dataset_id"] = str(ctx.get("dataset_id") or "metr_la")
    # 从问句补前端没显式给出的筛选条件（年份/时段/街道/排除）。
    # 只对 Chicago 数据集生效——LA 走的是 recurrence 专用上下文，不混用。
    if str(ctx.get("dataset_id", "")).startswith("chicago_"):
        _enrich_ctx_from_question(ctx)

    status, msg = _validate(ctx, cat)
    if status:
        return _reply(cat, ctx, ctx.get("dataset_id")
                      if ctx.get("dataset_id") in cat["datasets"]
                      else "metr_la", status, "validation", msg)

    ds = ctx["dataset_id"]
    # 未识别/歧义的成因条件：禁止静默退回全量，明确澄清 + 可点选候选（GPT 第三轮）。
    if ctx.get("needs_clarify") and ds == "chicago_crashes":
        cands = ctx.get("clarify_candidates") or []
        opts = "；".join("%s（%s）" % (c.get("label") or c.get("value"),
                                     c.get("value") or "") +
                        ("—" + c["note"] if c.get("note") else "")
                        for c in cands[:6])
        # 条件清单：每个原始要求逐个交代状态，不允许静默删条件后执行缩水查询。
        ledger = ctx.get("condition_ledger") or []
        rows = []
        for it in ledger[:8]:
            rows.append("· %s → %s（%s）" %
                        (it.get("requirement"),
                         it.get("field"),
                         {"applied": "已支持/已执行",
                          "needs_clarify": "待你澄清",
                          "not_applicable": "不涉及",
                          "unsupported": "当前数据不支持"}.get(it.get("status"), it.get("status"))))
        ledger_txt = ("\n条件清单：\n" + "\n".join(rows)) if rows else ""
        cp = ctx.get("condition_parse") or {}
        ans = ("有关键筛选条件没被可靠理解，所以**没有执行查询**"
               "（不会给你一个删掉条件后的缩水结果）。%s\n%s\n"
               "请点选要查的分类，或改问更明确的说法：%s。" %
               (cp.get("reason") or "", ledger_txt, opts))
        return _reply(cat, ctx, ds, "needs_clarify", "clarify", ans,
                      {"candidates": cands,
                       "condition_ledger": ledger,
                       "parse_audit": ctx.get("parse_audit") or [],
                       "unresolved": ctx.get("unresolved") or [],
                       "reason": cp.get("reason"),
                       "status_note": "未执行统计；无 result 数据"})
    asked_city = _city_in_question(ctx["q"])
    if asked_city and asked_city != CITY_OF.get(ds):
        return _reply(cat, ctx, ds, "city_mismatch", "capability",
                      "问题里明确提到%s，但当前地图上下文是%s。"
                      "请先切换地图，我不会沿用当前条件悄悄回答。" % (
                          "洛杉矶" if asked_city == "la" else "芝加哥",
                          "洛杉矶 METR-LA" if CITY_OF.get(ds) == "la"
                          else "芝加哥"))

    # 范围查询不产生筛选数字，且对未开放数值查询的数据集（速度切片）也应可查。
    if _is_scope_question(ctx["q"]):
        return _scope_reply(cat, ctx, ds)

    d = cat["datasets"][ds]
    # Chicago 单日速度切片：仅开放"低速排名"（GPT 审阅 Q2 方案 b + 严格口径）。
    # 叫"低速"不叫"拥堵"——不同路基准速度不同，平均速度低 ≠ 最堵；
    # 单日数据不足以判长期重复拥堵。其它数值查询仍按 not_enabled 拒绝。
    _low_words = ("低速", "慢", "速度低", "车速低", "哪段慢", "最慢", "较慢")
    if ds == "chicago_speed" and any(w in ctx["q"] for w in _low_words):
        st = _speed_stats(_rows("chicago_speed"), ctx)
        top = "、".join("%s(%s) 均速 %s、有效/预期 %d/%d、覆盖 %.1f%%" %
                        (x["street"] or x["segment_id"], x["segment_id"],
                         x["mean_speed"], x["n_valid"], x["expected_slots"],
                         x["coverage_pct"])
                        for x in st["ranked"][:8]) or "无满足覆盖率门槛的路段"
        hr = ("%s:00–%s:00" % (ctx.get("hour_from"), ctx.get("hour_to"))
              if ctx.get("hour_from") is not None else "全天")
        ans = ("这是**低速排名**，不是拥堵排名：数据只有 2023-06-13 单日（%s），"
               "速度单位/时区未核实；不同道路基准速度不同，均速低不等于最堵，"
               "单日也不足以判长期重复拥堵。%s"
               "低速路段（按均速升序，覆盖率≥50%% 项目原型规则）：%s。"
               "口径：采样间隔实测中位 614 秒，本窗口预期 %d 槽；"
               "缺测哨兵 -1（56,969/135,063，42.2%%）已剔除、未当 0；"
               "speed=0 共 162 条**含义未核实**，排名默认纳入 0 并同时给出排除版"
               "（见 result.ranked 的 mean_include_zero / mean_exclude_zero），"
               "两版差异需按数据字典确认后再定；覆盖率<50%% 的 %d 个路段不参与排名。"
               % (hr, "本次时段 " + hr + "。" if ctx.get("hour_from") is not None else "",
                  top, st["expected_slots"], len(st["low_coverage"])))
        return _reply(cat, ctx, ds, "ok", "chicago_speed.low_rank", ans,
                      st, {"effective_rows": sum(x["n_valid"] for x in st["ranked"]),
                           "slice_date": SPEED_DATE_COVERED})
    if d.get("enabled_for_query") is False:
        return _reply(cat, ctx, ds, "not_enabled", "capability",
                      "数据集 %s 尚未开放数值查询：%s" % (
                          ds, "; ".join(d.get("missing", [])) or "需先清洗核实"))

    congestion_words = ("最堵", "堵不堵", "堵车", "拥堵", "是不是堵", "有多堵")
    if ds.startswith("chicago_") and any(w in ctx["q"] for w in congestion_words):
        return _reply(cat, ctx, ds, "insufficient_evidence", "capability",
                      "当前 Chicago 数据是事故/许可记录，外加 2023-06-13 单日速度切片"
                      "（135,063 行 / 1047 路段 / 42.2% 缺测，已在 /chicago 速度视图着色）。"
                      "**事故数量不足以判断哪里最堵**；单日切片也不足以判长期重复拥堵。"
                      "判断拥堵需要连续多日速度序列。本回答不生成任何拥堵结论，"
                      "不把事故数当拥堵指数，也不读取速度视图的着色数据。")

    # 能力问句："能否在地图上标出某一类事故" —— 正面回答能做什么，
    # 并从真实 CSV 实算可标注的成因类型 Top 列表；绝不把事故成因当拥堵成因。
    # 命中范围放宽：用户直接说"在芝加哥地图上标出2024年某类事故"时，
    # 并没有"能否/可以"这类疑问词，但仍应给成因清单 + 地图入口，
    # 否则会掉进街道统计、且回答卡没有「在地图上看」按钮，用户只能点导航
    # 落到默认的洛杉矶视图，产生"问芝加哥却看到洛杉矶图"的错觉。
    _cap_hit = (ds == "chicago_crashes"
                and any(w in ctx["q"] for w in (
                    "标出", "标注", "高亮", "筛选", "分类", "类型", "成因",
                    "哪种", "某类", "一类", "任意一种", "分个类"))
                and any(w in ctx["q"] for w in ("事故", "车祸", "crash")))
    if _cap_hit:
        stats = _cause_stats(_rows(ds), ctx)
        tops = "、".join("%s（%d 条，其中 %d 条有坐标）" %
                        (k, v, stats["with_coord"].get(k, 0))
                        for k, v in stats["causes"][:6]) or "无"
        # 把真正生效的筛选条件回显出来，否则用户问"2024 年"却只看到
        # "样本内 N 条"，会以为年份没筛上（数字其实已经是 2024 的）。
        # 2026-12-15：日期/时段/街道交给 _condition_parts（旧写法 `a[:4]==b[:4]`
        # 只写「2025」，按 7 月筛了也不说；单小时还会写成「7–7 点」）。
        parts = _condition_parts(ctx)
        if ctx.get("cause_exclude"):
            lbl = ctx.get("cause_exclude_label") or "、".join(ctx["cause_exclude"])
            parts.append("已排除：" + lbl + "（主因与次因字段均剔除）")
        if ctx.get("cause_include"):
            # 正向筛选必须回显（GPT 第三轮：每个条件显示字段/值/包含关系/原句）
            lbl = ctx.get("cause_include_label") or "、".join(ctx["cause_include"])
            ev = "、".join(ctx.get("cause_evidence") or [])
            parts.append("只看成因：" + lbl +
                         ("（对应你说「%s」）" % ev if ev else ""))
        if ctx.get("weather_condition"):
            parts.append("事故时天气状况：" +
                         (ctx.get("weather_condition_label") or
                          "、".join(ctx["weather_condition"])) +
                         "（weather_condition 字段，不是事故成因）")
        if ctx.get("crash_type"):
            parts.append("碰撞类型：" + (ctx.get("crash_type_label") or
                                    "、".join(ctx["crash_type"])) +
                         "（这是碰撞形态字段，不是事故成因）")
        scope = ("当前条件 %s；" % "、".join(parts)) if parts else "未加年份/时段/街道筛选；"
        # 同一查询结果带真实匹配记录点（供地图按 result_id 高亮，不再靠回答文字）。
        # _cause_stats 只有成因聚合，这里补一份按同一 ctx 过滤的事故记录点。
        _cr = _crash_stats(_rows(ds), ctx)
        stats = dict(stats)
        stats["matched_points"] = _cr["matched_points"]
        stats["matched_points_truncated"] = _cr["matched_points_truncated"]
        stats["matched_rows"] = _cr["matched_rows"]
        stats["coord_rows"] = _cr["coord_rows"]
        stats["grid"] = _cr["grid"]
        stats["grid_cells"] = _cr["grid_cells"]
        stats["grid_total_points"] = _cr["grid_total_points"]
        stats["grid_step"] = _cr["grid_step"]
        _pts = len(_cr["matched_points"])
        if ctx.get("cause_exclude"):
            # 排除类查询：没有单一"选中"成因可用三角形高亮，剩余的是一个大类。
            # 必须讲清楚，否则用户看到满屏小点会以为筛选没生效（GPT 反复指出）。
            lbl = ctx.get("cause_exclude_label") or "、".join(ctx["cause_exclude"])
            ans = ("你问的是**排除类**查询：从事故记录中剔除「%s」后看剩下的。"
                   "%s剔除后匹配 **%d 条**（其中 %d 条有有效坐标），"
                   "地图按**全量 %d 条有坐标记录**聚合为 %d 个网格显示；"
                   "明细点仅放大后局部查看，不影响总体分布。"
                   "注意：彩色三角形只能高亮「选中的单一成因」，"
                   "无法用来高亮「排除掉一类后剩下的所有事故」——"
                   "所以这里看到的是剩余事故分布点，不是三角形标注。"
                   "剩下记录里填报的相关因素前几类：%s。"
                   "**排除的是「记录中填报了该因素」的事故，不等于证明剩余事故"
                   "不是该因素造成的**（主因/次因可能未填写或未知）。"
                   "这些只是事故记录中填报的相关因素，不是拥堵成因，也不构成因果证据；"
                   "本地保存的 5 万条导出切片，非全量、非随机样本，年份分布不均，不代表全市总体。"
                   % (lbl, scope, _cr["matched_rows"], _cr["coord_rows"],
                      _cr["grid_total_points"], _cr["grid_cells"], tops))
        elif ctx.get("cause_include") or ctx.get("crash_type") or ctx.get("weather_condition"):
            # GPT 第五轮：有具体筛选条件时，首句直接回答"能标多少条"，
            # 不再先报主因排名（筛选查主因或次因、排名按主因，口径不同）。
            # （筛选查主因或次因，排名却按主因分组，先报 437 条会让人以为
            #  混进了别的事故）。排名移到后面并显式标明口径不同。
            _n_match = _cr["matched_rows"]
            _n_coord = _cr["coord_rows"]
            _year = (ctx.get("date_from") or "")[:4]
            _lbl = (ctx.get("weather_condition_label") or
                    ctx.get("cause_include_label") or
                    ctx.get("crash_type_label") or "所选条件")
            # 无年份时不写"样本期 年"病句；两种首句都按有没有年份措辞
            _prefix = (_year + " 年芝加哥事故样本中，") if _year else "芝加哥事故样本中，"
            if ctx.get("weather_condition"):
                _head = (_prefix + "有 **%d 条记录**的事发天气状况为"
                         "「%s」，其中 **%d 条可在地图上查看**（有有效坐标）。%s"
                         % (_n_match, _lbl, _n_coord, scope))
            else:
                _head = (_prefix + "有 **%d 条记录**在主因或次因栏填报了"
                         "「%s」，其中 **%d 条可在地图上查看**（有有效坐标）。%s"
                         % (_n_match, _lbl, _n_coord, scope))
            ans = (_head +
                   "地图按全量 %d 条有坐标记录聚合为 %d 个网格显示，"
                   "部分标记会因坐标相同而重叠。"
                   "附带参考：下方按**主因字段**分组的排名（口径与上面的"
                   "主因或次因筛选不同，不是混入的其他事故）前几类是：%s。"
                   "这些只是事故记录中填报的相关因素，不是拥堵成因，也不构成因果证据；"
                   "本地保存的 5 万条导出切片，非全量、非随机样本，年份分布不均，不代表全市总体。"
                   % (_cr["grid_total_points"], _cr["grid_cells"], tops))
        else:
            # 能力问句（"你能标出任意一种吗"）：没有具体筛选条件，
            # 不能套用"筛选后 N 条"的话术，否则会出现"填报了所选条件"这类假条件。
            ans = ("可以：这里用的是**芝加哥**事故数据（不是洛杉矶 METR-LA）。"
                   "地图页右侧列表支持按事故记录填报的相关因素筛选并在图上标彩色三角形；"
                   "%s样本内事故记录填报的相关因素（按记录数，实算）前几类是：%s。"
                   "样本内该字段非空记录 %d 条。这些只是**事故记录中填报的相关因素**，"
                   "不是拥堵成因，也不构成因果证据；"
                   "该数据是本地保存的 5 万条导出切片，非全量、非随机样本，年份分布不均，不代表全市总体。"
                   % (scope, tops, stats["total"]))
        return _reply(cat, ctx, ds, "ok", "chicago_crashes.cause_types",
                      ans, stats, {"effective_rows": stats["total"]})

    if any(w in ctx["q"] for w in NEARBY_WORDS):
        if not ctx.get("bbox"):
            return _reply(cat, ctx, ds, "need_bbox", "nearby_events",
                          "附近共现线索必须带地图范围。请先在地图上「框选区域」，"
                          "或点选一个点生成小范围 bbox，再提问。")
        if ds.startswith("chicago_"):
            return _nearby_reply(cat, ctx)

    if ds == "metr_la":
        if la_recurrence_fn is None:
            return _reply(cat, ctx, ds, "not_enabled", "capability",
                          "LA 跨日查询函数未注入（服务端配置问题）。")
        sensor = ctx.get("selected_feature_id") or ctx.get("sensor")
        hour = ctx.get("hour_from")
        if sensor and hour is None:
            return _reply(cat, ctx, ds, "bad_filter", "la_recurrence",
                          "跨日重复低速必须指定时段：请先选小时（hour_from），再提问。")
        out = la_recurrence_fn(sensor=sensor, hour=hour,
                               date_from=ctx.get("date_from"),
                               date_to=ctx.get("date_to"))
        if "error" in out:
            return _reply(cat, ctx, ds, "query_error", "la_recurrence",
                          "跨日查询未返回数字（%s）。本次不生成任何统计。"
                          % out["error"], {"error": out["error"]})
        where = (out.get("result") or {}).get("where") or {}
        focus = []
        if where.get("lon") is not None and where.get("lat") is not None:
            focus = [{"street": str(sensor or "sensor"),
                      "lonlat": [where["lon"], where["lat"]],
                      "dataset_id": ds}]
        result = dict(out)
        result["focus_points"] = focus
        tr = {"la_source": "recurrence_ledger.json (B 档逐日位图)",
              "note": "分母是合格日期单元，不是自然日总数",
              "effective_days": (out.get("result", {}).get("recurrence") or {})
                                .get("n_valid_days_denominator")}
        return _reply(cat, ctx, ds, "ok", "la_recurrence",
                      out.get("answer", ""), result, tr)

    rows = _rows(ds)
    if ctx.get("selected_feature_id"):
        fid = str(ctx["selected_feature_id"])
        key = "crash_record_id" if ds == "chicago_crashes" else "uniquekey"
        hit = next((r for r in rows
                    if (r.get(key) or "").strip() == fid), None)
        if hit is None:
            return _reply(cat, ctx, ds, "not_found", "record_detail",
                          "样本内没有 id=%s 的记录。" % fid)
        return _reply(cat, ctx, ds, "ok", "record_detail",
                      "已定位记录 %s（样本内）。" % fid,
                      {"record": {k: hit.get(k) for k in list(hit)[:14]}})

    if ds == "chicago_crashes":
        stats = _crash_stats(rows, ctx)
        # 问年份要先判：用户问「芝加哥有哪些年份」时答街道 Top5 是答非所问。
        # year_distribution 在 _crash_stats 里已经是实算的，直接用。
        intent = ("year_distribution" if any(w in ctx["q"] for w in
                                             ("年份", "哪几年", "有哪些年", "年度",
                                              "覆盖年份", "年份范围"))
                  else "top_streets" if any(w in ctx["q"] for w in
                                            ("街道", "最多", "排名", "top", "哪些路"))
                  else "hour_distribution" if any(w in ctx["q"] for w in
                                                  ("时段", "小时", "几点", "分布"))
                  else "overview")
        top = "、".join("%s %d 条" % (k, v)
                       for k, v in stats["top_streets"][:5]) or "无"
        _exl = ctx.get("cause_exclude_label") or "、".join(ctx.get("cause_exclude") or [])
        excl_note = ("已排除 %s（主因与次因字段均剔除）；" % _exl) if ctx.get("cause_exclude") else ""
        incl_note = ""
        if ctx.get("cause_include"):
            _inl = ctx.get("cause_include_label") or "、".join(ctx["cause_include"])
            _ev = "、".join(ctx.get("cause_evidence") or [])
            incl_note = ("只看 %s（主因或次因命中）%s；" %
                         (_inl, "，对应你说「%s」" % _ev if _ev else ""))
        ctype_note = ""
        if ctx.get("crash_type"):
            ctype_note = ("碰撞类型 " +
                          (ctx.get("crash_type_label") or "、".join(ctx["crash_type"])) +
                          "（first_crash_type，非事故成因）；")
        elif ctx.get("crash_type_exclude"):
            ctype_note = ("已排除碰撞类型 " +
                          (ctx.get("crash_type_exclude_label") or
                           "、".join(ctx["crash_type_exclude"])) +
                          "（first_crash_type，非事故成因）；")
        wcond_note = ""
        if ctx.get("weather_condition"):
            wcond_note = ("事故时天气状况 " +
                          (ctx.get("weather_condition_label") or
                           "、".join(ctx["weather_condition"])) +
                          "（weather_condition 字段，不是事故成因）；")
        # 2026-12-15：条件回显统一走 _condition_parts（原来这里自己拼，年份漏写、
        # 单小时写成「7–7 点」）。只拼已解析出的条件，不在展示层重算任何数。
        time_note = "".join("%s；" % x for x in _condition_parts(ctx))
        _parts = [x for x in (time_note, wcond_note, excl_note,
                              incl_note, ctype_note) if x]
        cond = ("当前条件：" + "".join(_parts)) if _parts \
            else "未加年份/时段/街道/成因条件；"
        ans = ("%s样本内符合筛选条件的事故记录 %d 条（样本总计 %d 条，有坐标 %d 条）。"
               "街道记录数前五：%s。这是**事故记录条数**，不是拥堵程度；"
               "成因字段是事故记录填报的相关因素，不是拥堵成因。"
               "该数据是本地保存的 5 万条导出切片，非全量、非随机样本，年份分布不均，不代表全市总体事故。"
               % (cond, stats["matched_rows"], stats["total_sample_rows"],
                  stats["coord_rows"], top))
        # "0 条" vs "没有覆盖"：请求的年份若不在事故数据覆盖范围内，
        # 明确说数据不覆盖该年份，不能只报"0 条"让人误以为真实世界没事故。
        _df = ctx.get("date_from") or ""
        if _df and _df[:4].isdigit() and int(_df[:4]) not in CRASH_YEARS_COVERED:
            yrs = "%d–%d" % (min(CRASH_YEARS_COVERED), max(CRASH_YEARS_COVERED))
            ans = ("当前事故数据**不覆盖 %s 年**（事故记录仅覆盖 %s）；"
                   "因此没有可统计的事故样本。这不表示当年真实世界没有事故。"
                   % (_df[:4], yrs))
        elif stats["matched_rows"] == 0:
            ans += " 当前样本匹配 0 条（不代表该范围真实世界没有事故）。"
        if intent == "hour_distribution":
            peak = max(stats["hour_distribution"].items(), key=lambda x: x[1])
            ans += " 小时分布中 %s 时最多（%d 条）；这是计数，不是平均拥堵。" % (
                peak[0], peak[1])
        if intent == "year_distribution":
            _yr = stats.get("year_distribution") or {}
            if _yr:
                _parts = ["%s 年 %d 条" % (k, v) for k, v in sorted(_yr.items())]
                ans = ("芝加哥事故样本覆盖 %s 至 %s 年（共 %d 个年份），各年记录数：%s。"
                       "年份分布不均、这是本地 5 万条导出切片的逐年计数，"
                       "不代表全市各年真实事故总量。"
                       % (min(_yr), max(_yr), len(_yr), "、".join(_parts)))
            else:
                ans = "当前样本里没有可统计的年份分布。"
        return _reply(cat, ctx, ds, "ok", "chicago_crashes." + intent,
                      ans, stats, {"effective_rows": stats["matched_rows"]})

    stats = _permit_stats(rows, ctx)
    # 2026-12-15：这里原来一句条件都不写，线上「2025 年有哪些施工许可」回
    # 13338 条，正文没说这是哪一年、也没说没加别的条件。
    ans = ("%s样本内符合筛选条件的施工许可记录 %d 条（样本总计 %d 条，有坐标 %d 条）。"
           "状态分布：%s。**许可不等于实际正在施工**；起始日小时全为 00:00，无日内粒度。"
           % (condition_note(ctx), stats["matched_rows"], stats["total_sample_rows"],
              stats["coord_rows"],
              "、".join("%s %d" % (k, v) for k, v in
                       stats["status_distribution"].items()) or "无"))
    if stats["hour_filter_ignored"]:
        ans += " 本次请求的时段条件已明确忽略（" + stats["hour_note"] + "）。"
    return _reply(cat, ctx, ds, "ok", "chicago_permits.overview", ans, stats,
                  {"effective_rows": stats["matched_rows"]})


def catalog_public():
    cat = _catalog()
    return {
        "generated_at": cat.get("generated_at"),
        "datasets": {
            k: {kk: v.get(kk) for kk in
                ("city", "source", "version", "date_range",
                 "trusted_date_range", "map_window", "time_field",
                 "timezone_status", "speed_unit", "raw_rows",
                 "effective_rows", "coord_rows", "is_slice", "slice_note",
                 "supports", "missing", "enabled_for_query", "status_distribution",
                 "top_streets", "distinct_timestamps")}
            for k, v in cat["datasets"].items()},
        "map_snapshots": cat.get("map_snapshots"),
        "consistency_warning": cat.get("consistency_warning"),
        "snapshot_stale_notes": cat.get("snapshot_stale_notes"),
        "carried_from_engine_card": cat.get("carried_from_engine_card"),
    }
