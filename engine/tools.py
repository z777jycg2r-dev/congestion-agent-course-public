"""十二件确定性工具（报告 §6 拟议工具表 + 两项可视化 + 单日变化 + 能力边界 + 单路档案）。

每件工具返回结构化结果，并附带 `_trace`：记录工具参数、数据版本、样本量、
计算时间，满足「每次查询的时间范围、工具参数、样本量、计算结果和数据版本
均可回指」的可复现与证据回溯要求。

注意：本文件是确定性分析层，不直接调用大模型。大模型调度（②层）后续
会把自然语言映射到这些工具的参数上。
"""

from datetime import datetime, timezone
import re

from engine.analytics import (analyze_time_slots, daily_profile,
                              detect_anomalies, road_hour_heatmap,
                              weekly_deterioration)
from engine.forecast import evaluate_forecast
from engine.measures import retrieve_measures as _retrieve_measures
from engine.time_utils import get_windows, possible_slots, to_shanghai
from engine.schema import index_band
from engine.geo import map_snapshot

_AVAILABLE_FORECAST_MODELS = {"persistent", "hist_mean"}


def _trace(tool, params, dataset, extra=None):
    tr = {
        "tool": tool,
        "params": params,
        "data_version": dataset.version,
        "data_source": dataset.source,
        "data_cutoff": dataset.cutoff.isoformat(),
        "computed_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        tr.update(extra)
    return tr


def query_traffic(dataset, road_id, time_range=None, fields=None):
    """只读查询：返回观测数据、数据版本、覆盖率。"""
    recs = [r for r in dataset.records if r.road_id == road_id]
    if time_range:
        a, b = time_range
        recs = [r for r in recs if a <= to_shanghai(r.timestamp) <= b]
    if fields:
        recs = [{f: getattr(r, f) for f in fields} for r in recs]
    return {
        "road_id": road_id,
        "n_records": len(recs),
        "records": recs[:50],  # 预览，避免巨量输出
        "fields_requested": fields,
        "_trace": _trace("query_traffic", {"road_id": road_id,
                      "time_range": [t.isoformat() for t in time_range] if time_range else None,
                      "fields": fields}, dataset, {"returned": len(recs)}),
    }


def compare_periods(dataset, metric="delta_c", pairing="weekday-slot"):
    """两时段比较（默认 W1 vs W0），返回变化排名、原始数值、有效样本数。"""
    res = weekly_deterioration(dataset)
    levels = [
        {"road_id": v["road_id"], "road_name": v["road_name"],
         "mean_c_w1": v["mean_c_w1"], "band": v["band_w1"],
         "rank_absolute": v["rank_absolute"]}
        for v in res["ranked_absolute"]
    ]
    ranked = levels if metric == "mean_c_w1" else [
        {"road_id": v["road_id"], "road_name": v["road_name"],
         "delta_c": v["delta_c"], "mean_c_w1": v["paired_w1"],
         "mean_c_w0": v["paired_w0"], "n_valid_pairs": v["n_valid_pairs"],
         "coverage": v["coverage"], "D_speed": v["D_speed"],
         "rank_deterioration": v.get("rank_deterioration")}
        for v in res["ranked_deterioration"]
    ]
    return {
        "windows": res["windows"],
        "ranking": ranked,
        "absolute_top": levels[:3],
        "per_road": res["per_road"],
        "stability": None if metric == "mean_c_w1" else res["stability"],
        "_trace": _trace("compare_periods",
                        {"metric": metric, "pairing": None if metric == "mean_c_w1" else pairing},
                        dataset,
                        {"n_roads_ranked": len(ranked),
                         "minimum_pair_coverage": None if metric == "mean_c_w1" else res["cov_threshold"],
                         "slot_minutes": res["slot_minutes"],
                         "possible_pairs": possible_slots(dataset.slot_minutes)}),
    }


def analyze_time_slots_tool(dataset, road_ids=None, granularity="hour"):
    res = analyze_time_slots(dataset, road_ids=road_ids)
    return {
        "granularity": granularity,
        "per_road": res,
        "_trace": _trace("analyze_time_slots",
                        {"road_ids": road_ids, "granularity": granularity},
                        dataset, {"n_roads": len(res)}),
    }


def predict_traffic(dataset, road_id, horizon_min=15, model_version="persistent", *, evaluation=None):
    """短时预测。model_version 仅接受基线；其它明确拒绝（不编造）。"""
    if model_version not in _AVAILABLE_FORECAST_MODELS:
        return {
            "road_id": road_id,
            "horizon_min": horizon_min,
            "model_version": model_version,
            "supported": False,
            "rejection": (f"模型 '{model_version}' 本期未提供。可用基线："
                          f"{sorted(_AVAILABLE_FORECAST_MODELS)}；LibCity/图模型为扩展项。"),
            "_trace": _trace("predict_traffic",
                            {"road_id": road_id, "horizon_min": horizon_min,
                             "model_version": model_version}, dataset),
        }
    ev = evaluation if evaluation is not None else evaluate_forecast(dataset, road_id)
    if "error" in ev:
        return {"road_id": road_id, "supported": False, "rejection": ev["error"],
                "_trace": _trace("predict_traffic",
                                {"road_id": road_id, "horizon_min": horizon_min,
                                 "model_version": model_version}, dataset)}
    key = f"{horizon_min}min"
    h = ev["horizons"].get(key, {})
    model_err = h.get(model_version, {})
    return {
        "road_id": road_id,
        "horizon_min": horizon_min,
        "model_version": model_version,
        "supported": True,
        "test_error": model_err,
        "split": ev["split"],
        "note": "基线预测；真实数据模型通常不能直接推断『改变配时后』的效果。",
        "_trace": _trace("predict_traffic",
                        {"road_id": road_id, "horizon_min": horizon_min,
                         "model_version": model_version}, dataset,
                        {"n_test": ev["n_test"]}),
    }


def retrieve_measures(problem_type, known_evidence=None):
    """条件化疏导建议（来自措施库）。"""
    res = _retrieve_measures(problem_type, known_evidence)
    res["_trace"] = {
        "tool": "retrieve_measures",
        "params": {"problem_type": problem_type,
                   "known_evidence": known_evidence},
        "note": "纯本地模板库，无数据版本；证据不足时只给补充信息。",
    }
    return res


def simulate_options(scenario=None, baseline=None, candidate=None):
    """方案仿真（扩展项）。本期未实现，明确说明需 SUMO/ChatSUMO-Agent。"""
    return {
        "supported": False,
        "rejection": ("方案仿真为扩展项，本期未实现。需 SUMO 或 ChatSUMO-Agent "
                      "路网与需求，固定随机种子集合（≥5），成对实验并同时报告"
                      "全网与支路指标；方法与结论须标注为示范场景。"),
        "required_inputs": ["路网", "交通需求", "仿真时长", "随机种子集合",
                            "候选措施配置"],
        "params_received": {"scenario": scenario, "baseline": baseline,
                            "candidate": candidate},
        "_trace": {"tool": "simulate_options",
                   "params": {"scenario": scenario, "baseline": baseline,
                              "candidate": candidate},
                   "note": "扩展项，依赖外部仿真引擎。"},
    }


def detect_anomalies_tool(dataset, road_id, k=3.5):
    res = detect_anomalies(dataset, road_id, k=k)
    res["_trace"] = _trace("detect_anomalies",
                          {"road_id": road_id, "k": k}, dataset,
                          {"n_anomalies": res["n_anomalies"]})
    return res


def visualize_heatmap_tool(dataset, window="W1"):
    """道路 × 24 小时拥堵热力图（可视化数据，非文本分析）。

    2026-12-14 P0-1 配套：window 只接受 W1/W0。此前直接把参数透传给
    road_hour_heatmap，模型传进来一个任意字符串（例如把用户给的日期
    区间当成 window）就会抛 ValueError → 整轮 500。
    现在改成结构化拒绝：说明可选窗口，不渲染、不抛异常。
    """
    _w = str(window or "W1").strip().upper()
    if _w not in ("W1", "W0"):
        msg = ("热力图窗口只有 W1 / W0 两种固定口径，收到 %r。"
               "本轮拒绝渲染 —— 用一个不存在的窗口名凑一张图没有意义。"
               % (window,))
        return {"supported": False, "error": msg, "rejection": msg,
                "kind": "invalid_window", "window": None,
                "requested_window": window, "supported_windows": ["W1", "W0"],
                "_trace": _trace("visualize_heatmap", {"window": window}, dataset,
                                 {"rejected": True, "reason": "invalid_window"})}
    res = road_hour_heatmap(dataset, window=_w)
    res["_trace"] = _trace("visualize_heatmap", {"window": _w}, dataset,
                           {"n_cells": res["n_cells"],
                            "n_missing_cells": res["n_missing_cells"],
                            "value_min": res["value_min"],
                            "value_max": res["value_max"]})
    return res


def visualize_map_tool(dataset, hour=17, path=None, focus=None):
    """真实经纬度路况地图（METR-LA 全量测点）。

    focus: 需要高亮的传感器，形如
           [{"id": "717462", "label": "ΔC +0.658"}, ...] 或 id 字符串列表。
           用于把上一步的研判结果（恶化排名 / 异常 / 热力图峰值）落到地图上，
           而不是每次都只给一张与结论无关的全网路况图。
    """
    network = (dataset.meta or {}).get("geo_network")
    if network is None and (dataset.meta or {}).get("dataset") != "METR-LA":
        msg = ("地图需要 METR-LA 的传感器经纬度与路网距离文件；当前数据集为 "
               f"{dataset.source or '合成/自定义'}，无地理坐标，不画假地图。"
               "请用 --locations 接入含 road_id 和经纬度的 GeoJSON Point 文件。")
        return {"supported": False, "error": msg, "rejection": msg, "focus": [],
                "_trace": _trace("visualize_map", {"hour": hour}, dataset,
                                 {"rejected": True})}
    res = map_snapshot(hour=hour, path=path, network=network)
    st = res["hour_stats"]
    res["n_analysis_roads"] = len({r.road_id for r in dataset.records})

    # 研判结果 → 地图标注：只保留确实存在于路网里的 id，不编造点位
    # 分析层 road_id 带 "METR-" 前缀、地理层是纯数字 id，两种都要认
    by_id = {}
    for n in res["nodes"]:
        sid = str(n["id"])
        by_id[sid] = n
        by_id["METR-" + sid] = n
    items = []
    for f in (focus or []):
        if isinstance(f, dict):
            sid, label = str(f.get("id", "")), str(f.get("label") or "")
        else:
            sid, label = str(f), ""
        n = by_id.get(sid)
        if not n:
            continue
        hourly = n.get("hourly") or []
        v = hourly[int(hour) % 24] if hourly else None
        items.append({"id": str(n["id"]), "label": label, "v": v,
                      "lat": n["lat"], "lon": n["lon"]})
    res["focus"] = items
    res["_trace"] = _trace("visualize_map",
                           {"hour": res["hour"], "n_focus_requested": len(focus or [])},
                           dataset,
                           {"n_nodes": len(res["nodes"]),
                            "n_edges": len(res["edges"]),
                            "n_valid_nodes": st["n_valid"],
                            "n_missing_nodes": st["n_missing"],
                            "hour_mean": st["mean"],
                            "n_focus": len(items),
                            "geo_source": res["meta"]["source"]})
    return res


def daily_profile_tool(dataset, date=None, road_id=None):
    """指定日期一天内的拥堵变化（第 10 件工具；日期不可查时明确拒绝）。"""
    res = daily_profile(dataset, date=date, road_id=road_id)
    if res.get("error"):
        res["_trace"] = _trace("daily_profile", {"date": date, "road_id": road_id},
                               dataset, {"rejected": True, "reason": res["error"]})
        return res
    res["_trace"] = _trace("daily_profile",
                           {"date": res["date"], "road_id": road_id}, dataset,
                           {"n_records": res["n_records"],
                            "n_observed_hours": res["n_observed_hours"],
                            "day_mean": res["day_mean"],
                            "peak_hour": (res["peak"] or {}).get("hour")})
    return res


def capability_tool(dataset, question, samples=None, scope=None):
    """第 11 件工具：能力边界诊断（不确定时说清楚，而不是硬塞一个不相关结果）。

    它是一件**真工具**：返回可查日期范围、实际年份、被问到的年份/日期/地区、
    是否要实时数据、为什么没对上、以及当前真正能做的分析。全部字段从 dataset
    实算，不写死「2012」「METR-LA」，换数据源自动跟着变，并带 `_trace`。

    `scope` 由调度层从结构化信号传入（region_out / realtime / latest），
    用于区分「问了没接入的地区」「问了没有的实时路况」两类越界；
    工具本身不写死任何城市名或年份。
    """
    q = question or ""
    scope = scope or {}
    dates = sorted({str(r.timestamp)[:10] for r in dataset.records})
    years = sorted({d[:4] for d in dates})
    start, end = (dates[0], dates[-1]) if dates else (None, None)
    asked_region = scope.get("region_out")
    realtime_asked = bool(scope.get("realtime"))
    latest = scope.get("latest") or end
    today = datetime.now().date().isoformat()

    # 先剥掉「2012-05-09 / 5月9日」这类完整日期，剩下的 4 位年份才算「在问某一年」
    stripped = re.sub(r"20\d{2}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}\s*日?", " ", q)
    stripped = re.sub(r"\d{1,2}\s*月\s*\d{1,2}\s*[日号]", " ", stripped)
    my = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", stripped)
    asked_year = my.group(1) if my else None
    md = re.search(r"(?<!\d)((?:19|20)\d{2})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})", q)
    asked_date = ("%s-%02d-%02d" % (md.group(1), int(md.group(2)), int(md.group(3)))
                  if md else None)
    year_out = bool(asked_year and years and asked_year not in years)
    date_out = bool(asked_date and start and end and not (start <= asked_date <= end))

    capabilities = [
        "周度恶化对比（哪条路这周比上周更堵）",
        "时段画像（几点最堵、持续多久）",
        "异常/事故尖峰识别",
        "短时预测基线对照（15/30/60 分钟）",
        "条件化疏导措施建议",
        "单路原始观测查询",
        "道路 × 24 小时拥堵热力图",
        "真实经纬度路况地图（0–23 点时间轴）",
        "指定日期一天内的变化曲线",
        "把上一轮研判结果标到地图上",
    ]
    suggestions = [
        "有没有特定日期一天的变化情况",
        ("看 %s 这一天的曲线" % (start or "某一天")),
        "哪条路这周恶化最严重？",
        "给我一张图显示哪条路哪个时段最堵",
        "把恶化前三标到地图上",
    ]
    if asked_region:
        kind = "region_unavailable"
        reason = ("你问的是「%s」，但当前只加载了 %s（%s）这一份静态历史数据，"
                  "%s的数据并未接入本系统。%s我不会把 %s ~ %s 的分析结果"
                  "冒充成%s的路况。" %
                  (asked_region, dataset.source, dataset.city, asked_region,
                   ("我也没有 %s 的实时路况。" % today) if realtime_asked else "",
                   start, end, asked_region))
    elif year_out:
        kind = "out_of_range"
        reason = ("本数据集只覆盖 %s ~ %s（%s 年），没有 %s 年的观测；"
                  "我不会外推或编造该年份的数据。" %
                  (start, end, "/".join(years), asked_year))
    elif date_out:
        kind = "out_of_range"
        reason = ("%s 不在本数据集可查范围 %s ~ %s 内，没有该日观测，不外推。" %
                  (asked_date, start, end))
    elif asked_date and start and end and start <= asked_date <= end:
        kind = "date_supported"
        reason = "这个日期在数据范围内，可以查它一天内的变化曲线。"
    elif realtime_asked:
        kind = "realtime_unavailable"
        reason = ("我只有 %s ~ %s 的静态历史观测（最新一条为 %s），没有 %s 的实时路况；"
                  "不能把历史分析结果当成今天的实时状况。要查历史，可指定该范围内的"
                  "某一天，或问「哪条路这周恶化最严重？」。" %
                  (start, end, latest, today))
    else:
        kind = "unmatched"
        reason = ("这句我读到了，但它对不上我手上的分析工具；我不想拿一个不相关的"
                  "结果凑成答案，所以先说清楚能查什么。下面这些问法都可以直接点。")

    # 外壳注入了「确实能问」的例句时，直接用它，避免建议一句自己答不上来的问题
    sug = list(samples) if samples else suggestions
    res = {
        "kind": kind,
        "reason": reason,
        "asked_year": asked_year,
        "asked_date": asked_date,
        "asked_region": asked_region,
        "realtime_asked": realtime_asked,
        "latest_observation": latest,
        "data_range": {"start": start, "end": end, "n_days": len(dates),
                       "years": years},
        "capabilities": capabilities,
        "suggestions": sug,
        "samples": [],
        # 交互版与离线样张各说各的真实状态：样张是「回放预录结果」，
        # 交互版才是「工具当场计算」。旧文案在交互版里也写「离线静态样张」，
        # 会让用户误以为自己开的是离线页（2026-11-09 截图实测）。
        "note": (("本页为离线静态样张，只回放预录的真实运行结果；"
                  if scope.get("offline") else
                  "所有数字由确定性工具当场计算、可回指；") +
                 "结论只对已加载数据集成立，不外推到未接入地区或未观测年份；"
                 "本服务不联网取实时数据。"),
    }
    res["_trace"] = _trace("capability", {"question": q}, dataset,
                           {"kind": kind, "n_days": len(dates),
                            "asked_year": asked_year, "asked_date": asked_date,
                            "asked_region": asked_region,
                            "realtime_asked": realtime_asked})
    return res


def road_dossier_tool(dataset, road_id):
    """第 12 件工具：单路全景档案（回答「关于这条路的所有相关信息」）。

    把同一条路的观测概况、周度变化、时段画像、异常突变、短时预测、逐小时曲线
    与地理位置汇总成一份有证据的档案。每一节都标明来源工具与参数；
    本函数不新造任何数字，只调用既有确定性工具并摘录其结构化结果。

    明确列出「不包含什么」，避免把「所有相关信息」误读成「这条路的一切」。
    """
    rid = str(road_id or "")
    roads = sorted({str(r.road_id) for r in dataset.records})
    if rid not in roads:
        return {
            "error": "数据集中没有传感器 %s" % (rid or "(空)"),
            "available_roads": roads[:20],
            "n_available_roads": len(roads),
            "_trace": _trace("road_dossier", {"road_id": rid}, dataset,
                             {"error": "unknown_road"}),
        }

    name = next((r.road_name for r in dataset.records
                 if str(r.road_id) == rid), rid)
    sections = []

    def sec(title, source, params, data):
        sections.append({"name": title, "source_tool": source,
                         "params": params, "data": data})

    q = query_traffic(dataset, rid)
    sec("观测概况", "query_traffic", {"road_id": rid},
        {"n_records": q["n_records"]})

    cmp_res = compare_periods(dataset)
    pr = (cmp_res.get("per_road") or {}).get(rid) or {}
    rk = next((x for x in (cmp_res.get("ranking") or [])
               if x.get("road_id") == rid), {})
    ab = next((x for x in (cmp_res.get("absolute_top") or [])
               if x.get("road_id") == rid), {})
    sec("周度变化（W1 vs W0）", "compare_periods",
        {"metric": "delta_c", "pairing": "weekday-slot"},
        {"delta_c": rk.get("delta_c"),
         "rank_deterioration": rk.get("rank_deterioration"),
         "mean_c_w0": rk.get("mean_c_w0"),
         "mean_c_w1": rk.get("mean_c_w1"),
         "mean_speed_w1": pr.get("mean_speed_w1"),
         "coverage": pr.get("coverage"),
         "passes_cov": pr.get("passes_cov"),
         "band_w1": pr.get("band_w1"),
         "rank_absolute": pr.get("rank_absolute", ab.get("rank_absolute"))})

    ts = analyze_time_slots_tool(dataset, road_ids=[rid])
    sec("时段画像", "analyze_time_slots", {"road_ids": [rid]},
        (ts.get("per_road") or {}).get(rid) or {})

    an = detect_anomalies_tool(dataset, rid)
    sec("异常 / 突变识别", "detect_anomalies",
        {"road_id": rid, "k": an.get("k")},
        {"n_anomalies": an.get("n_anomalies"),
         "anomaly_rate": an.get("anomaly_rate"),
         "n_w1_records": an.get("n_w1_records"),
         "examples": (an.get("examples") or [])[:3],
         "note": an.get("note")})

    fc = predict_traffic(dataset, rid, horizon_min=30)
    sec("短时预测基线（30 分钟）", "predict_traffic",
        {"road_id": rid, "horizon_min": 30, "model_version": "persistent"},
        {"supported": fc.get("supported"),
         "test_error": fc.get("test_error"),
         "split": fc.get("split"),
         "note": fc.get("note"),
         "rejection": fc.get("rejection")})

    hm = visualize_heatmap_tool(dataset)
    row = next((m for m in (hm.get("matrix") or [])
                if m.get("road_id") == rid), None)
    hourly = [{"hour": c.get("hour"), "mean": c.get("mean"),
               "band": c.get("band")}
              for c in ((row or {}).get("cells") or [])]
    sec("逐小时拥堵（W1 窗口）", "visualize_heatmap", {"window": "W1"},
        {"n_hours": len(hourly), "hourly": hourly})

    location = None
    if str(dataset.source) == "METR-LA":
        try:
            from engine.geo import load_network
            key = rid.split("-")[-1]
            node = next((n for n in (load_network().get("nodes") or [])
                         if str(n.get("id")) == key), None)
            if node:
                lat = node.get("lat", node.get("latitude"))
                lon = node.get("lon", node.get("lng", node.get("longitude")))
                if lat is not None and lon is not None:
                    location = {"lat": lat, "lon": lon}
        except Exception:
            location = None
    sec("地理位置", "geo.load_network", {"sensor_key": rid.split("-")[-1]},
        {"location": location,
         "available": location is not None,
         "note": ("公开包内真实经纬度，非在线地图服务。" if location else
                  "仅 METR-LA 提供真实经纬度；其他数据集不拿洛杉矶坐标冒充。")})

    res = {
        "road_id": rid,
        "road_name": name,
        "n_sections": len(sections),
        "sections": sections,
        "sources": [s["source_tool"] for s in sections],
        "not_included": [
            "未观测路段、数据范围外的年份与日期（不外推、不编造）",
            "改变信号配时、封路、诱导等干预的效果（基线预测不能推断因果）",
            "LibCity / 图模型等未实现模型的结果，以及 SUMO 类方案仿真",
            "官方拥堵等级（本项目指数为速度代理，分级为项目工作阈值）",
        ],
        "note": ("档案只汇总本数据集上真实跑出的结果；每一节标明来源工具与参数，"
                 "可回指各自的 _trace。「所有相关信息」指上述可查维度，不含未观测内容。"),
    }
    res["_trace"] = _trace("road_dossier", {"road_id": rid}, dataset,
                           {"n_sections": len(sections),
                            "sources": res["sources"]})
    return res
