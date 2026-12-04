"""地理路况地图的数据层：读取 build_geo.py 产物，按小时给出节点/连边着色数据。

这里只做「取数 + 分级」，不做任何地图渲染，也不调用任何在线地图服务。
渲染由 agent_web.py 的 SVG 前端完成（真实经纬度自绘投影）。

重要口径区分（必须随图一起说）：
  - 地图展示**全量 207 个**真实传感器位置与逐小时路况；
  - 其余分析工具（ΔC 排名、热力图、预测…）基于固定 seed 抽样的 **12 个**传感器；
  - 两者共用同一 v_free/v_jam 标定与同一 W1 窗口，因此指数尺度一致，但覆盖范围不同，
    不可把地图上的「最堵路口」直接说成 12 路结论里的「最堵道路」。
"""

import json
import math
import os
import threading

from engine.schema import index_band

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(_BASE, "data", "geo_network.json")
_CACHE = {}
_LOCK = threading.Lock()


def load_network(path=None):
    """加载并缓存地理路网 JSON（进程内只读一次）。"""
    p = path or DEFAULT_PATH
    key = os.path.abspath(p)
    with _LOCK:
        if key not in _CACHE:
            if not os.path.exists(key):
                raise FileNotFoundError(
                    f"缺少 {key}，请先运行 python build_geo.py 生成地理路网数据")
            with open(key, encoding="utf-8") as f:
                _CACHE[key] = json.load(f)
        return _CACHE[key]


def attach_locations(dataset, path):
    """Join GeoJSON points to observed road IDs; aggregate measured indices by hour."""
    with open(path, encoding="utf-8") as f:
        collection = json.load(f)
    if collection.get("type") != "FeatureCollection":
        raise ValueError("--locations 需要 GeoJSON FeatureCollection")
    points = {}
    road_ids = {r.road_id for r in dataset.records}
    for feature in collection["features"]:
        props = feature.get("properties") or {}
        road = str(props.get("road_id", feature.get("id", "")))
        if road not in road_ids:
            continue
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "Point":
            raise ValueError(f"{road} 应使用 Point 坐标")
        lon, lat = map(float, geometry["coordinates"][:2])
        if not (-180 <= lon <= 180 and -90 <= lat <= 90) or road in points:
            raise ValueError(f"{road} 坐标越界或重复")
        points[road] = {"id": road, "lon": lon, "lat": lat, "sampled": True,
                        "hourly": [0.0] * 24, "n": [0] * 24}
    if not points:
        raise ValueError("GeoJSON 没有与观测 road_id 匹配的点")
    first = last = None
    for record in dataset.records:
        point = points.get(record.road_id)
        if point and math.isfinite(record.congestion_index):
            h = record.timestamp.hour
            point["hourly"][h] += record.congestion_index
            point["n"][h] += 1
            first = min(first or record.timestamp, record.timestamp)
            last = max(last or record.timestamp, record.timestamp)
    if first is None:
        raise ValueError("已定位道路缺少有效指数")
    for point in points.values():
        point["hourly"] = [round(v / n, 3) if n else None
                           for v, n in zip(point["hourly"], point["n"])]
    bounds = {axis + suffix: op(n[axis] for n in points.values())
              for axis in ("lat", "lon") for suffix, op in (("_min", min), ("_max", max))}
    meta = {"source": dataset.source, "title": dataset.city, "n_nodes": len(points),
            "n_edges": 0, "bounds": bounds, "window": {"start": first.isoformat(), "end": last.isoformat()},
            "caliber": "按已定位道路和 UTC+8 小时汇总全部有效观测的拥堵指数。",
            "timezone_note": "UTC+8", "edges_note": "仅展示已提供坐标的道路点。",
            "compliance": "坐标来自此次接入的 GeoJSON。"}
    dataset.meta["geo_network"] = {"meta": meta, "nodes": list(points.values()), "edges": []}


def map_snapshot(hour=17, path=None, network=None):
    """返回指定小时的路况地图快照（节点 + 连边 + 统计）。

    边色取两端节点该小时均值的算术平均；任一端缺测则该边不着色（灰），不插值。
    """
    net = network if network is not None else load_network(path)
    h = int(hour) % 24
    meta = net["meta"]

    nodes = []
    by_id = {}
    for n in net["nodes"]:
        v = n["hourly"][h]
        item = {
            "id": n["id"], "lat": n["lat"], "lon": n["lon"],
            "v": v, "band": index_band(v) if v is not None else None,
            "n": n["n"][h], "sampled": n["sampled"],
            # 时间轴在前端本地拖动，24 小时值一次性给全（聚合值，非插值）
            "hourly": n["hourly"],
        }
        nodes.append(item)
        by_id[n["id"]] = item

    edges = []
    for e in net["edges"]:
        a, b = by_id.get(e["a"]), by_id.get(e["b"])
        va, vb = (a["v"] if a else None), (b["v"] if b else None)
        v = round((va + vb) / 2, 3) if va is not None and vb is not None else None
        edges.append({
            "a": e["a"], "b": e["b"], "v": v,
            "band": index_band(v) if v is not None else None,
            "cost_m": e["cost_m"],
        })

    vals = [n["v"] for n in nodes if n["v"] is not None]
    top_nodes = sorted((n for n in nodes if n["v"] is not None),
                       key=lambda n: (-n["v"], n["id"]))[:5]
    # 24 小时全网均值 / 严重拥堵计数，供前端时间轴小柱图
    hour_series = []
    for k in range(24):
        col = [n["hourly"][k] for n in nodes if n["hourly"][k] is not None]
        hour_series.append({
            "hour": k,
            "mean": round(sum(col) / len(col), 3) if col else None,
            "n_severe": sum(1 for v in col if v > 8),
            "n_valid": len(col),
        })
    return {
        "hour": h,
        "window": meta["window"],
        "bbox": meta["bounds"],
        "nodes": nodes,
        "edges": edges,
        "hour_stats": {
            "mean": round(sum(vals) / len(vals), 3) if vals else None,
            "n_valid": len(vals),
            "n_missing": len(nodes) - len(vals),
            "n_severe": sum(1 for v in vals if v > 8),
        },
        "hour_series": hour_series,
        "top_nodes": top_nodes,
        "meta": meta,
        "note": (meta["caliber"] + " " + meta["edges_note"] + " " +
                 meta["compliance"]),
    }
