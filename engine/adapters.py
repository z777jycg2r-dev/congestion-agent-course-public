"""数据适配器：把任意真实数据源映射成统一的 Dataset。

设计要点（与用户确认）：引擎只依赖 `engine.schema.Dataset`，不关心数据来源。
因此「换真实数据」= 写一个小适配器，把真实数据转成 CongestionRecord 列表，
引擎（周度恶化 / 时段 / 异常 / 预测 / 措施）全部无需改动即可运行。

本文件提供：
  - to_csv / from_csv      ：最通用的真实数据入口（把真实数据导出 CSV 即可）
  - from_jiaotong_api      ：交大 API 适配器骨架（待用户给 endpoint/返回格式）
  - from_metr_la           ：公开科研数据 METR-LA 适配器（需 pandas+h5py）
其余真实源（温州 iid=9305 / 杭州平台）同理，照 from_csv 或 API 骨架补即可。
"""

import csv
import math
from datetime import datetime

from engine.schema import CongestionRecord, Dataset
from engine.time_utils import to_shanghai


# ---------- CSV：最通用的真实数据入口 ----------

def to_csv(dataset: Dataset, path: str):
    """把 Dataset 导出为 CSV（便于在真实数据侧先做格式对齐）。"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["road_id", "road_name", "timestamp", "congestion_index",
                    "speed", "congestion_mileage"])
        for r in dataset.records:
            w.writerow([r.road_id, r.road_name, r.timestamp.isoformat(),
                        r.congestion_index, r.speed, r.congestion_mileage])


def from_csv(path: str, *, city, source, version, cutoff=None, slot_minutes):
    """从 CSV 读回为 Dataset。

    期望列：road_id, road_name, timestamp(ISO8601), congestion_index,
    speed(可选), congestion_mileage(可选)。此 CSV 路径下 timestamp 按固定 UTC+8 解释；
    HDF5 适配器（METR-LA / PEMS-BAY）的时区口径见 _tz_note() 与 README §数据口径。
    cutoff 缺省时取数据最大时间戳（确保 W1/W0 窗口落在数据内）。
    """
    recs = []
    max_ts = None
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ts = to_shanghai(datetime.fromisoformat(row["timestamp"]))
            max_ts = ts if max_ts is None or ts > max_ts else max_ts
            recs.append(CongestionRecord(
                road_id=row["road_id"], road_name=row["road_name"],
                timestamp=ts,
                congestion_index=float(row["congestion_index"]),
                speed=(float(row["speed"]) if row.get("speed") not in (None, "")
                       else None),
                congestion_mileage=(float(row["congestion_mileage"])
                                   if row.get("congestion_mileage") not in (None, "")
                                   else None),
            ))
    if cutoff is None:
        cutoff = max_ts
    return Dataset(city=city, source=source, version=version,
                   cutoff=to_shanghai(cutoff), slot_minutes=slot_minutes,
                   records=recs, meta={"is_real": True, "dataset": source})


def validate_csv(path: str):
    """校验真实数据 CSV 的字段与可解析性，返回问题清单（供接入前自查）。"""
    required = {"road_id", "road_name", "timestamp", "congestion_index"}
    issues, n, bad_ts, roads = [], 0, 0, set()
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        missing = required - cols
        if missing:
            issues.append(f"缺少必需列: {sorted(missing)}")
        for row in reader:
            n += 1
            roads.add(row.get("road_id"))
            if not (row.get("road_id") or "").strip():
                issues.append(f"第{n}行缺少道路编号")
            for field in ("speed", "congestion_mileage"):
                if row.get(field) not in (None, ""):
                    try:
                        if not math.isfinite(float(row[field])):
                            raise ValueError("nonfinite")
                    except ValueError:
                        issues.append(f"第{n}行 {field} 需为有限数值")
            try:
                datetime.fromisoformat(row["timestamp"])
            except Exception:
                bad_ts += 1
            try:
                if not math.isfinite(float(row["congestion_index"])):
                    raise ValueError("nonfinite")
            except Exception:
                issues.append(f"第{n}行 congestion_index 非数值")
    if bad_ts:
        issues.append(f"{bad_ts}/{n} 行 timestamp 无法解析（需 ISO8601，如 2026-11-05T18:00:00+08:00）")
    if n == 0:
        issues.append("文件为空")
    return {"rows": n, "roads": len(roads), "issues": issues, "ok": not issues}


# ---------- 交大 API：骨架（待用户提供 endpoint/返回格式） ----------

def from_jiaotong_api(endpoint: str, api_key: str, *, city, source, version,
                      cutoff, slot_minutes, query=None):
    """交大 API 适配器骨架。

    用户待提供：endpoint、返回 JSON 的字段名（道路/时间/指数/速度）。
    下面用 TODO 标出需要按真实返回结构填充的映射；映射完成后即可直接喂引擎。
    """
    # TODO(用户给格式后填充)：发起请求并把 JSON 映射为 CongestionRecord
    # 例：resp = requests.get(endpoint, headers={"Authorization": f"Bearer {api_key}"}, params=query or {})
    #     for item in resp.json()["data"]:
    #         recs.append(CongestionRecord(road_id=item["road_id"], ...))
    raise NotImplementedError(
        "交大 API 适配器待接入：请把 endpoint 与返回 JSON 的字段映射给我，"
        "我据此填充 TODO 后即可运行。引擎与分析逻辑无需改动。")


# ---------- 温州数据开放平台（iid=9305）：样例自检 + 配置驱动映射 ----------

def probe_wenzhou_json(path: str):
    """接入前自检：不预设字段名，把真实返回样例的结构与可用性摊开。

    这一步是「温州数据能不能用」的判定关口。杭州导出就是栽在两处：
    ① 只有全市总指数、没有道路维度 → 逐路排名/异常全废；
    ② 只有 1 天 → 周度恶化 W1/W0 需要 ≥14 天，跑不了。
    所以先探测，再决定要不要接，避免白写适配器。

    返回一个 dict：结构摘要 + 逐项判定 + 建议。不做任何接口猜测。
    """
    import json as _json
    with open(path, encoding="utf-8") as f:
        obj = _json.load(f)

    # 找出样例里"记录列表"所在（常见包一层 data / records / rows / list）
    def find_list(o, trail="root"):
        if isinstance(o, list):
            return trail, o
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (list, dict)):
                    r = find_list(v, trail + "." + k)
                    if r:
                        return r
        return None
    found = find_list(obj)
    list_path, rows = found if found else ("(未找到数组)", [])
    sample = rows[0] if rows and isinstance(rows[0], dict) else {}

    # 字段清单 + 样例值（只描述，不推断含义）
    fields = {}
    for k, v in sample.items():
        fields[k] = {"type": type(v).__name__,
                     "example": str(v)[:60]}
    top_keys = list(obj.keys()) if isinstance(obj, dict) else []

    keys = " ".join(fields.keys()).lower()
    # 逐路维度的判定：字段里出现 road/link/section/道路/路段 之类
    has_road = any(kw in keys for kw in
                   ("road", "link", "section", "street", "道路", "路段", "sensor", "监测点"))
    # 时间字段
    time_candidates = [k for k in fields if any(
        kw in k.lower() for kw in ("time", "date", "stamp", "时间", "日期"))]
    # 指数/速度字段
    idx_candidates = [k for k in fields if any(
        kw in k.lower() for kw in ("index", "congest", "speed", "指数", "速度", "拥堵"))]

    # 时间跨度（若有时间字段）
    span_days, n_ts = None, 0
    if time_candidates:
        tk = time_candidates[0]
        parsed = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                parsed.append(datetime.fromisoformat(str(row.get(tk, "")).replace(" ", "T")))
            except Exception:
                pass
        n_ts = len(parsed)
        if parsed:
            span_days = round((max(parsed) - min(parsed)).total_seconds() / 86400, 2)

    checks = {
        "有记录数组": len(rows) > 0,
        "记录数": len(rows),
        "疑似逐路维度": has_road,
        "时间字段候选": time_candidates,
        "指数/速度字段候选": idx_candidates,
        "可解析时间数": n_ts,
        "时间跨度(天)": span_days,
        "跨度≥14天": (span_days is not None and span_days >= 14),
    }
    blockers = []
    if not rows:
        blockers.append("样例里没有记录数组，无法判断结构")
    if not has_road:
        blockers.append("未发现道路/路段/监测点字段 —— 若确为全市总指数，逐路引擎无法使用")
    if span_days is not None and span_days < 14:
        blockers.append(f"时间跨度仅 {span_days} 天，周度恶化(W1 vs W0)需 ≥14 天")
    if not time_candidates:
        blockers.append("未发现时间字段")
    if not idx_candidates:
        blockers.append("未发现拥堵指数或速度字段")

    return {
        "top_level_keys": top_keys,
        "records_path": list_path,
        "n_records_in_sample": len(rows),
        "fields": fields,
        "checks": checks,
        "blockers": blockers,
        "usable_for_engine": len(blockers) == 0,
        "next_step": ("可接：把 field_map 填好传给 from_wenzhou_json，引擎零改动即可跑。"
                      if not blockers else
                      "先解决上面的 blockers；若平台只能给全市聚合指数，"
                      "建议继续用 METR-LA 或让用户自有 CSV。"),
    }


def from_wenzhou_json(path: str, field_map: dict, *, records_path=None,
                      city="温州市", source="温州数据开放-iid9305", version="v1",
                      cutoff=None, slot_minutes=15):
    """把温州平台真实返回样例（JSON）按显式字段映射转成 Dataset。

    **不猜测接口、不编造字段**：field_map 必须由 probe_wenzhou_json 的结果
    人工确认后填入，形如：
        {"road_id": "roadCode", "road_name": "roadName",
         "timestamp": "collectTime", "congestion_index": "indexValue",
         "speed": "avgSpeed"}
    只填实际存在的键；speed 可省略。records_path 为列表所在的点分路径
    （如 "data.rows"），缺省时自动找第一个数组。

    鉴权/分页拉取留待平台文档与 appkey 到位后补 from_wenzhou_api；
    本函数负责「样例到手即可跑通整条链路」，且引擎/分析逻辑零改动。
    """
    import json as _json
    with open(path, encoding="utf-8") as f:
        obj = _json.load(f)

    ds = from_mapped_json(obj, field_map, records_path=records_path, city=city,
                          source=source, version=version, cutoff=cutoff, slot_minutes=slot_minutes)
    ds.meta.update({"dataset": "温州 iid=9305", "file": path})
    return ds


def from_mapped_json(obj, field_map, *, records_path=None, city, source, version,
                     cutoff=None, slot_minutes=15):
    """将已获取的一批 JSON 记录映射到统一的道路观测。"""
    if records_path:
        cur = obj
        for part in records_path.split("."):
            cur = cur[part]
        rows = cur
    else:
        def find_list(o):
            if isinstance(o, list):
                return o
            if isinstance(o, dict):
                for v in o.values():
                    r = find_list(v)
                    if r is not None:
                        return r
            return None
        rows = find_list(obj) or []

    if not isinstance(rows, list):
        raise ValueError("records_path 应指向记录数组")
    required = {"road_id", "road_name", "timestamp", "congestion_index"}
    missing = required - set(field_map)
    if missing:
        raise ValueError(f"field_map 缺必需映射: {sorted(missing)}")

    recs, max_ts, skipped = [], None, 0
    for row in rows:
        if not isinstance(row, dict):
            skipped += 1
            continue
        try:
            ts = to_shanghai(datetime.fromisoformat(
                str(row[field_map["timestamp"]]).replace(" ", "T")))
            rid = row[field_map["road_id"]]
            if rid is None or not str(rid).strip():
                raise ValueError("缺少道路编号")
            idx = float(row[field_map["congestion_index"]])
            if not math.isfinite(idx):
                raise ValueError("指数必须为有限数值")
        except (KeyError, ValueError, TypeError):
            skipped += 1
            continue
        sp = None
        if field_map.get("speed") and row.get(field_map["speed"]) not in (None, ""):
            try:
                sp = float(row[field_map["speed"]])
            except (ValueError, TypeError):
                pass
        recs.append(CongestionRecord(
            road_id=str(row[field_map["road_id"]]),
            road_name=str(row.get(field_map["road_name"], row[field_map["road_id"]])),
            timestamp=ts, congestion_index=idx, speed=sp))
        max_ts = ts if max_ts is None or ts > max_ts else max_ts

    if not recs:
        raise ValueError("按当前 field_map 未解析出任何记录 —— 字段名可能不对，"
                         "请先用 probe_wenzhou_json 核对样例结构")
    if cutoff is None:
        cutoff = max_ts
    ds = Dataset(city=city, source=source, version=version,
                 cutoff=to_shanghai(cutoff), slot_minutes=slot_minutes,
                 records=recs)
    ds.meta = {"is_real": True, "dataset": source, "records_path": records_path or "(auto)",
               "field_map": field_map, "n_skipped": skipped,
               "records_loaded": len(recs),
               "note": "字段映射由真实返回样例人工确认，未做接口猜测"}
    return ds


def from_wenzhou_api(app_key: str, app_secret: str, *, city="温州市",
                     source="温州数据开放-iid9305", version="v1", cutoff=None,
                     slot_minutes=15, endpoint=None, page_size=200, max_pages=50,
                     field_map=None, records_path=None):
    """温州市数据开放平台 iid=9305 在线拉取（待 appkey + 平台鉴权文档）。

    现状：**不启用**。缺两样东西，任一缺失都不写死：
      ① 应用审核通过后的 app_key/app_secret；
      ② 平台真实返回的 JSON 结构（字段名、分页字段、鉴权方式）。
    凭印象编接口会造出假数据，故此处明确拒绝。

    拿到后的接入顺序（不阻塞当前成品）：
      1) 把一次真实响应存成 JSON 文件，跑 probe_wenzhou_json(样例)
         —— 先判定"有没有逐路维度 + 是否≥14天"，杭州就栽在这两点；
      2) 确认可用后，把 field_map 填好，用 from_wenzhou_json(样例, field_map)
         先跑通本地链路（引擎零改动）；
      3) 最后按平台鉴权/分页规范补本函数的拉取部分，复用同一 field_map。
    """
    raise NotImplementedError(
        "温州 iid=9305 在线拉取待接入：需要先拿到 appkey 与真实返回 JSON 样例。"
        "请先用 probe_wenzhou_json(样例文件) 自检可用性，"
        "再用 from_wenzhou_json(样例, field_map) 跑通本地链路。"
        "引擎与分析逻辑无需改动。")


# ---------- 公开科研数据 METR-LA（需 h5py + numpy） ----------

def _tz_note(source, first_ts):
    """时区说明按数据源动态生成，年份取自真实时间轴，不把 PEMS-BAY 说成洛杉矶 2012。"""
    year = getattr(first_ts, "year", None)
    if source == "METR-LA":
        origin = "METR-LA 原始时间戳为 %s 年洛杉矶本地钟点、无时区信息" % year
        local = "LA"
    elif source == "PEMS-BAY":
        origin = "PEMS-BAY 原始时间戳为 %s 年加州湾区本地钟点、无时区信息" % year
        local = "湾区"
    else:
        origin = "%s 原始时间戳无时区信息" % source
        local = "数据源当地"
    return (origin + "；按固定 UTC+8 偏移挂载仅作引擎内部统一。"
            "星期—时段配对为相对结构，不受影响；绝对钟点不可作上海或"
            + local + "当地时钟解读。")


class _ScoreSamples:
    """Source-clock samples for the chosen slice only. Never serialize in public meta."""

    def __init__(self, times, sensors, speeds, valid, step):
        self.columns = {sensor: j for j, sensor in enumerate(sensors)}
        self.rows = {(t.date(), t.hour * 60 + t.minute): i for i, t in enumerate(times)}
        self.speeds = speeds
        self.speeds[~valid] = math.nan
        self.speeds.setflags(write=False)
        self.step = step

    def readings(self, sensor, day, slot, minutes):
        column = self.columns[sensor]
        start = slot * minutes
        values = []
        for minute in range(start, start + minutes, self.step):
            row = self.rows.get((day, minute))
            value = float(self.speeds[row, column]) if row is not None else math.nan
            values.append(value if math.isfinite(value) and value > 0 else None)
        return values


def from_metr_la(path: str, *, city="METR-LA(公开)", source="METR-LA",
                 version="v1", cutoff=None, slot_minutes=15,
                 v_free=None, v_jam=None, index_mode="linear",
                 n_sensors=None, days=28, seed=42, zero_as_missing=True,
                 window_policy="best-coverage"):
    """METR-LA 适配器：把 DCRNN 标准 .h5 速度矩阵映射成 Dataset。

    实测文件结构（两种常见打包都兼容）：
      组 'df'（hf-mirror / 57MB, float64）或 'data'（tsl / 11MB, float32）
        axis0 / block0_items : 传感器 ID bytes, 长度 207
        axis1                : 时间轴 int64（纳秒 epoch）, 长度 34272
        block0_values        : (34272, 207) = (时间, 传感器) 速度 mph
      时间跨度 2012-03-01 ~ 2012-06-27，5 分钟一步。

    slot_minutes 是**分析粒度**（默认 15，与报告 §4 及合成数据口径一致），
    与原始 5 分钟采样频率不同：桶内有效速度取均值（聚合，非插值；整桶
    缺失则该槽不产生记录）。    设为 5 可保留原始粒度做对照。注：末尾窗口因成段缺口在 5min 下会全部
    卡在 80% 门槛，但换成数据完整窗口后 5min 同样可跑通（见 check_sensitivity.py
    的 D 组，排名 Spearman=1.0）。默认 15min 是为与报告 §4 口径一致，
    不是因为 5min 本身不可用。

    三个必须显式处理的口径（否则结论不可信）：
      1) 0 与 NaN 是缺失哨兵（全量 8.11%），按 §4「不插值」直接剔除。
      2) 代理指数：METR-LA 只有速度、无官方拥堵指数。旧式
         clip((v_free-v)/v_free*10,1,10) 在高速自由流数据上约 75% 样本
         饱和到 1，导致 MAD=0、异常阈值退化。故默认 'linear'：
         clip(1 + 9*(v_free-v)/(v_free-v_jam), 1, 10)，
         METR-LA 的 v_free/v_jam 默认取整个原始文件有效速度的 P95/P5。
         选窗只决定分析记录及比较周，不改变历史指数标尺。
         'ratio' 保留旧口径，供敏感性对照。均为项目工作定义，非官方等级。
      3) 时间戳：原始 HDF5 时间轴无时区信息（METR-LA 为 2012 年洛杉矶、
         PEMS-BAY 为 2017 年加州湾区）。引擎要求
         时区感知 datetime，故按固定 UTC+8 偏移挂载，**仅作内部统一**；
         星期—时段配对为相对结构不受影响，但绝对钟点不可作上海/LA 解读。
         该限制写入 meta 并在报告披露。

    默认使用文件中的全部测点。仅显式传入较小的 n_sensors 时按 seed 抽样。
    测点 ID 与窗口写入 meta，便于复核历史样本。

    window_policy：'best-coverage'（默认）按**全部 207 个传感器**的逐日
    可用率扫描所有 14 天窗口，选数据最完整的窗口；只看完整性、不看任何
    分析结论（无 ΔC/排名参与），扫描表与所选排名写入 meta。'latest' 则固定
    取末尾窗口，供对照。这一步是数据质量筛选，不是显著性挑选，须在报告披露。
    """
    import random
    from collections import defaultdict
    from datetime import timedelta, timezone as _tz
    try:
        import h5py
        import numpy as np
    except ImportError:
        raise RuntimeError("from_metr_la 需要 h5py+numpy：pip install h5py numpy")

    # --- 1. 读取并识别表结构 ---
    with h5py.File(path, "r") as f:
        grp_name = next((g for g in ("df", "data", "speed")
                         if g in f and "block0_values" in f[g]), None)
        if grp_name is None:
            # 通用兜底：任何含 block0_values 的顶层组都按同一张 (时间×传感器) 表读
            grp_name = next((g for g in f.keys()
                             if isinstance(f.get(g), h5py.Group)
                             and "block0_values" in f[g]), None)
        if grp_name is None:
            raise ValueError(f"无法识别 HDF5 结构，顶层键={list(f.keys())}")
        g = f[grp_name]
        mat = g["block0_values"][:]                    # (time, sensor)
        items = g["block0_items"][:] if "block0_items" in g else g["axis0"][:]
        sensor_ids = [x.decode() if isinstance(x, bytes) else str(x) for x in items]
        # 时间轴：在 axis0/axis1 中找长度等于 mat 行数的整数数组
        tax = None
        for ax in ("axis1", "axis0"):
            if ax in g and len(g[ax]) == mat.shape[0] and \
                    np.issubdtype(g[ax].dtype, np.integer):
                tax = g[ax][:]
                break
        if tax is None:
            raise ValueError("未找到与速度矩阵行数匹配的时间轴")
        if mat.shape[1] != len(sensor_ids):
            mat = mat.T
        if mat.shape[1] != len(sensor_ids):
            raise ValueError(f"矩阵 {mat.shape} 与传感器数 {len(sensor_ids)} 不符")

    # --- 2. 时间轴单位自适应（ns / us / ms / s）---
    span = float(tax[1] - tax[0]) if len(tax) > 1 else 0.0
    for unit, div in (("ns", 1e9), ("us", 1e6), ("ms", 1e3), ("s", 1.0)):
        if 1 <= span / div <= 3600:
            break
    step_sec = span / div
    raw_step_minutes = max(1, int(round(step_sec / 60)))
    raw_times = [datetime.fromtimestamp(float(t) / div, _tz.utc).replace(tzinfo=None)
                 for t in tax]
    if slot_minutes is None:
        slot_minutes = raw_step_minutes
    if slot_minutes < raw_step_minutes or slot_minutes % raw_step_minutes:
        raise ValueError(f"分析粒度 {slot_minutes}min 必须是原始 {raw_step_minutes}min 的整数倍")

    # --- 3. 窗口选择（按数据完整性，不看结论）---
    finite_all = np.isfinite(mat)
    ok_all = (finite_all & (mat > 0)) if zero_as_missing else finite_all
    factor = max(1, slot_minutes // raw_step_minutes)
    day_ratio = defaultdict(list)
    for i in range(0, mat.shape[0], factor):
        # 一个分析槽只要桶内任一点有效即视为该传感器有数据
        day_ratio[raw_times[i].date()].append(
            float(ok_all[i:i + factor, :].any(axis=0).mean()))
    day_mean = {d: sum(v) / len(v) for d, v in day_ratio.items()}
    all_days = sorted(day_mean)

    cands = []
    for k in range(len(all_days) - 13):
        w = all_days[k:k + 14]
        cands.append((round(sum(day_mean[d] for d in w) / 14, 5), w[0], w[-1]))
    ranked_windows = sorted(cands, key=lambda c: (-c[0], c[2]))
    latest = [c for c in cands if c[2] == all_days[-1]]
    if window_policy == "best-coverage":
        chosen = ranked_windows[0]
        end_day = chosen[2]
    elif window_policy == "latest":
        chosen = latest[0] if latest else ranked_windows[0]
        end_day = all_days[-1]
    else:
        raise ValueError(f"未知 window_policy: {window_policy}")
    window_scan = {
        "policy": window_policy,
        "criterion": "全部 207 传感器逐日有效比例之和（只看完整性，不看 ΔC/排名）",
        "n_candidate_windows": len(cands),
        "chosen": {"W0_start": chosen[1].isoformat(), "W1_end": chosen[2].isoformat(),
                   "completeness": chosen[0],
                   "rank": ranked_windows.index(chosen) + 1},
        "top5": [{"completeness": c[0], "start": c[1].isoformat(),
                  "end": c[2].isoformat()} for c in ranked_windows[:5]],
        "latest_window": ({"completeness": latest[0][0],
                           "start": latest[0][1].isoformat(),
                           "end": latest[0][2].isoformat(),
                           "rank": ranked_windows.index(latest[0]) + 1}
                          if latest else None),
        "note": "按数据完整性筛选窗口，属数据质量筛选；该窗口不代表随机抽样，结论外推需谨慎",
    }

    # 取含 W1+W0 的末尾 days 个完整自然日
    start_day = end_day - timedelta(days=days - 1)
    t_lo = datetime(start_day.year, start_day.month, start_day.day)
    t_hi = datetime(end_day.year, end_day.month, end_day.day, 23, 59, 59)
    keep_t = [i for i, t in enumerate(raw_times) if t_lo <= t <= t_hi]
    if not keep_t:
        raise ValueError("所选时间窗口内无数据")
    end_ts = raw_times[keep_t[-1]]

    # --- 4. 测点范围，历史样本须显式指定 ---
    all_idx = list(range(len(sensor_ids)))
    if n_sensors and n_sensors < len(all_idx):
        picks = sorted(random.Random(seed).sample(all_idx, n_sensors))
    else:
        picks = all_idx
    sub = mat[np.ix_(keep_t, picks)]                 # (T, S)

    # --- 5. 缺失剔除与自由流/拥堵速度标定（全局，跨路可比）---
    finite = np.isfinite(sub)
    valid = finite & (sub > 0) if zero_as_missing else finite
    n_zero = int(((sub == 0) & finite).sum())
    n_nan = int((~finite).sum())
    if not valid.any():
        raise ValueError("所选切片内无有效速度值")
    # Boolean indexing creates a private array. Preserve the source and the analysis slice.
    archive = source == "METR-LA"
    good = mat[ok_all] if archive else sub[valid]
    calibration_n = int(good.size)
    auto_jam, auto_free = np.percentile(good, [5, 95], overwrite_input=True).tolist()
    del good
    vf = float(v_free) if v_free is not None else auto_free
    vj = float(v_jam) if v_jam is not None else auto_jam
    if not (math.isfinite(vf) and math.isfinite(vj) and vf > vj):
        raise ValueError(f"v_free({vf}) 必须大于 v_jam({vj})")

    def to_index(v):
        if index_mode == "ratio":       # 旧口径（会饱和，仅供对照）
            return max(1.0, min(10.0, (vf - v) / vf * 10.0))
        if index_mode == "linear":      # 默认：全量程线性拉伸
            return max(1.0, min(10.0, 1.0 + 9.0 * (vf - v) / (vf - vj)))
        raise ValueError(f"未知 index_mode: {index_mode}")

    # --- 6. 按分析粒度聚合（桶内有效值取均值，整桶缺失则该槽无记录）
    #   注意：这是聚合不是插值，符合 §4「长缺口不插值」；聚合后再算代理指数。
    def floor_slot(t):
        return t.replace(minute=(t.minute // slot_minutes) * slot_minutes,
                         second=0, microsecond=0)

    from itertools import groupby

    id_prefix = source.split("-")[0] + "-"   # METR- / PEMS-，不把湾区传感器叫成 METR
    n_expected_buckets = len(set(floor_slot(raw_times[i]) for i in keep_t)) * len(picks)
    recs, max_ts = [], None
    labels = [(f"{id_prefix}{sensor_ids[i]}", f"传感器 {sensor_ids[i]}") for i in picks]
    # 按时段流式聚合，避免同时保留全网每个测点每个时段的读数列表。
    for b, group in groupby(sorted(range(len(keep_t)), key=lambda i: raw_times[keep_t[i]]),
                            key=lambda i: floor_slot(raw_times[keep_t[i]])):
        buckets = defaultdict(list)
        for i in group:
            for j in range(len(picks)):
                if valid[i, j]:
                    buckets[j].append(float(sub[i, j]))
        if not buckets:
            continue
        ts = to_shanghai(b)
        for j, vals in sorted(buckets.items()):
            v = sum(vals) / len(vals)
            recs.append(CongestionRecord(
                road_id=labels[j][0],
                road_name=labels[j][1],
                timestamp=ts,
                congestion_index=to_index(v) if archive else round(to_index(v), 3),
                speed=v if archive else round(v, 2)))
        max_ts = ts if max_ts is None or ts > max_ts else max_ts

    if cutoff is None:
        # 「之前」口径：cutoff 当天不计入，取所选窗口末日的次日 00:00
        cutoff = datetime(end_day.year, end_day.month, end_day.day) + timedelta(days=1)
    cutoff = to_shanghai(cutoff)

    meta = {
        "is_real": True,
        "dataset": source,
        "file": path,
        "h5_group": grp_name,
        "time_axis": ax,
        "raw_shape": [int(mat.shape[0]), int(mat.shape[1])],
        "raw_speed_counts": {
            "zero": int(np.count_nonzero(mat == 0)), "negative": int(np.count_nonzero(mat < 0)),
            "nonfinite": int(np.count_nonzero(~finite_all)),
        },
        "raw_time_range": [raw_times[0].isoformat(), raw_times[-1].isoformat()],
        "time_unit": unit,
        "raw_step_minutes": raw_step_minutes,
        "analysis_granularity": {
            "slot_minutes": slot_minutes,
            "method": ("按分析槽对桶内有效速度取均值（聚合，非插值）；"
                       "整桶缺失则该槽不产生记录"),
            "expected_slots": n_expected_buckets,
            "produced_records": len(recs),
            "note": ("默认 15min 与报告 §4/合成数据口径一致。早期抽样实验中，末尾窗口在 5min "
                     "粒度下因成段缺口覆盖率仅 0.64~0.77 会全被 80% 门槛排除；"
                     "但在数据完整窗口下 5min 亦可通过且与 15min 排名一致"
                     "（Spearman=1.0，见 sensitivity_metr_la.json D 组）。"
                     "故成因是窗口数据质量，不是粒度本身。"),
        },
        "timezone_note": _tz_note(source, raw_times[0]),
        "sensor_selection": {"method": "全量" if picks == all_idx else f"固定 seed={seed} 均匀抽样",
                             "n_total": len(sensor_ids), "n_used": len(picks),
                             "ids": [sensor_ids[i] for i in picks]},
        "time_window": {"days": days, "start": t_lo.isoformat(),
                        "end": end_ts.isoformat(),
                        "W0_W1_end_day": end_day.isoformat()},
        "window_scan": window_scan,
        "missing": {"zero_as_missing": zero_as_missing, "n_zero_dropped": n_zero,
                    "n_nan_dropped": n_nan,
                    "note": "0/NaN 为缺失哨兵，按 §4 不插值、直接剔除"},
        "index_proxy": {
            "mode": index_mode,
            "v_free_exact": vf, "v_jam_exact": vj, "valid_readings": calibration_n,
            "calibration_days": len(all_days) if archive else days,
            "calibration_sensors": len(sensor_ids) if archive else len(picks),
            "calibration_start": (all_days[0] if archive else t_lo.date()).isoformat(),
            "calibration_end": (all_days[-1] if archive else end_day).isoformat(),
            "v_free": round(vf, 3), "v_jam": round(vj, 3),
            "v_free_auto_p95": round(auto_free, 3), "v_jam_auto_p5": round(auto_jam, 3),
            "formula": ("clip(1+9*(v_free-v)/(v_free-v_jam),1,10)" if index_mode == "linear"
                        else "clip((v_free-v)/v_free*10,1,10)"),
            "note": "项目工作定义的代理指数，非官方拥堵等级；速度→指数需敏感性分析",
        },
        "speed_unit": "mph（原始值，未换算为 km/h）",
        "records_loaded": len(recs),
        # 明确声明数据覆盖地区，供调度层判断「问的是不是别处」；
        # 不靠全文匹配 meta（时区说明里也会出现「上海」这类无关字样）。
        "region": ("美国加州湾区" if source.upper().startswith("PEMS")
                   else "美国加州洛杉矶" if source.upper().startswith("METR")
                   else city),
    }
    ds = Dataset(city=city, source=source, version=version, cutoff=cutoff,
                 slot_minutes=slot_minutes, records=recs, meta=meta)
    if source == "METR-LA" and zero_as_missing and index_mode == "linear":
        # Keep the sampled slice, not the whole HDF5 matrix or a path to reopen per hover.
        ds._score_samples = _ScoreSamples(
            [raw_times[i] for i in keep_t], meta["sensor_selection"]["ids"],
            sub.astype(float, copy=False), valid, raw_step_minutes)
    return ds


def from_pems_bay(path="data/PEMS-BAY.h5", **kwargs):
    """PEMS-BAY 适配器：与 METR-LA 同一份 DCRNN 标准 HDF5 表，只是组名/规模不同。

    用于验证「换数据源 = 换适配器，引擎零改动」，也作为跨数据集对照实验：
      325 个传感器 × 52116 个 5min 时步（2017 年，约 181 天），速度 mph。
      顶层组名 'speed'（METR-LA 是 'df'/'data'），由 from_metr_la 自动探测。
    地图功能仍只对 METR-LA 开放（geo_network.json 是 LA 的 207 个真实经纬度），
    换数据集会明确拒绝，不会拿 LA 的坐标画别处的图。
    """
    kw = {"city": "PEMS-BAY(公开)", "source": "PEMS-BAY", "version": "v1"}
    kw.update(kwargs)
    return from_metr_la(path, **kw)
