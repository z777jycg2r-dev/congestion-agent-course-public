"""合成数据生成器（仅用于演示，不代表任何真实城市观测）。

设计目标：用确定性种子生成一份「看起来像交通观测」的数据集，使得
分析引擎（周度恶化 / 时段分析 / 异常识别 / 预测基线）能被真实跑通并
复现。数据全部是合成值，绝不声称来自真实接口。

注入的几类可控信号（便于演示区分）：
- 慢性拥堵道路：基础指数长期偏高（绝对最堵，但不一定恶化）。
- 恶化道路：W1 相对 W0 出现渐进式抬升（恶化最多）。
- 数据缺口道路：随机缺测 + 一条长缺口（演示「长缺口不得插值」）。
"""

import random
from datetime import datetime, timedelta

from engine.schema import CongestionRecord, Dataset
from engine.time_utils import SHANGHAI, slot_index

# 合成道路清单（名称仅为演示风味，非真实路网）
ROADS = [
    ("R01", "中环高架(西向东)"),
    ("R02", "内环高架(北段)"),
    ("R03", "延安路隧道"),
    ("R04", "南北高架(南段)"),
    ("R05", "逸仙路高架"),
    ("R06", "龙阳路立交"),
    ("R07", "沪闵高架"),
    ("R08", "郊环高速(西北段)"),
]

# 道路角色：chronic=慢性拥堵, deteriorating=恶化, normal=正常, gap=有缺口
ROAD_ROLE = {
    "R01": "chronic",
    "R02": "deteriorating",
    "R03": "normal",
    "R04": "deteriorating",
    "R05": "normal",
    "R06": "chronic",
    "R07": "normal",
    "R08": "gap",
}

# 演示用「突发尖峰」（模拟事故/事件）：仅落在 W1 的某一天某一小时，
# 用于展示异常识别工具能抓住「突变」，与周度趋势（ΔC）互补。
SPIKES = [
    {"road_id": "R03", "days_before_cutoff": 2, "hour": 8, "add": 3.5},
]

BASE_LEVEL = {
    "chronic": 6.5,
    "deteriorating": 3.2,
    "normal": 2.6,
    "gap": 3.0,
}


def _diurnal(hour: int) -> float:
    """日内拥堵轮廓：早高峰 ~8 点、晚高峰 ~18 点。"""
    morning = 2.2 * max(0.0, 1 - ((hour - 8) ** 2) / 16)
    evening = 2.6 * max(0.0, 1 - ((hour - 18) ** 2) / 20)
    baseline = 0.6
    return baseline + morning + evening


def generate(cutoff: datetime, slot_minutes: int = 15, seed: int = 42,
             days: int = 21) -> Dataset:
    """生成 days 天、slot_minutes 粒度的合成数据集，截止于 cutoff 前一天。

    cutoff 当天不生成（与 §4「之前」一致），数据覆盖 W1+W0 共 14 天并
    向前多取几天供预测训练使用。
    """
    rng = random.Random(seed)
    cutoff = cutoff.astimezone(SHANGHAI)
    start = (cutoff.date() - timedelta(days=days)).strftime("%Y-%m-%d")
    start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=SHANGHAI)
    end_dt = cutoff - timedelta(minutes=slot_minutes)  # 不含 cutoff 当天

    ds = Dataset(
        city="合成市（演示）",
        source="synthetic_generator",
        version=f"synthetic-seed{seed}-slot{slot_minutes}",
        cutoff=cutoff,
        slot_minutes=slot_minutes,
        records=[],
    )

    step = timedelta(minutes=slot_minutes)
    t = start_dt
    while t <= end_dt:
        wd = t.weekday()
        # W1 判定：cutoff 前 7 天
        is_w1 = (cutoff.date() - t.date()).days in (1, 2, 3, 4, 5, 6, 7)
        for rid, rname in ROADS:
            role = ROAD_ROLE[rid]
            base = BASE_LEVEL[role]
            diu = _diurnal(t.hour)
            noise = rng.gauss(0, 0.25)

            # 恶化注入：W1 内随天数线性抬升（最多约 +1.6）
            ramp = 0.0
            if role == "deteriorating" and is_w1:
                day_in_w1 = 7 - (cutoff.date() - t.date()).days  # 1..7
                ramp = 0.18 * day_in_w1

            val = base + diu + ramp + noise

            # 突发尖峰注入（仅 W1 指定日小时，模拟事故）
            for sp in SPIKES:
                if (rid == sp["road_id"] and is_w1
                        and (cutoff.date() - t.date()).days == sp["days_before_cutoff"]
                        and t.hour == sp["hour"]):
                    val += sp["add"]

            val = max(1.0, round(val, 3))

            # 速度：与指数粗略反相关（仅演示），单位 km/h
            speed = max(5.0, round(60.0 / val + rng.gauss(0, 1.5), 1))

            # 缺口注入
            drop = False
            if role == "gap":
                if rng.random() < 0.18:        # 随机缺测
                    drop = True
                # 固定一个长缺口：W1 中的某个整天（演示不可插值）
                if is_w1 and t.date().day == (cutoff.date() - timedelta(days=3)).day \
                        and t.hour < 24:
                    drop = True
            if drop:
                continue

            ds.add(CongestionRecord(
                road_id=rid, road_name=rname, timestamp=t,
                congestion_index=val, speed=speed,
            ))
        t += step

    return ds
