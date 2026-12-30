"""数据模型与拥堵指数语义约定。

重要边界（来自前期调研报告 §2/§4）：
- 拥堵指数「越大越堵」已通过杭州平台实测确认（畅通<2 / 基本畅通 2-4 /
  轻度 [4,6) / 中度 [6,8) / 严重 ≥8）。该分级仅供参考展示，本项目不把它称为
  「官方拥堵等级」，异常阈值一律标注为「项目工作阈值」。
- 本模块只定义数据结构，不依赖任何大模型或真实数据接口。
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

# 参考杭州平台的分级，仅用于展示；不是本项目设定的官方等级。
INDEX_BANDS = [
    (2.0, "畅通"),
    (4.0, "基本畅通"),
    (6.0, "轻度拥堵"),
    (8.0, "中度拥堵"),
    (float("inf"), "严重拥堵"),
]


def index_band(value: float) -> str:
    for threshold, label in INDEX_BANDS:
        if value < threshold:
            return label
    return "严重拥堵"


@dataclass
class CongestionRecord:
    road_id: str
    road_name: str
    timestamp: datetime          # 必须是时区感知的 datetime（Asia/Shanghai）
    congestion_index: float      # 越大越堵（已确认语义）
    speed: Optional[float] = None        # 单位随数据源（METR-LA 为 mph，未换算）
    congestion_mileage: Optional[float] = None  # km，可空


@dataclass
class Dataset:
    city: str
    source: str            # 数据来源说明（合成/接口名）
    version: str           # 数据版本（可复现性需要）
    cutoff: datetime       # 数据截止时间（Asia/Shanghai 感知）
    slot_minutes: int      # 固定时间槽粒度（分钟）
    records: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # 真实数据来源/口径/抽样溯源

    def add(self, rec: CongestionRecord):
        self.records.append(rec)
