# -*- coding: utf-8 -*-
"""统一结果定位模型（GPT 架构评审第一节，2026-12-21）。

问题背景：同一个"用户选定的日期"散落在 date / date_from+date_to /
scope_from+scope_to / ranked_days[0].date 四处，各工具写入不一致，
地图/曲线/导出各自判断 → day_rank 单日结果无法上图、最堵最不堵串线。

本模块是**唯一权威来源**：任何工具结果产出后，先归一化成 ResultLocation，
下游（地图/曲线/导出/追问）只读 selection，不再各自解析散落字段。

严格遵守：
  · 只从服务端已算好的结果取字段，不重算、不猜、不编数字。
  · 用户已选中的单日优先于计算区间；date_from != date_to 绝不覆盖选中日。
  · 多日排名（ranked_days > 1）不给单一日期，交上层如实澄清（不静默挑一天）。
  · Pydantic 2 为硬依赖（已加入 requirements.txt）：不再"可选跳过"，
    结构错误必须显式暴露，不静默放行。
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class QueryRange(BaseModel):
    """参与计算的数据区间（不是用户选中的日期）。"""
    start: str | None = None
    end: str | None = None

    @field_validator("start", "end")
    @classmethod
    def _valid_date(cls, v):
        if v is not None and not _DATE_RE.match(str(v)):
            raise ValueError("query_range 日期格式错误: %r" % v)
        return v


class Selection(BaseModel):
    """用户/工具已选定的唯一定位对象。date 为单一权威日期锚点。"""
    date: str | None = None
    road_id: str | None = None
    sensor_id: str | None = None

    @field_validator("date")
    @classmethod
    def _valid_date(cls, v):
        if v is not None and not _DATE_RE.match(str(v)):
            raise ValueError("selection.date 格式错误: %r" % v)
        return v


class ResultLocation(BaseModel):
    """统一结果定位：所有下游动作的唯一数据源。"""
    result_type: str
    query_range: QueryRange = Field(default_factory=QueryRange)
    selection: Selection = Field(default_factory=Selection)
    metric: str | None = None
    unit: str | None = None
    # 排序方向：day_rank 的 asc(最堵/均速最低) vs desc(最不堵/均速最高)。
    # T12/T13 串线根因就是它没进统一模型，下游无法区分"最堵"和"最不堵"。
    order: Literal["asc", "desc"] | None = None
    selected_date_is_pick: bool = False  # 该日期是排名选出的，不是全量默认
    available_actions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _actions_consistent(self):
        # available_actions 必须与 selection 的数据完整性一致，不空承诺。
        acts = set(self.available_actions)
        if "open_map" in acts and not (self.selection.date or self.selection.sensor_id):
            raise ValueError("open_map 需要 date 或 sensor_id，但 selection 为空")
        if "show_curve" in acts and not self.selection.date:
            raise ValueError("show_curve 需要 date，但 selection.date 为空")
        return self


def _pick_date(res: dict) -> str | None:
    """从结果里挑出用户已选定的唯一日期，优先级从高到低。
    绝不拿计算区间(date_from/to)覆盖用户选中日。"""
    if not isinstance(res, dict):
        return None
    # 1) 已有统一字段
    sel = res.get("selection")
    if isinstance(sel, dict) and _DATE_RE.match(str(sel.get("date") or "")):
        return str(sel["date"])
    # 2) 直接 date
    d = res.get("date")
    if _DATE_RE.match(str(d or "")):
        return str(d)
    # 3) scope_from == scope_to（day_rank 单日选中）
    sf, st = res.get("scope_from"), res.get("scope_to")
    if sf and sf == st and _DATE_RE.match(str(sf)):
        return str(sf)
    # 4) 计算区间恰好单日（仅当它自己就是单日查询）
    df, dt = res.get("date_from"), res.get("date_to")
    if df and df == dt and _DATE_RE.match(str(df)):
        return str(df)
    # 5) 排名只有 1 天时取它；多天不选（交上层澄清，不静默挑一天）
    ranked = res.get("ranked_days")
    if isinstance(ranked, list) and len(ranked) == 1:
        d = (ranked[0] or {}).get("date")
        if _DATE_RE.match(str(d or "")):
            return str(d)
    return None


def _pick_ids(res: dict) -> tuple[str | None, str | None]:
    """挑出用户已选定的 sensor_id / road_id。多结果不静默取第一。"""
    if not isinstance(res, dict):
        return None, None
    sel = res.get("selection")
    sid = rid = None
    if isinstance(sel, dict):
        sid, rid = sel.get("sensor_id"), sel.get("road_id")
    if not sid:
        ranked = res.get("ranked_days")
        if isinstance(ranked, list) and len(ranked) == 1:
            sid = (ranked[0] or {}).get("sensor_id")
    if not sid:
        sid = res.get("sensor_id")
    if not rid:
        rid = res.get("road_id")
    return (str(sid) if sid else None, str(rid) if rid else None)


def _actions_for(res_type: str, sel: Selection) -> list[str]:
    """按数据完整性生成可用动作，不空承诺。"""
    acts: list[str] = []
    if sel.date or sel.sensor_id:
        acts.append("open_map")
    if sel.date:
        acts.append("show_curve")
    if res_type in ("day_rank", "compare_periods", "dashboard_stats"):
        acts.append("compare_day")
    return acts


def build_location(tool: str, res: dict) -> ResultLocation:
    """把任意工具结果归一化为统一定位模型。不修改 res。"""
    if not isinstance(res, dict):
        res = {}
    # 结果类型：metric 优先（day_rank 藏在 dashboard_stats.metric 里）
    rtype = str(res.get("result_type") or res.get("metric") or res.get("kind") or tool)
    date = _pick_date(res)
    sid, rid = _pick_ids(res)
    sel = Selection(date=date, road_id=rid, sensor_id=sid)
    qr = QueryRange(start=res.get("date_from"), end=res.get("date_to"))
    # 非法日期显式拒绝：scope/date 字段一旦出现就必须是合法 YYYY-MM-DD，
    # 否则静默降级到 ranked_days 会掩盖上游错误（实测 bad 日期曾静默通过）。
    for k in ("date", "scope_from", "scope_to", "date_from", "date_to"):
        v = res.get(k)
        if v is not None and not _DATE_RE.match(str(v)):
            raise ValueError("%s 日期格式错误: %r" % (k, v))
    order = res.get("order")
    if order not in ("asc", "desc", None):
        order = None
    loc = ResultLocation(
        result_type=rtype,
        query_range=qr,
        selection=sel,
        metric=res.get("metric"),
        unit=res.get("unit"),
        order=order,
        selected_date_is_pick=bool(res.get("ranked_days")),
        available_actions=_actions_for(rtype, sel),
    )
    return loc


def attach(tool: str, res: dict) -> dict:
    """在结果的副本上附加统一 selection 字段（单一权威来源）。
    不修改入参；结构错误显式抛异常，不静默放行。"""
    if not isinstance(res, dict):
        return res
    loc = build_location(tool, res)
    out = dict(res)
    out["selection"] = loc.selection.model_dump(exclude_none=True)
    out["result_type"] = loc.result_type
    out["available_actions"] = loc.available_actions
    if loc.unit:
        out["unit"] = loc.unit
    return out
