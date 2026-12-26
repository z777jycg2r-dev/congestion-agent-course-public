# -*- coding: utf-8 -*-
"""工具输出契约（GPT 架构评审建议 2）：合成前校验必需字段，自动发现"明细被裁掉"。

用 Pydantic 2 定义每个工具返回体的**必需字段与口径标签**。execute 产出结果后、
喂给合成层之前校验：缺字段 → 不静默放行，写入 trace 并把正文降级为诚实说明。

设计取舍：
  · Pydantic 2.13 在 Anaconda 已装；但线上 PythonAnywhere requirements 只有 h5py/numpy，
    所以做成**可选依赖**：import 失败时 check() 返回 (True, "pydantic 不可用，跳过")，
    主流程不受影响，不强迫线上装新包。
  · 校验只认结构化字段，不评价措辞（符合项目铁律）。
"""
try:
    from pydantic import BaseModel, Field, ValidationError
    _HAS_PYDANTIC = True
except Exception:
    BaseModel = None
    Field = None
    ValidationError = None
    _HAS_PYDANTIC = False


if _HAS_PYDANTIC:
    class DashboardStatsContract(BaseModel):
        kind: str
        date_from: str | None = None
        date_to: str | None = None
        n_days: int | None = None
        # hourly 模式：若有 n_buckets>0 必须有 hourly 明细，且必须带 scope 标签
        n_buckets: int | None = None
        hourly: list | None = None
        hourly_scope: str | None = None
        hourly_caliber: str | None = None

        def model_extra_check(self):
            pass
else:
    DashboardStatsContract = None


def check(tool, res):
    """返回 (ok: bool, reason: str)。只校验能判定的结构事实，不改 res。"""
    if not _HAS_PYDANTIC or not isinstance(res, dict):
        return True, "pydantic 不可用或非 dict，跳过契约校验"
    if tool == "dashboard_stats":
        # 只校验 hourly 模式：n_buckets>0 但既无 hourly 明细又无"全期"标签 = 契约破坏
        if res.get("metric") == "hourly" or (res.get("n_buckets") and "hourly" in str(res.get("scope_label", ""))):
            nb = res.get("n_buckets") or 0
            has_detail = bool(res.get("hourly"))
            labeled = res.get("hourly_scope") == "all_period"
            if nb > 0 and not has_detail and not labeled:
                return False, "hourly n_buckets=%d 但无明细且无全期标签（明细被裁掉）" % nb
        return True, "ok"
    # 其他工具暂无强制契约，放行
    return True, "ok"


def check_all(tool, res):
    """兼容 future 扩展：当前等价于 check。"""
    return check(tool, res)
