"""周度窗口与固定时间槽工具。

报告 §4 口径：
- W1 = 数据截止时间之前「最近 7 个完整自然日」
- W0 = W1 之前的 7 个完整自然日
- 固定时间槽用于按「星期—时段」配对比较

时区口径：原始 HDF5 时间轴是采集地本地钟点的数值、不带时区信息；
这里挂固定 UTC+8 偏移**只是为了让引擎内部时间槽统一，没有做时区换算**。
因此绝对钟点既不是上海时间，也不能当作采集地真实本地时钟解读。
（下方 SHANGHAI 常量只是这个内部偏移的载体，不代表数据来自上海时区。）
"""

from datetime import datetime, timedelta, timezone, timedelta as _td

# 上海自 1991 年起固定 UTC+8，无夏令时；2026 数据用固定偏移即精确，
# 同时避免 Windows 上缺失 tzdata 包的问题（零外部依赖、可移植）。
SHANGHAI = timezone(_td(hours=8), "Asia/Shanghai")


def to_shanghai(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=SHANGHAI)
    return dt.astimezone(SHANGHAI)


def slot_index(dt: datetime, slot_minutes: int) -> int:
    dt = to_shanghai(dt)
    return (dt.hour * 60 + dt.minute) // slot_minutes


def weekday_slot_key(dt: datetime, slot_minutes: int):
    """配对键：(星期, 时间槽)。星期用 Python weekday() 0=周一..6=周日。"""
    dt = to_shanghai(dt)
    return (dt.weekday(), slot_index(dt, slot_minutes))


def get_windows(cutoff: datetime):
    """返回 W1 / W0 的 [起, 止] datetime 区间与日期元组。

    cutoff 当天不计入（「之前」）；W1 为 cutoff 前一天往前推 7 个完整自然日。
    """
    cutoff = to_shanghai(cutoff)
    boundary = cutoff.date()
    w1_end = boundary - timedelta(days=1)
    w1_start = w1_end - timedelta(days=6)
    w0_end = w1_start - timedelta(days=1)
    w0_start = w0_end - timedelta(days=6)

    def day_range(s, e):
        return (
            datetime(s.year, s.month, s.day, 0, 0, 0, tzinfo=SHANGHAI),
            datetime(e.year, e.month, e.day, 23, 59, 59, tzinfo=SHANGHAI),
        )

    return {
        "W1": day_range(w1_start, w1_end),
        "W0": day_range(w0_start, w0_end),
        "W1_dates": (w1_start, w1_end),
        "W0_dates": (w0_start, w0_end),
    }


def slots_per_day(slot_minutes: int) -> int:
    return (24 * 60) // slot_minutes


def possible_slots(slot_minutes: int) -> int:
    """一整周可能的 (星期, 时间槽) 配对数 = 7 × 每天槽数。"""
    return 7 * slots_per_day(slot_minutes)
