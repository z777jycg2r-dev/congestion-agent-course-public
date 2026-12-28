"""Resolve model-selected dialogue acts against verified, session-local context.

Dates, rank positions and observations come from the question or checkpoint.
The planner can select a frame but cannot supply its slots or computed values.
"""

from datetime import date, timedelta
import re

from engine import dashboard_data, day_constraints, observations, result_tools
from engine.query_scope import Scope, clarification, extract, has_clock

ACTS = ("new", "edit_speed", "edit_rank", "compare_means")
BLOCK = (
    "hard_refusal",
    "unsupported_metric",
    "unsupported_condition",
    "realtime",
    "region_out",
    "chicago_word",
    "year_out",
    "memory_ask",
)
# A reference to memory cannot invalidate a bound, read-only projection.
READ_BLOCK = tuple(key for key in BLOCK if key != "memory_ask")
ALL_DAY = re.compile(r"全天|整天|不[限分]时|取消时段|all day|whole day|full day", re.I)
NETWORK = re.compile(r"全网|全市|整个洛杉矶|所有传感器|\bnetwork\b|all sensors|toàn mạng", re.I)
CHANGE = re.compile(r"换|改|挪|不对|说错|照旧|不变|还是|只看|改回|那[天个]|same|instead|how about", re.I)
DAY_PART = re.compile(r"早高峰|晚高峰|上午|下午|早上|晚上|傍晚|凌晨|morning|afternoon|evening", re.I)
EXCLUDE = re.compile(
    r"地图|标出|画出来|导出|下载|报告|事故|天气|预测|指数|车流量|哪里|哪个点|哪条|最慢的路|map\b|export|forecast|why\b|traffic volume",
    re.I,
)
SHIFT = re.compile(r"(?:往|向)?([前后])(?:挪|移|推|调)?([一二两三四五六七八九十\d]{1,2})天")


def offset(q):
    # Calendar ordinals such as 最后一天 contain 后一天 but are absolute.
    q = re.sub(r"最后一天|最前一天", "", q)
    match = SHIFT.search(q)
    if match:
        n = match[2]
        count = int(n) if n.isdigit() else day_constraints._CN_NUM.get(n)
        if count:
            return (1 if match[1] == "后" else -1) * count
    return int(bool(observations.NEXT.search(q) or "隔天" in q)) - int(bool(observations.PREV.search(q)))


def translated_window(q, prior):
    match = re.search(r"(提前|推迟|延后|早|晚|往前|往后)([一二两三四五六七八九十\d]{1,2})个?小时", q)
    if not match:
        return None
    span = prior.get("hours_filter")
    n = int(match[2]) if match[2].isdigit() else day_constraints._CN_NUM.get(match[2])
    if n and span:
        delta = n * (-1 if match[1] in ("提前", "早", "往前") else 1)
        if 0 <= span[0] + delta < span[1] + delta <= 24:
            return span[0] + delta, span[1] + delta
    return ()


def hour_extreme(state):
    """An extremum of the displayed series must use the displayed time bins."""
    q = state["question"]
    if "hours" not in state["views"] or not state["scope"].can_replay() or EXCLUDE.search(q):
        return None
    if not re.search(r"小时|时段|几点|哪个钟头|hour|time of day", q, re.I):
        return None
    if (
        DAY_PART.search(q)
        or ALL_DAY.search(q)
        or re.search(r"差|第|前[一二三四五六七八九十0-9]|几[个段]|why|原因|为什么", q, re.I)
    ):
        return None
    return speed_direction(q)


def speed_direction(q):
    """Validate a direction on a speed axis after binding the measure."""
    low = bool(re.search(r"最慢|最低|最堵|worst|slowest|lowest", q, re.I))
    high = bool(re.search(r"最快|最高|最畅|fastest|highest|best", q, re.I))
    if low != high:
        return "min" if low else "max"


def compare_recent(state):
    plan, q = state["plan"], state["question"]
    params = plan.get("params") or {}
    if "recent" not in state["views"] or not state["scope"].can_replay() or EXCLUDE.search(q):
        return False
    if re.search(r"时段|小时|最快|最慢|最高|最低|名次|fastest|slowest|hour", q, re.I):
        return False
    explicit = re.search(r"刚才|上次|上一个|前后|两次|上回|previous|last two", q, re.I)
    gap = re.search(r"差|相距|比.*[快慢]|difference|gap|faster|slower", q, re.I)
    return bool(gap and (explicit or plan.get("act") == "compare_means" or params.get("view") == "recent"))


def rank_edit(scope, q, old, act):
    rows = old.get("ranked_days")
    if not rows or old.get("order") not in ("asc", "desc"):
        return None
    if (
        scope.site_count
        or scope.hours
        or scope.sensor
        or scope.roads
        or scope.mean
        or (scope.start and scope.start == scope.end)
    ):
        return None
    if re.search(r"连续|对比|比较|附近|高速|freeway|highway", q, re.I):
        return None
    reverse = re.search(r"倒过来|反过来|反向|reverse", q, re.I)
    clear = re.search(r"不限星期|含周末|包括周末|不分工作日|所有日期|all days", q, re.I)
    if act == "new" and scope.start and not CHANGE.search(q) and not reverse:
        return None
    if not (
        scope.weekdays
        or reverse
        or clear
        or (
            act == "edit_rank"
            and (
                scope.start
                or day_constraints.parse_day_count(q)
                or re.search(r"前|最|top|fast|slow", q, re.I)
            )
        )
        or ("还是" in q and scope.start)
        or (scope.start and CHANGE.search(q))
    ):
        return None
    start, end = old.get("ranking_range") or (old.get("date_from"), old.get("date_to"))
    if not (start and end):
        return None
    order = day_constraints.explicit_day_order(q)
    if not order:
        if re.search(r"最快|最畅|均速最高|fastest", q, re.I):
            order = "desc"
        elif re.search(r"最慢|最堵|均速最低|slowest", q, re.I):
            order = "asc"
        elif reverse:
            order = "desc" if old["order"] == "asc" else "asc"
    count = day_constraints.parse_day_count(q)
    top = re.search(r"(?:前|top\s*)([一二两三四五六七八九十\d]+)", q, re.I)
    if not count and top:
        count = int(top[1]) if top[1].isdigit() and len(top[1]) < 4 else day_constraints._CN_NUM.get(top[1])
    return Scope(
        start=scope.start or start,
        end=scope.end or end,
        weekdays=() if clear else scope.weekdays or old.get("weekdays") or (),
        rank_order=order or old["order"],
        rank_count=count or old.get("select_n") or len(rows),
    )


def resolve(state, *, observation=None):
    """Bind omissions once. An invalid or ambiguous edit may only ask for input."""
    scope, q, last = state["scope"], state["question"], state["last"]
    act = state["plan"].get("act")
    old = last.get("result") or {}
    if (
        any(state["signals"].get(k) for k in BLOCK)
        or scope.relative
        or scope.issue not in (None, "time")
        or EXCLUDE.search(q)
        or last.get("realtime_unavailable")
    ):
        return scope
    rank = rank_edit(scope, q, old, act)
    if rank:
        return rank
    if scope.site_count or scope.weekdays or scope.roads or (scope.start and scope.start != scope.end):
        return scope
    if re.search(r"排名|排行|最慢的.{0,4}(?:测点|传感器)|最低的.{0,4}(?:测点|传感器)|最堵的.{0,4}天", q):
        return scope
    day = scope.start
    hours = scope.hours
    draft = last.get("speed_draft") or {}
    if not draft and last.get("pending_day") and (scope.sensor or NETWORK.search(q)):
        # The legacy sensor validator retains the pending day separately.
        # It supersedes the most recent successful measurement on correction.
        draft = {"date": last["pending_day"], "missing_subject": True}
    prior = old if old.get("kind") == "observed_speed" else (observation or {})
    network, clear = NETWORK.search(q), ALL_DAY.search(q)
    same_window = re.search(r"同一?时段|同一?时间|这个时段|这个小时|那个小时|same (?:time|hour)", q, re.I)
    focus = last.get("hour_focus") if same_window else None
    if focus and prior and not (hours or clear):
        hours = (focus["hour"], focus["hour"] + 1)
    shifted = translated_window(q, prior)
    if shifted is not None:
        if not shifted or hours or clear:
            return Scope(issue="time")
        hours = shifted
    delta = offset(q)
    short_day = re.search(r"(?<![\d月])([0-9]{1,2})[日号]", q) if not day else None
    # A bare clock was not necessarily a speed request during extraction.
    if not hours and (prior or draft) and has_clock(q):
        timed = extract(q, bind_clock=True)
        hours = timed.hours
        if timed.issue == "time":
            scope = scope.model_copy(update={"issue": "time"})
    if clear and hours:
        if not re.search(r"不看|取消|去掉|别看|不要|不限|instead of", q, re.I):
            return Scope(issue="time")
        hours = None
    vague = DAY_PART.search(q)
    selecting = bool(hours or scope.mean or clear or scope.issue == "time" or vague)
    if (not selecting and not draft and not prior) or (
        not selecting and not (day or short_day or delta or network or scope.sensor)
    ):
        return scope
    positions = result_tools.positions_in(q)
    choice = last.get("road_search") or {}
    road = scope.follow_road
    if selecting and positions and not choice and not old.get("ranked_days") and not delta:
        return Scope(issue="subject")
    if selecting and positions and choice.get("phase") == "choose":
        labels = choice.get("choices") or []
        if len(positions) != 1 or not 1 <= positions[0] <= len(labels):
            return Scope(issue="subject")
        road = labels[positions[0] - 1]
    elif selecting and not day and old.get("ranked_days"):
        rows = old["ranked_days"]
        if short_day:
            positions = [
                i
                for i, row in enumerate(rows, 1)
                if date.fromisoformat(row["date"]).day == int(short_day[1])
            ]
        if not positions and re.search(r"最后一|末位", q):
            positions = [len(rows)]
        if len(positions) == 1 and 1 <= positions[0] <= len(rows):
            day = date.fromisoformat(rows[positions[0] - 1]["date"])
        elif len(rows) == 1 and not positions and observations.REFERENCE.search(q):
            day = date.fromisoformat(rows[0]["date"])
        elif vague or hours or (scope.mean and not re.search(r"差|相距|比较|对比|gap", q, re.I)):
            return Scope(
                issue="time" if vague and not hours else "date", mean=True, hours=hours, sensor=scope.sensor
            )
        else:
            return scope
    if not prior and not draft and not (scope.mean or ((hours or vague) and (day or road))):
        return scope
    if (
        day
        and not selecting
        and not draft
        and not (
            act == "edit_speed"
            or CHANGE.search(q)
            or re.fullmatch(
                r"(?:那|就|就是|是|看|查)?(?:2012[年/-])?\d{1,2}[月/-]\d{1,2}[日号]?[呢吧嘛呀啊]?[？?。]?",
                q,
            )
        )
    ):
        return scope
    if (
        re.search(r"(?:最快|最慢|最低|最高|前.{1,3}名|哪天|几点|fastest|slowest)", q, re.I)
        and not scope.mean
        and not hours
    ):
        return scope
    # A complete new request replaces the active frame. A correction or
    # answer to the outstanding slot question updates only named dimensions.
    completion = draft and not (scope.mean and day and not CHANGE.search(q))
    base = draft if completion else prior
    inherit = bool(
        base
        and (
            completion
            or delta
            or short_day
            or (act == "edit_speed" or CHANGE.search(q) or not day or not scope.mean)
            and not (act == "new" and scope.mean and day)
        )
    )
    if completion and draft.get("missing_subject") and not (network or scope.sensor or road):
        return Scope(
            issue="subject", mean=True, start=day or draft.get("date"), end=day or draft.get("date")
        )
    if inherit and not day and base.get("date"):
        day = date.fromisoformat(base["date"])
    if short_day and day:
        try:
            day = day.replace(day=int(short_day[1]))
        except ValueError:
            return Scope(issue="date")
    if delta:
        if not day or scope.start:
            return Scope(issue="date")
        day += timedelta(days=delta)
    if day and day.isoformat() not in dashboard_data.daily()["days"]:
        return Scope(issue="date")
    sensor = scope.sensor
    if inherit and not (network or sensor or road):
        sensor, road = base.get("sensor_id"), base.get("road")
    if (network and (sensor or road)) or (sensor and road):
        return Scope(issue="subject")
    missing_time = scope.issue == "time" or (
        not hours and not clear and (DAY_PART.search(q) or (completion and draft.get("missing_time")))
    )
    if inherit and not (hours or clear or missing_time):
        hours = base.get("hours_filter")
    issue = "time" if missing_time else None if day else "date"
    return Scope(start=day, end=day, hours=hours, sensor=sensor, follow_road=road, mean=True, issue=issue)


def ask_for_slot(scope, lang):
    out = clarification(scope.issue, lang)
    draft = dict(
        date=scope.bounds[0],
        sensor_id=scope.sensor,
        road=scope.follow_road,
        hours_filter=scope.hours,
        missing_time=scope.issue == "time",
        missing_subject=scope.issue == "subject",
    )
    out["result"]["speed_draft"] = draft
    if lang == "zh":
        subject = f"测点 {scope.sensor} " if scope.sensor else scope.follow_road or "全网"
        if scope.issue == "subject":
            out["answer"] = (
                f"{scope.start or ''} 这个范围无法直接统计。请选择全网、一条有观测的道路或一个六位测点编号。"
            )
        elif not scope.start and scope.issue == "time":
            out["answer"] = "要查哪一天、几点到几点的均速？请给出月日和整点范围。"
        elif scope.issue == "time":
            known = f"{scope.start} " if scope.start else ""
            out["answer"] = (
                f"{known}{subject}要查几点到几点的均速？请给出整点范围，例如 07:00 到 09:00，含开始、不含结束。"
            )
        else:
            out["answer"] = f"要查哪一天{subject}的均速？请给出月和日，数据覆盖 2012-03-01 至 06-27。"
    return out
