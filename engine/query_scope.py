"""Server-owned constraints for METR-LA. Never trust date defaults from a model."""

import calendar
from datetime import date, timedelta
import re
import unicodedata
from typing import Literal

import cn2an
from pydantic import BaseModel, ConfigDict

from engine import dashboard_data, day_constraints, road_search, observations
from engine.speed_metrics import PROFILE, Metric, SpeedPlan, clarify


class Scope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    start: date | None = None
    end: date | None = None
    weekdays: tuple[int, ...] = ()
    hours: tuple[int, int] | None = None
    sensor: str | None = None
    sensors: tuple[str,...] = ()
    roads: tuple[str, ...] = ()
    mean: bool = False
    site_count: int | None = None
    rank_count: int | None = None
    rank_order: Literal["asc", "desc"] | None = None
    follow_road: str | None = None
    relative: bool = False
    issue: Literal["date", "time", "subject", "filter"] | None = None

    @property
    def bounds(self):
        return tuple(d.isoformat() if d else None for d in (self.start, self.end))

    def can_replay(self):
        return not (
            self.issue
            or self.sensors
            or self.relative
            or self.weekdays
            or self.start
            or self.hours
            or self.sensor
            or self.sensors
            or self.roads
        )

    def follow(self, question, previous):
        """Only a filter-only reply can inherit a verified calculation."""
        if self.issue or self.relative or not previous:
            return self
        q = question.strip().rstrip("。？！?!").strip()
        # Legacy single-site minimum: a time edit targets its unique winner.
        if self.start or previous.get("kind") == "observed_speed":
            return self
        if not previous.get("date") or previous.get("mean_mph") is None:
            return self
        correction = re.fullmatch(r"(?:说错了[，, ]*是|改成|换成|不对[，, ]*是)(\d{1,2})[日号]", q)
        time_only = re.fullmatch(
            r"(?:那|改成|换成)?(?:只看)?(?:早上|凌晨|上午|下午|晚上)?"
            r"[零一二两三四五六七八九十\d:点时至到–\- ]+呢?",
            q,
        )
        if not correction and not (time_only and re.search(r"点|时|:", q)):
            return self
        day = date.fromisoformat(previous["date"])
        if correction:
            try:
                day = day.replace(day=int(correction[1]))
            except ValueError:
                return Scope(issue="date")
            hours = previous.get("hours_filter")
        else:
            hours = extract(q + "平均速度").hours
            if not hours:
                return Scope(issue="time")
        # A road minimum identifies a particular sensor only when the winner is unique.
        sensor = previous.get("sensor_id")
        matches = previous.get("matches") or []
        if not sensor and previous.get("road") and len(matches) == 1 and not correction:
            sensor = matches[0]["sensor_id"]
        if previous.get("kind") != "observed_speed" and not sensor:
            return self
        return Scope(
            start=day,
            end=day,
            mean=True,
            hours=hours,
            sensor=sensor,
            follow_road=None if sensor else previous.get("road"),
        )

    def resolve_plan(self, plan, question, signals):
        """Bind explicit constraints before validation, never execute a weekly map for a date."""
        if (
            self.issue
            or self.sensors
            or self.relative
            or self.roads
            or any(
                signals.get(k)
                for k in (
                    "hard_refusal",
                    "unsupported_metric",
                    "unsupported_condition",
                    "realtime",
                    "region_out",
                    "chicago_word",
                    "year_out",
                )
            )
        ):
            return plan
        if plan.get("intent_type") not in ("query_tool", "clarify"):
            return plan
        direction = self.rank_order or day_constraints.explicit_day_order(question)
        params = plan.get("params") if isinstance(plan.get("params"), dict) else {}
        if self.site_count:
            params = dict(metric="top_lowest", top_n=self.site_count)
        elif self.rank_count and direction and self.start and self.start != self.end:
            params = dict(metric="day_rank", select_n=self.rank_count, order=direction)
            if self.rank_count == 1 and (
                day_constraints.requests_map(question) or signals.get("repeat_rank_map")
            ):
                params["output"] = "map"
        elif (
            direction
            and self.start
            and self.start != self.end
            and not self.sensor
            and not self.hours
            and day_constraints.parse_day_count(question) in (None, 1)
            and not re.search(r"连续|对比|比较|预测|附近|高速|freeway|highway", question, re.I)
        ):
            if params.get("order") and params["order"] != direction and not self.rank_order:
                return plan
            params = dict(metric="day_rank", select_n=1, order=direction)
            if day_constraints.requests_map(question) or signals.get("repeat_rank_map"):
                params["output"] = "map"
        elif (
            self.start
            and self.start == self.end
            and (
                self.mean
                or signals.get("dated_observation")
                or (signals.get("pending_road_date") and road_search.date_reply(question))
            )
        ):
            params = dict(metric="daily", date=self.start.isoformat())
        else:
            return plan
        return dict(
            plan,
            intent_type="query_tool",
            tool="dashboard_stats",
            params=params,
            candidates=[],
            missing_fields=[],
        )

    def bind(self, plan):
        """Only replace dates using explicitly resolved user evidence."""
        if plan.get("intent_type") != "query_tool" or not self.start:
            return plan
        p = dict(plan["params"]) if isinstance(plan.get("params"), dict) else {}
        if plan.get("tool") == "dashboard_stats":
            if self.start == self.end and p.get("metric") != "day_rank":
                p.pop("date_from", None)
                p.pop("date_to", None)
                p["date"] = self.start.isoformat()
            elif self.start != self.end:
                p.pop("date", None)
                p["date_from"], p["date_to"] = self.bounds
        elif plan.get("tool") == "daily_profile" and self.start == self.end:
            p["date"] = self.start.isoformat()
        return dict(plan, params=p)

    def problem(self, plan):
        if self.issue:
            return self.issue
        p = plan.get("params") or {}
        rank = p.get("metric") == "day_rank"
        if self.relative and (rank or plan.get("tool") != "compare_periods"):
            return "date"
        if self.weekdays and not rank:
            return "filter"
        if rank and (self.sensor or self.roads or self.hours or self.mean):
            return "filter"
        if self.sensor and not self.mean and p.get("sensor_id") != self.sensor:
            return "subject"
        if (
            self.mean
            and self.start
            and self.start != self.end
            and p.get("metric") not in ("daily", "overview", "hourly")
        ):
            return "filter"
        if self.hours and not self.mean:
            return "time"
        if self.hours and (self.roads or self.start != self.end or not self.start):
            return "time"
        if self.mean and self.start != self.end and (self.sensor or self.roads):
            return "filter"
        if self.start and self.start != self.end and plan.get("tool") != "dashboard_stats":
            return "date"
        if self.mean and self.sensor and not self.start:
            return "date"
        return None

    def profile(self, agent, question, lang):
        if not self.mean or not self.start or self.start != self.end or self.roads:
            return None
        previous = (agent._last_get() or {}).get("result") or {}
        road, sensor = self.follow_road, self.sensor
        if sensor and observations.NETWORK.search(question):
            return clarification("subject", lang)
        if not road and not sensor and not observations.NETWORK.search(question):
            if observations.REFERENCE.search(question) or re.search("改成|换成|不对|说的是", question):
                road, sensor = previous.get("road"), previous.get("sensor_id")
            if (
                not road
                and not sensor
                and re.search("这条路|传感器|高速|公路|freeway|highway", question, re.I)
            ):
                return clarification("subject", lang)
        if road and sensor:
            return clarification("subject", lang)
        out = SpeedPlan(
            Metric.PROFILE, self.start.isoformat(), road=road, sensor=sensor, hours=self.hours
        ).run(agent.ds, lang)
        r = out["result"]
        if not r.get("needs_user"):
            if (
                r.get("date") != self.start.isoformat()
                or r.get("sensor_id") != sensor
                or r.get("road") != road
                or (
                    self.hours
                    and any(not self.hours[0] <= row["hour"] < self.hours[1] for row in r["hourly"])
                )
            ):
                return clarification("filter", lang)
            agent._fire_exec(r, out["tool"], question)
        return out


def clarification(reason, lang):
    prompts = {
        "date": "请指定 METR-LA 覆盖期内的日期或起止日期（2012-03-01 至 06-27）。相对日期需要明确参照。",
        "time": "请指定一天和整点起止时间，例如 5月12日 08:00–09:00。区间含开始、不含结束。",
        "subject": "请一次指定一条道路或一个六位传感器编号。",
        "filter": "这些筛选条件不能同时用于当前统计。请缩小范围或分开查询。",
    }
    out = clarify(
        {
            "en": "Please specify one supported date range, time window and location. I cannot safely apply all filters.",
            "vi": "Vui lòng nêu rõ khoảng ngày, giờ và địa điểm. Không thể áp dụng mọi điều kiện.",
        }.get(lang, prompts[reason])
    )
    out["trace"]["constraint_error"] = reason
    return out


_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_MONTH = re.compile(
    r"(?<!\d)([0-9一二三四五六七八九十]{1,2})月|\b(" + "|".join(_MONTHS) + r")\b|\btháng\s+(\d{1,2})\b",
    re.I,
)
_CN_DIGITS = "零一二两三四五六七八九十"
_HOUR_TOKEN = rf"(?:\d{{1,2}}|[{_CN_DIGITS}]+)"
_HOUR_UNIT = r"(?:点(?!位|号)|时(?!段|间))"
_CLOCK = re.compile(rf"(?<!\d)(?<!\d[.:])(\d{{1,2}})(?:{_HOUR_UNIT}|:(\d\d))(?!\d)")
_CLOCK_LINK = r"\s*(?:到|至|[-~–—]|to|đến)\s*(?:凌晨|早上|上午|下午|晚上|中午|傍晚|晚间)?\s*"


def _normalize_clocks(q):
    """Normalize clock tokens before both calendar masking and hour extraction."""
    # Keep adjacent dates, sensor IDs and hours separated. Only remove spaces
    # within a time token, never between consecutive numbers.
    q = re.sub(rf"(?<=[\d{_CN_DIGITS}])\s+(?={_HOUR_UNIT})", "", q)
    q = re.sub(r"(?<=\d)\s*:\s*(?=\d{2}(?!\d))", ":", q)
    q = re.sub(rf"({_HOUR_UNIT})\s*整", r"\1", q)
    # Propagate the last endpoint's unit through a range, before converting
    # Chinese numerals. A date suffix or minutes cannot start a new range.
    return re.sub(
        rf"(?<![\d年月{_CN_DIGITS}])(?<!\d[.:/-])({_HOUR_TOKEN})"
        rf"(?={_CLOCK_LINK}{_HOUR_TOKEN}(?:{_HOUR_UNIT}|:\d{{2}}(?!\d)))",
        r"\1点", q,
    )


def has_clock(question):
    """A clock-only follow-up can omit the metric."""
    q = _normalize_clocks(unicodedata.normalize("NFKC", question))
    return bool(_CLOCK.search(q) or re.search(rf"[{_CN_DIGITS}]+{_HOUR_UNIT}", q))


_RELATIVE = re.compile(
    r"上周|上星期|本周|这周|上月|本月|最近|过去|昨天|前天|今年|去年|明年|this year|last (?:week|month)|this week|tuần trước",
    re.I,
)


def weekday_filter(q):
    """Parse inclusive weekday lists/ranges separately from exclusions."""
    labels = "一二三四五六日"
    q = q.replace("星期", "周").replace("礼拜", "周").replace("周天", "周日")
    groups = [
        (r"周末|双休日|weekends?|cuối tuần", {5, 6}),
        (r"工作日|weekdays?|ngày thường", set(range(5))),
    ]
    matches = [(m, group) for pattern, group in groups for m in re.finditer(pattern, q)]
    for m in re.finditer(r"周([一二三四五六日])(?:\s*(?:到|至|[-–])\s*周?([一二三四五六日]))?", q):
        first = labels.index(m[1])
        last = labels.index(m[2]) if m[2] else first
        matches.append((m, {(first + i) % 7 for i in range((last - first) % 7 + 1)}))
    # For corrections, the last mention of each group supersedes earlier mentions.
    decisions = {}
    for m, group in matches:
        before, after = q[: m.start()].rstrip(), q[m.end() :].lstrip()
        if re.search(
            r"(?:排除|去掉|剔除|不含|不算|不要|不看|除去|except|exclude|excluding|without)$", before
        ) or re.match(r"(?:就)?(?:算了|不要|不算|排除|除外|不看|去掉|剔除)", after):
            decisions[tuple(sorted(group))] = False
        else:
            decisions[tuple(sorted(group))] = True
    include, exclude = set(), set()
    for group, enabled in decisions.items():
        (include if enabled else exclude).update(group)
    keep = (include or set(range(7))) - exclude
    if not keep:
        return None
    return tuple(sorted(keep)) if len(keep) < 7 else ()


def extract(question, *, bind_clock=False):
    q = unicodedata.normalize("NFKC", question).casefold()
    q = re.sub(r"五一(?=那天|当天|节当天|节那天)", "5月1日", q)
    q = _normalize_clocks(q)
    # Discard a rejected month only when it is followed by a replacement.
    q = re.sub(
        r"(?:不要|不看|不是)[一二三四五六七八九十0-9]+月(?=.{0,8}[一二三四五六七八九十0-9]+月)", "", q
    )

    # Whitespace between a numeral and its calendar unit is immaterial.
    q = re.sub(r"(?<=\d)\s+(?=[年月日号])|(?<=[年月])\s+(?=\d)", "", q)
    # Convert 12-hour units before date extraction (e.g. "4-6 pm" is not April 6).
    def clock12(m):
        def to24(digits, period):
            h = int(digits)
            return (h % 12 + (12 if period == "pm" else 0)) if 1 <= h <= 12 else 99

        end = to24(m[3], m[4])
        if not m[1]:
            return f"{end}:00"
        start = to24(m[1], m[2] or m[4])
        return f"{start}:00 to {end}:00"

    q = re.sub(
        r"(?<![\d:])(?:(\d{1,2})(?::00)?\s*(am|pm)?\s*(?:to|[-–])\s*)?"
        r"(\d{1,2})(?::00)?\s*(am|pm)\b",
        clock12,
        q,
    )
    q = re.sub(
        r"([一二三四五六七八九十]+)月([一二三四五六七八九十]+)([号日])",
        lambda m: f"{cn2an.cn2an(m[1], 'smart')}月{cn2an.cn2an(m[2], 'smart')}日",
        q,
    )
    # Normalize only tokens with an explicit unit or language-specific date syntax.
    q = re.sub(
        rf"(?<![{_CN_DIGITS}])(?:二十[一二三四]?|十[一二三四五六七八九]?|[{_CN_DIGITS}])(?={_HOUR_UNIT})",
        lambda m: str(cn2an.cn2an(m[0], "smart")) if m[0] != "两" else "2",
        q,
    )
    if re.search(r"(?<!\d)\d{1,2}/\d{1,2}/\d{4}(?!\d)", q) and re.search(
        r"\b(?:ngày|tốc độ|toàn mạng|tháng|vào)\b", q
    ):
        q = re.sub(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)", r"\3-\2-\1", q)
    q = re.sub(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\b", r"\2月\1日", q)
    q = re.sub(
        r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b",
        lambda m: f"{_MONTHS[m[1]]}月{m[2]}日",
        q,
    )
    # The English modal 'may' before a pronoun is not a calendar month.
    q = re.sub(r"^may\s+(?:i|we|you)\b", "", q.strip())
    days = dashboard_data.daily()["days"]
    start = end = None
    first, last = date.fromisoformat(days[0]), date.fromisoformat(days[-1])
    years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", q)
    if any(int(year) != first.year for year in years):
        return Scope(issue="date")
    # Mask clock tokens without changing calendar offsets (08:00-09:00 contains 00-09).
    calendar_text = _CLOCK.sub(lambda m: " " * len(m[0]), q)
    matches = list(road_search._DATE_IN_QUERY.finditer(calendar_text))
    try:
        if matches:
            dates = [date.fromisoformat(road_search._date_string(m, days)) for m in matches]
            start, end = dates[0], dates[-1]
            if len(dates) > 2 or (
                len(dates) == 2
                and not re.search(
                    r"到|至|[-–—~]|\bto\b|through|đến" + (r"|\band\b" if "between " in q else ""),
                    q[matches[0].end() : matches[1].start()],
                )
            ):
                return Scope(issue="date")
            if len(dates) == 1 and re.search(r"(?:到|至|[-–~])\s*\d+日", q[matches[0].end() :]):
                return Scope(issue="date")
        elif m := _MONTH.search(q):
            if len(_MONTH.findall(q)) > 1:
                return Scope(issue="date")
            raw = m[1] or m[3]
            month = int(cn2an.cn2an(raw, "smart")) if raw else _MONTHS[m[2]]
            if re.search(r"\b(19|20)\d\d", q) and str(first.year) not in q:
                return Scope(issue="date")
            start = date(first.year, month, 1)
            calendar_end = start.replace(day=calendar.monthrange(first.year, month)[1])
            end = min(last, calendar_end)
            # Calendar position is independent of ranking by speed. The
            # final day of June is outside coverage even though June 27 exists.
            if re.search(r"(?:最后一|最末一)天|last day of", q):
                start = end = calendar_end
            elif re.search(r"月(?:份)?(?:的)?第一天|first day of", q):
                end = start
            # A day adjacent to a month name must not become a month-wide query.
            if m[2]:
                before = re.search(r"\b(\d{1,2})\s*$", q[: m.start()])
                after = re.search(r"^\s+(\d{1,2})\b", q[m.end() :])
                if before or after:
                    start = end = start.replace(day=int((before or after)[1]))
            elif re.match(r"[一二三四五六七八九十廿]+[日号]", q[m.end() :]):
                return Scope(issue="date")
        if re.search(r"第[一1]周|first week|tuần (?:đầu(?: tiên)?|thứ nhất)", q):
            if not start or matches:
                return Scope(issue="date")
            end = start + timedelta(days=6)
        elif re.search(r"第[二三四五\d]+周|(?:second|third|fourth) week|tuần thứ", q):
            return Scope(issue="date")
        correction = re.search(r"(?:改成|改为|换成|说错了[, ]*是)\s*(\d{1,2})[日号]", q)
        if correction and start and start == end:
            start = end = start.replace(day=int(correction[1]))
        if start and not first <= start <= end <= last:
            return Scope(issue="date")
    except (ValueError, KeyError):
        return Scope(issue="date")

    weekdays = weekday_filter(q)
    if weekdays is None:
        return Scope(issue="filter")
    if weekdays and start and start == end:
        if start.weekday() not in weekdays:
            return Scope(issue="date")
        weekdays = ()
    if weekdays and not start and road_search.query_choices(q):
        # Let the candidate picker collect a unique location and actual date.
        weekdays = ()
    sensors = re.findall(r"(?<!\d)\d{6}(?!\d)", q)
    mean = bool(
        (
            PROFILE.search(q)
            or re.search(
                r"跑多快|开多快|时速多少|平均时速|平均多快|车?速度平均|\b(?:network mean|mean speed|how fast)\b",
                q,
            )
            or (sensors and "observed speed" in q)
        )
        and not re.search(
            r"最(?!后一|末一)|最低|最高|哪个|排名|slowest|fastest|lowest|highest|几点|哪条", q
        )
    )
    roads = tuple(road_search.query_choices(q)) if mean or day_constraints.explicit_day_order(q) else ()
    if mean and re.search(r"市区|城区|市中心|downtown", q):
        return Scope(issue="subject", mean=True, start=start, end=end)
    if (
        mean
        and not sensors
        and not roads
        and re.search(
            r"(?<![0-9])[0-9]{3,6}(?![0-9])",
            re.sub(r"(?<!\d)2012(?!\d)", "", road_search._DATE_IN_QUERY.sub("", q)),
        )
    ):
        return Scope(issue="subject", mean=True, start=start, end=end)
    sensors = list(dict.fromkeys(sensors))
    if sensors and roads:
        return Scope(issue="subject")
    if re.search(
        r"(?:几点|哪个小时|什么时[段候]|什么时候).{0,6}最[堵慢快]|最[慢快堵].{0,6}(?:几点|哪个小时|哪个时段)|(?:worst|best|slowest|fastest) (?:time|hour)",
        q,
    ) and not re.search(r"测点|哪里|哪条|地图|传感器排名|哪天|哪一天", q):
        mean = True
    hours = None
    clocks = list(_CLOCK.finditer(q))

    def unclear_time():
        return Scope(
            start=start,
            end=end,
            sensor=sensors[0] if len(sensors)==1 else None,
            sensors=tuple(sensors) if len(sensors)>1 else (),
            roads=roads,
            mean=mean,
            issue="time",
            relative=bool(_RELATIVE.search(q)),
        )

    if mean and re.search(rf"[{_CN_DIGITS}]+{_HOUR_UNIT}|\d+\s*(?:am|pm)\b", q):
        return unclear_time()
    if re.search(
        rf"\d+{_HOUR_UNIT}\s*(?:半|[一三]刻|[\d{_CN_DIGITS}]+\s*分)|\d+\s*\.\s*\d+{_HOUR_UNIT}", q
    ):
        return unclear_time()
    if len(clocks) >= 2 or ((mean or bind_clock) and clocks):
        # Repeating the first endpoint before an explicit restriction is
        # redundant. Distinct intervals, comparisons and partial hours stay ambiguous.
        if len(clocks) == 3:
            lead, start_clock, _ = clocks
            bridge = q[lead.end() : start_clock.start()]
            if (
                lead[1] == start_clock[1]
                and lead[2] in (None, "00")
                and re.search(r"(?:只看|只查|仅看|限定在|focus on|only)\s*$", bridge)
                and not re.search(r"比|差|对照|上午|下午|晚上|早上|凌晨|傍晚|compare", bridge)
            ):
                clocks = clocks[1:]
        inclusive_end = len(clocks)==2 and clocks[1][2]=="59"
        if len(clocks) > 2 or any(m[2] not in (None, "00") for m in (clocks[:1] if inclusive_end else clocks)):
            return unclear_time()
        if len(clocks) == 2 and not re.fullmatch(
            _CLOCK_LINK,
            q[clocks[0].end() : clocks[1].start()],
        ):
            return unclear_time()
        h = [int(m[1]) for m in clocks]
        markers = re.findall(r"凌晨|早上|上午|下午|晚上|傍晚|中午|晚间|早高峰|晚高峰", q)
        # A single disambiguator also applies when supplied after the clock.
        period = markers[0] if len(markers) == 1 and len(clocks) == 1 else ""
        for i, m in enumerate(clocks):
            part = q[clocks[i - 1].end() if i else 0 : m.start()]
            markers = re.findall(r"凌晨|早上|上午|下午|晚上|傍晚|中午|晚间|早高峰|晚高峰", part)
            if markers:
                period = markers[-1]
            if period in ("下午", "晚上", "傍晚", "晚间", "中午", "晚高峰") and h[i] < 12:
                h[i] += 12
        hours = (h[0], h[1] + int(inclusive_end) if len(h) > 1 else h[0] + 1)
        if not 0 <= hours[0] < hours[1] <= 24:
            return unclear_time()
    elif mean and re.search(r"早高峰|晚高峰|上午|下午|早上|晚上|傍晚|morning|afternoon|evening", q):
        return unclear_time()
    site_count = None
    if re.search(r"最慢|最低|slowest|lowest", q) and re.search(r"测点|传感器|监测点|探头|的点|sensors?", q):
        m = re.search(r"([一二两三四五六七八九十]+|[0-9]{1,3})\s*(?:个|sensors?)", q)
        if m:
            site_count = int(m[1]) if m[1].isdigit() else day_constraints._CN_NUM.get(m[1])
            if not site_count or site_count > 10:
                return Scope(issue="filter")
    return Scope(
        start=start,
        end=end,
        weekdays=weekdays,
        hours=hours,
        mean=mean,
        site_count=site_count,
        sensor=sensors[0] if len(sensors)==1 else None,
        sensors=tuple(sensors) if len(sensors)>1 else (),
        roads=roads,
        relative=bool(_RELATIVE.search(q)),
    )
