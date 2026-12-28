"""Resolve single-day METR-LA speed questions against the last verified result."""

import re
from datetime import date, timedelta

from engine import hourly_speed, road_search
from engine.speed_metrics import Metric, SpeedPlan, PROFILE, clarify

NEXT = re.compile(r"第二天|后一天|下一天|次日|翌日|next day|ngày hôm sau", re.I)
PREV = re.compile(r"前一天|上一天|previous day|ngày hôm trước", re.I)
REFERENCE = re.compile(
    r"那天|当天|这天|那条路|这条路|这个点|该点|刚才|that day|same road|hôm đó", re.I
)
NETWORK = re.compile(
    r"全网|整个洛杉矶|所有传感器|全市|network.wide|all sensors|toàn mạng", re.I
)
ROAD_REFERENCE = re.compile(r"这条路|那条路")
ROAD_SUBJECT = re.compile(
    r"高速|附近|街道|大道|公路|(?<!条)路(?!况)|(?<![a-z])(?:street|avenue|road|freeway|hwy|highway)(?![a-z])", re.I
)
SENSOR = re.compile(r"(?<!\d)(\d{6})(?!\d)")


def resolve(agent, question, signals, lang):
    """Return None for requests owned by other tools, including pending choices."""
    last = agent._last_get()
    if last.get("road_search") or any(
        signals.get(key)
        for key in (
            "realtime",
            "unsupported_metric",
            "unsupported_condition",
            "chicago_word",
        )
    ):
        return None
    if re.search(
        r"本周|上周|这周|本月|上月|过去|最近|未来|整月|哪些|第[一二三四五六七八九]名|最高|最快|地图|热力|预测|事故|原因|天气|工作日|周末|高峰|早上|中午|傍晚|上午|下午|晚上|凌晨|排名|哪条|哪里|哪个点|哪段|多少车|车流量|今天|昨天|明天|实时|指数|相比|比较|对比|\d+\s*(?:点|时|:)",
        question,
    ):
        return None
    dates = list(road_search._DATE_IN_QUERY.finditer(question))
    offset = int(bool(NEXT.search(question))) - int(bool(PREV.search(question)))
    if len(dates) > 1 or (dates and offset):
        return None
    old = last.get("result") or {}
    day = old.get("date")
    if not day and old.get("date_from") == old.get("date_to"):
        day = old.get("date_from")
    pending_day = last.get("pending_day")
    switch = (pending_day or day) and re.fullmatch(
        r"(?:那|换成|再看|改成)?(?:全网|全市|所有传感器|(?:传感器)?\d{6})(?:呢|吧)?[？?。]?",
        question.strip(),
    )
    if switch and pending_day:
        day = pending_day
    profile = PROFILE.search(question) or switch
    bare = road_search.date_reply(question)
    profile = profile or (day and re.search(r"曲线|折线图|趋势图", question))
    if not (profile or offset or (day and bare)):
        return None
    if not profile and last.get("tool") not in (
        "observed_speed",
        "daily_slowest_sensor",
    ):
        return None
    subject = road_search._DATE_IN_QUERY.sub(" ", question)
    if road_search.query_choices(question):
        residual = road_search._NUMBER_101.sub("", subject.casefold())
        if re.search(r"\d", residual) or NETWORK.search(subject):
            return clarify("请一次选择一个查询范围，指定道路、传感器或全网。")
        return None
    if road_search._NUMBER_101.search(question.casefold()) and not bare:
        return None
    if dates:
        day = road_search._date_string(dates[0], agent.ds.meta["raw_time_range"])
    if not day:
        if offset or REFERENCE.search(question):
            return clarify("请先指定一个查询日期，例如 2012-05-13。")
        return None
    try:
        day = (date.fromisoformat(day) + timedelta(days=offset)).isoformat()
    except (ValueError, TypeError, OverflowError):
        return clarify("日期无效，请核对年月日。")
    first, last_day = [v[:10] for v in agent.ds.meta["raw_time_range"]]
    if not first <= day <= last_day:
        return clarify(f"{day} 超出 METR-LA 观测范围（{first} 至 {last_day}）。")
    # Strip confirmed dates first. Other unbound numbers must never turn
    # into a network-wide statistic (short sensor IDs or highway numbers).
    sensors = SENSOR.findall(subject)
    if ROAD_SUBJECT.search(REFERENCE.sub("", subject)):
        return clarify(
            {
                "en": "Which road or sensor do you mean?",
                "vi": "Bạn muốn chọn đường hoặc cảm biến nào?",
            }.get(lang, "没有确认道路，请提供道路名称或六位传感器编号。"),
            day,
        )
    if re.search(r"\d", SENSOR.sub("", subject)) or (
        not sensors
        and not NETWORK.search(subject)
        and re.search(r"传感器|观测点|sensor", subject, re.I)
        and not re.search(r"这个传感器|这个点|该点", subject)
    ):
        return clarify(
            {
                "zh": "请核对道路名称或提供六位传感器编号。要查全部观测点，请指定全网。",
                "en": "Check the road name or enter a six-digit sensor ID. For the network, specify all sensors.",
                "vi": "Kiểm tra tên đường hoặc nhập mã cảm biến sáu chữ số. Để xem tất cả, chọn toàn mạng.",
            }.get(lang, "Please specify a road or sensor."),
            day,
        )
    if len(sensors) > 1 or (sensors and NETWORK.search(question)):
        return clarify("请选择一个传感器或全网，当前曲线只支持一个范围。", day)
    inherit = (
        offset
        or bare
        or REFERENCE.search(question)
        or not dates
        or (day and re.search(r"呢[？?。]?$|换成|改成", question.strip()))
    )
    road = old.get("road") if inherit else None
    sensor = old.get("sensor_id") if inherit else None
    if any(
        name.casefold() in question.casefold()
        for name in hourly_speed.road_groups()
        if not name.isdigit()
    ):
        return None
    if NETWORK.search(question):
        road = sensor = None
    elif sensors:
        sensor, road = sensors[0], None
    elif re.search(r"这个点|该点|这个传感器", question):
        sensor = sensor or (old.get("evidence") or {}).get("sensor_id")
        if not sensor:
            return clarify("请提供要查询的传感器编号。", day)
        road = None
    elif ROAD_REFERENCE.search(question) and not road:
        return clarify("请指定道路名称，例如 US 101。")
    metric = Metric.PROFILE
    if not profile and last.get("tool") == Metric.SLOWEST and not sensor:
        metric = Metric.SLOWEST
    return SpeedPlan(metric, day, road, sensor).run(agent.ds, lang)
