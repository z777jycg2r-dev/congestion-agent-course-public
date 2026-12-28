"""Resolve a named LA road, a user's choice, and a clock date before computing speed."""

import re
import unicodedata
from rapidfuzz import process, fuzz
from engine.speed_metrics import Metric, PROFILE
from engine.road_flow import RoadFlow

from engine import hourly_speed

# Candidate names only. Membership is determined by the nearest-road data.
_ALIASES = {
    "101": ("101", "Hollywood Freeway", "Ventura Freeway"),
    "圣迭戈高速": ("San Diego Freeway",),
    "金州高速": ("Golden State Freeway",),
    "圣安娜高速": ("Santa Ana Freeway",),
    "格伦代尔高速": ("Glendale Freeway",),
    "好莱坞高速": ("Hollywood Freeway",),
    "文图拉高速": ("Ventura Freeway",),
}
_NUMBER_101 = re.compile(
    r"(?<![a-z0-9])(?:(?:us|u\.s\.|route|highway|hwy)\s*[- ]?\s*)?101(?![a-z0-9])"
)
_CHOICE = re.compile(
    r"(?:(?:我|就)?选(?:择)?\s*)?第?\s*([1-9一二三四五六七八九])\s*(?:个|条|项)?"
)
_DATE_TEXT = r"(?:(?P<year>(?:19|20)\d\d)[年/-])?(?P<month>\d{1,2})[月/-](?P<day>\d{1,2})(?:日|号)?"
_DAY = re.compile(
    r"(?:日期[为是]?|就看|就|查|看|那|改成|换成)?\s*"
    + _DATE_TEXT
    + r"(?:当天)?(?:呢|吧)?(?:[，, ]*(?:标到地图上|在地图上标出来))?"
)
_DATE_IN_QUERY = re.compile(r"(?<!\d)" + _DATE_TEXT + r"(?!\d)")


def residual_conditions(question):
    """Remove recognized entities before looking for unsupported road classes."""
    text = unicodedata.normalize("NFKC", question).casefold()
    for alias in _ALIASES:
        if not alias.isdigit():
            text = text.replace(alias, " ")
    return re.sub(f"(?:{_NUMBER_101.pattern})\\s*(?:号)?高速(?:公路)?", " ", text)


def date_reply(question):
    return _DAY.fullmatch(
        unicodedata.normalize("NFKC", question).strip().rstrip("。?!").strip()
    )


def _date_string(match, coverage):
    year = match["year"]
    if not year:
        if coverage[0][:4] != coverage[1][:4]:
            return None
        year = coverage[0][:4]
    return f'{year}-{int(match["month"]):02}-{int(match["day"]):02}'


def query_choices(question):
    q = unicodedata.normalize("NFKC", question or "").casefold()
    # 12-16 模糊检索修复：动作词覆盖「车速低/速度低/车速慢」等自然改写，
    # 不只认验收原句的「慢/低速/堵」。US 101 由 _NUMBER_101 识别，不用改别名。
    if not PROFILE.search(q) and not re.search(
        r"慢|低速|堵|slow|congest|车速低|速度低|车速慢|哪段.{0,6}低|哪条.{0,6}低|最低速",
        q,
    ):
        return []
    if re.search(
        r"实时|现在|今天|昨天|明天|事故|车流量|预测|上海|北京|芝加哥|公里|英里|早高峰|晚高峰",
        q,
    ):
        return []
    return named_roads(q, fuzzy=True)


def named_roads(question, *, fuzzy=False):
    """Entity binding is independent of a request for speed or a search."""
    q = unicodedata.normalize("NFKC", question or "").casefold()
    groups = hourly_speed.road_groups()
    names = []
    q = re.sub(r"(?<![a-z])fwy(?![a-z])", "freeway", q)
    if _NUMBER_101.search(q):
        names.extend(_ALIASES["101"])
    for name in groups:
        if not name.isdigit() and name.casefold() in q:
            names.append(name)
    for alias, labels in _ALIASES.items():
        if not alias.isdigit() and alias in q:
            names.extend(labels)
    if not names and fuzzy:
        # Fuzzy matching proposes candidates only. Require a distinctive road token.
        index = {name.casefold(): name for name in groups if not name.isdigit()}
        generic = {
            "drive",
            "street",
            "avenue",
            "freeway",
            "parkway",
            "state",
            "east",
            "west",
            "north",
            "south",
        }
        for token in re.findall(r"[a-z]{5,}", q):
            if token in generic:
                continue
            tokens = {
                word
                for name in index
                for word in name.split()
                if len(word) >= 5 and word not in generic
            }
            for word, _, _ in process.extract(
                token, sorted(tokens), scorer=fuzz.ratio, score_cutoff=84, limit=3
            ):
                names.extend(name for key, name in index.items() if word in key.split())
    return list(dict.fromkeys(name for name in names if name in groups))


def respond(agent, question, state, lang):
    ds = agent.ds
    if ds.source != "METR-LA":
        return None
    q = (
        unicodedata.normalize("NFKC", question or "")
        .casefold()
        .strip()
        .rstrip("。?!")
        .strip()
    )
    names = query_choices(q)
    coverage = ds.meta.get("raw_time_range")
    if not coverage:
        return None
    selected = None
    day = None
    hourly = bool(PROFILE.search(q)) and not re.search(r"哪里|哪个点|哪段", q)
    if names:
        if hourly and re.search(
            r"早上|上午|中午|下午|傍晚|晚上|凌晨|\d+\s*(?:点|时|:)", q
        ):
            return None
        sig = agent._signals(question)
        if any(
            sig[k]
            for k in (
                "hard_refusal",
                "chicago_word",
                "unsupported_metric",
                "unsupported_condition",
            )
        ):
            return None
        dates = list(_DATE_IN_QUERY.finditer(q))
        if len(dates) > 1:
            return None
        if dates:
            day = _date_string(dates[0], coverage)
        flow = RoadFlow(names, Metric.PROFILE if hourly else Metric.SLOWEST, day=day)
    else:
        if not isinstance(state, dict) or not isinstance(state.get("choices"), list):
            return None
        hourly = state.get("metric") == "hourly"
        groups = hourly_speed.road_groups()
        names = list(
            dict.fromkeys(
                n for n in state["choices"] if isinstance(n, str) and n in groups
            )
        )
        if isinstance(state.get("date"), str) and re.fullmatch(
            r"\d{4}-\d{2}-\d{2}", state["date"]
        ):
            day = state["date"]
        if not names:
            return None
        selected = state.get("road") if state.get("road") in names else None
        flow = RoadFlow(
            names, Metric.PROFILE if hourly else Metric.SLOWEST, selected, day
        )
        # Accept a selection and a date in one reply, in either order.
        dates = list(_DATE_IN_QUERY.finditer(q))
        if len(dates) > 1:
            return None
        date_match = date_reply(q)
        if dates and not date_match:
            rest = _DATE_IN_QUERY.sub("", q).strip(" ,，。")
            if _CHOICE.fullmatch(rest) or any(rest == n.casefold() for n in names):
                date_match = dates[0]
                q = rest
        label = re.sub(r"^(?:我|就)?选(?:择)?\s*", "", q)
        named = next(
            (
                n
                for n in names
                if label in (n.casefold(), n.casefold().removesuffix(" freeway"))
            ),
            None,
        )
        if not named and label in _ALIASES and len(_ALIASES[label]) == 1:
            (alias_name,) = _ALIASES[label]
            if alias_name in names:
                named = alias_name
        choice = _CHOICE.fullmatch(q.removesuffix("吧"))
        if date_match:
            flow.set_date(_date_string(date_match, coverage))
        if named:
            flow.pick(named)
        elif choice:
            index = (
                "一二三四五六七八九".find(choice[1])
                if not choice[1].isascii()
                else int(choice[1]) - 1
            )
            if index < len(names):
                flow.pick(names[index])
        elif not date_match and not (
            re.fullmatch(r"[\d年月日号./ -]+", q)
            or q.startswith(("我选", "选择", "就选"))
        ):
            # An unrelated question goes to the regular planner.
            return None

    trace = {"tool": "road_search", "query_executed": False, "data_version": ds.version}
    selected, day = flow.road, flow.day
    labels = ("zh", "en", "vi")
    language = labels.index(lang) if lang in labels else 0
    if flow.is_ready():
        out = flow.plan().run(ds, lang)
        if out["trace"]["query_executed"] and out["result"].get("available", True):
            return out
        flow.retry()
        answer = out["answer"]
        answer += (
            " "
            + (
                "请重新输入日期，已保留所选道路。",
                "Enter another date for this road.",
                "Hãy nhập ngày khác cho đường đã chọn.",
            )[language]
        )
    elif flow.is_date():
        first, last = (d[:10] for d in coverage)
        prompt = (
            "已选 {road}。要查哪一天？请输入 {a} 至 {b} 之间的日期。",
            "Selected {road}. Which date between {a} and {b}?",
            "Đã chọn {road}. Bạn muốn xem ngày nào từ {a} đến {b}?",
        )
        answer = prompt[language].format(road=selected, a=first, b=last)
    else:
        groups = hourly_speed.road_groups()
        prompt = (
            "请选一个道路标签。我会在最近道路标为该名称的观测点中，找出当天小时均速最低的位置。",
            "Choose a nearest-road label to find its slowest sensor and hour on a date.",
            "Chọn tên đường gần nhất để tìm cảm biến và giờ có tốc độ thấp nhất trong ngày.",
        )
        if hourly:
            prompt = (
                "请选择道路，查看当天均速和逐小时曲线。",
                "Choose a road for daily and hourly mean speeds.",
                "Chọn đường để xem tốc độ trung bình ngày và từng giờ.",
            )
        unit = ("个观测点", "sensors", "cảm biến")[language]
        options = [
            f"{i}. {name} ({len(groups[name])} {unit})"
            for i, name in enumerate(names, 1)
        ]
        answer = "\n".join([prompt[language], *options])
        if day:
            answer = f"{day} · {answer}"
    draft = flow.snapshot()
    trace["phase"] = flow.state
    result = {
        "kind": "intent_clarify",
        "needs_user": True,
        "road_search": draft,
        "suggestions": names if not selected else [],
        "_trace": trace,
    }
    return {
        "answer": answer,
        "tool": "general",
        "params": {},
        "result": result,
        "trace": trace,
        "via": "deterministic",
        "synth_via": "deterministic",
    }
