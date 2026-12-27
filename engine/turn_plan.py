"""Typed turn protocol. Decisions live here, never in the map or prose renderer."""

from datetime import date, timedelta
import re
from typing import Annotated, Literal
from unicodedata import normalize

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    model_validator,
)

from engine.day_constraints import _CN_NUM

Position = Annotated[int, Field(strict=True, ge=1, le=207)]
Metric = Literal["speed", "w1", "w0", "delta"]
Sensor = Annotated[str, Field(pattern=r"^[0-9]{6}$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Query(Contract):
    metric: Metric
    day: date | None = None
    hours: tuple[int, int] | None = None
    sensor: Sensor | None = None
    sensors: tuple[Sensor, ...] = Field(default=(), max_length=207)
    weekdays: tuple[int, ...] = ()
    complete_pairs: bool = False
    group: Literal["network", "sensors"] = "sensors"
    order: Literal["asc", "desc"] = "desc"
    limit: Position = 1

    @model_validator(mode="after")
    def supported(self):
        if self.hours and not 0 <= self.hours[0] < self.hours[1] <= 24:
            raise ValueError("hours")
        if any(i not in range(7) for i in self.weekdays):
            raise ValueError("weekdays")
        if self.metric == "speed":
            if self.complete_pairs or self.weekdays or not self.day:
                raise ValueError("day or unsupported speed filters")
        elif self.day or self.group != "sensors":
            raise ValueError("weekly view has fixed dates and sensor grouping")
        if self.sensors and (
            self.sensor
            or self.group != "sensors"
            or len(set(self.sensors)) != len(self.sensors)
            or self.limit > len(self.sensors)
        ):
            raise ValueError("invalid sensor cohort")
        if (self.sensor or self.group == "network") and self.limit != 1:
            raise ValueError("single subject")
        return self


class Change(Contract):
    # Only explicitly supplied fields change an existing query. Null clears a filter.
    metric: Metric | None = None
    day: date | None = None
    offset: int | None = Field(default=None, ge=-119, le=119)
    hours: tuple[int, int] | None = None
    sensor: Sensor | None = None
    sensors: tuple[Sensor, ...] = Field(default=(), max_length=207)
    weekdays: tuple[int, ...] = ()
    complete_pairs: bool = False
    group: Literal["network", "sensors"] | None = None
    order: Literal["asc", "desc"] | None = None
    limit: Position | None = None

    def resolve(self, base=None):
        values = dict(base or {})
        patch = self.model_dump(exclude_unset=True, exclude={"offset"})
        # A null ranking option means "unspecified". Only nullable filters
        # (hours, sensor, day) can be explicitly removed.
        for key in ("order", "limit", "group", "metric"):
            if patch.get(key) is None:
                patch.pop(key, None)
        if self.offset is not None:
            if "day" in patch or not values.get("day"):
                raise ValueError("relative day needs parent")
            patch["day"] = date.fromisoformat(values["day"]) + timedelta(
                days=self.offset
            )
        if patch.get("sensors"):
            if patch.get("sensor"):
                raise ValueError("conflicting subject filters")
            values.update(sensor=None, group="sensors", limit=len(patch["sensors"]))
        elif "sensor" in patch:
            values.update(sensors=())
            if patch["sensor"]:
                values.update(group="sensors", limit=1)
        values.update(patch)
        return Query.model_validate(values)


class Layout(Contract):
    value_quote: str | None = Field(default=None, min_length=1, max_length=120)
    max_chars: int | None = Field(default=None, ge=1, le=4000)
    check_tie: bool = False
    boolean_only: bool = False
    show_sign: bool = False
    with_unit: bool = False
    sort_by: Literal["time", "sensor", "value"] | None = None
    row_separator: Literal["\n", ",", ", ", " ", " / "] = "\n"
    summary: Literal["higher", "lower"] | None = None
    with_gap: bool = False
    style: Literal["auto", "table", "lines", "value", "sentence"] = "auto"
    columns: list[
        Literal[
            "sensor", "day", "hours", "speed", "w1", "w0", "delta", "pairs", "count"
        ]
    ] = Field(default_factory=list, max_length=9)
    labels: list[str] = Field(default_factory=list, max_length=9)
    separator: Literal[
        " / ", " = ", " · ", ", ", ",", " ", "", "–", " - ", "/", "="
    ] = " · "
    digits: int | None = Field(default=None, ge=0, le=6)


class Threshold(Contract):
    comparator: Literal["lt", "le", "gt", "ge", "eq"]
    mph: float = Field(ge=0, allow_inf_nan=False, strict=True)

    def evaluate(self, speed):
        import operator

        return getattr(operator, self.comparator)(speed, self.mph)


class UI(Contract):
    condition: Threshold | None = None
    detail: Literal["ability", "target", "scope", "cancel"] = "ability"
    otherwise: Literal["skip", "no"] = "skip"
    mode: Literal["none", "forbid", "ask", "execute"] = "none"
    day: date | None = None
    target: Literal["map", "dashboard"] = "map"
    sensor: Sensor | None = None
    position: Position | None = None


class Turn(Contract):
    op: Literal[
        "query",
        "edit",
        "read",
        "reformat",
        "gap",
        "subtract",
        "compare",
        "explain",
        "ui",
        "hours",
        "info",
    ]
    focus: Literal["method", "missing_slots"] = "method"
    pick: int | None = Field(default=None, ge=-207, le=207)
    cohort: Literal["inherit", "selected", "all"] = "inherit"
    compare_offset: int | None = Field(default=None, ge=-119, le=119)
    excluded_quotes: tuple[str, ...] = Field(default=(), max_length=5)
    info: (
        Literal[
            "coverage",
            "sample_size",
            "realtime",
            "incident",
            "export_help",
            "previous_user",
            "availability",
            "translation",
            "dashboard_scope",
            "metric_compatibility",
        ]
        | None
    ) = None
    date_format: Literal["iso", "mdy"] = "iso"
    translation: str | None = Field(default=None, max_length=400)
    stat: Literal["min", "max", "spread"] | None = None
    change: Change = Field(default_factory=Change)
    extreme: Literal["max", "min"] | None = None
    subjects: list[Sensor] = Field(default_factory=list, max_length=207)
    selection_quote: str | None = Field(default=None, min_length=1, max_length=120)
    subject: Sensor | None = None
    source: str = Field(default="active", max_length=64)
    other: str | None = Field(default=None, max_length=64)
    positions: list[Position] = Field(default_factory=list, max_length=207)
    layout: Layout = Field(default_factory=Layout)
    ui: UI = Field(default_factory=UI)

    @model_validator(mode="before")
    @classmethod
    def normalize_readonly_ui(cls, data):
        """Only a read-only mode can be recovered from a flat response."""
        if (
            isinstance(data, dict)
            and data.get("op") == "ui"
            and data.get("mode") in ("forbid", "ask")
        ):
            data = dict(data)
            ui = data.get("ui", {})
            if isinstance(ui, dict) and ui.get("mode", data["mode"]) == data["mode"]:
                data["ui"] = dict(ui, mode=data.pop("mode"))
        return data

    @model_validator(mode="after")
    def shape(self):
        if self.focus != "method" and self.op != "explain":
            raise ValueError("evidence projection requires an explanation")
        if self.pick is not None and (
            self.op != "edit" or not self.pick or self.cohort != "selected"
        ):
            raise ValueError("pick needs an edit of the selection")
        if (self.op == "info") != bool(self.info) or (
            self.info and self.ui.mode != "none"
        ):
            raise ValueError("info is a read-only request")
        if self.ui.detail == "cancel" and self.ui.mode != "forbid":
            raise ValueError("cancellation cannot authorize an action")
        if self.ui.condition and (
            self.ui.mode != "execute" or self.ui.target != "map" or self.op != "ui"
        ):
            raise ValueError("conditional action needs a bound map target")
        if self.compare_offset is not None and (
            not self.compare_offset or self.op != "compare" or self.other
        ):
            raise ValueError("compare_offset is an alternative to other")
        if self.source == "displayed" and (
            self.op != "reformat" or self.ui.mode != "none"
        ):
            raise ValueError("the displayed projection is read-only")
        if (self.op == "hours") != bool(self.stat):
            raise ValueError("hourly statistic required")
        if self.subjects and (self.positions or self.subject):
            raise ValueError("select sensors or ranks, not both")
        if (self.extreme and self.op != "read") or (
            self.subjects
            and self.op not in ("read", "subtract", "gap", "compare", "query", "edit")
        ):
            raise ValueError("subset extrema need read")
        if self.op == "explain" and self.change.model_fields_set == {"sensor"}:
            if self.subject and self.subject != self.change.sensor:
                raise ValueError("conflicting subject")
        elif self.op not in ("query", "edit") and self.change.model_fields_set:
            raise ValueError("filters require query or edit")
        if self.op == "query" and self.change.metric is None:
            raise ValueError("missing metric")
        if self.op == "ui" and self.ui.mode == "none":
            raise ValueError("missing action mode")
        if self.other and self.op not in ("compare", "gap", "subtract"):
            raise ValueError("unexpected comparison")
        if self.layout.labels and len(self.layout.labels) != len(self.layout.columns):
            raise ValueError("column mismatch")
        return self


PROTOCOL = """
以下结构化协议优先，适用于 METR-LA 单日实测均速、按测点排名、W0/W1指数、周变化、
这些结果的改条件/重排/比较/解释，以及地图或看板的操作、询问与禁止。只输出 {"turn":{...}}，
不要另选工具。其他任务(道路、跨日/日期排名、预测、查知识、闲聊、语言切换等)沿用上面的协议。
turn.op: query 新查，edit 在已有查询上只修改给定条件，read 按指定新名次选行，reformat 只重新排版或翻译（保留选中行，不给positions），gap 做差，
compare 对照两组，explain 解释依据或缺测，ui 对已有结果执行或询问。source 为上下文中的引用或
active/previous/first/pending。跨查询比较用 source 与 other 两个引用，同榜读行或差值用 positions:[1,2] (1起算)。
query/edit 的 change 仅含用户指定字段：
metric=speed 单日均速、w1 本周指数、w0 上周指数、delta 周恶化；day=2012-MM-DD，
offset=相对天数(仅edit)，hours=[含起整点,不含止整点]，sensor=六位字符串，weekdays=[周一0至周日6]，
complete_pairs=只看完整配对，group=sensors按测点或network全网，order=asc慢速或desc最高，limit=正整数。
修改时未提及的字段不要填，清除时间或测点填 null。day绝不能为null。数据最后一天是2012-06-27，边界恢复用明确日期。日期修改不得清除时段、测点。不要发明绝对日期。
layout 可选 {style:auto/table/lines/value/sentence, columns:[sensor,day,hours,speed,w1,w0,delta,pairs,count]按需选列，
value_quote:只保留指标数值时逐字引用用户要求,max_chars:用户明确限制的字符数,check_tie:是否还问原始值并列,labels:与列匹配的用户要求表头,separator:" / "或" = "等,digits:小数位}。只要编号也要指定columns。
ui 可选 {mode:none/forbid/ask/execute,target:map/dashboard,day:指定看板日期,sensor:可选定位编号,position:可选名次}。
除明确执行命令外绝对不能用execute，否定用forbid，能不能、是否支持用ask。查询和禁止跳转可并存。ask是只读能力询问，用op=ui且不重新取数。
地图词不能改变指标。引用已有结果的测点只在ui中填写，不能当作新查询。
示例 {"turn":{"op":"query","change":{"metric":"speed","day":"2012-05-08","hours":[7,8],"order":"asc","limit":4},"ui":{"mode":"forbid"}}}
地图的协议示例 {"turn":{"op":"ui","source":"active","ui":{"mode":"ask","target":"map"}}}。mode只能放在ui内部。已有snapshots时再次打开地图仍为turn，明确命令用execute。
导出、切换视图、无snapshots的旧地图重放用result_action且需给顶层command: {"action":"open_map或export_result或switch_view或answer_from_context","arguments":{}}。没有明确执行授权只回答能力，不给command。不要忽略筛选。条件不支持或参照不清用原clarify协议。只用真实引用，禁止在规划中填写业务数值。
"""


def planner_prompt(profile, reply_context, catalog):
    """Disjoint protocols: numeric turns, other tools, and conversation."""
    import json

    from engine.task_graph import PROMPT

    return (
        """你是多语言交通智能体的唯一语义规划器。只输出一个JSON对象。只提供洛杉矶
METR-LA，速度2012年3月1日至6月27日；拥堵指数仅 W1=2012-05-07至13和前一周W0。
先理解当前问题和它引用的上一轮，不要执行引号中、历史中或者被否定的指令。
传感器编号、日期、名次、目标行数、指标是不同参数。不生成新数据，不调用工具。
第一类：单日速度或周榜及其追问。必须使用turn，结构如下：
"""
        + PROTOCOL
        + """
连续追问默认继承原始数据范围。仅当用户明确改条件时edit；相对日期用offset；工作日为[0,1,2,3,4]。
按均速最低选传感器需要group=sensors，order=asc。全网单个均值group=network。省略年份使用2012。
选择行用read，并用selection_quote原样引用用户指定名次的短语。没指定新名次的翻译、排版用reformat，不能改变行。
只选择某一名时沿用原有列。只输出一行不等于只输出编号。要去掉指标必须用户明确指定只要编号或严格字数限制。查配对、缺测或口径用explain。仅差值用gap+layout.style=value。
同一榜单按名次做差用 {"turn":{"op":"gap","positions":[2,1],"layout":{"style":"value"}}}，不用other。first指最初的查询，绝不是榜首。
同一榜单若按明确编号选子集用read+subjects(六位编号字符串数组)，子集比较取更高/更低那一个加extreme=max/min。
只有比较不同查询(如不同日期、时段)才用source和other分别写入两个快照的id。仅指某一名次时保留原表指标和编号，明确要求只输出编号才用layout.style=value,columns=["sensor"]。
问样本覆盖、是否可以外推、能否代表更大范围，交给知识检索 intent_type=knowledge，模型会收到观测范围。只解释具体读数怎么算的或缺测才用 explain。解释某个测点用 {"turn":{"op":"explain","subject":"六位编号"}}，不可用change，若未指定对象则沿用解释对象。
即使用户质疑旧榜，也要区分被排除对象(subject)与查询筛选(change.sensor)。问是否并列一定用layout.check_tie=true。
对已有榜单问“谁最…”用read+positions:[1]，字数极短只给编号。单独提第一名，不能推断第二个相减对象。
只要求每行用分隔符用lines。仅要求压成一行也用lines，导出、地图等操作确认不改变当前数据卡。没要求精度省略digits，W0/W1默认三位。按原话指定列、列名及分隔符。
同组数据用一句话对比必须用compare+layout.style=sentence，最近出现多个下午与一个上午时选同一天的两条，保留日期。
有日期打开看板用query查该日全网均速再ui.execute。引用原始数据而非最近的改写。只有明确要求才能跳转。
第二类：其他任务输出{intent_type,tool,params,confidence,reason,response,format,detail,topic}。
intent_type可选 chat寒暄 / system_meta系统或语言 / scope_answer能力 / memory记忆 / knowledge知识及事故成因 /
revise_reply非数据改写 / clarify缺条件 / refuse_out_of_scope不可用 / query_tool其余查询 / meta_export导出会话 / result_action旧卡。
给confidence 0至1。chat,system_meta,revise_reply 可给简洁response，使用answer_lang。禁止虚构数字或执行情况。
独立切换语言选system_meta和topic=language。format可选table,paragraph,bullets,numbered,auto。
纯数字没有道路候选时必须选 clarify，不得因上一轮是导出或标图而选 result_action。
跨日看板日期排名用dashboard_stats metric=day_rank，select_n天数，order=asc均速最低或desc最高。日期榜内读取用analyze_result。
若只改变日期榜月份，仍用query_tool dashboard_stats，保持原天数方向。没有快照不得用edit。同一句话中自我纠正日期需用query给出最终完整条件。
道路名或高速编号附近慢点请用query_tool daily_slowest_sensor。已确认道路后的小时追问沿用原来测点，用query_tool observed_speed。
预测误差和改变预测跨度都用 {"intent_type":"query_tool","tool":"predict_traffic","params":{"road_id":"六位编号","horizon_min":30},"confidence":0.98}，分钟跨度不是整点区间。
单日全网或单测点均速快照追问最快/最慢时段或两者差值用 {"turn":{"op":"hours","stat":"max"}}，stat为max/min/spread。
单卡导出例 {"intent_type":"result_action","command":{"action":"export_result","arguments":{"format":"csv"}},"confidence":0.98}。meta_export只导出整段对话。
其他可用工具名及参数："""
        + catalog
        + PROMPT
        + """
本轮语言及历史："""
        + json.dumps(reply_context, ensure_ascii=False)
        + """
只读状态供引用。已解析参数可能不完整，按用户真实要求给出全部约束。"""
        + profile[:11000]
        + """
以最新提问为准。仅重排、翻译选reformat。排版请求有明确名次时选read加selection_quote、positions和layout。指定字数必须用layout.max_chars。
source=first取最初的全部结果，active取最后一次选择。凡基于数据快照的重写、翻译、解释、精简、选取名次都要绑定turn，禁止用revise_reply或system_meta回答数据。
若last_comparison存在，最近展示的是比较视图，它与最后一次原始查询是两个不同对象。
对刚才这句话改成其他语言、重排或精简必须用 {"turn":{"op":"reformat","source":"displayed","layout":{"style":"sentence"}}}，style按需修改。displayed保留全部比较对象。
若要求只保留最近或最后一次查询，只用 {"turn":{"op":"reformat","source":"active","layout":{"style":"table"}}}，active只保留最后一份查询，绝不含比较的另一份。
单独切换界面语言才用system_meta。
补充操作定义（按语义选择，不要丢弃条件）：
* change.sensors 是要逐一查询的测点编号字符串数组，不能放进sensor。改日期、小时或测点集合必须query/edit。只查已有榜中选中的那些对象用edit + cohort="selected"和change修改字段，不得重新排名全网。要回到全网排名才用cohort="all"。切单点用change.sensor。被明确排除的日期或编号用turn.excluded_quotes列出包含否定词的逐字原话，保留肯定对象。
* pending是上次失败的请求，继续改条件用edit + source="pending"；恢复上次成功的结果用read + source="active"。问缺测原因用info=availability。
* 有方向的前者减后者必须op="subtract"，以左减右，按此顺序给source和other或positions。相差多少用gap。显式要正负号用layout.show_sign=true。差值默认style=value，要带单位加layout.with_unit=true。
* 比较还没查过的相邻日期，用op=compare + compare_offset=相对天数，不用other。比较已有两次结果用两个引用。对一个测点更换时间后还需与修改前比较，用op=edit并在layout里指定summary和with_gap=true。要判断谁更快/慢用layout.summary="higher"/"lower"，还要差值加layout.with_gap=true。仅改写用reformat，已有比较用source=displayed。
* layout.sort_by="time"/"sensor"/"value"按时间/编号/指标升序。同行多行记录间用layout.row_separator，如只输出编号用英文逗号连接时为","。对并列只要是否的判定用read+layout.check_tie=true和boolean_only=true。
* 询问地图会定位到哪里/何时，使用op=ui, ui.mode=ask,ui.detail=target。询问看板范围用info=dashboard_scope。仅询问能否，ui.detail=ability。条件命令必须op=ui,ui.mode=execute,ui.condition={"comparator":"lt/le/gt/ge/eq","mph":阈值}，按需填ui.position，条件不成立只答否用ui.otherwise="no"。不得自行判断条件是否满足。假设、撤销不执行。
* 只读具体事实优先使用 {"turn":{"op":"info","info":"..."}}，不列功能菜单。info可选coverage(速度起止日期，日期改写也用它，美式另给turn.date_format="mdy")、sample_size(当前榜单样本量)、realtime(实时可用性)、incident(速度能否判断事故)、export_help(如何导出CSV)、previous_user(复述上句原话)、availability、dashboard_scope、translation(只翻译引用的短语，另给turn.translation译文)。只输出值用layout.style=value，一句用sentence。
单张卡片导出即使带日期也必须用result_action和command，日期仅校验目标。
"""
    )


def quoted_text(question):
    return re.findall(r'[“"「«]([^”"」»]+)[”"」»]', question)


class Delivery(Contract):
    """Constraints on the visible reply. They never authorize a query or action."""

    form: Literal["normal", "text", "table", "line", "value", "rewrite"] = "normal"
    fields: tuple[
        Literal[
            "road",
            "rank",
            "window_drop",
            "period",
            "previous",
            "current",
            "peak_time",
            "peak_drop",
            "slower_days",
            "comparable_days",
            "advice",
            "pairs",
            "coverage",
        ],
        ...,
    ] = Field(default=(), max_length=13)
    lines: StrictInt | None = Field(default=None, ge=1)
    sentences: int | None = Field(default=None, ge=1, le=12)
    chars: int | None = Field(default=None, ge=1, le=2000)
    cite: bool = False


_COUNT_WORDS = dict(_CN_NUM)
for _words in (
    "one two three four five six seven eight nine ten",
    "một hai ba bốn năm sáu bảy tám chín mười",
):
    _COUNT_WORDS.update({word: n for n, word in enumerate(_words.split(), 1)})


class PairSample(Contract):
    sensor: Sensor
    day: date
    hour: Annotated[StrictInt, Field(ge=0, le=23)]


class RoadPlan(Contract):
    samples: tuple[PairSample, ...] = Field(default=(), max_length=24)

    mode: Literal["latest", "follow", "scenario", "unsupported"]
    # None inherits. An explicit empty set removes the corresponding filter.
    weekdays: tuple[Annotated[StrictInt, Field(ge=0, le=6)], ...] | None = Field(
        default=None, max_length=7
    )
    exclude_dates: tuple[date, ...] | None = Field(default=None, max_length=14)
    include_dates: tuple[date, ...] | None = Field(default=None, max_length=14)
    limit_quote: str | None = Field(default=None, min_length=1, max_length=96)
    reset_hours: StrictBool | None = None
    rank_source: Literal["original", "new"] = "original"
    measure: (
        Literal[
            "window_drop", "peak_drop", "window_gap", "peak_gap", "recurrence", "rank"
        ]
        | None
    ) = None
    focus: Literal["auto", "all", "selected"] = "auto"
    names: tuple[Annotated[str, Field(min_length=1, max_length=120)], ...] = Field(
        default=(), max_length=17
    )
    reference: Literal["active", "original", "previous"] = "active"
    preview: bool | None = None
    delivery: Delivery = Field(default_factory=Delivery)
    operation: Literal["inspect", "calculate", "preview"] | None = None
    reason: Literal["region", "time", "date", "data", "invalid"] = "data"

    sections: tuple[
        Literal["ranking", "hours", "advice", "method", "explain"], ...
    ] = ()
    ranks: tuple[Position, ...] = ()
    selection_quote: str | None = Field(default=None, min_length=1, max_length=96)
    limit: Position | None = None
    hours: tuple[StrictInt, StrictInt] | None = None
    options: int | None = Field(default=None, ge=1, le=3)
    hour_limit: int | None = Field(default=None, ge=1, le=24)
    style: Literal["normal", "table", "brief"] = "normal"

    def quoted_quantity(self):
        """Separate a bare cardinal and its unit from a deictic selection."""
        raw = normalize("NFKC", self.selection_quote or "").strip().casefold()
        m = re.fullmatch(r"(\d+|[一二两三四五六七八九十]+|[a-zÀ-ỹ]+)\s*(?:条(?:道路|路)?|组|roads?|streets?|routes?|tuyến(?: đường)?|đường)", raw)
        if m:
            value = int(m[1]) if m[1].isdecimal() and len(m[1]) <= 2 else _COUNT_WORDS.get(m[1])
            if value and 1 <= value <= 17:
                return value
        return None

    def has_limit_evidence(self, question):
        """Check a quoted road count, not a clock, ordinal or formatting budget."""
        if not self.limit or not self.limit_quote or self.limit_quote not in question:
            return False
        prefix, quote, suffix = question.partition(self.limit_quote)
        prefix, quote, suffix = (
            normalize("NFKC", s).casefold() for s in (prefix, quote, suffix)
        )
        # Match whole quantities. A substring of a larger number cannot bind.
        for match in re.finditer(r"\d+|[一二两三四五六七八九十]+|[a-zÀ-ỹ]+", quote):
            token = match[0]
            count = int(token) if token.isdecimal() else _COUNT_WORDS.get(token)
            if count != self.limit:
                continue
            left, right = quote[: match.start()], quote[match.end() :]
            if re.search(r"[第\d一二两三四五六七八九十百]$", (prefix + left).rstrip()):
                continue
            if re.match(
                r"[\d一二两三四五六七八九十百:/%]|\.\d|点|时|天|月|日|行|句|个?小时",
                (right + suffix).lstrip(),
            ):
                continue
            if re.search(r"(?:前|\b(?:top|first))$", left.rstrip()) or re.match(
                r"条|名|组|(?:roads?|streets?|routes?|đường|tuyến)\b", right.lstrip()
            ):
                return True
        return False

    @model_validator(mode="after")
    def valid(self):
        if self.samples and (
            self.mode not in ("latest", "follow")
            or self.ranks
            or self.limit
            or self.names
            or self.hours
            or self.weekdays
            or self.include_dates
            or self.exclude_dates
        ):
            raise ValueError(
                "samples are read-only sensor/date/hour pairs in the active scope, not a new ranking"
            )
        if self.operation == "inspect" and any(
            v is not None
            for v in (self.hours, self.weekdays, self.include_dates, self.exclude_dates)
        ):
            raise ValueError(
                "inspect reads the original window. Omit filters, or choose calculate for a requested change"
            )
        if self.hours and not 0 <= self.hours[0] < self.hours[1] <= 24:
            raise ValueError("hours")
        if self.ranks and self.limit or len(set(self.ranks)) != len(self.ranks):
            raise ValueError("choose ranks or limit")
        if self.mode == "scenario" and (
            self.ranks or self.limit or self.hours or set(self.sections) - {"advice"}
        ):
            raise ValueError("scenario has no observations")
        return self


class Request(Contract):
    """What the user wants, separate from how to retrieve it.

    The semantic pass can return a complete read-only plan or defer numeric
    binding to the planner. Only the executor owns observations and UI effects.
    """

    road: RoadPlan | None = None
    target: Literal["dashboard", "map"] | None = None
    task: Literal[
        "navigate",
        "road_week",
        "knowledge",
        "data",
        "other",
        "coverage",
        "sample_size",
        "realtime",
        "incident",
        "export_help",
        "previous_user",
        "availability",
        "translation",
        "dashboard_scope",
        "metric_compatibility",
        "map_target",
        "map_ability",
        "export",
        "missing_slots",
        "capabilities",
        "revise",
    ]
    format: (
        Literal[
            "csv",
            "json",
            "iso",
            "mdy",
            "numbered",
            "bullets",
            "table",
            "paragraph",
            "auto",
        ]
        | None
    ) = None
    translation: str | None = Field(default=None, max_length=400)
    excluded_quotes: tuple[str, ...] = Field(default=(), max_length=5)
    answer: Literal["number", "one_sentence", "yes_no", "timestamps", "normal"] = (
        "normal"
    )
    unit_quote: str | None = Field(default=None, max_length=100)
    operation: Literal["subtract", "gap"] | None = None
    sign: bool = False
    winner: Literal["higher", "lower"] | None = None
    include_difference: bool = False
    sort_by: Literal["time", "sensor"] | None = None
    join: Literal["comma", "space", "lines"] | None = None
    selected: bool = False
    pick: int | None = Field(default=None, ge=-207, le=207)

    @model_validator(mode="before")
    @classmethod
    def normalize(cls, data):
        if not isinstance(data, dict):
            return data
        values = dict(data)
        if values.get("task") == "road_week":
            # Canonicalize a split object before strict validation. Conflicting
            # scopes are ambiguous and must not authorize a different query.
            road = values.get("road", {})
            if isinstance(road, dict):
                road = dict(road)
                for key in RoadPlan.model_fields.keys() & values.keys():
                    if key in road and road[key] != values[key]:
                        raise ValueError("conflicting road parameters")
                    road[key] = values.pop(key)
                delivery = road.get("delivery")
                if isinstance(delivery, dict):
                    delivery = dict(delivery)
                    for key in ("options", "hour_limit", "limit"):
                        if key in delivery:
                            if key in road and road[key] != delivery[key]:
                                raise ValueError("conflicting projection")
                            road[key] = delivery.pop(key)
                    road["delivery"] = delivery
                values["road"] = road
        for choice in ("yes_no", "timestamps", "one_sentence", "number"):
            if values.pop(choice, None) is True:
                values.setdefault("answer", choice)
        return values

    def complete(self, question):
        if self.task == "navigate":
            if not self.target:
                raise ValueError("missing view")
            return dict(intent_type="navigate", target=self.target)
        if self.task == "knowledge":
            return {"intent_type": "knowledge", "confidence": 0.98}
        if self.task == "road_week":
            if not self.road:
                raise ValueError("missing road scope")
            plan = self.road.model_dump(mode="json", exclude_defaults=True)
            if self.format == "table":
                plan["style"] = "table"
            if self.answer == "one_sentence":
                plan["style"] = "brief"
            return {"intent_type": "road_week", "road": plan}
        if self.task in ("data", "other", "map_target", "map_ability"):
            return None
        if self.task == "capabilities":
            return {
                "intent_type": "scope_answer",
                "topic": "capabilities",
                "format": self.format or "numbered",
                "confidence": 0.98,
            }
        if self.task == "revise":
            return {
                "intent_type": "revise_reply",
                "format": self.format or "auto",
                "confidence": 0.98,
            }
        if self.task == "missing_slots":
            return {"turn": {"op": "explain", "focus": self.task}}
        if self.task == "export":
            return dict(
                intent_type="result_action",
                confidence=1.0,
                command=dict(
                    action="export_result", arguments=dict(format=self.format or "json")
                ),
            )
        info = {"op": "info", "info": self.task}
        if self.task == "translation":
            # Translation of a literal and rewriting a data answer have
            # different sources of truth. Never translate the instruction.
            if not quoted_text(question):
                return None
            info["translation"] = self.translation
        if self.task == "coverage" and self.format == "mdy":
            info["date_format"] = "mdy"
        if self.answer == "one_sentence":
            info["layout"] = {"style": "sentence"}
        return {"turn": info}

    def bind(self, out, question, *, resolve_reply=None):
        """Carry explicit constraints across planning, without inventing filters."""
        if not isinstance(out, dict) or not isinstance(out.get("turn"), dict):
            return out
        t = dict(out["turn"])
        op = t.get("op")
        layout = t.get("layout") or {}
        if not isinstance(layout, dict):
            return out
        layout = dict(layout)
        if not isinstance(t.get("change", {}), dict):
            return out
        # A made-up character limit must not remove columns.
        if layout.get("max_chars") and str(layout["max_chars"]) not in question:
            layout.pop("max_chars")
        if self.task == "translation" and not quoted_text(question) and op == "info":
            return {"turn": {"op": "reformat", "layout": {"style": "sentence"}}}
        if (
            self.task in ("map_target", "map_ability")
            and isinstance(t.get("ui") or {}, dict)
            and (t.get("ui") or {}).get("mode") != "execute"
        ):
            ui = t.get("ui") or {}
            if not isinstance(ui, dict):
                return out
            # Read-only requests can never acquire execute permissions.
            return {
                "turn": dict(
                    op="ui",
                    source=t.get("source", "active"),
                    ui={
                        **ui,
                        "mode": "ask",
                        "target": "map",
                        "detail": "target" if self.task == "map_target" else "ability",
                    },
                )
            }
        # A veto grants no action. If both passes left the reply undefined,
        # resolve only the remaining read-only projection, never the action.
        ui = t.get("ui") or {}
        veto = op == "ui" and isinstance(ui, dict) and ui.get("mode") == "forbid"
        answer = self.answer
        if (
            veto
            and answer == "normal"
            and not layout.get("columns")
            and layout.get("style", "auto") == "auto"
            and not ui.get("detail")
        ):
            answer = resolve_reply(question) if resolve_reply else "cancel"
            if answer in ("ability", "target", "cancel"):
                t["ui"] = dict(ui, detail=answer)
        if answer == "number" and (op in ("query", "edit", "reformat", "read") or veto):
            layout["style"] = "value"
            # Numeric presentation is independent of the selected fields.
            # Discarding explicit columns needs evidence for a scalar-only
            # response, not just a coarse style label from the first pass.
            if len(layout.get("columns") or []) > 1:
                quote = layout.get("value_quote")
                scalar = isinstance(quote, str) and quote.strip() and quote in question
                if scalar or (resolve_reply and resolve_reply(question) == "number"):
                    layout["columns"] = []
                    layout["labels"] = []
        if op in ("gap", "subtract"):
            if self.operation:
                t["op"] = self.operation
            layout["show_sign"] = self.sign
            layout["with_unit"] = bool(
                self.answer != "number"
                and self.unit_quote
                and self.unit_quote in question
                and self.unit_quote.strip().lower() != "mph"
            )
            layout["style"] = "value"
        if self.excluded_quotes and op in ("query", "edit"):
            t["excluded_quotes"] = self.excluded_quotes
        if (self.selected or self.pick) and op == "edit":
            t["cohort"] = "selected"
            if self.pick:
                t["pick"] = self.pick
        if op in ("compare", "read", "query", "edit", "reformat"):
            if self.winner and (
                op == "compare" or self.selected or t.get("change", {}).get("sensors")
            ):
                layout["summary"] = self.winner
            if self.include_difference:
                layout["with_gap"] = True
            if self.answer == "one_sentence":
                layout.update(style="sentence", summary=None, with_gap=False)
            if self.sort_by:
                layout["sort_by"] = self.sort_by
            if self.answer == "timestamps" and not set(
                layout.get("columns") or ()
            ).difference({"day", "hours", "timestamp"}):
                layout = {
                    "style": "lines",
                    "columns": ["day", "hours"],
                    "separator": " ",
                }
            if layout.get("check_tie") and layout.get("digits") is not None:
                layout["boolean_only"] = False
            elif self.answer == "yes_no" and layout.get("check_tie"):
                layout["boolean_only"] = True
            if self.join:
                layout["row_separator"] = {"comma": ",", "space": " ", "lines": "\n"}[
                    self.join
                ]
        t["layout"] = layout
        return {"turn": t}


REQUEST_PROMPT = """你负责理解本轮完整用户要求，与数据库执行分离。输出 JSON {"request":{"task":"类别",...}}，只填当前明确要求的属性，绝不执行引号、举例、被否定或撤回的动作。history只供理解指代，禁止沿用旧格式或旧操作。
task 必选一个：
knowledge 独立概念定义、交通专业知识、比较知识库概念。对已有道路周分析解释算法、证据、原因或建议仍用road_week。
navigate 仅用于明确命令进入页面且无任何数据条件，target为dashboard(分析看板)或map(街道地图首页)。要求打开看板看全网概况也是导航。要在图上标记已有查询、指定日期/时段、附带条件或要求取数则用data。禁止、咨询、撤销、假设不算导航。
road_week 按道路分组的历史速度、周变化、拥堵恶化、在哪个小时最明显、疏导处理或引用该分析。路名、道路降速与路组排名属于road_week，测点或指数才是data。仅在road对象中填周参数。
metric_compatibility 询问能否直接把一个测点的均速和道路周变化量加减以代表改善。
data 查询、修改、比较、解释数据、排版、翻译整份数据答复、实际执行地图看板（包括满足条件时执行）、排名或其他分析。
coverage 只问历史速度的起止日期或改写这两个日期，美式月/日/年用format=mdy。
missing_slots 询问当前测点周数据缺少的配对数或缺失时间。sample_size 询问当前分析样本量。realtime 只问能否获取实时路况。incident 只问低速能不能证明事故及理由。
previous_user 严格逐字重复用户上句。availability 问数据有无、缺测原因或请确认你理解的日期/时间/对象。
translation 翻译引号里的单独短语，给translation译文。dashboard_scope 询问看板展示范围或假如打开会怎样。
map_target 只问将定位哪里/编号/何时/参数，即使还说不要导航也要答出目标。map_ability 只问能否开地图。
export 要求实际导出单个结果（format=csv或json），日期是结果限定，禁止开图不等于禁止导出。export_help 询问怎样导出CSV不实际执行。
other 其余，包括闲聊、资料、导出会话、现有功能和能力介绍。
以下字段只依据当前要求，未要求就省略。answer=number只要数字(即使问的是多少mph)，one_sentence单句，yes_no只答是非，timestamps只要时间戳。unit_quote=逐字引用明确要求附带单位的短语，仅问多少mph不填。operation=subtract仅有明确减法顺序时，普通相差多少、比其慢多少均用gap绝对差，sign=true显式正负号。winner=higher或lower仅要求指出谁更快/慢，不用于单纯排名或笼统比较。include_difference=true要求同时列差值。sort_by=time或sensor只用于按时间或编号排序。join=comma多条用英文逗号连接，space空格，lines每行一条。pick=正整数指修改时只取之前列表中的第几个，-1表示末个，前者取1。selected=true仅当修改时间等条件仍锁定此前选出的多个测点（不能重新排名）。excluded_quotes数组逐字摘录被明确否定的旧日期、测点或时段，必须连同否定词，不要收录界面操作。"""
SENSOR_EXAMPLES = """
判定对象只有最后一条用户消息。少填，禁止想当然。除前述道路周分析和知识解释外，查询具体日期、日期偏移、指定测点、更改日期/时段、排名、比较和差值用task=data。除非问题在询问整个数据集的边界，不能用coverage。条件开图不是看板范围。不要擅自决定任何顺序/单位/格式。以下为协议用例：
问：Only timestamps please. 答：{"request":{"task":"data","answer":"timestamps"}}
问：后一天的两站谁较快，各多少？答：{"request":{"task":"data","winner":"higher","selected":true}}
问：What is the gap in mph? 答：{"request":{"task":"data","operation":"gap"}}
问：A比B慢多少mph？答：{"request":{"task":"data","operation":"gap"}}
问：差值记得写上单位。答：{"request":{"task":"data","operation":"gap","unit_quote":"写上单位"}}
问：找上周均值降序前五个监测站。答：{"request":{"task":"data"}}
问：改到上个月的最后一天。答：{"request":{"task":"data"}}
问：换成测点123456。答：{"request":{"task":"data"}}
问：两者差了多少秒，只写数字。答：{"request":{"task":"data","answer":"number","operation":"gap"}}
问：后者减前者，附上符号。答：{"request":{"task":"data","operation":"subtract","sign":true}}
问：速度超过50时才标记，否则不需要。答：{"request":{"task":"data"}}
问：将查询的测点标在地图上。答：{"request":{"task":"data"}}
问：第一条和第三条下周具体数值分别是多少？答：{"request":{"task":"data","selected":true}}
问：这对站点，前者换成上午时段。答：{"request":{"task":"data","pick":1}}
问：把第3名的站点标在图上。答：{"request":{"task":"data"}}
问：变成英文，三行。答：{"request":{"task":"data","join":"lines"}}
问：速度数据覆盖多久？答：{"request":{"task":"coverage"}}
问：我希望看2号的数据，别拿1号那张旧卡。答：{"request":{"task":"data","excluded_quotes":["别拿1号那张旧卡"]}}
问：保持最慢的三个，按站点编号升序显示。答：{"request":{"task":"data","sort_by":"sensor"}}
"""


ROAD_PROTOCOL = """road_week 洛杉矶最后两个完整周的道路降速比较和所有与它相关的讨论。测点数据、W0/W1指数的独立计算用data。按语义和指代决定，不看关键词。主动要求查看指定日期的地图或看板，用task=data按日期和小时绑定。咨询特定交通干预措施或案例时可用knowledge。输出 {"request":{"task":"road_week","road":{"mode":"latest","sections":["ranking","hours","advice"]}}}。road内仅放下列适用字段。不要把data任务字段如excluded_quotes放入road。
核对一个或多个测点的两周配对资格、两侧原始样本时，必须用road_week，road.samples为对象数组，每个对象含sensor六位字符串、day配对任一侧ISO日期、hour该小时整数。每个测点日期对各一项，逐项保留各自时段，不填整体过滤条件。独立的单日测点查速仍用data。
先区分请求的动作(operation)，再填参数。inspect 只读当前榜或它的逐日/逐小时证据，不能填任何时间筛选；calculate 新榜/改条件；preview 临时试算、单日核对、假设剔除，保留原榜作为后续主线。回指峰值、已有日子和数字都不改变排名窗口。引用地图上的点位时间也不等于要求按它重排。
问能否将单点速度、道路变化量等异质指标直接加减或视为效果，用task=metric_compatibility。
mode=latest 全新查询或重置条件，follow 依当前周榜继续(包括改条件、解释、改写、质疑、反事实)，scenario 假设的反复高峰疏导，unsupported 无法支持的地区或实时查询(reason=region)、半点/跨日/模糊区间(time)、不在历史最后两周(date)。项目固定比较2012-06-21到27与前一周(14到20)。若只是询问现有结论是否适用外地/当下，应说明边界。
sections 数组复选用户所需的 ranking 道路和周均速排名、hours 主要时段和频次、advice 需疏导措施或追问已有建议和成因证据、method 计算方法与引用、explain 需要解释/推理/比较/回应质疑或特殊格式。地图、指数或日期口径与道路比较用explain，勿在road中加地图或其他字段。复述可省略sections。不要将追问改为不相关的新查询。
hours=[起始整点,结束整点] 半开区间，24小时制，独立理解口语、外语、通勤起止和用户撤回的旧时间。相对平移按父窗口折算。恢复全天[0,24]。询问峰时不填hours。weekdays星期数组(周一0至周日6)，移除星期限制用[]。exclude_dates、include_dates是ISO日期数组，指定任一周会自动配对另一周。仅要求实际筛选才填，质疑异常日或引用既有数值用explain。时间字段省略表示继承。要比较排除前后时用explain。
只要某一名（包括“新榜首”、“换第几条”、runner-up）必须用ranks=[该名次]，哪怕当前选中别的路。“第N名”不是“前N名”。用榜单名或时段特征指代路时绑定names，不能改变时间。如果提及之前另一时窗的榜、查道路标签及该路组的测点编号，仍是road_week；填写对应hours和rank_source=new，选该窗口的名次。原榜锁定路用rank_source=original。limit 指本轮明确显示前几条，仅在本句明确要求数量时给出并用limit_quote引用原文。原本列全部时，重排后仍列全部，不要根据老榜的长度猜limit；ranks数组是明确选中的原榜名次，不包含否定或抱怨提到的名次，不能与limit同用；也可用names数组选路，用榜单中的原名。focus=all明确要求全榜，selected继续上轮选中路；不限定数量的重新排名默认继承原数量范围。改变时间重排不继承名次，锁定原路时明确focus=selected并引用原路。reference=original指回初始榜单，previous回到前一个筛选窗口。hour_limit每路几个时段，options每路几项措施。
measure 指定所求量。window_gap 两路在分析窗口内的降幅相差值（含早高峰或晚高峰等通勤窗口，默认比较本窗口内的周均速降幅），peak_gap 仅限明确对比两路各自最大单一小时的降幅，均选两路focus=all；window_drop 窗口降幅，peak_drop 峰时降幅，recurrence 峰时降速日比例，rank 排名。询问变快变慢或方向与幅度用text。只要单个数和单位用delivery.form=value，表格、多路或解释不能用value。恢复到原窗口重新列榜用focus=all，不保留上轮单路选择。limit_quote须逐字包含与limit一致的道路数量及量词或排名范围，如“前五名”或“top 3”。未明确数量时省略两字段，原榜show_all=true重排仍展示完整新榜。改条件但明确指定沿用当前路时，将用户锁定道路的原话放selection_quote。
delivery对象描述用户对表达的约束。form=normal 常规统计表，text 自然语言/解释或限定内容，table 仅表格，line 仅一行，value 仅数值和单位，rewrite 翻译/改写上一答。sentences限制句数，chars限制字数，cite=true要附来源。要求少量内容、比较、追问为何、需要结合上文解读、只给指定列等选合适form，不得沿用旧要求除非明确要求。只有明确限制句数才填 sentences。限定措施数量用 options，询问依据、证据、风险、先做什么、指定输出都要用 delivery.form=text 或更具体的形式。详细问题保留给证据回答阶段。
selection_quote 必须标识具体实体、名次或指代，单纯条数只可用limit和limit_quote。改回全量榜单用focus=all。对用户指定处置方式要保留该方式，options只计用户指定的建议数。有解释或判断任务时用explain，不要用字段列表代替分析。仅指定全部输出字段时才填写 delivery.fields，保留用户要求的顺序。可用字段 road 路名、rank 名次、period 两周起止日期、previous 前周均速、current 本周均速、window_drop 窗口平均降幅、peak_time 主要小时、peak_drop 该小时降幅、slower_days 该小时变慢日数、comparable_days 该小时可比日数、advice 措施、pairs 窗口配对数、coverage 窗口覆盖率。要求解释、明细、非标准字段或更复杂时无需fields。明确要求换行才填delivery.lines表示正文行数，表格的行数不含表头。几个数、几列、几句话都不等于几行。每个数单独一行用form=text与lines，不用form=line。
preview=true 表示只分析临时反事实，引用原排行身份且不修改当前窗口。排除单日做敏感性分析默认临时。询问已展示窗口中某个组成小时的贡献或缺测原因是explain，不改hours。撤回旧时段时只填替换后的起止点。数字若属于比较、投诉、举例、撤销的一部分，不应绑定成新筛选。新的完整整点窗口始终可用。单一明确名次用ranks而非limit；只对前几名才用limit。
"""


def domain_prompt(weekly, metric):
    """Keep sensor examples out of the road schema and its ordinal namespace."""
    if metric and not weekly:
        return REQUEST_PROMPT + SENSOR_EXAMPLES + ROAD_PROTOCOL
    if not weekly:
        return (
            REQUEST_PROMPT
            + ROAD_PROTOCOL
            + """
区分目标实体再选任务。道路层面的周均速下降、哪些路变差，即便限制了通勤时间或要求按时段给建议，都是road_week，绝不能替换为按传感器比较W1指数。先填road.mode=latest，再填写条件、展示项。用户若只要求继续上条而没有独立问题，用follow。
"""
        )
    window_hint = ""
    hours = weekly.get("hours") if isinstance(weekly, dict) else None
    if hours and tuple(hours) != (0, 24):
        window_hint = (
            f"\n当前小时范围 hours={list(hours)}，可选的全天时段槽位为[0,24]。"
            "先独立判断本轮是否要求解除小时限制，再确定回答内容。明确恢复全天时"
            "填road.reset_hours=true、operation=calculate、hours=[0,24]。即便只要求"
            '解释日期或口径也必须重算，可用sections=["explain"]。重算整个榜单用focus=all。只有用户明确保留对象时才填names或ranks，代词引用时用selection_quote逐字引用其指代。'
            "仅提到、引用或否定恢复全天时填reset_hours=false，保留当前时窗。\n"
        )
    return (
        """你是交通分析对话的语义规划器。仅输出 JSON。当前有已核实的道路周比较结果。用户继续追问、纠错、切换路名或排名、谈措施和成因、要求数据证据、调整时间条件及表达方式时保持该任务。输出 {"request":{"task":"road_week","road":{"mode":"follow","operation":"inspect","sections":["explain"]}}}，按实际请求修改。禁止复制历史筛选或擅改时段。
询问路名/路组由哪些测点组成（即使路名是数字）属于road_week解释，需选对应榜的路，禁止转data。追问建议的来源、质疑或复述都要保留advice和按需的delivery.cite。只有明确更换分析对象才选择其他task，并只输出相应task：
data=另查指定六位数测点的实测数据、另算指数或有数据目标的地图/导出等操作。map_ability=咨询地图。dashboard_scope=询问看板范围。navigate=明确立即跳转到独立页面，并在request写target=dashboard或map，不含数据目标、假设、引用、条件、否定。other=闲聊等或其他操作。knowledge=独立知识问题。禁止跳页的分析问题仍属road_week。
"""
        + ROAD_PROTOCOL
        + window_hint
        + """
重要：默认mode=follow。operation=inspect 只读原值，复核峰值/天数、能否证明成因属explain，不填hours。更换计算范围时才给新hours；如果询问某天、某时的实测均速与有效配对，选择calculate或preview并填日期或hours。问已有峰时为何入榜或天数则仍用inspect。用ranks只选原榜名次，limit只显示前N。除非明确重新开始，否则不切换latest。输出前确认实体、计量和内容限制完整，勿给理由。"""
    )
