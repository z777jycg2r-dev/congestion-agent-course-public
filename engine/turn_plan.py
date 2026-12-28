"""Typed turn protocol. Decisions live here, never in the map or prose renderer."""

from datetime import date, timedelta
import re
from typing import Annotated, Literal, get_args
from unicodedata import normalize

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationInfo,
    model_validator,
)

from engine.day_constraints import _CN_NUM
from engine.road_priority import PrioritySpec

Position = Annotated[int, Field(strict=True, ge=1, le=207)]
Metric = Literal["speed", "w1", "w0", "delta"]
# Older proposals name a suspected topic. They grant the same read-only
# capability and never select the conclusion or a mathematical operation.
Interpretation = Literal["interpretation", "metric_compatibility", "incident"]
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
    grain: Literal["window", "hour"] | None = None
    hour_label: Literal["range", "start"] = "range"
    sort_quote: str | None = Field(default=None, min_length=1, max_length=100)
    value_quote: str | None = Field(default=None, min_length=1, max_length=120)
    max_chars: int | None = Field(default=None, ge=1, le=4000)
    check_tie: bool = False
    boolean_only: bool = False
    show_sign: bool = False
    with_unit: bool = False
    speed_unit: Literal["mph", "km/h"] | None = None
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
    view: Literal["auto", "none", "weekly_rank", "weekly_profile", "score_pairs"] = "auto"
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
            Interpretation,
            "export_help",
            "previous_user",
            "availability",
            "translation",
            "dashboard_scope",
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
            self.info and self.ui.mode not in ("none","forbid")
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
        if self.source in ("faster", "slower") and (
            self.op != "ui" or self.ui.target != "map" or self.ui.condition
            or self.ui.position or self.positions or self.subject or self.extreme
        ):
            raise ValueError("a comparison map reference selects a single observation")
        if self.source == "displayed" and (
            self.op != "reformat" or self.ui.mode not in ("none","forbid")
        ):
            raise ValueError("displayed is read-only. For map selection use the requested map_reference (faster/slower) as source.")
        if self.change.metric == "speed" and self.view == "weekly_profile":
            raise ValueError("weekly_profile is index-only. For dated speed extrema use query + stat=min/max/spread, without a weekly view.")
        if self.stat and self.op in ("query", "edit"):
            if (self.change.metric not in (None, "speed") or self.view not in ("none","auto")
                    or self.layout.grain == "hour" or self.ui.mode not in ("none","forbid")):
                raise ValueError("Use stat for one daily speed extremum, not a series or UI action.")
        elif (self.op == "hours") != bool(self.stat):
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
turn.view 是数据投影，独立于选行和修改过滤条件。可选 weekly_rank 周榜，weekly_profile 周指数分小时曲线、最堵或增幅最大时刻，score_pairs 逐槽配对/分数推导，none 不画图。仅在用户明确禁止绘图、要求仅表格或仅数字时指定view=none。对已有测点的配对明细、热图和缺测定位使用view=score_pairs，即使同时提问具体缺失时间。一般排名默认weekly_rank，展示结构无需额外指定。已有周榜问某站几点、两个峰或按小时展开用 op=read,view=weekly_profile，以positions选榜中名次或subject选择站。不要把选中对象设为新查询过滤器，不改原榜指标。缺测用 explain, focus=missing_slots。新查单站分时用 query,view=weekly_profile。完整配对重排基于原周榜用 edit。图表不是地图，不能授权导航。
turn.op: query 新查，edit 在已有查询上只修改给定条件，read 按指定新名次选行，reformat 只重新排版或翻译（保留选中行，不给positions），gap 做差，
compare 对照两份不同的查询结果，explain 解释依据或缺测，ui 对已有结果执行或询问。source 为上下文中的引用或
active/previous/first/pending。跨查询比较用 source 与 other 两个引用，同榜读行或差值用 positions:[1,2] (1起算)。
query/edit 的 change 仅含用户指定字段：
metric=speed 单日均速、w1 本周指数、w0 上周指数、delta 周变化。day=2012-MM-DD 仅用于 speed 单日查询，周指标不填 day，日期区间由系统按完整窗口核对。按某周独立均值排名用w1或w0。核对同一对象两个统计周的变化是单次配对计算，metric=delta。已有周指数查询时用 edit 保留对象和筛选，change 只改 metric。w0 与 w1 是配对列，previous 是上一份查询结果的引用，不能表示上周。配对变化不需要 other 或 positions。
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
连续追问默认继承原始数据范围。改指标或筛选条件用 edit；相对日期用offset；工作日为[0,1,2,3,4]。
单日拥堵程度以有观测的时段均速为依据。定位低速地点用 metric=speed、group=sensors、order=asc，limit按用户要求，未指定沿用默认值。全网单个均值group=network。省略年份使用2012。
选择行用read，并用selection_quote原样引用用户指定名次的短语。没指定新名次的翻译、排版用reformat，不能改变行。
只选择某一名时沿用原有列。只输出一行不等于只输出编号。要去掉指标必须用户明确指定只要编号或严格字数限制。查配对、缺测或口径用explain。仅差值用gap+layout.style=value。
同一榜单按名次做差用 {"turn":{"op":"gap","positions":[2,1],"layout":{"style":"value"}}}，不用other。first指最初的查询，绝不是榜首。
同一榜单若按明确编号选子集用read+subjects(六位编号字符串数组)，子集比较取更高/更低那一个加extreme=max/min。
只有比较不同查询(如不同日期、时段)才用source和other分别写入两个快照的id。仅指某一名次时保留原表指标和编号，明确要求只输出编号才用layout.style=value,columns=["sensor"]。
已有观测能支持哪些判断、能否外推、不同度量能否对照，使用 {"turn":{"op":"info","info":"interpretation"}}，不替用户推断结论或运算。独立知识检索用 knowledge。只解释具体读数怎么算的或缺测才用 explain。解释某个测点用 {"turn":{"op":"explain","subject":"六位编号"}}，不可用change，若未指定对象则沿用解释对象。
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
历史预测逐点对齐、恢复时误差、时距评估均为 predict_traffic，params.view 为 forecast_trace（预测曲线/逐点回测，默认15分钟）或 forecast_metrics（各时距MAE和RMSE），不画图为none。延续前站可以省略road_id。预测误差和改变预测跨度都用 {"intent_type":"query_tool","tool":"predict_traffic","params":{"road_id":"六位编号","horizon_min":30},"confidence":0.98}，分钟跨度不是整点区间。
单日实测的最快/最慢小时或速度差均用 stat，依次为 max/min/spread，最堵取最低均速。新查或换测点、日期、范围用 op=query、change 指定 metric=speed、day 和 sensor 或 group=network，并在 turn 层给出 stat。沿用已验证的同一分析对象用 op=hours 加 stat。极值统计只比较有读数的小时，勿要求完整逐时序列或周指数视图。沿用原日期和时段。榜单中已选的唯一测点可直接继承，另选名次用 positions，明示编号用 subject。多项未指定对象时先澄清。周指数的分时峰值和增幅用 read + weekly_profile。以上分析都不用全历史画像 analyze_time_slots。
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
比较结果的地图定位用 op=ui，source 直接填写快慢指代 faster 或 slower（取自 snapshots.map_reference）。不填写快照 ID、名次或坐标。displayed 是整张表，仅用于 reformat，不能定位。没有可区分的目标时先澄清。
若要求只保留最近或最后一次查询，只用 {"turn":{"op":"reformat","source":"active","layout":{"style":"table"}}}，active只保留最后一份查询，绝不含比较的另一份。
单独切换界面语言才用system_meta。
补充操作定义（按语义选择，不要丢弃条件）：
* change.sensors 是要逐一查询的测点编号字符串数组，不能放进sensor。改日期、小时或测点集合必须query/edit。只查已有榜中选中的那些对象用edit + cohort="selected"和change修改字段，不得重新排名全网。要回到全网排名才用cohort="all"。切单点用change.sensor。被明确排除的日期或编号用turn.excluded_quotes列出包含否定词的逐字原话，保留肯定对象。
* pending是上次失败的请求，继续改条件用edit + source="pending"；恢复上次成功的结果用read + source="active"。问缺测原因用info=availability。
* 有方向的前者减后者必须op="subtract"，以左减右，按此顺序给source和other或positions。相差多少用gap。显式要正负号用layout.show_sign=true。差值默认style=value，要带单位加layout.with_unit=true。
* 比较还没查过的相邻日期，用op=compare + compare_offset=相对天数，不用other。比较已有两次结果用两个引用。对一个测点更换时间后还需与修改前比较，用op=edit并在layout里指定summary和with_gap=true。要判断谁更快/慢用layout.summary="higher"/"lower"，还要差值加layout.with_gap=true。仅改写已有比较时用reformat和source=displayed。
* change.hours 指定完整查询区间。要分别看区间内每个小时，用 layout.grain="hour"，要合并为一次统计用 "window"。仅按起始时刻标记小时用 layout.hour_label="start"。
* 排名已按change.order和指标排序，不再指定layout.sort_by。仅当用户另外要求按编号、时间或数值重新排列这些结果时才指定layout.sort_by，并在layout.sort_quote内逐字引用重排的要求。layout.sort_by="time"/"sensor"/"value"按时间/编号/指标升序。同行多行记录间用layout.row_separator，如只输出编号用英文逗号连接时为","。对并列只要是否的判定用read+layout.check_tie=true和boolean_only=true。
* 询问地图会定位到哪里/何时，使用op=ui, ui.mode=ask,ui.detail=target。询问看板范围用info=dashboard_scope。仅询问能否，ui.detail=ability。条件命令必须op=ui,ui.mode=execute,ui.condition={"comparator":"lt/le/gt/ge/eq","mph":阈值}，按需填ui.position，条件不成立只答否用ui.otherwise="no"。不得自行判断条件是否满足。假设、撤销不执行。
* 只读具体事实优先使用 {"turn":{"op":"info","info":"..."}}，不列功能菜单。info可选coverage(速度起止日期，日期改写也用它，美式另给turn.date_format="mdy")、sample_size(当前榜单样本量)、realtime(实时可用性)、interpretation(当前记录的证据边界、可比性或成因判断)、export_help(如何导出CSV)、previous_user(复述上句原话)、availability、dashboard_scope、translation(只翻译引用的短语，另给turn.translation译文)。只输出值用layout.style=value，一句用sentence。
单张卡片导出即使带日期也必须用result_action和command，日期仅校验目标。
"""
    )


def quoted_text(question):
    return re.findall(r'[“"「«]([^”"」»]+)[”"」»]', question)


class Delivery(Contract):
    """Constraints on the visible reply. They never authorize a query or action.

    Fields identify the requested measures in order, including different
    grains of the same road. Lines count body rows, excluding table headers.
    """

    form: Literal["normal", "text", "table", "line", "value", "rewrite"] = "normal"
    fields: tuple[
        Literal[
            "road",
            "rank",
            "window_drop",
            "period",
            "date_pair",
            "interval",
            "recurrence",
            "previous",
            "current",
            "peak_time",
            "peak_drop",
            "slower_days",
            "comparable_days",
            "window_slower_days",
            "window_comparable_days",
            "window_recurrence",
            "advice",
            "pairs",
            "coverage",
        ],
        ...,
    ] = Field(default=(), max_length=19, description="Ordered output fields, including measures retained on reformat.")
    lines: StrictInt | None = Field(default=None, ge=1, description="Body rows, excluding table headers.")
    sentences: int | None = Field(default=None, ge=1, le=12)
    chars: int | None = Field(default=None, ge=1, le=2000)
    cite: bool = False


_COUNT_WORDS = dict(_CN_NUM)
for _words in (
    "one two three four five six seven eight nine ten",
    "một hai ba bốn năm sáu bảy tám chín mười",
):
    _COUNT_WORDS.update({word: n for n, word in enumerate(_words.split(), 1)})


class MethodRead(Contract):
    """A read-only method request before resolving the subject namespace."""
    op: Literal["explain"]
    focus: Literal["method"]
    subject: Annotated[str, Field(min_length=1, max_length=120)]
    source: Literal["active"] = "active"
    view: Literal["auto", "none"] = "auto"
    layout: dict = Field(default_factory=dict, max_length=0)


class PairSample(Contract):
    sensor: Sensor
    day: date
    hour: Annotated[StrictInt, Field(ge=0, le=23)]


Requirements = Annotated[tuple[Annotated[str, Field(min_length=1, max_length=200)], ...], Field(max_length=10)]


class QuoteReview(Contract):
    """Only descriptive obligations are allowed. The question owns the quotation."""
    task: Literal["review_quote"]
    requirements: Requirements = ()


class RoadOperands(Contract):
    # An open set of user obligations that cannot be expressed as a projection.
    # These are descriptions, never a source of executable filters or values.
    requirements: Requirements = ()
    priority: PrioritySpec | None = None
    view: Literal["auto", "none", "road_hour_grid", "road_coverage", "advice_path", "scope_compare"] = "auto"
    samples: tuple[PairSample, ...] = Field(default=(), max_length=24)

    mode: Literal["latest", "follow", "scenario", "unsupported"]
    # None inherits. An explicit empty set removes the corresponding filter.
    weekdays: tuple[Annotated[StrictInt, Field(ge=0, le=6)], ...] | None = Field(
        default=None, max_length=7
    )
    weekday_quote: str | None = Field(default=None, min_length=1, max_length=96)
    snapshot_only: StrictBool = False
    audit_detail: Literal["sites", "speeds", "change"] | None = None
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
    reason: Literal["region", "time", "date", "data", "invalid", "criterion"] = "data"

    sections: tuple[
        Literal["ranking", "hours", "advice", "method", "explain"], ...
    ] = ()
    ranks: tuple[Position, ...] = ()
    selection_quote: str | None = Field(default=None, min_length=1, max_length=96)
    limit: Position | None = None
    hours: tuple[StrictInt, StrictInt] | None = None
    options: int | None = Field(default=None, ge=1, le=3)
    hour_limit: int | None = Field(default=None, ge=1, le=24)
    # Evidence coordinates only, never a filter on chart or ranking data.
    candidate_hours: tuple[Annotated[StrictInt, Field(ge=0, le=23)], ...] = Field(
        default=(), max_length=24
    )
    style: Literal["normal", "table", "brief"] = "normal"


class RoadIntent(RoadOperands):
    """Sparse model input. Internal execution fields are not model parameters."""
    scope_intent: Literal["inspect", "calculate", "audit", "preview", "relation"]


class RoadPlan(RoadOperands):
    """Execution plan after binding and compilation."""
    purpose: Literal["rank", "peak", "advice", "explain", "subset", "relation",
                     "rewrite", "sensitivity", "members", "method", "compare"] | None = None
    operation: Literal["inspect", "calculate", "preview","audit"] | None = None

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

    @model_validator(mode="before")
    @classmethod
    def normalize_ranking_table(cls, data):
        """Window loss is already the ordering and value of a ranking table."""
        if not isinstance(data, dict) or data.get("measure") != "window_drop":
            return data
        delivery = data.get("delivery")
        if isinstance(delivery, Delivery):
            delivery = delivery.model_dump()
        if (isinstance(delivery, dict) and delivery.get("form") == "table"
                and data.get("sections") in (["ranking"], ("ranking",))
                and data.get("view") != "scope_compare"
                and not delivery.get("fields")):
            return dict(data, measure=None)
        return data

    @model_validator(mode="after")
    def valid(self):
        if self.snapshot_only and (self.operation != "audit" or self.samples):
            raise ValueError("snapshot_only requires a road audit")
        if self.weekday_quote and not self.weekdays:
            raise ValueError("weekday_quote needs a weekday filter")
        if self.priority:
            if (self.mode not in ("latest", "follow") or self.samples
                    or self.operation == "audit" or self.view == "scope_compare"):
                raise ValueError("Priority compares road groups in one weekly analysis window")
            if self.measure and self.measure != self.priority.metric:
                raise ValueError("Use only priority.metric, remove measure. The comparison includes each value. Explicit operands need scope=selected with names or ranks. Retaining the displayed cohort uses scope=displayed.")
            if self.priority.scope == "displayed" and self.mode != "follow":
                raise ValueError("Displayed subjects need a previous road result")
            if self.priority.scope == "selected":
                if not (self.names or self.ranks) or (self.names and self.ranks):
                    raise ValueError("Bind selected operands by names or ranks. To retain the displayed cohort use scope=displayed with no names or ranks.")
            elif self.names or self.ranks:
                raise ValueError("Explicit operands require priority.scope=selected")
            if self.limit:
                raise ValueError("Use ranks to select the comparison set, not a display limit")
        if self.samples and (
            self.mode not in ("latest", "follow")
            or self.ranks
            or self.limit
            or self.operation not in (None, "inspect", "audit")
            or self.reference != "active"
            or self.reset_hours
            or any(v is not None for v in (
                self.hours, self.weekdays, self.include_dates, self.exclude_dates
            ))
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
        "field_sample",
        "navigate",
        "road_week",
        "knowledge",
        "review_quote",
        "data",
        "other",
        "coverage",
        "sample_size",
        "realtime",
        Interpretation,
        "export_help",
        "previous_user",
        "availability",
        "translation",
        "dashboard_scope",
        "map_target",
        "map_ability",
        "export",
        "missing_slots",
        "capabilities",
        "forecast",
        "export_chat",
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
    # Sparse fields on the existing Pydantic boundary. Unset options stay
    # absent, so a follow-up can inherit the last verified computation.
    speed_unit: Literal["mph", "km/h"] | None = None
    response: str | None = Field(default=None, max_length=2000)
    focus_tools: list[str] = Field(default_factory=list, max_length=16)
    item_limit: int | None = Field(default=None, ge=1, le=12)
    list_requested: StrictBool = False
    road_id: Sensor | None = None
    horizon_min: StrictInt | None = None
    model_version: Literal["persistent", "hist_mean"] | None = None
    view: Literal["forecast_trace", "forecast_metrics", "none"] | None = None
    unit_quote: str | None = Field(default=None, max_length=100)
    operation: Literal["subtract", "gap"] | None = None
    sign: bool = False
    winner: Literal["higher", "lower"] | None = None
    include_difference: bool = False
    sort_by: Literal["time", "sensor", "value"] | None = None
    join: Literal["comma", "space", "lines"] | None = None
    selected: bool = False
    pick: int | None = Field(default=None, ge=-207, le=207)

    @model_validator(mode="before")
    @classmethod
    def normalize(cls, data, info: ValidationInfo):
        if not isinstance(data, dict):
            return data
        values = dict(data)
        if values.get("task") == "review_quote":
            # Validate metadata without forwarding generated prose as evidence.
            return {"task": QuoteReview.model_validate(values).task}
        if values.get("task") in get_args(Interpretation) and "delivery" in values:
            # The capability has no arguments. A purely presentational
            # constraint must not cause a fallback to the data planner.
            delivery = Delivery.model_validate(values.pop("delivery"))
            shape = delivery.model_dump(exclude_defaults=True)
            if (set(shape) - {"form", "sentences"} or delivery.form not in ("normal", "text")
                    or delivery.sentences not in (None, 1)):
                raise ValueError("unsupported interpretation layout")
            if delivery.sentences == 1:
                if values.get("answer", "one_sentence") != "one_sentence":
                    raise ValueError("incompatible answer formats")
                values["answer"] = "one_sentence"
        if values.get("task") == "road_week":
            from engine.task_control import compile_road, resolve_request
            if not (info.context or {}).get("operands_bound"):
                values = resolve_request(values)
            road = values["road"]
            values["road"] = compile_road(road)
        for choice in ("yes_no", "timestamps", "one_sentence", "number"):
            if values.pop(choice, None) is True:
                values.setdefault("answer", choice)
        return values

    def complete(self, question):
        if self.task=="field_sample":
            return {"intent_type":"field_sample"}
        if self.task == "navigate":
            if not self.target:
                raise ValueError("missing view")
            return dict(intent_type="navigate", target=self.target)
        if self.task == "review_quote":
            if not quoted_text(question):
                raise ValueError("a quotation is required")
            return dict(intent_type="knowledge", content_source="quotation")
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
        if self.task == "export_chat":
            return {"intent_type": "meta_export"}
        if self.task == "forecast":
            return {
                "intent_type": "query_tool", "tool": "predict_traffic",
                "params": self.model_dump(exclude_none=True, include={
                    "road_id", "horizon_min", "model_version", "view"
                }),
            }
        if self.task in ("capabilities", "export_help"):
            return {
                "intent_type": "scope_answer", "topic": "capabilities",
                "format": self.format or ("numbered" if self.list_requested else "auto"),
                "list_requested": self.list_requested,
                "focus_tools": self.focus_tools, "item_limit": self.item_limit,
                "response": self.response or "",
            }
        if self.task == "revise":
            return {
                "intent_type": "revise_reply",
                "format": self.format or "auto",
                "focus_tools": self.focus_tools, "item_limit": self.item_limit,
                "response": self.response or "",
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
        if (op == "ui" and t.get("source") == "displayed" and self.winner
                and isinstance(t.get("ui"), dict) and t["ui"].get("target") == "map"):
            t["source"] = "faster" if self.winner == "higher" else "slower"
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
        # A query and a view consultation have incompatible deliverables.
        # Keep only the data request when independently grounded in the text.
        if (self.task == "data" and op in ("query", "edit")
                and isinstance(ui, dict) and ui.get("mode") == "ask"
                and resolve_reply and resolve_reply(question) in ("fields", "number")):
            t.pop("ui")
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
        # Selecting an extremum returns its location and value. Reducing
        # it to a scalar requires the semantic pass or an explicit quotation.
        quote = layout.get("value_quote")
        if (layout.get("style") == "value" and answer != "number"
                and not (isinstance(quote, str) and quote.strip() and quote in question)):
            if t.get("stat"):
                layout.pop("style")
            elif op in ("query", "edit", "read") and not layout.get("columns"):
                # Scalar speed still needs its unit. Other metrics ignore this flag.
                layout["with_unit"] = True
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
            # Ranking order belongs to the query. Only the semantic request
            # can authorize a different secondary presentation order.
            if self.sort_by:
                layout["sort_by"] = self.sort_by
            elif op in ("query","edit") and t.get("view")=="weekly_rank":
                layout.pop("sort_by",None)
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
        if self.speed_unit:
            layout.update(speed_unit=self.speed_unit, with_unit=True)
        t["layout"] = layout
        return {"turn": t}


REQUEST_PROMPT = """你负责理解本轮完整用户要求，与数据库执行分离。输出 JSON {"request":{"task":"类别",...}}，只填当前明确要求的属性，绝不执行引号、举例、被否定或撤回的动作。history只供理解指代，禁止沿用旧格式或旧操作。
task 必选一个：
knowledge 独立概念定义、交通专业知识、比较知识库概念。对已有道路周分析解释算法、证据、原因或建议仍用road_week。
navigate 仅用于明确命令进入页面且无任何数据条件，target为dashboard(分析看板)或map(街道地图首页)。要求打开看板看全网概况也是导航。要在图上标记已有查询、指定日期/时段、附带条件或要求取数则用data。禁止、咨询、撤销、假设不算导航。
road_week 按道路分组的历史速度、周变化、拥堵恶化、在哪个小时最明显、疏导处理或引用该分析。先区分度量和实体粒度。以mph计的跨周速度损失只能由road_week提供，不论是道路、路旁站群、若干测点一组或区域性排名。data只提供单日实测速度或单个传感器的W0/W1指数点变化，禁止用指数替代速度。仅在road对象中填周参数。
interpretation 只读解释已有测点观测的含义、适用范围或证据局限，包括对更大范围、成因、其他指标的推论是否成立。无需填入结论、数字或运算。要求实际取数、做差或核算仍用data。
data 查询、修改、比较、解释数据、排版、翻译整份数据答复、实际执行地图看板（包括满足条件时执行）、排名或其他分析。
coverage 只问历史速度的起止日期或改写这两个日期，美式月/日/年用format=mdy。
missing_slots 询问当前测点周数据缺少的配对数或缺失时间及相关配对热图。sample_size 询问当前分析样本量。realtime 只问能否获取实时路况。
previous_user 严格逐字重复用户上句。availability 问数据有无、缺测原因或请确认你理解的日期/时间/对象。
translation 翻译引号里的单独短语，给translation译文。dashboard_scope 询问看板展示范围或假如打开会怎样。
map_target 只问将定位哪里/编号/何时/参数，即使还说不要导航也要答出目标。map_ability 只问能否开地图。
export 要求实际导出单个结果（format=csv或json），日期是结果限定，禁止开图不等于禁止导出。导出咨询和使用说明属于 capabilities，保留对话和单卡的区别。
other 其余，包括闲聊、资料。
实际数值请求明确要求速度单位时用 speed_unit="km/h" 或 "mph"，只填目标单位。以下字段只依据当前要求，未要求就省略。answer=number只要数字(即使问的是多少mph)，one_sentence单句，yes_no只答是非，timestamps只要时间戳。unit_quote=逐字引用明确要求附带单位的短语，仅问多少mph不填。operation=subtract仅有明确减法顺序时，普通相差多少、比其慢多少均用gap绝对差，sign=true显式正负号。winner=higher或lower仅要求指出谁更快/慢，不用于单纯排名或笼统比较。include_difference=true要求同时列差值。sort_by=time或sensor只用于按时间或编号排序。join=comma多条用英文逗号连接，space空格，lines每行一条。pick=正整数指修改时只取之前列表中的第几个，-1表示末个，前者取1。selected=true仅当修改时间等条件仍锁定此前选出的多个测点（不能重新排名）。excluded_quotes数组逐字摘录被明确否定的旧日期、测点或时段，必须连同否定词，不要收录界面操作。"""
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


ROAD_PROTOCOL = """road_week 洛杉矶最后两个完整周的道路降速比较和所有与它相关的讨论。测点数据、W0/W1指数的独立计算用data。按语义和指代决定，不看关键词。主动要求查看指定日期的地图或看板，用task=data按日期和小时绑定。咨询特定交通干预措施或案例时可用knowledge。输出 {"request":{"task":"road_week","road":{"mode":"latest","scope_intent":"calculate","sections":["ranking","hours","advice"]}}}。road内仅放下列适用字段。区分单个最高项与多项列举。若只取整窗降幅榜首，使用ranks=[1]和rank_source=new绑定它，后续代词继承该对象；若询问哪些组或多组排序，才沿用多项。动作偏好和表述形式分开，禁止绘图用view=none，form=text只决定文字排版。可选 view 区分图表投影：road_hour_grid 日期×小时降速，road_coverage 配对覆盖率，advice_path 措施依据(须选advice)，scope_compare 前后重排名，none 禁止绘图。要求表格只需delivery.form=table。筛选后的跟进仍要继承星期和排除日，询问分母不应重置过滤器。不要把data任务字段如excluded_quotes放入road。
核对一个或多个测点的两周配对资格、两侧原始样本时，必须用road_week，road.samples为对象数组，每个对象含sensor六位字符串、day配对任一侧ISO日期、hour该小时整数。每个测点日期对各一项，逐项保留各自时段，不填整体过滤条件。独立的单日测点查速仍用data。
先确定证据范围。road.scope_intent 只能取 inspect、calculate、audit、preview、relation。explain 只能出现在 sections 数组中。inspect 只读原榜或已有证据，不复制时间筛选。calculate 新榜或改条件。preview 临时改变条件做反事实试算。audit 核验一个指定的共同子范围。relation 仅用于已有 subset 和同一主榜的关系。
比较各路最大降速小时并核对用户指定钟头是否入选、配对数或覆盖率时，用 sections 包含 hours，另用 road.candidate_hours 列出待核对的整点起时（24 小时制）。这是当前窗口内的证据行，不修改 hours，不用 audit，也不填猜测的峰值。
整窗日数用 ranking 和 window_comparable_days、window_slower_days、window_recurrence，分别为整窗可比天数、变慢天数和变慢日/可比日。峰时日数只取各路最大合格降速小时的记录。沿用原范围时用 inspect 和 sections=["hours"]，不把整个区间传给 audit。整窗频次与各自峰时频次是不同统计量。若要解释两者差异，加 explain 并把判断要求写入 road.requirements。
解释、归类、证据边界或摘要在 sections 中加 explain，保留同时需要的证据章节。road.requirements 只列无法通过字段表达的说明义务，不能替代 sections。即使排成表格也只设置 delivery.form=table，省略 fields。仅投影原始字段时按顺序设 delivery.fields，选 ranking 或 hours，省略 requirements。回指峰值、已有日子和数字都不改变排名窗口。引用地图上的点位时间也不等于要求按它重排。
仅讨论单点观测的适用范围、跨指标可比性或能否据此推断效果，用task=interpretation。已有道路周榜的解释仍用road_week。
mode=latest 全新查询或重置条件，follow 依当前周榜继续(包括改条件、解释、改写、质疑、反事实)，scenario 假设的反复高峰疏导，unsupported 无法支持的地区或实时查询(reason=region)、半点/跨日/模糊区间(time)、不在历史最后两周(date)。项目固定比较2012-06-21到27与前一周(14到20)。若只是询问现有结论是否适用外地/当下，应说明边界。
若要核验原榜某组在特定日期或星期及小时子集的实际配对、快慢或参与测点，不改名次，用scope_intent=audit，mode=follow。要同时解释原榜与核验子集的关系则用scope_intent=relation，只读两个范围，不重复给出筛选。用ranks或names锁定全部被问到的原榜对象，包括需要核实的对照组。不能只在requirements里提及。仅 audit 用 include_dates指定核验日期、hours指定核验时段。核验子集 subset 的日期与主榜日期分开。延续核验只填改动条件，省略日期沿用子集。明确询问完整周、原统计期或逐周均值时，用 include_dates=[] 恢复主榜日历，禁止复制上一次的单日日期对。仅指某个星期几或某一天则保留具体筛选。低覆盖亦可核验，不能从整周的平均推断。要求对筛选范围重排名用calculate。追问改变时间后榜首是否一样，以ranking为主，勿继承措施。跨任务恢复原先两组要从初始排名选择两个操作数。
sections 数组复选用户所需的 ranking 道路、排名及其统计窗口的周均速，hours 窗口内的峰值小时和频次、advice 需要现场核查项、措施前提、疏导建议或成因证据（可与 hours 同选）、method 计算方法与引用、explain 需要解释/推理/比较/回应质疑或特殊格式。地图、指数或日期口径与道路比较在 sections 中加 explain，勿在road中加地图或其他字段。复述可省略sections。不要将追问改为不相关的新查询。
hours=[起始整点,结束整点] 半开区间，24小时制，独立理解口语、外语、通勤起止和用户撤回的旧时间。相对平移按父窗口折算。恢复全天[0,24]。询问峰时不填hours。weekdays星期数组(周一0至周日6)，移除星期限制用[]。exclude_dates、include_dates是ISO日期数组，指定任一周会自动配对另一周。仅要求实际筛选才填，质疑异常日或引用既有数值用 sections=["explain"]。时间字段省略表示继承。要比较排除前后时在 sections 中加 explain。
同一日历条件只表达一次。由星期定位的一对日期只填对应日期，不能再推导剩余星期。仅当另有独立星期限制时才同时填weekdays，并把该限制的独立原文填入weekday_quote。单对日期剔除后核验原榜变化用preview，明确将新条件用于后续时用calculate和preview=false。禁止复算的道路核验用audit和snapshot_only=true，原榜日期证据不够时先澄清。核验子集只在延续audit时继承，重新按周计算沿用主榜条件。
只要某一名（包括“新榜首”、“换第几条”、runner-up）必须用ranks=[该名次]，哪怕当前选中别的路。“第N名”不是“前N名”。用榜单名或时段特征指代路时绑定names，不能改变时间。如果提及之前另一时窗的榜、查道路标签及该路组的测点编号，仍是road_week；填写对应hours和rank_source=new，选该窗口的名次。原榜锁定路用rank_source=original。limit 指本轮明确显示前几条，仅在本句明确要求数量时给出并用limit_quote引用原文。原本列全部时，重排后仍列全部，不要根据老榜的长度猜limit；ranks数组是明确选中的原榜名次，不包含否定或抱怨提到的名次，不能与limit同用；也可用names数组选路，用榜单中的原名。focus=all明确要求全榜，selected继续上轮选中路；不限定数量的重新排名默认继承原数量范围。改变时间重排不继承名次，锁定原路时明确focus=selected并引用原路。reference=original指回初始榜单，previous回到前一个筛选窗口。hour_limit每路几个时段，options每路几项措施。
只有明确要求按给定依据在多条路之间选优、判定哪方更高或更低、核对是否并列时，才必须填写 road.priority 对象及 sections=["explain"]，由计算工具选出结论。priority 内三个字段都必填：
metric 只按决策依据选。recurrence 为各路在本窗口内各自最大合格降速小时的降速日数/该小时可比日数；window_recurrence 为整个窗口的降速日数/窗口可比日数；peak_drop 为各路最大合格单小时降幅；window_drop 为整段均速降幅；coverage 为整段有效配对覆盖率。先确定各路使用哪个时段，再确定跨路按什么量比较。时间定位与比较依据可以不同。direction 取 max 或 min。scope 取 displayed（沿用上一张榜实际展示的对象，follow）、selected（指定子集，另填 road.names 或 road.ranks）、declining（全部达标降速组）或 eligible（全部达标组，含未降速）。不得代选赢家、预先截断候选集或另填 limit、measure。一般榜单比较、重排周榜、取原榜名次、求差值、逐路列举或提供建议不用 priority。翻译、改写、精简或解释既有结果不得发起新选优。要求排优先级但依据不明确时用 mode=unsupported、reason=criterion，不猜测。
measure 指定所求量。window_gap 两路在分析窗口内的降幅相差值（含早高峰或晚高峰等通勤窗口，默认比较本窗口内的周均速降幅），peak_gap 仅限明确对比两路各自最大单一小时的降幅，均选两路focus=all；window_drop 窗口降幅，peak_drop 峰时降幅，recurrence 峰时降速日比例，rank 排名。询问变快变慢或方向与幅度用text。只要单个数和单位用delivery.form=value，表格、多路或解释不能用value。恢复到原窗口重新列榜用focus=all，不保留上轮单路选择。limit_quote须逐字包含与limit一致的道路数量及量词或排名范围，如“前五名”或“top 3”。未明确数量时省略两字段，原榜show_all=true重排仍展示完整新榜。改条件但明确指定沿用当前路时，将用户锁定道路的原话放selection_quote。
delivery对象描述用户对表达的约束。form=normal 常规统计表，text 自然语言/解释或限定内容，table 仅表格，line 仅一行，value 仅数值和单位，rewrite 翻译/改写上一答。sentences限制句数，chars限制字数，cite=true要附来源。要求少量内容、比较、追问为何、需要结合上文解读、只给指定列等选合适form，不得沿用旧要求除非明确要求。只有明确限制句数才填 sentences。限定措施数量用 options，询问依据、证据、风险、先做什么、指定输出都要用 delivery.form=text 或更具体的形式。详细问题保留给证据回答阶段。
selection_quote 仅能摘录当前用户原话中的具体实体、名次或指代，不复制历史话语。单纯条数只可用limit和limit_quote。改回全量榜单用focus=all。对用户指定处置方式要保留该方式，options只计用户指定的建议数。有解释或判断任务时在 sections 中加 explain，不要用字段列表代替分析。仅指定全部输出字段时才填写 delivery.fields，保留用户要求的顺序。可用字段 road 路名、rank 名次、period 两周的日历日期范围、interval 当前统计区间的起止钟点、previous 前周均速、current 本周均速、window_drop 整个统计区间的周均速降幅、peak_time 区间内降幅最大的单一小时、peak_drop 该单小时降幅、slower_days 该小时变慢日数、comparable_days 该小时可比日数、date_pair 日观测对的两个日期、recurrence 峰时变慢日数/可比日数、advice 措施、pairs 窗口配对数、coverage 窗口覆盖率。保持被引用结果的统计范围。榜单行的时段及降幅对应 interval 和 window_drop，单独分析峰值才选择 peak_time 和 peak_drop，明确问哪几天才选 period。有其他子问题或分析判断时省略fields，交给证据写作，不得自行给出数值或结论。明确要求换行才填delivery.lines表示正文行数，表格的行数不含表头。几个数、几列、几句话都不等于几行。每个数单独一行用form=text与lines，不用form=line。
同一路的不同统计粒度各用独立字段，按用户顺序填写 delivery.fields。仅要降幅时，整窗用 window_drop，最大小时用 peak_drop，不附加原始均速或时刻。仅重排这些数值仍用 inspect，保留原字段和顺序，单独设置 form 与 lines。单路表格每项指标一行时 lines 等于字段数，横排列为一行时 lines=1。
preview=true 表示只分析临时反事实，引用原排行身份且不修改当前窗口。排除单日做敏感性分析默认临时。询问已展示窗口中某个组成小时的贡献或缺测原因在 sections 中加 explain，不改hours。撤回旧时段时只填替换后的起止点。数字若属于比较、投诉、举例、撤销的一部分，不应绑定成新筛选。新的完整整点窗口始终可用。单一明确名次用ranks而非limit；只对前几名才用limit。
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
            "填road.reset_hours=true、scope_intent=calculate、hours=[0,24]。"
            "新排名的数量用 limit 与本轮 limit_quote 表达。focus=all 与旧选路的 names、ranks、selection_quote 互斥。"
            "仅提到、引用或否定恢复全天时填reset_hours=false，保留当前时窗。\n"
        )
    if isinstance(weekly, dict) and weekly.get("subset"):
        window_hint += (
            "\n当前有两个已核实的证据范围。只读刚核查的 subset 用 inspect、sections=[\"explain\"]，"
            "摘录子集字段用 delivery.fields，时段列为 interval。hours 章节只指原榜峰值。"
            "subset 是服务器保存的只读观测引用，不能出现在请求中。"
            "比较该观测与所属总体时，用 mode=follow、scope_intent=relation、sections=[\"explain\"]，"
            "由服务器按同一路组和同一统计粒度关联两者，不复制任何一方的时间和日期。"
            "用户另选统计范围时按其明示条件处理。"
        )
    return (
        """你是交通分析对话的语义规划器。仅输出 JSON。当前有已核实的道路周比较结果，仅用于解析引用。用户继续追问、纠错、切换路名或排名、谈措施和成因、要求数据证据、调整时间条件及表达方式时保持该任务。输出 request 对象，task=road_week，road 至少包含 mode、scope_intent 和 sections。禁止复制历史筛选或擅改时段。
询问路名/路组由哪些测点组成（即使路名是数字）属于road_week解释，需选对应榜的路，禁止转data。追问建议的来源、质疑或复述都要保留advice和按需的delivery.cite。切换目标时选择相应task。咨询产品功能和操作说明独立于历史任务。
data=另查指定六位数测点的实测数据、另算指数或有数据目标的地图/导出等操作。map_ability=咨询地图。dashboard_scope=询问看板范围。navigate=明确立即跳转到独立页面，并在request写target=dashboard或map，不含数据目标、假设、引用、条件、否定。other=闲聊等或其他操作。knowledge=独立知识问题。禁止跳页的分析问题仍属road_week。
"""
        + ROAD_PROTOCOL
        + window_hint
        + """
默认 mode=follow。每个被请求的判断都要绑定对应的证据范围与对象。沿用已有子集的观测值用 inspect，新增或改变核查用 audit，比较子集与原统计、讨论二者结论是否一致必须用 relation。原榜不因核查而改变。除非明确重新开始，否则不切换 latest。"""
    )
