"""Read-only analytics on the current server checkpoint.

The model selects a view, operation and positions. Never accept rows, source
identifiers, units, executable expressions or computed values from the model.
"""
import re
from decimal import Decimal
from typing import Annotated, Literal

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from pydantic import BaseModel, ConfigDict, Field, model_validator

from engine.day_constraints import _CN_NUM


Position = Annotated[int, Field(ge=1, le=100)]


class Analysis(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    view: Literal["change", "level", "days", "sensors", "hours", "recent"]
    op: Literal["pick", "gap", "leaders", "min", "max", "spread", "counts", "basis"]
    positions: list[Position] = Field(default_factory=list, max_length=10)
    detail: Literal["brief", "normal", "evidence"] = "normal"

    @model_validator(mode="after")
    def arguments(self):
        n = len(self.positions)
        if n != len(set(self.positions)):
            raise ValueError("duplicate_position")
        if self.op == "pick" and not n:
            raise ValueError("positions_required")
        if self.op == "gap" and n != 2:
            raise ValueError("two_positions_required")
        if self.op not in ("pick", "gap") and n:
            raise ValueError("unexpected_positions")
        if self.op == "counts" and self.view != "change":
            raise ValueError("requires_weekly_change")
        if self.op == "leaders" and self.view not in ("change", "level"):
            raise ValueError("incompatible_views")
        return self


# Ordered projections of approved tool output fields. Hour positions rank by
# speed (ascending), never assume that a row's position is its clock hour.
VIEWS = {
    "change": ("ranking_top", "road_id", "delta_c", "拥堵指数周变化量", "weekly change", "mức thay đổi tuần"),
    "level": ("absolute_top", "road_id", "mean_c_w1", "当周平均拥堵指数", "weekly index", "chỉ số tuần"),
    "days": ("ranked_days", "date", "mean", "日均速度", "daily mean", "tốc độ ngày"),
    "sensors": ("top10", "sensor_id", "mean", "测点均速", "sensor mean", "tốc độ cảm biến"),
    "recent": ("recent", "label", "value", "实测均速", "observed mean", "tốc độ trung bình"),
    "hours": ("hourly", "hour", "mean", "小时均速", "hourly mean", "tốc độ theo giờ"),
}


def project(last):
    """Project the actual card, preserving missing ranks and original order."""
    r = last.get("result") or {}
    if not isinstance(r, dict) or r.get("needs_user") or last.get("realtime_unavailable"):
        return {}
    views = {}
    for key, (field, identity, value, *_) in VIEWS.items():
        if key=="recent":
            continue
        rows = r.get(field)
        if not isinstance(rows, list) or not rows or len(rows) > 100:
            continue
        if key == "hours" and r.get("kind") != "observed_speed":
            continue
        if any(not isinstance(x, dict) or x.get(identity) is None for x in rows):
            continue
        items = []
        for x in rows:
            number = x.get("mean_unrounded", x.get(value))
            if type(number) not in (float, int) or not Decimal(str(number)).is_finite():
                number = None
            label = f"{x[identity]:02d}:00" if key == "hours" else str(x[identity])
            items.append({"label": label, "value": number, "n_valid": x.get("n_valid")})
        if key == "hours":
            items = sorted((x for x in items if x["value"] is not None), key=lambda x: x["value"])
        if items:
            views[key] = items
    if views.get("change") and r.get("n_ranked") != len(views["change"]):
        # Old persisted cards can have a truncated weekly top list.
        views.pop("change")
    return views


def recent_means(last):
    """Exactly two consecutive measurements, chronological, with provenance."""
    rows = []
    for r, rid in [(last["prior_mean"], last["prior_mean"].get("result_id")),
                   (last["result"], last.get("result_id"))]:
        if not rid or not r.get("date") or not r.get("scope_label") or not r.get("n_valid"):
            return {}
        rows.append(dict(label=f"{r['date']} · {r['scope_label']}", value=r["mean_mph"],
                         n_valid=r["n_valid"], result_id=rid))
    if rows[0]["result_id"] == rows[1]["result_id"]:
        return {}
    return {"recent":rows}


def describe(views):
    if not views:
        return ""
    menu = ", ".join(f"{k}={VIEWS[k][3]}({len(v)}行)" for k,v in views.items())
    axes = ""
    if {"change","level"} <= views.keys():
        axes = (
            "周对比卡包含两张表，change 是恶化程度或拥堵增幅，level 是这一周本身的拥堵程度。"
            "问这两个最高值是否对应同一个测点是读卡比较，用 "
            '{"intent_type":"query_tool","tool":"analyze_result","params":{"view":"change","op":"leaders"}}。'
            "只问最堵的若干个，读 level 用 pick，按当前要求给 positions。"
            "两表均已有数据，不再运行 compare_periods。解释指标用 basis，只有问外部定义或原因才检索知识库。"
        )
    return (
        axes + "本轮可用只读工具 analyze_result，限定为上一张卡的已列行：" + menu +
        "。用户追问原卡名次、差距、极值、换个方式简述，优先用 intent_type=query_tool, "
        "tool=analyze_result。不要用 knowledge 或 result_action 回答这些数字问题。"
        "params 只含 view,op,positions,detail。pick 按原排名取任意行(首位[1]，前三位[1,2,3])，"
        "recent 仅用于比较前后两次查询的均速，用 gap [1,2]，按时间先后。询问时段极值用 hours。"
        "gap 只比较明确指定的两个名次如[2,4]。hours 按均速从慢到快排。min/max/spread 为表内最小/最大/极差，"
        "两个极值之间的差必须用 spread，永远不要自行猜测极值所在行号。"
        "leaders 比较 change 和 level 的榜首是否相同，view=change。后四种操作 positions=[]。"
        "detail=brief 只报结论，normal 正常，evidence 给出依据。"
        "counts 是 change 全部测点的改善和恶化数量；basis 用于解释指标、取数依据、有效观测数量，"
        "优先用 last_read.view。两者 positions=[]。只在用户要求查新的全期汇总时用 overview。"
        "询问原卡第几天的日期也用 pick，不用 memory。不得用 min/max 代替数量。"
        "不要猜其他列、名次或范围。新条件用原有查询工具，导出或标图走界面动作。"
    )


def positions_in(question):
    """Verify explicit ordinals, independently of the model's chosen operation."""
    words = re.findall(r"第([一二三四五六七八九十两]+|[0-9]+)(?![0-9十])", question)
    return [int(w) if w.isdigit() and len(w)<5 else _CN_NUM.get(w, 0) for w in words]


def rank_gap(question):
    positions = positions_in(question)
    if len(positions) == 2 and re.search(r"差|相距|gap|difference", question, re.I):
        return positions
    return []


def rank_selection(question, views, last, plan):
    """Bind row references to a verified card, never to generated prose."""
    if not views:
        return None
    if plan.get("tool") == "analyze_result":
        try:
            Analysis.model_validate(plan.get("params"))
        except ValueError:
            return None
    positions = positions_in(question)
    from engine.query_scope import affirmed
    if not positions or not affirmed(re.compile(r"第[一二三四五六七八九十两0-9]+(?:名|位)"), question):
        return None
    prev = last.get("last_read") or {}
    params = plan.get("params") or {}
    view = params.get("view") if isinstance(params, dict) else None
    if view and view not in views:
        return None
    if view not in views:
        view = prev.get("view")
    if view not in views:
        view = (
            next(iter(views))
            if len(views) == 1
            else "change"
            if "change" in views
            else None
        )
    if view not in views or re.search("倒数", question):
        return None
    if re.search(r"最后一名|末位|末名", question):
        positions.append(len(views[view]))
    if len(positions) == 1 and plan.get("intent_type") in ("revise_reply","road_week"):
        return dict(view=view, op="pick", positions=positions, detail="brief")
    if len(positions) == 2 and (
        re.search("差|相距", question)
        or (
            prev.get("view") == view
            and prev.get("op") == "gap"
            and re.fullmatch(
                r"(?:那|那么|换成|改成)?(?:第[一二三四五六七八九十两0-9]+[名位]?)"
                r"(?:与|和|跟|、)(?:第[一二三四五六七八九十两0-9]+[名位]?|最后一名|末位|末名)"
                r"(?:呢|又如何)?[?？。]?", re.sub(r"\s+", "", question)
            )
        )
    ):
        return dict(view=view, op="gap", positions=positions)
    return None


def bind(args, views, question):
    """Validate operand identity separately from the model's syntax."""
    spec = Analysis.model_validate(args)
    if spec.view == "recent" and (spec.op != "gap" or set(spec.positions) != {1, 2}):
        raise ValueError("requires_two_means")
    indices = positions_in(question)
    if re.search(r"最后一|末位|末名",question) and spec.view in views:
        indices.append(len(views[spec.view]))
    if indices and "倒数" in question and spec.view in views:
        size = len(views[spec.view])
        directions = re.findall(r"(倒数)?第(?:[一二三四五六七八九十两]+|[0-9]+)",question)
        if len(directions)!=len(indices) or any(not 1<=i<=size for i in indices):
            raise ValueError("rank_out_of_bounds")
        indices = [size+1-i if rev else i for rev,i in zip(directions,indices)]
        spec = spec.model_copy(update={"positions":indices})
    if indices and set(indices) != set(spec.positions):
        raise ValueError("explicit_position_mismatch")
    if spec.op == "gap" and not indices:
        # A positional gap requires evidence that positions were requested.
        # Extremes are computed from the data, not LLM-proposed row IDs.
        low = re.search(r"最[慢低小]|slowest|lowest|minimum|chậm nhất", question, re.I)
        high = re.search(r"最[快高大]|fastest|highest|maximum|nhanh nhất", question, re.I)
        if low and high:
            spec = spec.model_copy(update={"op":"spread", "positions":[]})
        elif spec.view == "hours":
            raise ValueError("hourly_gap_requires_ranks_or_spread")
    return validate(spec.model_dump(), views)


def derive_request(proposal, views, question, previous):
    """Complete a two-stage plan from explicit operands or a filter-only edit."""
    indices = rank_gap(question)
    if len(views) == 1 and indices:
        # Only one compatible numeric axis. Restate the user-supplied operands
        # rather than accepting an invented rank from an optional second step.
        return dict(view=next(iter(views)), op="gap", positions=indices)
    if proposal:
        return proposal
    if previous and re.fullmatch(r"(?:如果|那)?(?:改成|换成|换到|改为)?(?:2012年)?[0-9一二三四五六七八九十]+月(?:呢|，其他不变)?[？?]?", question.strip()):
        if previous.get("view") in views and previous.get("op") in ("gap","spread","pick"):
            return {k:previous[k] for k in ("op","view","positions")}
    return None


def validate(args, views):
    spec = Analysis.model_validate(args)
    rows = views.get(spec.view)
    if not rows or (spec.op == "leaders" and not {"change", "level"} <= views.keys()):
        raise ValueError("view_unavailable")
    if any(i > len(rows) for i in spec.positions):
        raise ValueError("rank_out_of_bounds")
    return spec


def compute(spec, views):
    rows = views[spec.view]
    if spec.op == "leaders":
        return [dict(views[key][0], view=key, position=1) for key in ("change", "level")]
    indexed = [dict(row, position=i, view=spec.view) for i, row in enumerate(rows, 1)]
    if spec.op in ("counts","basis"):
        return indexed
    if spec.positions:
        return [indexed[i-1] for i in spec.positions]
    valid = [x for x in indexed if x["value"] is not None]
    if not valid:
        raise ValueError("missing_values")
    lo = min(valid, key=lambda x:x["value"])
    hi = max(valid, key=lambda x:x["value"])
    if spec.op == "spread" and len(valid) < 2:
        raise ValueError("insufficient_values")
    return {"min":[lo], "max":[hi], "spread":[lo,hi]}[spec.op]


def render(spec, items, lang):
    def tr(zh, en, vi):
        return {"en":en, "vi":vi}.get(lang, zh)

    def metric(view):
        return tr(*VIEWS[view][3:])

    def label(x):
        if x["view"] in ("change", "level", "sensors"):
            return tr("测点 ", "sensor ", "cảm biến ") + x["label"].removeprefix("METR-")
        return x["label"]

    if any(x["value"] is None for x in items):
        raise ValueError("missing_values")
    if spec.op == "counts":
        n = len(items)
        better = sum(x["value"] < 0 for x in items)
        worse = sum(x["value"] > 0 for x in items)
        flat = n - better - worse
        return tr(f"参与周对比的 {n} 个测点中，{better} 个拥堵减轻，{worse} 个加重，{flat} 个不变。",
                  f"Of {n} sensors, {better} improved, {worse} worsened and {flat} were unchanged.",
                  f"Trong {n} cảm biến, {better} cải thiện, {worse} xấu đi và {flat} không đổi."), None
    if spec.op == "basis":
        if spec.view in ("change", "level"):
            return tr("周变化量看的是比前一周加重或减轻了多少。当周平均指数看的是这一周本身有多堵，所以两张榜的第一名可能不同。",
                      "Change compares weeks. Level measures congestion in the later week.",
                      "Thay đổi so sánh hai tuần. Mức độ đo ùn tắc trong tuần sau."), None
        n = sum(x.get("n_valid") or 0 for x in items)
        return tr(f"这张卡按{metric(spec.view)}比较，计算时只保留有限且大于零的速度观测。"
                  + (f"所选时段共有 {n:,} 条有效观测。" if spec.view=="hours" and n else ""),
                  f"The {metric(spec.view)} uses only finite, positive observations.",
                  f"Chỉ dùng quan sát tốc độ hữu hạn và dương cho {metric(spec.view)}."), None
    if spec.op == "leaders":
        a, b = map(label, items)
        same = a == b
        return tr(("两项都是同一处。" if same else "两项落在不同的测点。") +
                  f"拥堵指数增幅最大的是{a}，当周平均拥堵指数最高的是{b}。",
                  f"Biggest increase: {a}. Highest weekly index: {b}.",
                  f"Tăng nhiều nhất: {a}. Chỉ số tuần cao nhất: {b}."), None
    unit = "" if spec.view in ("change", "level") else " mph"
    title = metric(spec.view)
    def fact(x):
        val = x["value"]
        value = f"{val:+.4f}" if spec.view == "change" else f"{val:.4f}"
        row = label(x)
        if spec.op == "pick":
            i = x["position"]
            row = tr(f"第{i}名是{row}", f"#{i} {row}", f"Hạng {i} {row}")
        if spec.detail == "brief" and spec.op == "pick":
            return row
        return row + tr("（", " (", " (") + value + unit + tr("）", ")", ")")
    detail = tr("，", ", ", ", ").join(map(fact, items))
    if spec.op in ("gap", "spread"):
        a,b = [Decimal(str(x["value"])) for x in items]
        gap = abs(a-b)
        quantity = f"{gap:.4f}{unit}"
        text = tr(f"两者的{title}相差 {quantity}。", f"The {title} difference is {quantity}. ",
                  f"Chênh lệch {title} là {quantity}. ")
        if spec.view == "days" and a != b:
            fast, slow = map(label, items if a > b else reversed(items))
            text = tr(f"{fast} 的日均速度比 {slow} 快 {quantity}。",
                      f"{fast} was {quantity} faster than {slow} on average. ",
                      f"Tốc độ trung bình ngày {fast} cao hơn ngày {slow} {quantity}. ")
        if spec.view=="recent" and a!=b and lang=="zh":
            text = f"后一次比前一次{'快' if b>a else '慢'} {quantity}。"
        if spec.detail != "brief":
            text += detail
        if spec.detail == "evidence":
            text += f" |{a} − ({b})| = {gap:.4f}{unit}"
        return text, float(gap)
    if spec.op in ("min", "max"):
        word = tr("最低", "Minimum ", "Thấp nhất ") if spec.op=="min" else tr("最高", "Maximum ", "Cao nhất ")
        return tr(f"这张卡中{title}{word}的是", word+title+": ", word+title+": ") + detail, None
    return tr(f"按{title}排名，", title.capitalize()+": ", title+": ") + detail, None


@tool(response_format="content_and_artifact")
def analyze_result(request: Analysis, views: Annotated[dict, InjectedState("views")],
                   lang: Annotated[str, InjectedState("lang")]):
    """Read ranked values or compare items on the server's current card."""
    spec = validate(request.model_dump(), views)
    items = compute(spec, views)
    answer, gap = render(spec, items, lang)
    return answer, dict(items=items, gap=gap, **spec.model_dump())


def ranked_answer(r, lang, detail):
    """Render each value adjacent to its own identity; no LLM number rewriting."""
    if r.get("error") or (lang == "zh" and r.get("weekdays")):
        return None
    if r.get("metric") not in ("day_rank","top_lowest"):
        return None
    days = r["metric"] == "day_rank"
    rows = r.get("ranked_days" if days else "top10")
    if not rows or not r.get("date_from") or not r.get("date_to"):
        return None
    start, end = r["date_from"], r["date_to"]
    def tr(zh, en, vi):
        return {"zh": zh, "en": en, "vi": vi}[lang]

    span = start if start == end else start + tr(" 至 ", " to ", " đến ") + end
    if r.get("weekdays"):
        names = tr("", "Mon Tue Wed Thu Fri Sat Sun", "T2 T3 T4 T5 T6 T7 CN").split()
        span += " · " + ", ".join(names[i] for i in r["weekdays"])
    high = days and r.get("order") == "desc"
    direction = tr("最高", "highest", "cao nhất") if high else tr("最低", "lowest", "thấp nhất")
    unit = tr("天", "day", "ngày") if days else tr("个测点", "sensor", "cảm biến")
    if lang == "en" and len(rows) != 1:
        unit += "s"
    lines = [tr(f"{span}，平均速度{direction}的 {len(rows)} {unit}如下。",
                f"{span} · {len(rows)} {unit} with the {direction} average speed",
                f"{span} · {len(rows)} {unit} có tốc độ trung bình {direction}")]
    locations = {}
    if not days and detail != "brief":
        from engine.hourly_speed import _locations
        locations = _locations()
    for i,row in enumerate(rows,1):
        name = row["date" if days else "sensor_id"]
        speed = row.get("mean")
        if speed is None:
            return None
        text = f"{i}. {name} · {speed:.2f} mph"
        nearby = locations.get(str(name), {}).get("nearest_road") or {}
        if nearby.get("name"):
            text += " · " + tr("邻近 ", "near ", "gần ") + nearby["name"]
            if nearby.get("d_m") is not None:
                text += f" ({nearby['d_m']} m)"
        if detail != "brief" and row.get("coverage") is not None:
            text += " · " + tr("覆盖率", "coverage", "độ phủ") + f" {row['coverage']:.1%}"
        if detail == "evidence" and row.get("n_valid") is not None:
            text += f" · {row['n_valid']:,} " + tr("条有效观测", "valid observations", "quan sát hợp lệ")
        lines.append(text)
    if detail != "brief":
        if lang == "zh":
            lines.append("这里用实测均速反映通行情况，速度越低代表行驶越慢。")
        if r.get("coverage_threshold"):
            threshold = r["coverage_threshold"]
            lines.append(tr(f"只比较覆盖率达到 {threshold:.0%} 的测点。",
                            f"Minimum sensor coverage: {threshold:.0%}.",
                            f"Độ phủ tối thiểu của cảm biến: {threshold:.0%}."))
        url = (r.get("links") or {}).get("dashboard")
        if url:
            label = tr("查看看板", "Open dashboard", "Mở bảng điều khiển")
            lines.append(f"[{label}]({url})")
    return "\n\n".join(lines)


def summary(out, lang, detail, question=""):
    """Present measured facts only. Preserve the complete structured card."""
    if (lang == "zh" and detail == "evidence") or not out.get("trace", {}).get("query_executed"):
        return None
    r = out.get("result") or {}
    if out.get("tool") == "compare_periods" and r.get("ranking_top") and r.get("windows"):
        first = r["ranking_top"][0]
        windows = r["windows"]
        n = r.get("n_ranked")
        if not n or not first.get("road_name") or not (first.get("delta_c") or 0) > 0:
            return None
        def span(key):
            return (" 至 " if lang == "zh" else " – ").join(v[:10] for v in windows[key])
        if lang != "zh":
            if not all(x.get("road_id") for x in r["ranking_top"]):
                return None
            multiple = detail == "evidence" or re.search(r"哪几个|哪些|排下|排一下|排个|列出来|list|which sensors|liệt kê", question, re.I)
            worse = [x for x in r["ranking_top"] if x["delta_c"] > 0]
            title = ("Mức tăng chỉ số ùn tắc" if lang == "vi" else "Increase in congestion index")
            sensors = "cảm biến" if lang == "vi" else "sensors"
            rows = [f"{title} · {n} {sensors} · W1 ({span('W1')}) vs W0 ({span('W0')})"]
            for i, x in enumerate(worse if multiple else worse[:1], 1):
                sensor = str(x["road_id"]).removeprefix("METR-")
                rows.append(f"{i}. {sensor} · +{x['delta_c']:.4f}")
            return "\n\n".join(rows)
        if re.search(r"哪几个|哪些|排下|排一下|排个|列出来", question):
            worse = [x for x in r["ranking_top"] if x["delta_c"]>0]
            rows = [f"{i}. {x['road_name']} · +{x['delta_c']:.4f}" for i,x in enumerate(worse,1)]
            return (f"{span('W1')} 和前一周 {span('W0')} 相比，{n} 个测点中有 {len(rows)} 个拥堵加重。"
                    "按拥堵指数增幅从大到小排列。\n\n" + "\n\n".join(rows))
        return (f"在这 {n} 个参与比较的测点里，{first['road_name']} 的拥堵加重最多，"
                f"拥堵指数上升了 {first['delta_c']:.4f}。\n\n"
                f"比较的是 {span('W1')} 和前一周 {span('W0')}。")
    if lang != "zh":
        return None
    if r.get("kind") == "observed_speed" and r.get("mean_mph") is not None:
        valid = [x for x in r.get("hourly", []) if x.get("mean") is not None and x.get("n_valid")]
        if not valid:
            return None
        slow = min(valid, key=lambda x:x["mean"])
        subject = ("测点 " if r.get("sensor_id") else "") + r["scope_label"]
        if r.get("hours_filter"):
            start, end = r["hours_filter"]
            subject = subject.split(" · ")[0] + f"在 {start:02}:00 至 {end:02}:00 之间"
        text = f"{r['date']}，{subject}的平均速度为 {r['mean_mph']:.2f} mph。"
        if detail != "brief":
            if len(valid)>1:
                text += f"最慢的一小时从 {slow['hour']:02d}:00 开始，均速 {slow['mean']:.2f} mph。"
            text += f"\n\n统计覆盖 {r['sensors']} 个传感器，共 {r['n_valid']:,} 条有效观测。"
        return text
