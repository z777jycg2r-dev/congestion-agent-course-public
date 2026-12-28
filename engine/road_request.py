"""Normalize every model-facing weekly protocol to a single semantic request.

The proposed operands are bound before formatting or repairing an invalid
projection. An observation can be addressed by its index in the verified
checkpoint. Its dates, values and provenance never come from the writer.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import re
from typing import Literal, get_args
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, ConfigDict, Field

from engine import task_control
from engine.turn_plan import Delivery, MethodRead, Request, RoadPlan, Turn

# Repairs can fix types and invalid projection fields but cannot change an
# already supplied operand or increase the permissions of a request.
# Generate the complete set from the actual request schema. A new input
# defaults to immutable. Only projection fields can be repaired separately.
OPERANDS = task_control.road_operands() - {"delivery"}


class Conflict(ValueError):
    """Changing the user's task is not a schema repair."""


@dataclass(frozen=True)
class OperandLock:
    values: tuple
    delivery: tuple

    @classmethod
    def capture(cls, road):
        layout = road.get("delivery")
        if not isinstance(layout,dict):
            layout = {}
        return cls(tuple((k,deepcopy(road[k])) for k in sorted(OPERANDS) if k in road),
                   tuple((k,deepcopy(v)) for k,v in layout.items()
                         if k in Delivery.model_fields and k != "fields"))

    def verify(self, road, *, bound: RoadPlan | None = None):
        current=type(self).capture(road)
        expected, actual = dict(self.values), dict(current.values)
        # Only a validated read of a bound ranking has no new ordering.
        # Reference and ordinals stay locked, as does every valid source.
        source = expected.get("rank_source")
        if (bound and bound.mode == "follow" and bound.operation == "inspect"
                and bound.ranks and not (bound.reset_hours or bound.preview)
                and isinstance(source, str)
                and source not in get_args(RoadPlan.model_fields["rank_source"].annotation)):
            expected.pop("rank_source")
            actual.pop("rank_source", None)
        if actual != expected:
            raise Conflict("repair changes task operands")
        if dict(current.delivery)!=dict(self.delivery):
            raise Conflict("repair changes delivery")


def address_book(result):
    """Only the visible, server-materialized peak records are addressable."""
    entries = []
    rows = result.get("items") if isinstance(result, dict) else None
    if not isinstance(rows, (list, tuple)):
        return entries
    for row in rows[:17]:
        if not isinstance(row, dict) or not row.get("name"):
            continue
        peak = row.get("peak") or {}
        for item in peak.get("daily") or ():
            if (item.get("pairs") and item.get("drop") is not None
                    and item.get("current_date") and item.get("previous_date")):
                entries.append(dict(road=row["name"],hour=peak["hour"],
                                    previous_day=item["previous_date"],day=item["current_date"],
                                    change=round(-item["drop"],4)))
    return entries


class Member(BaseModel):
    """A predicate over a materialized relation. Never an ordinal row ID."""
    model_config = ConfigDict(extra="forbid")
    # Some providers echo the transport's response format inside the object.
    type: Literal["json_object"] = "json_object"
    target: Literal["row","whole","unsure"]
    direction: Literal["increase","decrease","equal"] | None = None
    magnitude: str | None = Field(default=None, max_length=20)
    quote: str = ""
    subject: Literal["current","specified"] = "current"
    subject_quote: str = ""
    detail: Literal["sites","speeds","change"] = "speeds"

    def matches(self, row, question):
        change=Decimal(str(row["change"]))
        if self.direction and self.direction!=("increase" if change>0 else "decrease" if change<0 else "equal"):
            return False
        if self.magnitude is None:
            return bool(self.direction)
        if self.magnitude not in question or not self.magnitude.replace(".","",1).isdigit():
            raise Conflict("missing literal measurement")
        try:
            value=Decimal(self.magnitude)
            return value.is_finite() and abs(change).quantize(value)==value
        except InvalidOperation as exc:
            raise Conflict("invalid precision") from exc


def address_row(llm, question, request, active, evidence):
    """Resolve implicit singletons against visible records, without a new query.

    The planner may propose hours and ordinals for a demonstrative. Those
    suggestions cannot identify an exception inside an existing series.
    The resolver sees neither proposal nor values, so must express a predicate.
    Only the measurement store can evaluate it and choose a unique match.
    """
    scope = request.get("scope_intent")
    layout = request.get("delivery") or {}
    # A date-pair column has a finer grain than a peak or ranking.
    # It can only be read by resolving a unique already materialized row.
    member_read = (scope in ("inspect", "audit") and isinstance(layout, dict)
                   and isinstance(layout.get("fields"), list) and "date_pair" in layout["fields"])
    record = task_control.displayed_record(request, active or {})
    # A bound interval is already an audit scope. A date-pair column
    # still requires a single observation within that interval.
    filters = task_control.WINDOW if record and not member_read else task_control.WINDOW[1:]
    if ((scope != "audit" and not member_read) or request.get("mode")!="follow"
            or request.get("samples") or request.get("reference","active")!="active"
            or not active or any(request.get(k) is not None for k in filters)):
        return request
    if member_read and (not record or type(record.get("peak_hour")) is not int or not evidence):
        raise Conflict("missing displayed peak")
    if not evidence:
        return request
    payload = dict(utterance=question, visible=active.get("selected",[]))
    ref = Member.model_validate(llm.chat_json([
        dict(role="system",content=(
            "解析用户是否在已有观测里单挑某一次。输出 JSON，不生成序号、日期、地点或时段。"
            '一般核对、整个时段或全部日期用 {"target":"whole"}。'
            '若要求找出某一次变化或例外，返回 {"target":"row","quote":"本句中要求选取的连续原文",'
            '"direction":"increase 或 decrease 或 equal","subject":"current 或 specified"}。'
            "方向以速度本身判断，恢复、提速是increase，降速是decrease。例外取与所述多数相反的方向。"
            "若句中给出精确变化量，增加 magnitude 为不含符号或单位的原文数字字符串，"
            "天数和占比不是变化量。subject 默认 current 指当前展示集，仅在本句明示路名或名次时"
            "用 specified 并给 subject_quote。无法确定的单例返回 unsure。"
            "单对还需选择 detail：列出站点编号为 sites，问幅度或差值为 change，只看日期时段和速度为 speeds。")),
        dict(role="user",content=json.dumps(payload,ensure_ascii=False))
    ],temperature=0.0,max_tokens=160,timeout=12,retries=0))
    if ref.target=="whole" and not (member_read or ref.direction or ref.magnitude):
        return request
    if ref.target!="row" or not ref.quote.strip() or ref.quote not in question:
        raise Conflict("unbound observation")
    if member_read and ref.magnitude is None:
        # A quoted decimal still constrains the candidate when the parser
        # returned only its direction. Do not treat whole counts as losses.
        decimals = re.findall(r"(?<![\d.])\d+\.\d+(?!\d)", ref.quote)
        if len(decimals) > 1:
            raise Conflict("ambiguous measurement")
        if decimals:
            ref = Member.model_validate(dict(ref.model_dump(), magnitude=decimals[0]))
    names=active.get("selected") or list(dict.fromkeys(r["road"] for r in evidence))
    if ref.subject=="specified":
        if not ref.subject_quote.strip() or ref.subject_quote not in question:
            raise Conflict("unbound subject")
        names = task_control.road_subjects(request, active)
        if not names:
            raise Conflict("missing subject")
    if member_read:
        if record["name"] not in names or request.get("reset_hours"):
            raise Conflict("conflicting observation subject or window")
        names = [record["name"]]
    candidates = [r for r in evidence if r["road"] in names and ref.matches(r,question)]
    if len(candidates)!=1 or len(names)!=1 or request.get("limit"):
        raise Conflict("no unique observation")
    member=candidates[0]
    result={k:v for k,v in request.items() if k not in
            ("ranks","rank_source","selection_quote","focus","reset_hours")}
    if member_read:
        if (member["hour"] != record["peak_hour"] or
                request.get("hours") and request["hours"] != [member["hour"], member["hour"] + 1]):
            raise Conflict("conflicting observation interval")
        # Only a proven peak member can alias its clock to an audit interval.
        fields = ["interval" if f == "peak_time" else f for f in layout["fields"]]
        if not all(isinstance(f,str) for f in fields) or len(set(fields)) != len(fields):
            raise Conflict("invalid observation projection")
        result["delivery"] = dict(layout, fields=fields)
        result["scope_intent"] = "audit"
    result.update(names=[member["road"]],hours=[member["hour"],member["hour"]+1],
                  include_dates=[member["day"]],snapshot_only=True,audit_detail=ref.detail)
    return result


def normalize_reference(road, active, question):
    """Eliminate equivalent encodings of a view before locking the task.

    An hour already present on a displayed peak is a label in a read, not
    necessarily an instruction to change the measurement window.
    """
    if not active or road.get("mode")!="follow" or road.get("reference","active")!="active":
        return road
    spec=dict(road)
    priority=spec.get("priority")
    if isinstance(priority,dict) and priority.get("scope")=="selected" and not (
            spec.get("ranks") or spec.get("names") or priority.get("ranks") or priority.get("names")):
        selected=active.get("selected")
        shown=[d["name"] for d in active.get("displayed") or () if isinstance(d,dict) and "name" in d]
        if selected and selected==shown:
            spec["priority"]=dict(priority,scope="displayed")
    if spec.get("scope_intent")!="inspect":
        return spec
    # A read may echo its verified calendar. Keep edits, resets and
    # child filters visible to the existing calendar binder.
    if not (active.get("subset") or active.get("audit") or spec.get("weekday_quote")
            or spec.get("reset_hours")):
        for key in ("weekdays", "include_dates", "exclude_dates"):
            if (key in spec and key in active and isinstance(spec[key], list)
                    and spec[key] == active[key] and all(type(v) is type(w)
                        for v, w in zip(spec[key], active[key]))):
                spec.pop(key)
    # Use the existing card selector before the operand lock, so the writer
    # and the next turn see the same explicit ordinal as the user.
    if (active.get("names") and not (priority or spec.get("names") or spec.get("limit"))
            and isinstance(spec.get("ranks"), list) and len(spec["ranks"]) == 1
            and spec.get("rank_source","original") == "original"):
        from engine.result_tools import rank_selection
        pick = rank_selection(question, {"ranking":active["names"]}, {}, {"intent_type":"road_week"})
        if pick and pick["op"] == "pick":
            spec["ranks"] = pick["positions"]
    # An inspection owns its own interval. Leave even a repeated parent
    # clock intact for bind_date_predicate to check against that interval.
    if "hours" in spec and task_control._references_subset(
            spec, active, active.get("subset") or active.get("audit")):
        return spec
    # Bind a quoted historical row before Request validates read-only
    # operands. A clock echoed from the question names the checkpoint.
    # The executor still requires exactly one matching saved ranking.
    if (spec.get("sections") == ["explain"] and spec.get("focus", "auto") == "auto"
            and not (priority or spec.get("ranks") or spec.get("limit"))):
        from engine import hourly_speed, query_scope
        from engine.turn_plan import quoted_text
        labels = quoted_text(question)
        quote = spec.get("selection_quote")
        if (len(labels) == 1 and quote in (None, labels[0])
                and labels[0] in hourly_speed.road_groups()
                and (not spec.get("names") or spec["names"] == labels)):
            clock = query_scope.extract(question).hours
            if clock:
                spec.update(names=labels, selection_quote=labels[0])
                if task_control._same_filter("hours", spec.get("hours"), list(clock)):
                    spec.pop("hours")
        elif (not labels and isinstance(quote, str) and quote.isdecimal()
              and spec.get("names") == [quote] and question.count(quote) == 1):
            # The established count validator distinguishes a quantity
            # from a numeric road label, clock or ordinal.
            count = RoadPlan(mode="follow", limit=int(quote), limit_quote=question)
            if count.has_limit_evidence(question):
                spec.pop("names")
                spec.pop("selection_quote")
                spec.update(limit=count.limit, limit_quote=count.limit_quote)
    record = task_control.displayed_record(spec, active)
    quote = spec.get("selection_quote")
    inherited = record and active.get("selected") == [record["name"]]
    if inherited and isinstance(quote, str) and quote not in question and not spec.get("limit"):
        # A stale quote cannot authorize selection. The current selection
        # already resolves independently on this read.
        spec.pop("selection_quote")
    hours=spec.get("hours")
    if hours:
        peak = (record or {}).get("peak_hour")
        if (isinstance(hours, list) and all(type(h) is int for h in hours)
                and (hours == active.get("hours") or
                     (type(peak) is int and hours == [peak, peak + 1] and not active.get("subset")))):
            spec.pop("hours")
    return spec


def refused(reason="invalid"):
    return {"intent_type":"road_week","road":{"mode":"unsupported","reason":reason}}


def _point_relation(raw, context):
    """A point and a suspended road card only support interpretation.

    An hour can label a displayed peak, never introduce a new window here.
    The existing interpretation path revalidates both records at execution.
    """
    card = context.get("suspended_road") or {}
    road = raw["road"]
    if (context.get("active_metric") != "speed" or not card
            or card.get("subset") or card.get("audit")
            or set(raw) != {"task", "road"} or road.get("mode") != "follow"
            or road.get("sections") != ["explain"]
            or set(road) - {"mode", "scope_intent", "sections", "ranks", "hours", "view", "delivery"}
            or road.get("view", "auto") not in ("auto", "none")):
        raise Conflict("no compatible observation pair")
    spec = RoadPlan.model_validate({k:v for k,v in road.items() if k != "scope_intent"})
    record = task_control.displayed_record(road, card)
    if len(spec.ranks) != 1 or not record:
        raise Conflict("unbound road rank")
    peak = record.get("peak_hour")
    if spec.hours and (type(peak) is not int or spec.hours != (peak, peak + 1)):
        raise Conflict("unbound road observation")
    request = Request(task="interpretation", delivery=spec.delivery)
    info = request.complete("")["turn"]
    turn = Turn(**info, positions=list(spec.ranks), ui={"mode":"forbid"})
    return dict(intent_type="structured_turn", turn=turn.model_dump(mode="json", exclude_defaults=True))


def method_read(turn, active, question):
    """Resolve a method subject before the sensor-only Turn parser sees it."""
    from engine.road_state import _matches

    if not active or active.get("subset"):
        return None
    try:
        read = MethodRead.model_validate(turn)
    except ValueError:
        return None
    if read.subject.isnumeric():
        return None
    names = active.get("names") or []
    matches = _matches(read.subject, names)
    if len(matches) != 1:
        return None
    name = matches[0]
    if not task_control.displayed_record({"names": [name]}, active):
        return None
    # Require a unique literal prefix in the question as well as a proposed
    # subject. A generated name alone cannot replace a sensor operand.
    words = name.split()
    prefixes = (" ".join(words[:i]) for i in range(1, len(words) + 1))
    if not any(p.casefold() in question.casefold() and _matches(p, names) == [name]
               for p in prefixes):
        return None
    return Request.model_validate(dict(task="road_week", road=dict(
        mode="follow", scope_intent="inspect", sections=["method"], names=[name],
        view="none"))).complete(question)


def _bind_content(llm, question, road, active):
    """A proposed clock column cannot decide whether advice is required."""
    if (not active or road.get("mode") != "follow" or road.get("scope_intent") != "inspect"
            or road.get("reference", "active") != "active" or active.get("subset")
            or road.get("sections") != ["hours"] or road.get("measure") or road.get("priority")
            or any(road.get(k) is not None for k in task_control.WINDOW)):
        return road
    layout = road.get("delivery") or {}
    if (not isinstance(layout, dict) or layout.get("form") not in ("normal", "text", "line", None)
            or layout.get("fields") not in (None, [], ["peak_time"])
            or not task_control.displayed_record(road, active)):
        return road
    # Reuse the existing, read-only evidence classifier. It cannot provide
    # operands, tools, action arguments or numerical facts.
    if not road.get("options"):
        if not (layout.get("sentences") or layout.get("lines") or layout.get("form") == "line"):
            return road
        from engine.knowledge import weekly_binding
        if "advice" not in (weekly_binding(llm, question, active) or ()):
            return road
    # The advice renderer binds the verified peak clock itself. Requesting
    # the hours section as well would add unsolicited losses and day counts.
    return dict(road, sections=["advice"])


def plan(llm, question, raw, turns, active, context):
    """One model ingress, one constrained repair and one public output type."""
    lock = None
    parent_label = None
    for attempt in range(2):
        try:
            if not isinstance(raw,dict) or raw.get("task")!="road_week":
                raise Conflict("domain")
            try:
                raw = task_control.resolve_request(raw)
                if "subset" in raw or {"operation", "purpose"}.intersection(raw["road"]):
                    return refused()
            except ValueError:
                # Without a unique operand set a second draft could change
                # the task before a lock exists. Do not grant that authority.
                return refused()
            # Canonicalize before locking. A repair cannot switch evidence owners.
            try:
                if not active and raw["road"].get("scope_intent") == "relation":
                    if attempt:
                        raise Conflict("repair cannot request a different capability")
                    return _point_relation(raw, context)
                raw["road"] = task_control.explanation_scope(raw["road"], active)
            except ValueError:
                return refused()
            # A resumed road read can name a saved table while the active
            # observation still owns point operations and comparisons.
            raw["road"] = normalize_reference(
                raw["road"], active or context.get("suspended_road"), question
            )
            road=raw["road"]
            # The planner can quote only this utterance. An invalid reference
            # must not silently become either a single selection or all roads.
            quote = road.get("selection_quote")
            if quote is not None and (not isinstance(quote, str) or not quote.strip() or quote not in question):
                raise Conflict("unbound selection")
            hours=road.get("hours")
            if isinstance(hours,list) and any(type(x) is float and not x.is_integer() for x in hours):
                return refused("time")
            if "subset" in road:
                # Planner context is never an operand. Only an exact copy
                # (empty filters optional) may reach the one schema retry.
                from engine import query_scope
                from engine.turn_plan import RoadIntent
                child = (active or {}).get("subset")
                echo = road["subset"]
                if (attempt or road.get("scope_intent") != "relation"
                        or not task_control._references_subset(road, active, child)
                        or road.get("view", "auto") not in ("auto", "none")
                        or not isinstance(echo, dict) or not child.get("roads") or not child.get("hours")
                        or echo != {k: v for k, v in child.items() if v or k in echo}):
                    return refused()
                try:
                    RoadIntent(mode="follow", scope_intent="relation", names=echo["roads"],
                               **{k: echo[k] for k in task_control.WINDOW if k in echo})
                except ValueError:
                    return refused()
                if hours is not None and not task_control._same_filter("hours", hours, child["hours"]):
                    if (not task_control._same_filter("hours", hours, active.get("hours"))
                            or query_scope.has_clock(question)
                            or any(k in road for k in task_control.WINDOW if k != "hours")):
                        return refused("date")
                    # Preserve the complete proposal in both the lock and
                    # repair prompt. Only a separate semantic check can
                    # confirm that the parent clock was merely a label.
                    parent_label = hours
                    lock = OperandLock.capture(road)
                    raise ValueError("subset 仅为只读上下文。若 hours 是用户要求的整窗，不能改为子时段。"
                                     "仅比较已核验观测与所属统计时，不回传上下文标签或筛选。")
            if lock:
                if parent_label is not None:
                    if "hours" in road:
                        return refused("date")
                    lock.verify(dict(road, hours=parent_label))
                    probe = dict(raw, road=dict(road, scope_intent="inspect"))
                    if task_control.bind_date_predicate(llm, question, probe, active) != raw:
                        return refused("date")
            else:
                try:
                    raw=task_control.bind_date_predicate(llm, question, raw, active)
                except ValueError:
                    return refused("date")
                try:
                    raw["road"]=address_row(llm,question,raw["road"],active,context.get("paired_observations"))
                except ValueError:
                    return refused()
                raw["road"] = _bind_content(llm, question, raw["road"], active)
                lock=OperandLock.capture(raw["road"])
            request=Request.model_validate(raw, context={"operands_bound": True})
            if request.road is None:
                raise ValueError("missing road plan")
            if attempt and lock and parent_label is None:
                lock.verify(road, bound=request.road if active else None)
            if request.road.mode=="follow" and not active and not context.get("suspended_road"):
                # A valid ordinal can only refer to a parent. Preserve the
                # request for the capability's missing-parent diagnostic. It
                # may not fall back to an unrelated new leaderboard.
                if not (attempt or request.road.ranks or request.road.names):
                    lock=OperandLock.capture(dict(raw["road"],mode="latest"))
                    raise ValueError("no weekly checkpoint. Independent queries use latest")
            return request.complete(question)
        except Conflict:
            return refused()
        except ValueError as exc:
            if attempt:
                return refused()
            correction=llm.chat_json([*turns,
                dict(role="assistant",content=json.dumps({"request":raw},ensure_ascii=False)),
                dict(role="user",content=(
                    "仅修正 road_week 的无效格式。保持已有对象、统计范围、原榜身份、权限及交付要求。"
                    "不能安全修复时返回 unsupported。"+str(exc)[:380]))],
                temperature=0.0,max_tokens=480,timeout=15,retries=0)
            raw=correction.get("request") if isinstance(correction,dict) else None
    return refused()
