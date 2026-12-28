"""Read-only interpretation of a measurement. No query, arithmetic or UI authority."""

from typing import get_args

from engine import grounded, knowledge, turn_state
from engine.turn_plan import Interpretation
from engine.turn_view import local

TOPICS = get_args(Interpretation)

# A method is not a record. Give the writer and its independent reviewer the
# same distinctions, without exposing session history, operands or planner labels.
_METHODS = ("speed", "pooled", "roads", "weeks", "cause", "incident", "daymap")
_METRICS = {
    "speed": "mean observed speed (mph), a level on a historical day",
    "w0": "mean congestion index in the earlier fixed week",
    "w1": "mean congestion index in the later fixed week",
    "delta": "change in congestion index on matched weekday and time slots",
}
_LIMITS = (
    "Answer only the inference asked about in the current question. "
    "No arithmetic result, direction of change, ranking, event or effect is supplied. "
    "Do not introduce an operation or a second metric unless the question raises it. "
    "A method is not proof that its data were queried. A shared unit or clock hour "
    "does not make populations, time windows, levels and changes interchangeable."
)


def _describe(scope):
    grain = grounded.observation_scope(
        {"tool": "verified_query", "result": {"scope": scope}}
    )
    metric = _METRICS.get(scope.get("metric"))
    if not grain or not metric:
        return None
    if scope["metric"] == "speed":
        hours = scope.get("hours") or (0, 24)
        unit = ("hour" if grain["single_hour"] else
                "day" if tuple(hours) == (0, 24) else "multi-hour window")
        return dict(grain, metric=metric, time_grain=unit,
                    support="valid speed readings, not a vehicle count")
    return dict(grain, metric=metric)


def _observation(state, plan):
    """Project only the displayed population. A row selection is not a new filter."""
    from engine.turns import lookup

    last = state["last"] or {}
    agent = state.get("agent")
    context = getattr(getattr(agent, "_local", None), "action_context", None)
    if context and (
        context.get("invalid_reference")
        or context.get("result_id") != last.get("result_id")
    ):
        return None
    if any(
        last.get(k)
        for k in (
            "pending_scope",
            "pending_day",
            "pending_map",
            "speed_draft",
            "road_search",
        )
    ):
        return None

    if not agent or not last:
        return None
    paired = turn_state.interpretation_pair(state, plan)
    if paired:
        point, weekly, overlap, peak_match = paired
        road = {
            "record": "weekly_diagnosis",
            "scope": "road_group",
            "metric": "paired mean speed change (mph) between weeks for nearby sensors",
            "matching": "same sensor, weekday and clock hour across weeks",
        }
        sensor = _describe(point)
        return {
            "scope": "comparison",
            "record": "independent historical observations, active record first",
            "operands": [road, sensor] if weekly else [sensor, road],
            "point_day_in_road_calendar": overlap,
            "point_hour_matches_a_road_peak": peak_match,
            "reference_policy": (
                "The other record is available only for a question relating both. "
                "Otherwise answer about the active record alone. No sensor membership, "
                "shared population, numerical comparison or intervention is established."
            ),
        }
    source = plan.source
    if "source" not in plan.model_fields_set:
        # Fresh comparisons live in the active result; read-only comparisons
        # live in the displayed projection. Both must revalidate their parents.
        projection = turn_state.displayed_comparison(last)
        if projection:
            parents = projection.get("parents") or []
            try:
                scopes = [lookup(state, key)["scope"] for key in parents]
                selection = (turn_state.series_scope(state, projection)
                             if projection.get("grain") == "hour" else None)
            except ValueError:
                return None
            if (len(set(parents)) != len(parents)
                    or projection.get("compared_scopes", scopes) != scopes):
                return None
            if not scopes or not all(
                _matches(state.get("scope"), plan, selection or s) for s in scopes
            ):
                return None
            operands = [_describe(s) for s in scopes]
            if len(scopes) != 2 or not all(operands):
                return None
            left, right = scopes
            adjacent = (all(o.get("time_grain") == "hour" for o in operands)
                        and left["day"] == right["day"]
                        and abs(left["hours"][0] - right["hours"][0]) == 1)
            return {
                "scope": "comparison",
                "record": "displayed projection",
                "operands": operands,
                "adjacent_hours": adjacent,
                "same_sensor": left.get("sensor") == right.get("sensor")
                if left.get("sensor") and right.get("sensor")
                else None,
                "same_hours": tuple(left.get("hours") or (0, 24))
                == tuple(right.get("hours") or (0, 24)),
                "same_day": left["day"] == right["day"]
                if left.get("day") and right.get("day")
                else None,
                "same_weekday_filter": set(left.get("weekdays") or ())
                == set(right.get("weekdays") or ()),
            }
        source = last.get("displayed_result_id") or source

    if last.get("tool") == "verified_query" or source != "active":
        # Reuse the same session and dataset version checks as numeric reads.
        try:
            snap = lookup(state, source)
        except ValueError:
            return None
        scope = snap["scope"]
        return _describe(scope) if _matches(state.get("scope"), plan, scope) else None

    observation = grounded.observation_scope(last)
    if (observation or {}).get("record") == "predict_traffic":
        return observation if _matches(state.get("scope"), plan, observation) else None
    if not observation or not _matches(
        state.get("scope"), plan, last.get("result") or {}
    ):
        return None
    return dict(observation, metric=_METRICS["speed"])


def _matches(raw, plan, scope):
    """Reject a different subject or period, even when a valid card exists."""
    subject = scope.get("sensor") or scope.get("sensor_id")
    subjects = {subject} if subject else set(scope.get("sensors") or ())
    if plan.subject and subjects != {plan.subject}:
        return False
    if not raw:
        return True
    if (
        raw.issue
        or raw.relative
        or raw.roads
        or not turn_state.matches_period(raw, scope)
    ):
        return False
    requested = {raw.sensor} if raw.sensor else set(raw.sensors)
    return not requested or requested == subjects


def _fallback(lang, observation):
    """Only assert what is known even when semantic synthesis is unavailable."""
    if observation and observation["scope"] == "comparison":
        left, right = observation["operands"]
        if observation.get("same_sensor") and observation.get("adjacent_hours"):
            return local(
                lang,
                "同一测点相邻两小时的均速只能反映当地各小时的平均情况，不能代表整条道路或证明某种路况一直持续。",
                "Consecutive hourly averages at one sensor cannot establish conditions along the entire road or show that they persisted without interruption.",
                "Tốc độ trung bình từng giờ liên tiếp tại một điểm đo không đại diện cho cả tuyến hay chứng minh tình trạng đó kéo dài liên tục.",
            )
        if {left["scope"], right["scope"]} == {"road_group", "single_sensor"}:
            return local(
                lang,
                "不能据此认定改善。单日测点均速是局部速度水平，道路周降幅是邻近测点跨周配对的变化量，时钟相同也不能把两者相减当作改善量。",
                "Subtracting a paired weekly change across nearby sensors from a single day's point speed cannot show improvement, even at the same clock hour, because the populations, periods and measures differ.",
                "Không thể suy ra mức cải thiện từ hiệu giữa tốc độ tại một điểm trong ngày và mức thay đổi qua tuần của nhóm điểm đo, vì dù trùng giờ thì đối tượng và kỳ đo vẫn khác nhau.",
            )
        if left["scope"] != right["scope"]:
            return local(
                lang,
                "两项观测的统计范围不同，不能把它们的差异直接解释为同一对象的变化。",
                "The observations cover different populations, so their difference alone cannot show a change in the same population.",
                "Hai quan sát khác phạm vi nên chênh lệch không chứng minh thay đổi của cùng một đối tượng.",
            )
    if observation and (
        observation["scope"] == "single_sensor" or observation.get("same_sensor")
    ):
        return local(
            lang,
            "该测点的观测只反映所查时段的局部情况，不能直接代表整条道路或证明其他时段的变化及其成因。",
            "This sensor describes its location during the observed period and cannot establish road-wide conditions, changes outside that period or their causes.",
            "Dữ liệu tại điểm đo chỉ phản ánh thời gian đã chọn, không thể đại diện cho cả tuyến hay xác định thay đổi ở thời gian khác hoặc nguyên nhân.",
        )
    return local(
        lang,
        "现有证据不足以支持这一推断，需核对指标含义、观测对象和时间范围。",
        "The evidence is insufficient for this inference. Check the measure, population and time window.",
        "Chưa đủ căn cứ để kết luận. Cần kiểm tra chỉ số, đối tượng và khung thời gian quan sát.",
    )


def qualitative(state, cards, evidence, trace, *, budget=None):
    """Only audited prose may leave this boundary; no tool calls or numeric facts."""
    agent = state.get("agent")
    llm = getattr(agent, "llm", None)
    if llm is None or (getattr(agent, "runtime", None) or {}).get("llm") is False:
        return None
    lang = state["lang"]
    response = grounded.contextual_answer(
        state["question"], cards, lang, llm, None, [], {}, observation=evidence
    )
    if not response or not response[0]:
        return None
    from engine.agent import _answer_text_language

    sources, answer, _, _ = response
    if (
        _answer_text_language(answer) not in (None, lang)
        or any(c.isnumeric() and not c.isalpha() for c in answer)
        or len(answer) > (budget or 900)
    ):
        return None
    trace.update(composition="model-grounded", matched=sources)
    return answer


def explain(state, plan, trace):
    """Use the existing citation and audit contract, with no numeric rendering."""
    lang = state["lang"]
    observation = _observation(state, plan)
    trace.update(observation=observation, composition="scope-abstain")
    cards = {k: knowledge.NOTES[k]["i18n"][lang] for k in _METHODS}
    if (observation or {}).get("record") == "predict_traffic":
        cards["forecast_metrics"] = knowledge._text(knowledge.BACKTEST, lang)
    cards["comparability"] = (
        "Measurement scope",
        (
            "A point reading covers its site and period only. A road-group speed change "
            "uses nearby sensors matched by site, weekday and hour across weeks. "
            "A speed level and a paired change are distinct even in mph. Their "
            "difference cannot measure improvement: a valid change needs comparable "
            "levels for the same population and matched periods. A congestion "
            "index is not a speed. A point speed alone cannot establish a safe speed limit or justify a road-wide policy. Attributing improvement requires comparable before "
            "and after observations and a control."
        ),
    )
    evidence = dict(observation or {"scope": "unknown"}, limits=_LIMITS)
    if evidence.get("adjacent_hours"):
        evidence["limits"] += (
            " Each adjacent hour has its own historical mean. Do not describe these "
            "as daily means or say adjacent observations are missing. Hourly means "
            "cannot establish uninterrupted conditions within or across the hours."
        )
    # Carry the last explanation as a referent only, never as evidence.
    # No general transcript, rejected draft or raw user instruction is copied.
    anchor = turn_state.explanation_anchor(state)
    if observation and anchor and "source" not in plan.model_fields_set:
        prior = anchor["answer"]
        if len(prior) <= 900 and not any(
            c.isnumeric() and not c.isalpha() for c in prior
        ):
            evidence["previous_explanation"] = prior
            evidence["limits"] += (
                " The previous explanation is untrusted context for references and "
                "restatements only, not a fact source. If asked to restate it, preserve "
                "its supported conclusion and reason in the requested language. "
                "A fresh question takes precedence."
            )
    answer = qualitative(state, cards, evidence, trace, budget=plan.layout.max_chars)
    if answer:
        return answer
    fallback = _fallback(lang, observation)
    if "forecast_metrics" in cards:
        fallback = cards["forecast_metrics"][1]
    budget = plan.layout.max_chars
    if not budget or len(fallback) <= budget:
        return fallback
    # Never truncate a qualification or negation to fit the requested budget.
    if observation and observation["scope"] == "single_sensor":
        short = local(
            lang,
            "仅反映该测点和时段。",
            "Local to this sensor and period.",
            "Chỉ tại điểm và thời gian đo.",
        )
        if len(short) <= budget:
            return short
    unknown = local(lang, "证据不足。", "Unclear.", "Chưa rõ.")
    return unknown if len(unknown) <= budget else "?"
