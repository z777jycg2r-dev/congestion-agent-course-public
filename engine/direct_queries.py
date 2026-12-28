"""Ordered direct handlers. A miss transfers control to the general planner."""

import os
import re
from engine import evidence, hourly_speed, knowledge, observations, road_search, day_constraints
from engine.speed_metrics import Metric, SpeedPlan


def _record(agent, question, out):
    if out and out["trace"].get("query_executed"):
        agent._fire_exec(out["result"], out["tool"], question)
    return out


def dated_site_match(question):
    """One explicit date, one site extremum. Preserve restricted queries for planning."""
    dates = list(road_search._DATE_IN_QUERY.finditer(question))
    if len(dates) != 1:
        return None
    subject = road_search._DATE_IN_QUERY.sub("", question).strip(" ，。？?!")
    site = r"(?:哪一?条路|哪一?个(?:传感器|监测点)|传感器|监测点)"
    extreme = r"(?:最堵|最拥堵|最慢|速度最低)"
    if not re.fullmatch(rf"(?:请问|查一下)?(?:当天)?(?:{site}{extreme}|{extreme}的?{site})", subject):
        return None
    return dates[0], subject


def _dated_site(agent, question, signals, lang):
    parsed = dated_site_match(question)
    if not parsed:
        return None
    match, subject = parsed
    day = road_search._date_string(match, agent.ds.meta["raw_time_range"])
    out = SpeedPlan(Metric.SLOWEST, day, show_map=False).run(agent.ds, lang)
    if "条路" in subject and out["result"].get("available"):
        winner = evidence.slowest_road_label(day, hourly_speed.road_groups())
        if winner:
            out["result"]["road_daily_min"] = winner
            out["trace"]["road_metric"] = "SUM(total)/SUM(n) by nearest road label"
            out["answer"] = (f"{day} 按最近道路标签汇总，日均速度最低的是 {winner['label']}，"
                             f"{winner['mean_mph']:.2f} mph（{winner['n_valid']} 条有效读数）。"
                             "标签按地理邻近分配，不能确认整条道路的拥堵程度。另按全网单点小时均速比较，"
                             + out["answer"])
    return out


def resolve(agent, question, signals, lang, road_context, safe_only=False, boundary_only=False):
    last = agent._last_get()
    # A server checkpoint takes precedence over stale browser state.
    draft = last.get("road_search") or road_context
    if agent.ds.source == "METR-LA" and "chicago_query" not in agent.tool_catalog:
        guard = _la_scope(agent, question, signals, lang, last, draft, boundary_only=boundary_only)
        if guard:
            return guard
    if agent.ds.source == "METR-LA":
        from engine import query_scope
        context = getattr(getattr(agent, "_local", None), "action_context", None)
        scope = query_scope.extract(question)
        if scope.mean and last.get("tool") == "weekly_diagnosis":
            scope = scope.bind_population(question, last, context, agent._history())
        if scope.sensor_reference and not scope.sensor:
            return query_scope.sensor_clarification(scope, lang)
    if boundary_only:
        return None
    # Explicit offline mode uses the same calendar and observation constraints.
    # A failed or required model must never trigger this path.
    if (agent.ds.source == "METR-LA" and not safe_only and not agent._llm_enabled()
            and os.getenv("REQUIRE_MODEL") != "1" and not draft):
        scope = scope.follow(question, last.get("result"))
        if last and not last.get("pending_day") and not scope.issue:
            from engine import dialogue
            scope = dialogue.resolve(dict(plan={}, question=question, scope=scope, last=last, signals=signals))
        proposal = scope.resolve_plan({"intent_type": "query_tool"}, question, signals)
        if proposal.get("tool") == "dashboard_stats":
            bound = scope.bind(proposal)
            issue = scope.problem(bound)
            if issue:
                return query_scope.clarification(issue, lang)
            if scope.mean:
                return scope.profile(agent, question, lang)
            params = dict(bound["params"], weekdays=scope.weekdays, question=question)
            if params.get("output") == "map":
                return agent._ranked_day_map(question, params) or query_scope.clarification("filter", lang)
            result = agent.execute("dashboard_stats", params)
            if result.get("error"):
                return query_scope.clarification("filter", lang)
            agent._fire_exec(result, "dashboard_stats", question)
            return dict(tool="dashboard_stats", params=params, via="deterministic",
                        synth_via="deterministic", answer=agent._dashboard_answer(question, result),
                        result=agent._trim("dashboard_stats", result),
                        trace=dict(result.get("_trace") or {}, query_executed=True))
    observation = dated_observation(agent, question, signals, lang)
    if observation:
        return observation
    if safe_only:
        return bound_observation(agent, question, signals, lang, last, draft)
    note = knowledge.answer(
        question, lang=lang, last=last, llm=agent.llm if agent._llm_enabled() else None
    )
    if note:
        if last.get("road_search"):
            note["result"]["road_search"] = last["road_search"]
        if last.get("pending_day"):
            note["result"]["pending_day"] = last["pending_day"]
        return note
    if agent.ds.source == "METR-LA" and not draft:
        observed = observations.resolve(agent, question, signals, lang)
        if observed:
            return _record(agent, question, observed)
    # These handlers already record their own tool execution when applicable.
    for handler in (
        agent._answer_example_week,
        agent._date_existence_answer,
        agent._invalid_road_id_answer,
        agent._answer_day_rank_desc,
        agent._answer_heatmap_request,
    ):
        out = handler(question, lang)
        if out:
            return out
    out = road_search.respond(agent, question, draft, lang)
    return _record(agent, question, out)


def dated_observation(agent, question, signals, lang):
    # Resolve exact dated observations before any planner can substitute the
    # weekly hour-only map. The same typed tools run in both model modes.
    if agent.ds.source == "METR-LA" and not signals.get("hard_refusal"):
        dated_map = agent._answer_map_date_scope(question, lang)
        if dated_map:
            return dated_map
        site = _dated_site(agent, question, signals, lang)
        if site:
            return _record(agent, question, site)
        day = agent.sensor_hour_date(question, signals)
        if day:
            out = SpeedPlan(Metric.SLOWEST, day, show_map=bool(signals.get("map"))).run(
                agent.ds, lang)
            return _record(agent, question, out)
    return None


def bound_observation(agent, question, signals, lang, last, draft):
    """Resolve a named road or an outstanding observation slot, never a leaderboard."""
    # Resolution of named road candidates and outstanding slots belongs to
    # RoadFlow. Free-form questions still pass to the model planner.
    if not day_constraints.explicit_day_order(question):
        road = road_search.respond(agent, question, draft, lang)
        if road:
            return _record(agent, question, road)
        if not draft and (last.get("pending_day") or (last.get("result") or {}).get("date")):
            return _record(agent, question, observations.resolve(agent, question, signals, lang))
    return None


def recover(agent, question, signals, lang, state):
    """A failed planner can resume a typed observation or report a hard boundary.

    No default-period ranking or generic map matching. A server-owned pending
    date may still be filled, but it cannot authorize browser navigation.
    """
    last = agent._last_get() or {}
    draft = last.get("road_search")
    boundary = resolve(agent, question, signals, lang, draft, safe_only=True, boundary_only=True)
    if boundary:
        return boundary
    scope = state["scope"]
    if scope.hours or scope.problem({"tool": None}) or signals.get("hard_refusal"):
        return None
    if not draft and last.get("pending_map"):
        return _pending_map(agent, question, lang)
    if not day_constraints.explicit_day_order(question):
        observation = dated_observation(agent, question, signals, lang)
        if observation:
            return observation
    return bound_observation(agent, question, signals, lang, last, draft)


def _pending_map(agent, question, lang):
    parsed = road_search.date_reply(question)
    if not parsed:
        return None
    day = road_search._date_string(parsed, agent.ds.meta["raw_time_range"])
    return agent._observed_map(question, day, lang)


def _la_scope(agent, question, signals, lang, last, draft, *, boundary_only=False):
    """Keep scope and dated playback independent of the language-model service."""
    first, end = [v[:10] for v in agent.ds.meta["raw_time_range"]]
    q = re.sub(r"\s+", "", question).rstrip("。?？!")

    def boundary(kind, zh, en, vi, **extra):
        answer = {"zh": zh, "en": en, "vi": vi}.get(lang, zh)
        trace = dict(tool="capability", via="scope-guard", query_executed=False)
        result = dict(
            kind=kind,
            query_executed=False,
            supported_instead=[f"METR-LA · {first} – {end} · mph"],
            **extra,
        )
        return dict(
            answer=answer,
            tool="capability",
            via="scope-guard",
            trace=trace,
            result=result,
            synth_via="deterministic",
        )

    if re.search(
        r"哪些城市|哪个城市|支持什么城市|什么城市的数据|有哪些地区|which cities|what cities|thành phố nào",
        question,
        re.I,
    ):
        return boundary(
            "la_scope",
            f"当前仅提供洛杉矶 METR-LA 历史观测，单日地图覆盖 {first} 至 {end}。周度对比使用固定抽样窗口。",
            f"Los Angeles only. Historical METR-LA observations from {first} to {end}.",
            f"Chỉ có dữ liệu lịch sử Los Angeles từ {first} đến {end}.",
        )
    # "现在" may modify the act of showing a historical ranking.
    state_question = question
    if day_constraints.explicit_day_order(q) and day_constraints.requests_map(q):
        state_question = question.replace("现在", "")
    if signals.get("realtime") or (
        not road_search._DATE_IN_QUERY.search(q)
        and re.search(
            "当前|现在|实时|今天|此刻|right now|live traffic|hiện tại", state_question, re.I
        )
        and re.search(
            "哪里堵|哪里慢|堵不堵|路况|拥堵|车速|交通|traffic|speed|giao thông",
            question,
            re.I,
        )
    ):
        return boundary(
            "realtime_unavailable",
            f"本站没有实时路况。可查询 {first} 至 {end} 的洛杉矶历史观测。",
            f"No live traffic. Historical data cover {first} to {end}.",
            f"Không có dữ liệu trực tiếp. Dữ liệu lịch sử từ {first} đến {end}.",
        )
    missing = agent._missing_data_answer(question, signals)
    if missing:
        missing["result"]["kind"] = "missing_observations"
        return missing
    if "预测" in q and re.search(
        "边界后|超出.*范围|数据结束后|最后一天之后|截止日后", q
    ):
        return boundary(
            "forecast_boundary",
            f"洛杉矶历史观测截至 {end}。超出观测范围后没有实测数据可验证，也没有接入未来路况服务。",
            f"Observations end on {end}. No future traffic service is connected.",
            f"Dữ liệu kết thúc vào {end}. Không có dịch vụ dự báo tương lai.",
        )
    if not boundary_only and not draft and last.get("pending_map") and road_search.date_reply(q):
        out = _pending_map(agent, q, lang)
        if not out["result"]["available"]:
            return boundary(
                "intent_clarify",
                f"请输入 {first} 至 {end} 的有效地图日期。",
                f"Choose {first} to {end}.",
                f"Chọn từ {first} đến {end}.",
                pending_map=True,
                needs_user=True,
            )
        return out
    if (
        not draft
        and re.search("地图|map|bản đồ", question, re.I)
        and re.search(
            "某日|某一天|某天|单日|一天的|动态|逐小时|回放|single day|one day|một ngày",
            question,
            re.I,
        )
        and not re.search(
            r"热力|附近|高速|\d|预测|实时|对比|周|区间|freeway|heatmap", q, re.I
        )
        # 2026-12-21 架构诊断 A1：用户说「最不拥堵一天的地图/最堵一天的地图」时，
        # 日期已由排名规则唯一定义（最不堵=均速最高日），不是"某一天"的模糊指代，
        # 不该追问具体日期。这类句子交给 dashboard_stats(day_rank) 规则链处理。
        and not re.search(r"最不?拥堵|最不?堵|最畅通|排名|第一名|最拥堵|最慢", q, re.I)
        and not road_search.query_choices(q)
    ):
        return boundary(
            "intent_clarify",
            f"要回放哪一天的洛杉矶速度地图？请选择 {first} 至 {end} 的日期。",
            f"Which date should the map replay? Choose {first} to {end}.",
            f"Bạn muốn xem bản đồ ngày nào từ {first} đến {end}?",
            pending_map=True,
            needs_user=True,
        )
    if boundary_only:
        return None
    if re.fullmatch(
        r"(?:请问)?(?:哪条路(?:这周|本周)|W1比W0哪条路)恶化最严重", q, re.I
    ):
        tool = "compare_periods"
        result = agent.execute(tool, {})
        trace = result.get("_trace") or {}
        trace.update(tool=tool, query_executed=True, via="historical-windows")
        out = dict(
            tool=tool,
            answer=agent._format_basic(question, tool, result),
            trace=trace,
            via="historical-windows",
            result=agent._trim(tool, result),
            synth_via="deterministic",
        )
        if lang != "zh":
            from engine.result_tools import summary
            out["answer"] = summary(out, lang, "brief", question) or out["answer"]
        agent._fire_exec(result, tool, question)
        return out
    return None
