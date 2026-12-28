"""Offline conversations through TrafficAgent. Only the planner is scripted."""

from unittest.mock import Mock

import h5py
import numpy as np
import pytest

from engine.adapters import from_metr_la
from engine.agent import TrafficAgent
from engine.turn_plan import Turn
from engine.visualizations import attach

DATA = "data/METR-LA.h5"
MINIMUM = "这个测点哪个小时平均车速最低？"


@pytest.fixture(scope="module")
def dataset():
    return from_metr_la(DATA)


@pytest.fixture
def ask(dataset, monkeypatch):
    monkeypatch.delenv("SESSION_DB", raising=False)
    monkeypatch.setenv("UNIFIED_GRAPH", "1")
    monkeypatch.setenv("TCA_VISUALIZATIONS", "1")
    model = Mock(spec=["chat_json"])
    agent = TrafficAgent(dataset, llm=model)

    def invoke(question, *, tool=None, params=None, action_context=None, **plan):
        if tool:
            assert not plan
            proposal = {
                "intent_type": "query_tool",
                "tool": tool,
                "params": params or {},
                "confidence": 0.99,
            }
        else:
            turn = Turn.model_validate(plan)
            proposal = {"turn": turn.model_dump(mode="json", exclude_unset=True)}
        model.chat_json.return_value = proposal
        out = agent.answer(
            question, lang="zh", lang_mode="manual", action_context=action_context
        )
        assert not out.get("actions")
        return out

    return invoke


def daily_rank(ask, day, *, limit=3, hours=None):
    change = {
        "metric": "speed",
        "group": "sensors",
        "order": "asc",
        "day": day,
        "limit": limit,
    }
    when = day
    if hours:
        change["hours"] = hours
        when += f" {hours[0]:02}:00–{hours[1]:02}:00"
    what = "哪个测点平均车速最低" if limit == 1 else "平均车速最低的三个测点是哪些"
    out = ask(f"{when}，{what}？", op="query", change=change)
    result = out["result"]
    assert result.get("kind") == "verified_view", out["answer"]
    assert len(result["items"]) == limit
    assert result["scope"]["group"] == "sensors" and not result["scope"]["sensor"]
    return result["items"]


def pick(ask, rows, rank):
    quote = f"第{rank}名"
    out = ask(f"只看{quote}。", op="read", positions=[rank], selection_quote=quote)
    row = rows[rank - 1]
    assert out["result"].get("items") == [row], out["answer"]
    assert row["sensor"] in out["answer"]
    assert not out["trace"]["query_executed"]
    return row


def raw_extreme(day, sensor, hours, stat):
    """Independently pool the archive's valid five-minute readings by hour."""
    with h5py.File(DATA, "r") as archive:
        group = archive["df"]
        dates = group["axis1"][:].astype("datetime64[ns]").astype("datetime64[D]")
        values = group["block0_values"][dates == np.datetime64(day)]
        if sensor is not None:
            column = group["block0_items"][:].astype(str).tolist().index(sensor)
            values = values[:, column]
    candidates = []
    for hour in range(*(hours or (0, 24))):
        samples = values[hour * 12 : (hour + 1) * 12]
        valid = samples[np.isfinite(samples) & (samples > 0)]
        if valid.size:
            candidates.append((valid.mean(), hour, valid.size))
    return (min if stat == "min" else max)(candidates)


def check_hour(out, day, sensor, hours=None, *, stat="min"):
    speed, hour, count = raw_extreme(day, sensor, hours, stat)
    interval = f"{hour:02}:00–{hour + 1:02}:00"
    result = out["result"]
    assert result.get("items"), (
        f"Expected {day} {sensor or 'network'} {interval}, {speed:.2f} mph, n={count}. "
        f"Got {out['answer']} ({out['trace'].get('constraint_error')})"
    )
    (row,) = result["items"]
    assert (row["sensor"], row["day"], row["hours"]) == (sensor, day, interval)
    assert row["count"] == count
    assert row["speed"] == pytest.approx(speed)
    assert interval in out["answer"] and f"{speed:.2f}" in out["answer"]
    if sensor:
        assert sensor in out["answer"]


def check_clarification(out):
    assert out["result"].get("needs_user"), out["answer"]
    assert not out["trace"]["query_executed"]
    assert not out["result"].get("items")


def test_read_one_rank_then_find_its_slowest_hour(ask):
    day = "2012-03-15"
    rows = daily_rank(ask, day)
    chosen = pick(ask, rows, 2)
    assert chosen["sensor"] == "717458"
    out = ask(MINIMUM, op="hours", stat="min")
    check_hour(out, day, chosen["sensor"])


def test_only_winner_is_already_unambiguous(ask):
    day = "2012-06-16"
    (winner,) = daily_rank(ask, day, limit=1)
    assert winner["sensor"] == "764853"
    # This hour has only ten valid readings, even though the nominal count is 12.
    out = ask("该测点当天哪个小时平均车速最低？", op="hours", stat="min")
    check_hour(out, day, winner["sensor"])


@pytest.mark.parametrize("network", [False, True], ids=["selected", "network"])
def test_preserve_window_when_resolving_population(ask, network):
    day, hours = "2012-06-19", [11, 15]
    chosen = pick(ask, daily_rank(ask, day, hours=hours), 2)
    assert chosen["sensor"] == "717458"
    # The two minima are 12:00 and 14:00. Both all-day minima lie outside the window.
    subject = "换成全网" if network else "还是这个测点"
    out = ask(f"时段不变，{subject}，哪个小时平均车速最低？", op="hours", stat="min")
    check_hour(out, day, None if network else chosen["sensor"], hours)
    if network:
        assert chosen["sensor"] not in out["answer"]


@pytest.mark.parametrize("subset", [False, True], ids=["top-three", "two-selected"])
def test_no_guess_from_multiple_rows_and_ranking_still_readable(ask, subset):
    rows = daily_rank(ask, "2012-06-15")
    if subset:
        selected = ask(
            "只看第2名和第3名。",
            op="read",
            positions=[2, 3],
            selection_quote="第2名和第3名",
        )
        assert selected["result"]["items"] == rows[1:]
    out = ask(MINIMUM, op="hours", stat="min")
    check_clarification(out)
    pick(ask, rows, 3)


def test_explicit_network_can_follow_a_single_winner(ask):
    day = "2012-06-13"
    (winner,) = daily_rank(ask, day, limit=1)
    out = ask("换成全网，当天哪个小时平均车速最低？", op="hours", stat="min")
    check_hour(out, day, None)
    assert winner["sensor"] not in out["answer"]


def test_switch_from_named_sensor_to_network_after_hourly_answer(ask):
    day, hours = "2012-06-19", [11, 15]
    ask(
        "2012-06-19 11:00–15:00 测点717458平均车速是多少？",
        op="query",
        change={"metric": "speed", "sensor": "717458", "day": day, "hours": hours},
    )
    point = ask(MINIMUM, op="hours", stat="min")
    check_hour(point, day, "717458", hours)
    network = ask("时段不变，换成全网，哪个小时平均车速最低？", op="hours", stat="min")
    check_hour(network, day, None, hours)


def test_network_hourly_mean_pools_all_valid_samples(ask):
    day, hours = "2012-06-19", [11, 15]
    ask(
        "2012-06-19 11:00–15:00 全网平均车速是多少？",
        op="query",
        change={"metric": "speed", "group": "network", "day": day, "hours": hours},
    )
    network = ask("同一时段内，全网哪个小时平均车速最低？", op="hours", stat="min")
    check_hour(network, day, None, hours)


def test_one_hour_ranking_does_not_authorize_an_all_day_search(ask):
    rows = daily_rank(ask, "2012-06-19", hours=[11, 12])
    pick(ask, rows, 2)
    out = ask(
        "只在刚才的时段内，这个测点哪个小时平均车速最低？", op="hours", stat="min"
    )
    assert out["result"].get("needs_user"), out["answer"]
    assert not out["result"].get("items")


@pytest.mark.parametrize("positions", [[1], [4]], ids=["first", "undisplayed"])
def test_planner_cannot_guess_a_rank_for_an_ambiguous_reference(ask, positions):
    daily_rank(ask, "2012-03-15")
    check_clarification(ask(MINIMUM, op="hours", stat="min", positions=positions))


@pytest.mark.parametrize(
    "extra", [{"positions": [1]}, {"subject": "771667"}], ids=["rank", "sensor"]
)
def test_planner_cannot_silently_replace_the_selected_sensor(ask, extra):
    day = "2012-03-15"
    chosen = pick(ask, daily_rank(ask, day), 2)
    out = ask(MINIMUM, op="hours", stat="min", **extra)
    if out["result"].get("needs_user"):
        check_clarification(out)
    else:
        check_hour(out, day, chosen["sensor"])


@pytest.mark.parametrize("planned", [3, 1], ids=["grounded", "conflicting"])
def test_explicit_change_of_rank_must_match_the_question(ask, planned):
    day = "2012-03-15"
    rows = daily_rank(ask, day)
    pick(ask, rows, 2)
    out = ask(
        "第3名哪个小时平均车速最低？",
        op="hours",
        stat="min",
        positions=[planned],
        selection_quote="第3名",
    )
    if planned != 3 and out["result"].get("needs_user"):
        check_clarification(out)
    else:
        check_hour(out, day, rows[2]["sensor"])


def test_negated_network_does_not_expand_population(ask):
    day = "2012-03-15"
    chosen = pick(ask, daily_rank(ask, day), 2)
    out = ask("不要全网，只看这个测点，哪个小时平均车速最低？", op="hours", stat="min")
    check_hour(out, day, chosen["sensor"])


def test_today_cannot_be_answered_with_the_old_historical_day(ask):
    pick(ask, daily_rank(ask, "2012-03-15"), 2)
    out = ask("这个测点今天哪个小时平均车速最低？", op="hours", stat="min")
    assert not out["trace"]["query_executed"], out["answer"]
    assert not out["result"].get("items")


def test_network_mean_has_no_single_station_to_refer_to(ask):
    out = ask(
        "2012-06-19 全网平均车速是多少？",
        op="query",
        change={"metric": "speed", "day": "2012-06-19", "group": "network"},
    )
    assert out["result"]["scope"]["group"] == "network"
    check_clarification(ask(MINIMUM, op="hours", stat="min"))


def test_two_station_comparison_has_no_unique_subject(ask):
    sensors = ["717458", "717462"]
    for sensor in sensors:
        ask(
            f"2012-06-19 测点{sensor}平均车速是多少？",
            op="query",
            change={"metric": "speed", "day": "2012-06-19", "sensor": sensor},
        )
    both = ask(
        "比较这两个测点的平均车速", op="compare", source="previous", other="active"
    )
    assert [r["sensor"] for r in both["result"]["items"]] == sensors
    check_clarification(ask(MINIMUM, op="hours", stat="min"))


@pytest.mark.parametrize("tool", ["predict_traffic", "dashboard_stats"])
def test_unrelated_result_does_not_reactivate_old_sensor(ask, tool):
    pick(ask, daily_rank(ask, "2012-03-15"), 2)
    if tool == "predict_traffic":
        new = ask(
            "717462 未来15分钟预测误差是多少？",
            tool=tool,
            params={"road_id": "717462", "horizon_min": 15, "view": "forecast_metrics"},
        )
    else:
        new = ask(
            "按全天均速最低列出排名前三的日期。",
            tool=tool,
            params={"metric": "day_rank", "select_n": 3, "order": "asc"},
        )
    assert new["tool"] == tool and not new["result"].get("needs_user")
    check_clarification(ask(MINIMUM, op="hours", stat="min"))


def test_older_displayed_rank_cannot_turn_into_a_newer_network_mean(ask):
    day = "2012-03-15"
    rows = daily_rank(ask, day)
    newer = ask(
        "2012-06-19 全网平均车速是多少？",
        op="query",
        change={"metric": "speed", "day": "2012-06-19", "group": "network"},
    )
    assert newer["result"]["scope"]["group"] == "network"
    read = ask(
        "回到最开始的测点排名，只看第3名。",
        op="read",
        source="first",
        positions=[3],
        selection_quote="第3名",
    )
    assert read["result"]["items"] == [rows[2]]
    out = ask(MINIMUM, op="hours", stat="min")
    if out["result"].get("needs_user"):
        check_clarification(out)
    else:
        check_hour(out, day, rows[2]["sensor"])


def test_legacy_peak_tool_honors_selection_and_window(ask):
    day, hours = "2012-06-19", [11, 15]
    chosen = pick(ask, daily_rank(ask, day, hours=hours), 2)
    check_hour(ask(MINIMUM, tool="analyze_time_slots"), day, chosen["sensor"], hours)


@pytest.mark.parametrize(
    "question,tool,params,stat",
    [
        (MINIMUM, "dashboard_stats", {"metric": "hourly"}, "min"),
        ("这个测点哪个小时平均车速最高？", "analyze_time_slots", {}, "max"),
    ],
    ids=["dashboard-scope", "peak-direction"],
)
def test_legacy_routes_cannot_change_scope_or_direction(
    ask, question, tool, params, stat
):
    day = "2012-03-15"
    chosen = pick(ask, daily_rank(ask, day), 2)
    out = ask(question, tool=tool, params=params)
    if out["result"].get("needs_user"):
        check_clarification(out)
    else:
        check_hour(out, day, chosen["sensor"], stat=stat)


def test_invalid_reference_cannot_fall_back_to_unfiltered_peak_tool(ask):
    pick(ask, daily_rank(ask, "2012-03-15"), 2)
    out = ask(
        MINIMUM, tool="analyze_time_slots", action_context={"invalid_reference": True}
    )
    check_clarification(out)


def chart(out, dataset, kind):
    """Use the same publication path as the web response."""
    payload = {"result_id": out.get("result_id")}
    attach(payload, out, dataset, {})
    assert payload.get("visualizations"), (out["answer"], payload.get("viz_status"))
    (view,) = payload["visualizations"]
    assert view["kind"] == kind
    return view


def profile(ask, dataset, ranking, rank):
    selected = pick(ask, ranking["result"]["items"], rank)
    out = ask(
        "这个测点本周最堵和比上周增幅最大的分别是哪个小时？",
        op="read",
        view="weekly_profile",
    )
    assert out["result"].get("items") == [selected], out["answer"]
    assert selected["sensor"] in out["answer"]
    view = chart(out, dataset, "weekly_profile")
    assert view["source"]["result_ids"] == [ranking["result_id"]]
    assert view["scope"]["entity_id"] == view["summary"]["sensor"] == selected["sensor"]
    return out["answer"], view


def weekly_ranking(ask):
    ranking = ask(
        "W1 拥堵指数最高的三个测点是哪些？",
        op="query",
        view="weekly_rank",
        change={"metric": "w1", "limit": 3},
    )
    assert len(ranking["result"]["items"]) == 3
    return ranking["result"]["items"]


def test_weekly_profile_requires_a_single_subject(ask):
    weekly_ranking(ask)
    out = ask("这个测点本周最堵是哪个小时？", op="read", view="weekly_profile")
    check_clarification(out)


@pytest.mark.parametrize(
    "extra", [{"subjects": ["717804"]}, {"extreme": "max"}], ids=["subjects", "extreme"]
)
def test_weekly_profile_cannot_replace_the_chosen_row(ask, dataset, extra):
    chosen = pick(ask, weekly_ranking(ask), 2)
    out = ask("这个测点本周最堵是哪个小时？", op="read", view="weekly_profile", **extra)
    if out["result"].get("needs_user"):
        check_clarification(out)
    else:
        view = chart(out, dataset, "weekly_profile")
        assert view["summary"]["sensor"] == chosen["sensor"]
        assert chosen["sensor"] in out["answer"]


def test_weekly_index_cannot_answer_a_speed_question(ask):
    pick(ask, weekly_ranking(ask), 2)
    out = ask("这个测点哪个小时的平均车速最高？", op="hours", stat="max")
    check_clarification(out)


@pytest.mark.parametrize(
    "question,metric,sensor,peak,level,increase,delta,pairs",
    [
        (
            "W1 拥堵指数最高的三个测点是哪些？",
            "w1",
            "717462",
            16,
            7.55657,
            19,
            2.98589,
            671,
        ),
        (
            "按周拥堵指数增幅给出前三名。",
            "delta",
            "716958",
            9,
            7.05257,
            17,
            2.84154,
            672,
        ),
    ],
    ids=["w1-incomplete", "delta-complete"],
)
def test_weekly_profile_distinguishes_peak_from_largest_increase(
    ask, dataset, question, metric, sensor, peak, level, increase, delta, pairs
):
    ranking = ask(
        question, op="query", view="weekly_rank", change={"metric": metric, "limit": 3}
    )
    answer, view = profile(ask, dataset, ranking, 2)
    summary = view["summary"]
    assert view["scope"]["metric"] == metric
    assert summary["sensor"] == sensor
    assert (summary["pairs"], summary["expected"]) == (pairs, 672)
    assert (summary["peak_hour"], summary["largest_increase_hour"]) == (peak, increase)
    hourly = view["datasets"]["hourly"]
    assert [r["hour"] for r in hourly] == list(range(24))
    assert sum(r["pairs"] for r in hourly) == pairs
    # Reference values from matching the two weeks' 15-minute scores by weekday and time.
    for hour, key, value in [(peak, "w1", level), (increase, "delta", delta)]:
        assert hourly[hour][key] == pytest.approx(value, abs=5e-6)
        interval = f"{hour:02}:00–{hour + 1:02}:00"
        assert any(
            interval in line and f"{value:.5f}" in line for line in answer.splitlines()
        )


def test_weekend_profile_then_audit_missing_pair_in_same_window(ask, dataset):
    ranking = ask(
        "周末 08:00–13:00，W1 指数最高的三个测点是哪些？",
        op="query",
        view="weekly_rank",
        change={"metric": "w1", "weekdays": [5, 6], "hours": [8, 13], "limit": 3},
    )
    _, view = profile(ask, dataset, ranking, 2)
    summary = view["summary"]
    assert summary["sensor"] == "717462"
    assert (summary["peak_hour"], summary["largest_increase_hour"]) == (12, 12)
    assert (summary["pairs"], summary["expected"]) == (39, 40)
    assert summary["w1"] == pytest.approx(4.49571795)
    assert [(r["hour"], r["pairs"]) for r in view["datasets"]["hourly"]] == [
        (8, 8),
        (9, 7),
        (10, 8),
        (11, 8),
        (12, 8),
    ]
    audit = ask(
        "这个测点缺了哪些配对？",
        op="explain",
        focus="missing_slots",
        view="score_pairs",
    )
    assert "717462" in audit["answer"] and "2012-05-05 09:45" in audit["answer"]
    pairs = chart(audit, dataset, "score_pairs")
    assert pairs["scope"] == view["scope"]
    slots = pairs["datasets"]["slots"]
    assert len(slots) == 40
    (missing,) = [r for r in slots if r["delta"] is None]
    assert (missing["date0"], missing["date1"], missing["slot"]) == (
        "2012-05-05",
        "2012-05-12",
        39,
    )
    assert missing["w0"] is None and missing["w1"] is not None
