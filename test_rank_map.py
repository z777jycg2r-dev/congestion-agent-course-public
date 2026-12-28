"""Regression examples with simulated model plans. Not an independent holdout."""
from unittest.mock import Mock, patch

import pytest
from engine.adapters import from_metr_la
from engine.agent import TrafficAgent
from engine import action_plan, intent_planner

FAST = "能给我最不拥堵一天的地图吗"
SLOW = "换成最堵的一天看看"


def plan(order, **kwargs):
    return dict(intent_type="query_tool", tool="dashboard_stats", confidence=.99,
                params=dict(metric="day_rank", select_n=1, output="map", order=order, **kwargs))


@pytest.fixture(scope="module")
def agent():
    model = Mock()
    # The real graph accepts a typed plan. Unknown envelopes must not
    # initiate an unplanned road lookup on a failed model turn.
    model.chat_json.return_value = dict(intent_type="query_tool", tool="dashboard_stats",
                                        params={"metric": "daily"}, confidence=.99)
    return TrafficAgent(from_metr_la("data/METR-LA.h5"), llm=model)


def test_rank_then_reverse(agent):
    guessed = dict(intent_type="query_tool", tool="visualize_map", params={}, confidence=.99)
    with patch.object(intent_planner, "build_plan",
                      side_effect=[guessed, plan("desc"), guessed, plan("asc")]) as planner:
        for question, date, speed, coverage in [
            (FAST, "2012-05-28", 64.3161, .9684),
            (SLOW, "2012-06-01", 54.1463, .5665),
        ]:
            out = agent.answer(question)
            assert out["result"]["kind"] == "daily_speed_map"
            top, = out["result"]["ranked_days"]
            assert top["date"] == out["trace"]["map_date"] == date
            assert (top["mean"], top["coverage"]) == (speed, coverage)
        assert planner.call_count == 4
        # Unified architecture supplies recent history on every turn. The old
        # empty-history assertion tested the context bypass removed on 2026-12-22.
        history = planner.call_args.kwargs["history"]
        assert [item["role"] for item in history] == ["user", "assistant"]
        assert history[0]["content"] == FAST


def test_replay_boundary():
    context = {"result_id": "old"}
    assert not action_plan.should_handle("现在把最拥堵的一天标出来", context)
    assert action_plan.should_handle("把刚才的结果标出来", context)


@pytest.mark.parametrize("bad", [plan("asc"), plan("desc", date="2012-05-07"),
                                 plan("desc", date_from="2012-03-01"),
                                 plan("desc", sensor_id="761599")])
def test_invalid_plan(agent, bad):
    validated, error = intent_planner.validate_plan(bad, agent.tool_catalog, {"question": FAST})
    assert error and not validated


def test_range(agent):
    question = "2012-05-01到2012-05-10最堵的一天地图"
    good = plan("asc", date_from="2012-05-01", date_to="2012-05-10")
    assert intent_planner.validate_plan(plan("asc"), agent.tool_catalog, {"question": question})[1]
    validated, error = intent_planner.validate_plan(good, agent.tool_catalog, {"question": question})
    assert not error
    result = agent._ranked_day_map(question, validated["params"])
    assert "2012-05-01" <= result["trace"]["map_date"] <= "2012-05-10"


def test_history_vs_live(agent):
    with patch.object(intent_planner, "build_plan", return_value=plan("asc")):
        assert agent.answer("现在把最拥堵的一天标出来")["trace"]["map_date"] == "2012-06-01"
        assert agent.answer("现在洛杉矶哪里堵")["result"]["kind"] == "realtime_unavailable"


def test_model_enabled_state_machine(agent):
    with patch.object(agent, "_model_judge", side_effect=AssertionError("unexpected replanning")):
        def ask(q, sid="road"):
            return agent.answer(q, session_id=sid)["result"]
        assert "101" in ask("洛杉矶101附近哪里比较慢")["road_search"]["choices"]
        assert ask("101")["road_search"]["road"] == "101"
        assert ask("给我看某一天动态拥堵地图", "other")["pending_map"]
        assert ask("5月13日", "other")["sensors"] == 207
        result = ask("2012-05-13")
        assert result["road"] == "101" and result["sensors"] == 3
        assert ask("那5月14日呢")["road"] == "101"


def test_dates_do_not_depend_on_model(agent):
    with patch.object(agent, "_model_judge", side_effect=AssertionError("unexpected model request")):
        for q, day, sensor in (
            ("2012年5月12号哪条路最堵", "2012-05-12", "718090"),
            ("2012年5月12号拥堵地图", "2012-05-12", "718090"),
            ("2012年5月13号最堵的传感器", "2012-05-13", "718045"),
        ):
            r = agent.answer(q, session_id="calendar")["result"]
            assert r["date"] == day and r["matches"][0]["sensor_id"] == sensor


def test_weekly_layer_cannot_claim_calendar_day(agent):
    guessed = dict(intent_type="query_tool", tool="visualize_map", params={"hour":17}, confidence=.99)
    validated, error = intent_planner.validate_plan(
        guessed, agent.tool_catalog, {"question":"2012年5月12号拥堵地图"})
    assert not validated and error["code"] == "dated_map_required"


def test_road_metric_against_raw_hdf(agent):
    import h5py
    import numpy as np
    from engine import hourly_speed
    with h5py.File(agent.ds.meta["file"]) as source:
        group = source[agent.ds.meta["h5_group"]]
        days = group["axis1"][:].astype("datetime64[" + agent.ds.meta["time_unit"] + "]").astype("datetime64[D]")
        raw = group["block0_values"][:][days == np.datetime64("2012-05-12")]
        ids = [v.decode() if isinstance(v, bytes) else str(v) for v in group["block0_items"][:]]
    means = {}
    for label, members in hourly_speed.road_groups().items():
        sample = raw[:, [i for i, sid in enumerate(ids) if sid in members]]
        valid = sample[np.isfinite(sample) & (sample > 0)]
        if valid.size:
            means[label] = (valid.mean(dtype=np.float64), valid.size)
    winner = agent.answer("2012年5月12号哪条路最堵")["result"]["road_daily_min"]
    assert winner["label"] == min(means, key=means.get)
    mean, n = means[winner["label"]]
    assert winner["mean_mph"] == pytest.approx(mean) and winner["n_valid"] == n
