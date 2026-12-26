"""Regression tests with fixed tool state, no external credentials."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine import auxiliary, query_scope, turn_view, verified_query
from engine.turn_plan import Change, Layout, UI
from engine.turns import target


def test_null_options_and_explicit_filter_removal():
    q = Change(
        day="2012-05-12", metric="speed", group="network", order=None, limit=None
    ).resolve()
    assert q.limit == 1 and q.order == "desc"
    base = dict(q.model_dump(mode="json"), hours=[8, 9], order="asc")
    assert Change(order=None).resolve(base).order == "asc"
    assert Change(hours=None).resolve(base).hours is None


def test_typed_calendar_patch():
    state = dict(
        scope=query_scope.extract("换成4月，其他不变"),
        question="换成4月，其他不变",
        last=dict(
            tool="dashboard_stats",
            result=dict(
                ranked_days=[{}] * 3,
                order="asc",
                date_from="2012-05-01",
                date_to="2012-05-31",
                select_n=3,
            ),
        ),
    )
    patch = dict(op="edit", change=dict(date_from="2012-04-01", date_to="2012-04-30"))
    plan = auxiliary.ranking_edit(state, patch)
    assert plan["params"] == dict(
        metric="day_rank",
        date_from="2012-04-01",
        date_to="2012-04-30",
        order="asc",
        select_n=3,
    )
    patch["change"]["date_to"] = "2012-04-29"
    assert auxiliary.ranking_edit(state, patch) is None


def test_network_map_does_not_invent_site():
    scope = dict(
        metric="speed", group="network", day="2012-05-12", hours=None, sensor=None
    )
    ui = UI(mode="execute")
    action = target(ui, dict(scope=scope), [1])
    assert action["date"] == scope["day"] and "sensor_id" not in action
    with pytest.raises(ValueError):
        target(ui, dict(scope=dict(scope, hours=[7, 9])), [1])


def test_hourly_profile_is_weighted():
    scope = dict(
        metric="speed", group="network", day="2012-05-13", hours=None, sensor=None
    )
    hi, lo = verified_query.hourly(scope, "spread")
    assert hi["hours"] == "09:00–10:00"
    assert hi["speed"] - lo["speed"] == pytest.approx(10.1632, abs=0.00005)


def test_bad_narrative_keeps_both_values_in_one_sentence():
    llm = Mock()
    llm.chat_json.return_value = {"sentence": "@A@ @B@ 99 mph"}
    state = dict(agent=SimpleNamespace(llm=llm), lang="zh", question="给司机一句话")
    base = dict(day="2012-05-11", sensor="764949")
    rows = [
        dict(base, speed=59.78, hours="08:00–09:00"),
        dict(base, speed=28.49, hours="17:00–18:00"),
    ]
    sentence = turn_view.narrative(
        state, rows, [{}, {}], "speed", Layout(style="sentence")
    )
    assert all(t in sentence for t in ("59.78", "28.49"))
    assert (
        sentence.count("。") == 1 and " / " not in sentence and "99 mph" not in sentence
    )


@pytest.mark.parametrize(
    "lang,label", [("zh", "拥堵指数"), ("en", "congestion index"), ("vi", "ùn tắc")]
)
def test_comparison_preserves_metric(lang, label):
    scopes = [
        dict(metric="w1", weekdays=d, hours=[17, 18]) for d in [list(range(5)), [5, 6]]
    ]
    rows = [dict(sensor="717462", w1=8.236), dict(sensor="717804", w1=7.900)]
    out = turn_view.narrative(
        dict(lang=lang), rows, scopes, "w1", Layout(style="sentence")
    )
    assert all(
        term in out
        for term in (label, "W1", "8.236", "7.900", "717462", "717804", "17:00")
    )
    assert "mph" not in out and "均速" not in out


@pytest.mark.parametrize(
    "request_text, expected",
    [
        ("改成一句英文。", "en"),
        ("请用两行越南语", "vi"),
        ("改成3段中文", "zh"),
        ("为什么上次给了一句英文？", "zh"),
        ("先别换成英文。", "zh"),
    ],
)
def test_reply_language_is_not_a_saved_switch(request_text, expected):
    from engine.agent import _resolve_answer_lang, language_switch

    assert _resolve_answer_lang(request_text, "zh", "manual")[0] == expected
    assert language_switch(request_text) is None


def test_projection_and_latest_source_are_independent():
    from engine.turn_plan import Turn
    from engine.turns import process

    ds = SimpleNamespace(version="test", source="METR-LA")
    scope = dict(
        metric="speed",
        day="2012-05-11",
        sensor="764949",
        group="sensors",
        weekdays=[],
        complete_pairs=False,
    )
    snaps = []
    for ref, start, speed in [("am", 8, 59.78), ("pm", 17, 28.49)]:
        row = dict(
            sensor="764949",
            day=scope["day"],
            hours=f"{start:02}:00–{start + 1:02}:00",
            speed=speed,
        )
        snaps.append(
            dict(
                id=ref,
                scope=dict(scope, hours=[start, start + 1]),
                rows=[row],
                selected=[1],
                cohort=1,
                version=ds.version,
                dataset=ds.source,
            )
        )
    state = dict(
        agent=SimpleNamespace(ds=ds),
        scope=query_scope.Scope(),
        question="重排",
        lang="zh",
        last=dict(
            snapshots=snaps,
            projection=dict(parents=["am", "pm"], items=[s["rows"][0] for s in snaps]),
        ),
    )
    for ref, count in [("displayed", 2), ("active", 1)]:
        d = process(
            state, Turn(op="reformat", source=ref, layout=Layout(style="table"))
        )
        assert len(d["result"]["items"]) == len(d["result"]["parents"]) == count
        assert ("59.78" in d["answer"]) == (count == 2)
        assert "28.49" in d["answer"] and not d["actions"]
    with pytest.raises(ValueError):
        Turn(op="ui", source="displayed", ui=UI(mode="execute"))


def test_table_has_precedence_over_an_optional_separator():
    layout = Layout(
        style="table",
        columns=["sensor", "delta"],
        labels=["传感器编号", "周恶化"],
        separator=" · ",
    )
    rows = [dict(sensor="716958", delta=0.4493), dict(sensor="717804", delta=0.2706)]
    assert turn_view.project(rows, "delta", layout, "zh").splitlines() == [
        "| 传感器编号 | 周恶化 |",
        "| --- | --- |",
        "| 716958 | +0.4493 |",
        "| 717804 | +0.2706 |",
    ]
    lines = Layout(style="lines", columns=["sensor", "delta"], separator=" = ")
    assert turn_view.project(rows, "delta", lines, "zh").splitlines() == [
        "716958 = +0.4493",
        "717804 = +0.2706",
    ]


@pytest.fixture
def road_card():
    return dict(
        tool="daily_slowest_sensor",
        result_id="winner",
        snapshots=[],
        result=dict(
            available=True,
            road="101",
            date="2012-05-13",
            source="METR-LA",
            mean_mph=45.55902777777778,
            evidence=dict(sensor_id="764858", hour=13),
            matches=[dict(sensor_id="764858", hour=13, samples=12)],
            _trace=dict(
                tool="daily_slowest_sensor",
                query_executed=True,
                data_source="METR-LA",
                data_version="v1",
                unit="mph",
                grain="sensor,hour",
            ),
        ),
    )


def test_edit_road_result_after_map(road_card):
    from engine.turns import bind_checkpoint, process
    from engine.turn_plan import Turn

    ds = SimpleNamespace(source="METR-LA", version="v1")
    agent = SimpleNamespace(ds=ds, _fire_exec=Mock())
    last = bind_checkpoint(road_card, ds)
    assert not road_card["snapshots"]
    assert bind_checkpoint(last, ds) == last
    q = "那凌晨0点呢"
    state = dict(
        agent=agent,
        lang="zh",
        last=last,
        signals={},
        question=q,
        scope=query_scope.extract(q).follow(q, last["result"]),
    )
    out = process(state, Turn(op="edit", change=Change(hours=(0, 1))))
    assert out["trace"]["query_executed"] and not out["actions"]
    (row,) = out["result"]["items"]
    assert (row["day"], row["sensor"], row["hours"]) == (
        "2012-05-13",
        "764858",
        "00:00–01:00",
    )
    assert row["speed"] == pytest.approx(65.27546296296296)
    assert out["_snapshots"][0]["id"] == "winner"
    assert out["_snapshots"][0]["rows"][0]["speed"] == 45.55902777777778
    agent._fire_exec.assert_called_once()


@pytest.mark.parametrize(
    "fault", ["tie", "hour", "version", "empty", "missing_id", "origin"]
)
def test_invalid_road_card_cannot_reactivate_old_sensor(road_card, fault):
    from engine.turns import bind_checkpoint

    ds = SimpleNamespace(source="METR-LA", version="v1")
    road_card["snapshots"] = [dict(id="unrelated")]
    res = road_card["result"]
    if fault == "tie":
        res["matches"].append(dict(sensor_id="771667", hour=13, samples=12))
    elif fault == "hour":
        res["evidence"]["hour"] = 12
    elif fault == "version":
        ds.version = "v2"
    elif fault == "empty":
        res["matches"][0]["samples"] = 0
    elif fault == "missing_id":
        road_card.pop("result_id")
    else:
        res["_trace"]["query_executed"] = False
    assert not bind_checkpoint(road_card, ds)["snapshots"]
