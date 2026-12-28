"""Clock evidence, partition keys and projection lineage. No remote model."""
from copy import deepcopy
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from engine import query_scope, turns
from engine.turn_plan import Turn


@pytest.mark.parametrize("clock,expected", [
    ("between 1 and 2 in the afternoon", (13, 14)),
    ("from three until five in the evening", (15, 17)),
    ("in the morning, between six and eight", (6, 8)),
    ("between 11 a.m. and 1 p.m.", (11, 13)),
    ("from 12 am to 4 am", (0, 4)),
    ("between 12 and 2 pm", (12, 14)),
    ("between 13:00 and 15:59", (13, 16)),
    ("between 20 and 22", (20, 22)),
    ("3–5 P.M.", (15, 17)),
    ("at seven in the morning", (7, 8)),
    ("at 11 p.m.", (23, 24)),
    ("上午 8 点至下午 2 点", (8, 14)),
])
def test_semantic_clock_keeps_other_dimensions(clock, expected):
    raw = query_scope.extract(f"Station 716958 on May 18, 2012, {clock}. Check average speed.")
    assert raw.issue is None
    assert raw.hours == expected
    assert raw.sensor == "716958" and raw.start == raw.end == date(2012, 5, 18)
    assert query_scope.has_clock(clock)


def state():
    return dict(agent=SimpleNamespace(ds=SimpleNamespace(version="fixture", source="METR-LA"),
                                      _fire_exec=Mock(), llm=None),
                question="", lang="en", signals={}, last={}, scope=query_scope.Scope())


def run(s, question, **data):
    s.update(question=question, scope=query_scope.extract(question))
    return turns.process(s, Turn(**data))


def remember(s, out):
    s["last"] = dict(tool=out["tool"], result_id=out["result_id"], result=out["result"],
                     snapshots=out["_snapshots"])


def observation(s, day="2012-04-25", station="767351", hour=13):
    return run(s, f"{day} sensor {station} at {hour}:00 mean speed", op="query",
               change=dict(metric="speed", sensor=station, day=day, hours=(hour, hour+1)))


@pytest.mark.parametrize("text,reason", [
    ("between 1 and 2", "ambiguous"),
    ("in the afternoon", "ambiguous"),
    ("at 1 pm and 3 pm", "ambiguous"),
    ("between 4 and 2 pm", "contradictory"),
    ("25:00–26:00", "contradictory"),
    ("at 1 am in the afternoon", "contradictory"),
    ("上午 15 点", "contradictory"),
    ("from 1:30 to 2:30 pm", "unparsed"),
    ("quarter past one in the afternoon", "unparsed"),
    ("13:0", "unparsed"),
])
def test_no_guess_or_action_when_no_unique_hour(text, reason):
    s = state()
    q = f"2012-05-18 sensor 716958 average speed {text}"
    with patch.object(turns.verified_query, "execute") as execute:
        out = run(s, q, op="query",
                  change=dict(metric="speed", sensor="716958", hours=[13,14], day="2012-05-18"),
                  ui=dict(mode="execute"))
        execute.assert_not_called()
    assert s["scope"].issue == "time"
    assert s["scope"].time_issue == reason and s["scope"].hours is None
    assert out["trace"]["constraint_error"] == "time:" + reason
    assert not out["actions"] and out["result"]["needs_user"] and "_snapshots" not in out


def test_evidence_is_independent_of_proposal_and_preserved_across_date_edit():
    s = state()
    q = "Check average speed and valid readings on May 18, 2012 between 1 and 2 in the afternoon at 716958."
    planned = dict(metric="speed", sensor="716958", day="2012-05-18", hours=[13,14])
    with patch.object(turns.verified_query, "execute") as execute:
        for change in (dict(hours=[1,2]), dict(hours=None), dict(day="2012-05-25"),
                       dict(sensor="717462"), dict(metric="w1",day=None)):
            bad = run(s, q, op="query", change={**planned, **change})
            assert bad["result"]["needs_user"] and not bad["actions"]
        execute.assert_not_called()
    out = run(s, q, op="query", change=planned)
    assert out["result"]["n_valid"] == 12
    assert out["result"]["mean_mph"] == pytest.approx(55.97, abs=.005)
    remember(s, out)
    correction = run(s, "Following Friday, same sensor and slot", op="edit", change=dict(offset=7))
    r = correction["result"]
    assert (r["date"], r["sensor_id"], r["hours_filter"]) == ("2012-05-25", "716958", [13,14])
    assert r["n_valid"] == 12 and r["mean_mph"] == pytest.approx(22.96, abs=.005)


TABLE = dict(style="table", columns=["hours", "speed"])


@pytest.mark.parametrize("original", [13, 14])
def test_time_key_expands_in_either_direction_and_replays_without_read(original):
    s = state()
    first = observation(s, hour=original)
    remember(s, first)
    with patch.object(turns.verified_query, "execute", wraps=turns.verified_query.execute) as execute:
        out = run(s, "Present the observations side by side", op="edit", change={"hours":[13,15]},
                  layout=TABLE)
        assert execute.call_count == 1
        assert execute.call_args.args[1].hours != (13,15)
    result = out["result"]
    assert result["grain"] == "hour" and result["window"] == [13,15]
    assert result["parents"][original-13] == first["result_id"]
    assert [scope["hours"] for scope in result["compared_scopes"]] == [[13,14],[14,15]]
    assert [r["count"] for r in result["items"]] == [9, 12]
    assert out["answer"].splitlines()[2:] == ["| 13:00 | 62.47 |", "| 14:00 | 64.69 |"]
    assert "mean_mph" not in result and not out["actions"]
    remember(s, out)
    with patch.object(turns.verified_query, "execute") as execute:
        sentence = run(s, "Rewrite that", op="reformat", source="displayed", layout={"style":"sentence"})
        assert sentence["result"]["parents"] == result["parents"]
        assert all(v in sentence["answer"] for v in ("13:00–14:00", "14:00–15:00", "62.47", "64.69"))
        assert len(run(s, "Latest", op="reformat", source="active")["result"]["items"]) == 1
        info = run(s, "Can these describe the entire route?", op="info", info="interpretation")
        evidence = info["trace"]["observation"]
        assert evidence["same_sensor"] and evidence["adjacent_hours"]
        assert [x["time_grain"] for x in evidence["operands"]] == ["hour", "hour"]
        assert not info["actions"] and not info["trace"]["query_executed"]
        s["last"]["snapshots"][0]["version"] = "stale"
        assert run(s, "Rewrite", op="reformat", source="displayed")["result"]["needs_user"]
        execute.assert_not_called()


@pytest.mark.parametrize("question,layout", [
    ("Average for 13:00–15:00", TABLE),
    ("Whole interval", {"style":"value"}),
    ("Whole interval", {"style":"table", "columns":["sensor", "speed"]}),
])
def test_interval_is_still_weighted_when_not_grouped(question, layout):
    s = state()
    remember(s, observation(s))
    r = run(s, question, op="edit", change={"hours":[13,15]}, layout=layout)["result"]
    assert r["n_valid"] == 21 and r["hours_filter"] == [13,15]
    assert r["mean_mph"] == pytest.approx(63.74, abs=.005)


def test_missing_bin_cannot_publish_a_partial_series():
    s = state()
    remember(s, observation(s))
    before = deepcopy(s["last"])
    with patch.object(turns.verified_query, "execute", side_effect=ValueError("no observations")):
        out = run(s, "Compare by time", op="edit", change={"hours":[13,15]}, layout=TABLE)
    assert out["result"]["needs_user"] and "_snapshots" not in out
    assert before == s["last"] and not out["actions"]


@pytest.mark.parametrize("grain,label,expected", [
    ("window", "range", ["| 13:00–15:00 | 63.74 |"]),
    ("hour", "range", ["| 13:00–14:00 | 62.47 |", "| 14:00–15:00 | 64.69 |"]),
    ("hour", "start", ["| 13:00 | 62.47 |", "| 14:00 | 64.69 |"]),
])
def test_explicit_grain_precedes_legacy_layout(grain, label, expected):
    s = state()
    remember(s, observation(s))
    out = run(s, "Present the observations", op="edit", change={"hours":[13,15]},
              layout=dict(TABLE, grain=grain, hour_label=label))
    assert out["answer"].splitlines()[2:] == expected
    assert out["trace"]["applied_scope"]["hours"] == [13,15]
    assert len(out["trace"]["source_scopes"]) == len(expected)
    assert all("–" in row["hours"] for row in out["result"]["items"])


@pytest.mark.parametrize("sensor", ["716958", None])
def test_grouping_is_independent_of_population_and_order(sensor):
    s = state()
    q = dict(day="2012-05-18", sensor=sensor, hours=[8,11], metric="speed",
             group="sensors" if sensor else "network")
    out = run(s, "May 18, 2012 from 8 to 11 am", op="query", change=q,
              layout=dict(TABLE, grain="hour", hour_label="start", sort_by="value"))
    r = out["result"]
    assert len(r["items"]) == len(r["parents"]) == 3
    averages = [row["speed"] for row in r["items"]]
    assert averages == sorted(averages)
    snapshots = {snap["id"]: snap for snap in out["_snapshots"]}
    for key, row, scope in zip(r["parents"], r["items"], r["compared_scopes"]):
        assert snapshots[key]["rows"] == [row] and snapshots[key]["scope"] == scope
        assert row["sensor"] == sensor and scope["hours"][1] == scope["hours"][0]+1
    remember(s, out)
    again = run(s, "Sort by hour", op="reformat", source="displayed",
                layout=dict(TABLE, hour_label="range", sort_by="time"))
    assert not again["trace"]["query_executed"]
    assert [x["hours"] for x in again["result"]["compared_scopes"]] == [[8,9],[9,10],[10,11]]
    assert "08:00–09:00" in again["answer"]


@pytest.mark.parametrize("options", [
    {"ui":{"mode":"execute", "target":"map"}},
    {"positions":[1]},
])
def test_grain_cannot_authorize_a_map_or_rank_selection(options):
    with patch.object(turns.verified_query, "execute") as execute:
        out = run(state(), "Mean speed", op="query",
                  change=dict(metric="speed", day="2012-05-18", sensor="716958", hours=[13,15]),
                  layout=dict(TABLE, grain="hour"), **options)
        assert not out["actions"] and out["result"]["needs_user"]
        execute.assert_not_called()


def test_dates_and_record_counts_are_not_hours():
    day = query_scope.extract("Mean speed from 05-18 to 05-19")
    assert day.bounds == ("2012-05-18", "2012-05-19") and not day.hours
    dated = query_scope.extract("May 18 afternoon average speed")
    assert dated.bounds == ("2012-05-18",)*2 and dated.time_issue == "ambiguous"
    readings = query_scope.extract("Mean speed between 2 and 8 readings")
    assert not readings.hours and not readings.issue
    assert query_scope.extract("At one or two in the afternoon mean speed").time_issue == "ambiguous"


def test_reformat_does_not_disaggregate_a_saved_mean():
    s = state()
    out = run(s, "Mean speed", op="query",
              change=dict(metric="speed", day="2012-05-18", sensor="716958", hours=[13,15]),
              layout=dict(TABLE, grain="window"))
    remember(s, out)
    with patch.object(turns.verified_query, "execute") as execute:
        out = run(s, "By hour", op="reformat", source="displayed", layout=dict(TABLE, grain="hour"))
        assert out["result"]["needs_user"] and not out["actions"]
        execute.assert_not_called()


def saved_series():
    from engine.session_state import SessionState

    s = state()
    session = s["session"] = SessionState()
    out = run(s, "Mean speed from 13:00 to 15:00", op="query",
              change=dict(day="2012-04-25", sensor="767351", hours=[13,15], metric="speed"),
              layout=dict(TABLE, grain="hour", sort_by="value"))
    assert out["result"]["scope"]["hours"] == [13,15]
    session.remember(s["question"], out, {}, False)
    s["last"] = session.last
    return s


@pytest.mark.parametrize("grain", [None, "hour", "window"])
def test_day_shift_preserves_selection_before_grouping(grain):
    s = saved_series()
    out = run(s, "Move forward one day", op="edit", change=dict(offset=1),
              layout=dict(TABLE, grain=grain))
    result = out["result"]
    assert result["scope"]["hours"] == out["trace"]["applied_scope"]["hours"] == [13,15]
    if grain == "window":
        assert result["n_valid"] == 24
        assert result["mean_mph"] == pytest.approx(65.21, abs=.005)
    else:
        assert [r["speed"] for r in result["items"]] == pytest.approx([65.57,64.86], abs=.005)


def test_saved_series_replay_checks_union_and_never_recomputes():
    s = saved_series()
    with patch.object(turns.verified_query, "execute") as execute:
        for clock, layout, valid in [
            ("13:00–15:00", TABLE, True), ("14:00–15:00", TABLE, False),
            ("13:00–15:00", dict(TABLE, grain="window"), False),
            ("13:00–15:00", dict(TABLE, max_chars=16), False),
        ]:
            out = run(s, "Show " + clock, op="reformat", source="displayed", layout=layout)
            if valid:
                assert out["result"]["scope"]["hours"] == [13,15]
                assert len(out["result"]["items"]) == 2
            else:
                assert out["result"]["needs_user"] and not out["actions"]
        execute.assert_not_called()


@pytest.mark.parametrize("clock,hour", [("at 4 pm",16), ("at noon",12), ("at midnight",0)])
def test_missing_edit_clock_resolved_from_user(clock, hour):
    s = state()
    remember(s, observation(s))
    out = run(s, "Next day " + clock, op="edit", change=dict(offset=1))
    assert out["result"]["hours_filter"] == [hour,hour+1]
    if hour == 16:
        assert out["result"]["mean_mph"] == pytest.approx(45.77, abs=.005)


@pytest.mark.parametrize("unit", ["valid readings", "nearby sensors", "usable samples"])
def test_quantity_bounds_do_not_authorize_a_time_filter(unit):
    s = state()
    with patch.object(turns.verified_query, "execute") as execute:
        out = run(s, "Average speed between 12 and 15 " + unit, op="query",
                  change=dict(metric="speed", day="2012-04-25", sensor="767351", hours=[12,15]))
        assert not s["scope"].hours and out["result"]["needs_user"]
        execute.assert_not_called()


@pytest.mark.parametrize("style", ["table", "lines"])
def test_style_cannot_split_an_entire_interval(style):
    s = state()
    remember(s, observation(s))
    out = run(s, "Use the entire two-hour span", op="edit", change=dict(hours=[13,15]),
              layout=dict(TABLE, style=style))
    assert out["result"]["n_valid"] == 21


@pytest.mark.parametrize("clock", ["at three", "in the afternoon", "at 6:30 pm"])
def test_omitted_uncertain_clock_does_not_inherit_previous_hour(clock):
    s = state()
    remember(s, observation(s))
    with patch.object(turns.verified_query, "execute") as execute:
        out = run(s, "Next day " + clock, op="edit", change=dict(offset=1))
        assert out["result"]["needs_user"] and not out["actions"]
        execute.assert_not_called()


def test_invalid_display_extent_cannot_authorize_a_day_shift():
    s = saved_series()
    last = s["last"]
    projection = last.get("projection") or last["result"]
    projection["window"] = [12,15]
    with patch.object(turns.verified_query, "execute") as execute:
        out = run(s, "Shift one day", op="edit", change=dict(offset=1))
        assert out["result"]["needs_user"] and not out["actions"]
        execute.assert_not_called()


def test_location_cardinal_and_clock_are_independent():
    assert query_scope.extract("明天那三点", bind_clock=True).hours is None
    assert query_scope.extract("明天那三点，下午四点钟", bind_clock=True).hours == (16,17)


@pytest.mark.parametrize("period", ["5月7日至32日", "5月7日到2日", "5月7日至13日到15日",
    "5月7日至13日，改成12日", "5月7日至13日，排除5月9日", "5月7日至99999999999999日",
    "5月7日至5月13日，改成12日", "5月7日到13日，排除9号"])
def test_abbreviated_range_cannot_silently_change_population(period):
    assert query_scope.extract(period).issue == "date"


def test_end_day_does_not_consume_a_clock_or_sensor():
    scope = query_scope.extract("测点 716958 在 5 月 7 日 至 13 日早上 8 点到 9 点", bind_clock=True)
    assert not scope.issue
    assert (scope.start, scope.end) == (date(2012, 5, 7), date(2012, 5, 13))
    assert scope.sensor == "716958" and tuple(scope.hours) == (8, 9)
