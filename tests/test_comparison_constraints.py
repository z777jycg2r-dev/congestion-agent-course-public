"""Offline operand and evidence boundary regressions."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from engine import query_scope, turns
from engine.turn_plan import Query, Turn


@pytest.fixture
def pair():
    def card(key, hour, value):
        scope = Query(
            metric="speed", day="2012-05-06", sensor="700001", hours=(hour, hour + 1)
        ).model_dump(mode="json")
        row = {
            "day": scope["day"],
            "hours": f"{hour}:00–{hour + 1}:00",
            "sensor": scope["sensor"],
            "speed": value,
        }
        return {
            "id": key,
            "scope": scope,
            "version": "v",
            "dataset": "METR-LA",
            "rows": [row],
            "cohort": 1,
            "selected": [1],
        }

    cards = [card("a", 10, 42.25), card("b", 13, 48.75)]
    return {
        "agent": SimpleNamespace(
            ds=SimpleNamespace(version="v", source="METR-LA"), llm=None
        ),
        "lang": "zh",
        "signals": {},
        "question": "比较两个时段",
        "scope": query_scope.Scope(),
        "last": {"tool": "verified_query", "result_id": "b", "snapshots": cards},
    }


def run(state, question, op="info", **kw):
    state.update(question=question, scope=query_scope.extract(question))
    if op == "info":
        kw["info"] = "interpretation"
    return turns.process(state, Turn(op=op, **kw))


@pytest.mark.parametrize("op", ["compare", "gap", "subtract"])
@pytest.mark.parametrize(
    "question",
    [
        "2012年5月7日这两个时段的均速差多少？",
        "测点700002两个时段的平均速度差多少？",
        "限定在13点到14点比较",
        "周一的均速差多少？",
        "9点的读数相差多少？",
    ],
)
def test_explicit_constraints_on_both_operands(pair, op, question):
    before = deepcopy(pair["last"])
    out = run(pair, question, op, other="previous")
    assert out["result"]["needs_user"] and not out["actions"]
    assert not out["trace"]["query_executed"] and pair["last"] == before


def test_valid_scope_and_one_wrong_operand(pair):
    def diff():
        return run(
            pair,
            "测点700001两个时段的均速差多少？",
            "subtract",
            other="previous",
            layout={"style": "value", "digits": 2},
        )

    assert diff()["answer"] == "6.50"
    first = pair["last"]["snapshots"][0]
    first["scope"]["sensor"] = first["rows"][0]["sensor"] = "700002"
    assert diff()["result"]["needs_user"]
    out = run(pair, "700001 和 700002 相差多少？", "gap", other="previous")
    assert out["trace"]["verified_projection"] and not out["trace"]["query_executed"]
    assert "6.5000" in out["answer"]


def test_same_snapshot_and_derived_day(pair):
    with patch.object(turns.verified_query, "execute") as execute:
        out = run(pair, "测点700003和前一天对比", "compare", compare_offset=-1)
        assert out["result"]["needs_user"]
        execute.assert_not_called()
    card = pair["last"]["snapshots"][-1]
    card["scope"].update(sensor=None, limit=2)
    card["rows"].append(dict(card["rows"][0], sensor="700002"))
    card["cohort"] = 2
    assert run(pair, "5月7日相差多少？", "gap", positions=[1, 2])["result"][
        "needs_user"
    ]


def test_weekday_and_singleton(pair):
    scope = pair["last"]["snapshots"][-1]["scope"]
    scope.update(sensor=None, sensors=["700001"])
    assert run(pair, "周一的观测可以外推吗？")["trace"]["observation"] is None
    assert (
        run(pair, "周日测点700001的观测可以外推吗？")["trace"]["observation"]["scope"]
        == "single_sensor"
    )


def test_comparison_evidence(pair):
    pair["last"]["snapshots"][0]["scope"].update(sensor=None, group="network")
    pair["last"]["projection"] = {"parents": ["a", "b"]}
    obs = run(pair, "两项观测能说明什么？")["trace"]["observation"]
    assert [x["scope"] for x in obs["operands"]] == [
        "network_aggregate",
        "single_sensor",
    ]
    assert all("speed" in x["metric"] for x in obs["operands"])
    assert obs["same_day"] and not obs["same_hours"]
    assert all(x not in str(obs) for x in ("700001", "42.25", "48.75", "2012-05-06"))


@pytest.mark.parametrize("lang", ["zh", "en", "vi"])
@pytest.mark.parametrize("budget", [1, 12, 35])
def test_fallback_budget(pair, lang, budget):
    pair["lang"] = lang
    out = run(pair, "能外推吗？", layout={"max_chars": budget})
    assert 0 < len(out["answer"]) <= budget
