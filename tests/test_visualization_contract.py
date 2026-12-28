"""Regression tests across the trust, calculation and presentation boundaries."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import pytest

from engine import visualizations as viz
from engine.road_state import Window
from engine.evidence_scope import audit
from engine.turn_plan import RoadPlan, Turn
from engine.paragraphs import paragraphs
from engine.visualizations import schema


def test_preference_does_not_grant_action():
    plan = Turn.model_validate(dict(op="read", view="weekly_profile", positions=[1]))
    assert plan.ui.mode == "none" and not plan.change.model_fields_set
    for value in ("javascript:alert(1)", {}, "map", "X" * 5000):
        with pytest.raises(ValueError):
            Turn.model_validate(dict(op="read", view=value))


def test_zero_is_not_missing():
    r = Window((20, 24)).calculate()
    r["road_context"] = {
        "names": [item["name"] for item in r["ranking"]],
        "hours": [20, 24],
    }
    plan = RoadPlan(
        mode="follow", operation="audit", include_dates=["2012-06-23"], ranks=[1, 2]
    )
    initial, _ = audit(r, plan, "zh")
    assert [row["pairs"] for row in initial["items"]] == [2, 4]
    r["road_context"]["audit"] = initial["scope"]
    changed, text = audit(
        r, RoadPlan(mode="follow", operation="audit", hours=[23, 24]), "zh"
    )
    assert [
        (row["pairs"], row["expected_pairs"], row["drop"]) for row in changed["items"]
    ] == [(0, 2, None), (0, 4, None)]
    assert "2012-06-16 → 2012-06-23" in text
    assert initial["scope"]["hours"] == [20, 24]
    assert [row["name"] for row in initial["items"]] == [
        row["name"] for row in changed["items"]
    ]


def test_paragraphs_keep_claims_and_markup():
    sentence = "同一测点的有效读数必须同时满足条件，才能报告该小时的变化。"
    text = "**依据。** " + sentence * 10 + "[来源](/knowledge?lang=zh#measures)"
    formatted = paragraphs(text, "zh")
    assert formatted.count("\n\n") >= 2
    assert formatted.replace("\n", "") == text
    assert "**依据。**" in formatted
    for prefix in ("| ", "- ", "1. ", "~~~"):
        assert paragraphs(prefix + text, "zh") == prefix + text
    en = "Average loss was 0.194 mph. " * 11
    assert paragraphs(en, "en").replace("\n", "") == en
    assert "0.194 mph" in paragraphs(en, "en")


def test_isolated_reference_and_invalid_payloads():
    ds = SimpleNamespace(source="METR-LA")

    def session(i):
        uid = str(i)
        sensor = str(700000 + i)
        record = dict(
            session_id=uid,
            revision=viz.revision(),
            subjects=[sensor],
            result_id=uid,
            tool="verified_query",
            result={"scope": {"metric": "delta"}},
        )
        req = dict(action="locate", value=sensor, ref=uid, revision=viz.revision())
        assert viz.drill(req, uid, record, ds, "en") == dict(sensor=sensor)
        for request, sid, entry in [
            (req, "outsider", record),
            (req, uid, None),
            (dict(req, value="999999"), uid, record),
            (dict(req, sql="1"), uid, record),
            (dict(req, revision="old"), uid, record),
            (dict(req, ref="bad"), uid, record),
        ]:
            with pytest.raises(ValueError):
                viz.drill(request, sid, entry, ds, "zh")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(session, range(12)))


def test_closed_schema_and_fail_open_text(monkeypatch):
    for row in (
        {"tooltip": "x"},
        {"text": "<script>"},
        {"source": "https://example.com"},
        {"hour": 24},
        {"hours": [12, 3]},
    ):
        with pytest.raises(ValueError):
            schema.validate(row)
    with pytest.raises(KeyError):
        schema.publish({"kind": "unknown"}, ["r"])

    def broken(*_):
        raise RuntimeError("sensitive detail")

    monkeypatch.setattr(viz, "_project", broken)
    original = dict(answer="retained", result_id="test")
    for source, enabled in [("other", "1"), ("METR-LA", "0"), ("METR-LA", "1")]:
        payload = original.copy()
        monkeypatch.setenv("TCA_VISUALIZATIONS", enabled)
        viz.attach(payload, {}, SimpleNamespace(source=source), {})
        assert payload["answer"] == "retained" and "visualizations" not in payload
        assert ("viz_status" in payload) == (source == "METR-LA" and enabled == "1")
        assert "sensitive" not in str(payload)


def test_weekly_rank_presentation_requires_semantic_order():
    from engine.turn_plan import Request

    plan = {
        "turn": {
            "op": "query",
            "view": "weekly_rank",
            "change": {"metric": "delta", "limit": 3},
            "layout": {"sort_by": "sensor"},
        }
    }
    normal = Request(task="data").bind(plan, "show the largest changes")
    assert not normal["turn"]["layout"].get("sort_by")
    ordered = Request(task="data", sort_by="sensor").bind(
        plan, "then sort by sensor id"
    )
    assert ordered["turn"]["layout"]["sort_by"] == "sensor"


def test_secondary_sort_checked_after_repair():
    from engine.turns import bound_layout

    plan = Turn(
        op="query",
        change={"metric": "delta", "limit": 2},
        layout={"sort_by": "sensor", "sort_quote": "sort by id"},
    )
    assert not bound_layout(plan, "rank top two", "delta").layout.sort_by
    assert (
        bound_layout(plan, "rank top two then sort by id", "delta").layout.sort_by
        == "sensor"
    )
    assert bound_layout(plan, "rank", "w1").layout.sort_by is None


def test_presentation_only_delta_keeps_projection():
    from engine.turns import presentation_plan

    plan = Turn(op="edit", view="none", layout={"style":"table"})
    assert presentation_plan(plan).op == "reformat"
    for change in ({"hours":None}, {"weekdays":[]}, {"complete_pairs":False}):
        edited = Turn(op="edit", change=change, layout={"style":"table"})
        assert presentation_plan(edited).op == "edit"


def test_short_rewrite_does_not_accept_length_only_decrease(monkeypatch):
    from engine import road_answer as ra

    monkeypatch.setattr(ra, "_check", lambda *a: None)
    drafts = iter(["仍然很长" * 30, "证据不足，先核实路况。"])
    client = SimpleNamespace(chat=lambda *a, **kw: next(drafts))
    rules = SimpleNamespace(form="text", chars=None, fields=[], lines=None, sentences=1)
    trace = {}
    result = ra._condense(client,"一段很长的描述" * 60, rules, "zh", {}, [], trace)
    assert result == "证据不足，先核实路况。"
    assert trace["compression"] == "validated"


@pytest.mark.parametrize("form,lang", [("table","vi"), ("normal","zh"), ("text","en")])
def test_audit_renders_both_observed_speeds_and_same_pairs(form, lang):
    r = Window((8, 9)).calculate()
    r["road_context"] = {"names": [item["name"] for item in r["ranking"]], "hours": [8, 9]}
    plan = RoadPlan(mode="follow", operation="audit", include_dates=["2012-06-27"],
                    names=["Glendale Freeway"], delivery={"form":form})
    result, text = audit(r, plan, lang)
    row = result["items"][0]
    assert row["pairs"] > 0 and f"{row['pairs']}/{row['expected_pairs']}" in text
    assert all(f"{row[key]:.4f}" in text for key in ("previous", "current", "drop"))
    assert text.startswith("|") == (form == "table")
