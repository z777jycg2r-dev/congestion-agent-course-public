"""Offline checks at the decision → presentation boundary. No live planner."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from engine import road_answer, road_decision, road_delivery
from engine.query_scope import Scope
from engine.turn_plan import Delivery


def render(*, last=None, lang="zh", draft=None, **changes):
    llm = Mock()
    llm.chat_json.return_value = {}
    if draft is None:
        llm.chat.side_effect = TimeoutError()
    else:
        llm.chat.return_value = draft
    agent = SimpleNamespace(
        llm=llm,
        ds=SimpleNamespace(source="METR-LA", version="test"),
        _local=SimpleNamespace(action_context={}),
        _fire_exec=Mock(),
    )
    plan = {"mode": "follow" if last else "latest", **changes}
    history = [{"role": "assistant", "content": last["answer"]}] if last else []
    state = {
        "agent": agent,
        "validated": {"road": plan},
        "scope": Scope(),
        "last": last or {},
        "signals": {},
        "question": "",
        "lang": lang,
        "history": history,
    }
    out = road_decision.decide(state)["output"]
    state["output"] = out
    if out["result"]["kind"] == "road_week":
        out = road_answer.compose(state, out)
    assert not out["actions"]
    return out, llm


def assert_table(text, count):
    lines = text.splitlines()
    assert len(lines) == count + 2
    assert all(line.startswith("|") and line.endswith("|") for line in lines)
    assert len({line.count("|") for line in lines}) == 1
    assert "---" in lines[1]


@pytest.mark.parametrize("lang", ["zh", "en", "vi"])
def test_table_only_uses_verified_active_window(lang):
    initial, _ = render(weekdays=list(range(5)), sections=["ranking", "hours"])
    out, llm = render(
        last=initial,
        lang=lang,
        operation="inspect",
        sections=["ranking", "hours"],
        delivery={"form": "table"},
    )
    assert not out["trace"]["query_executed"]
    assert out["trace"]["composition"] == "verified_table"
    assert out["trace"]["delivery_form"] == "table"
    assert initial["result"]["road_context"]["delivery"] == {}
    assert out["result"]["items"] == initial["result"]["items"]
    assert_table(out["answer"], 2)
    for line, row in zip(
        out["answer"].splitlines()[2:], initial["result"]["items"], strict=True
    ):
        p = row["peak"]
        for field in (
            row["name"],
            f"{row['pairs']}/{row['expected_pairs']}",
            f"{row['drop']:.2f}",
            f"{p['hour']:02d}:00",
            f"{p['days_down']}/{p['days_total']}",
        ):
            assert field in line
    llm.chat.assert_not_called()
    llm.chat_json.assert_not_called()


def test_failed_table_cannot_replay_narrative_or_expand_fields():
    out, _ = render(
        sections=["ranking", "explain"],
        draft="This is only a preface.",
        delivery={"form": "table", "fields": ["current", "road"], "lines": 2},
    )
    assert out["trace"]["writer_errors"]
    assert_table(out["answer"], 2)
    assert out["answer"].splitlines()[0] == "| 本周均速 | 道路 |"
    assert all(line.count("|") == 3 for line in out["answer"].splitlines())


def test_no_previous_report_or_date_heading_after_explanation_failure():
    first, _ = render(sections=["ranking", "hours"])
    for draft in (None, first["answer"], first["answer"].splitlines()[0]):
        out, _ = render(
            last=first,
            sections=["explain"],
            operation="inspect",
            delivery={"form": "text", "sentences": 1},
            draft=draft,
        )
        assert out["answer"] and "2012-" not in out["answer"]
        assert len(out["answer"]) < 80
        assert out["trace"]["composition"] == "verified_fallback"


def test_coverage_is_projected_without_a_draft():
    out, llm = render(
        view="road_coverage", sections=["explain"], ranks=[1], delivery={"form": "text"}
    )
    assert "994/1344" in out["answer"] and "74.0%" in out["answer"]
    llm.chat.assert_not_called()


def test_fields_independent_of_peak_eligibility():
    out, _ = render(
        hours=[1, 5],
        limit=1,
        sections=["ranking", "hours"],
        delivery={"form": "table", "fields": ["road", "window_drop", "peak_time"]},
    )
    assert_table(out["answer"], 1)
    assert out["answer"].endswith("mph | — |")


def test_failures_do_not_discard_table_only():
    for request in (
        {"hours": [2, 8], "sections": ["ranking"]},
        {"mode": "unsupported", "reason": "time"},
        {"sections": ["explain"], "draft": "unverified"},
    ):
        out, _ = render(delivery={"form": "table"}, **request)
        assert_table(out["answer"], 1)


def test_hours_and_ordinals_do_not_grant_arbitrary_counts():
    book = {
        "selected": [],
        "window": {"hours": [8, 11], "delivery": {"lines": 3}},
        "calendar": [["2012-06-20", "2012-06-27"]],
    }
    for text in ("1. Inspect\n2. Record", "08:00–11:00", "10:00–11:00", "2012-06-27"):
        assert not road_answer._check(text, Delivery(), book, [])
    for text in (
        "3 vehicles",
        "1. Check 2 vehicles",
        "08:00–11:00, 8 samples",
        "07:00–08:00",
        "11:00–12:00",
        "10:30",
        "2012-06-21",
        "27 samples",
        "1. Inspect\n12. Record",
    ):
        assert road_answer._check(text, Delivery(), book, []), text


def test_table_row_count_is_a_real_constraint():
    draft = "| Road |\n|---|\n| Hill |"
    assert road_answer._check(draft, Delivery(form="table", lines=2), {}, [])
    assert not road_answer._check(draft, Delivery(form="table", lines=1), {}, [])


@pytest.mark.parametrize("lang,hours,rank,window,peak", [
    ("vi", [17, 19], 2, "Mức giảm trung bình toàn khung giờ", "Mức giảm lớn nhất trong một giờ"),
    ("en", [9, 13], 1, "Mean drop over the full window", "Largest hourly drop"),
    ("zh", [14, 20], 2, "全时段均速降幅", "最大小时降幅"),
])
def test_one_road_two_grains_then_table(lang, hours, rank, window, peak):
    first, _ = render(hours=hours, ranks=[rank], sections=["ranking"])
    row, = first["result"]["items"]
    read = dict(lang=lang, names=[row["name"]], purpose="rank", operation="inspect",
                sections=["ranking", "hours"])
    short, llm = render(last=first, delivery=dict(form="text", lines=2), **read)
    llm.chat.assert_not_called()
    a, b = f"{row['drop']:.2f} mph", f"{row['peak']['drop']:.2f} mph"
    assert short["answer"].splitlines() == [f"{window} {a}", f"{peak} {b}"]
    tab, llm = render(last=short, delivery=dict(form="table"), **read)
    llm.chat.assert_not_called()
    assert_table(tab["answer"], 2)
    assert tab["answer"].splitlines()[2:] == [f"| {window} | {a} |", f"| {peak} | {b} |"]
    for out in (short, tab):
        assert out["trace"]["delivery_fields"] == ["window_drop", "peak_drop"]
        assert not out["trace"]["query_executed"]
        assert out["result"]["items"] == [row]
        assert out["result"]["road_context"]["hours"] == hours
    assert first["result"]["road_context"]["delivery"] == {}


@pytest.mark.parametrize("form,lines", [("line", 1), ("table", 1), ("table", 2)])
def test_requested_measure_order_and_row_count(form, lines):
    fields = ["peak_drop", "window_drop"]
    out, _ = render(hours=[9, 13], ranks=[2], sections=["ranking", "hours"], purpose="rank",
                    delivery=dict(form=form, lines=lines, fields=fields))
    row, = out["result"]["items"]
    text = out["answer"]
    a, b = f"{row['peak']['drop']:.2f} mph", f"{row['drop']:.2f} mph"
    if form == "table":
        assert_table(text, lines)
    else:
        assert len(text.splitlines()) == 1
    assert text.count("mph") == 2 and text.index(a) < text.index(b)
    assert out["trace"]["delivery_fields"] == fields


def test_drop_rows_do_not_replace_a_different_road_or_multi_road_table():
    first, _ = render(hours=[17, 19], ranks=[1], sections=["ranking"])
    read = dict(purpose="rank", operation="inspect", sections=["ranking", "hours"])
    short, _ = render(last=first, delivery=dict(form="text", lines=2), **read)
    other, _ = render(last=short, ranks=[2], delivery=dict(form="table"), **read)
    assert_table(other["answer"], 1)
    assert first["result"]["ranking"][1]["name"] in other["answer"]
    both, _ = render(last=short, focus="all", delivery=dict(form="table", lines=2), **read)
    assert_table(both["answer"], 2)
    for row in first["result"]["ranking"]:
        assert row["name"] in both["answer"]


@pytest.mark.parametrize("lang,lines,reuse", [
    ("vi", 2, None), ("zh", None, True), ("en", None, False),
])
def test_peak_section_only_reuses_both_saved_measures_for_reformat(lang, lines, reuse):
    fields = ["peak_drop", "window_drop"]
    first, _ = render(hours=[9, 13], ranks=[2], sections=["ranking", "hours"],
                      purpose="rank", delivery=dict(form="text", fields=fields, lines=2))
    row, = first["result"]["items"]
    with patch.object(road_answer, "_same_measures", return_value=reuse) as confirm:
        out, llm = render(last=first, lang=lang, purpose="peak", operation="inspect",
                          sections=["hours"], delivery=dict(form="table", lines=lines))
    assert confirm.call_count == int(lines is None)
    assert not out["trace"]["query_executed"] and out["result"]["items"] == [row]
    llm.chat.assert_not_called()
    if lines or reuse:
        assert_table(out["answer"], 2)
        assert out["trace"]["delivery_fields"] == fields
        assert [line.split("|")[-2].strip() for line in out["answer"].splitlines()[2:]] == [
            f"{row['peak']['drop']:.2f} mph", f"{row['drop']:.2f} mph"]
    else:
        assert_table(out["answer"], 1)
        assert f"{row['peak']['hour']:02d}:00" in out["answer"]
        assert f"{row['drop']:.2f}" not in out["answer"]


def test_explicit_peak_field_cannot_recover_the_window_drop():
    first, _ = render(hours=[17, 19], ranks=[2], sections=["ranking", "hours"],
                      delivery=dict(form="text", fields=["window_drop", "peak_drop"], lines=2))
    with patch.object(road_answer, "_same_measures", return_value=True) as confirm:
        out, _ = render(last=first, operation="inspect", purpose="peak", sections=["hours"],
                        delivery=dict(form="table", fields=["peak_time"]))
    confirm.assert_not_called()
    assert_table(out["answer"], 1)
    assert out["trace"]["delivery_fields"] == ["peak_time"]
    assert "17:00–18:00" in out["answer"] and "mph" not in out["answer"]


@pytest.mark.parametrize("lang,hours,rank,check,proposal", [
    ("zh", [0, 24], 1, "分时流量", "错峰"),
    ("en", [0, 24], 2, "incident reports", "coordinate clearance and warnings"),
    ("vi", [17, 19], 1, "Trước tiên", "lệch giờ"),
])
@pytest.mark.parametrize("phase,lines,sentences", [
    ("compact", 2, None), ("compact", 2, 1), ("check", 1, 2), ("check", 2, 2),
])
def test_hour_and_advice_layout_preserves_stage(lang, hours, rank, check, proposal,
                                                phase, lines, sentences):
    card, _ = render(hours=hours, sections=["ranking"])
    row = card["result"]["ranking"][rank - 1]
    h = row["peak"]["hour"]
    span = f"{h:02}:00–{h+1:02}:00"
    with patch.object(road_answer, "_selection", return_value=dict(projection=phase, count=1, ids=[])):
        out, llm = render(last=card, lang=lang, names=[row["name"]], operation="inspect",
                          purpose="advice", sections=["advice", "hours"], options=1,
                          delivery=dict(form="text", lines=lines, sentences=sentences))
    text = out["answer"]
    assert out["trace"]["composition"] == "verified_" + phase
    assert not out["trace"]["query_executed"]
    assert len(text.splitlines()) == lines
    assert text.count(row["name"]) == text.count(span) == 1
    assert span in text.splitlines()[0] and check in text.splitlines()[-1]
    assert (proposal in text) == (phase == "compact")
    if phase == "compact":
        assert "mph" not in text and "/" not in text
    if sentences:
        assert road_delivery.sentence_count(text) == sentences
    llm.chat.assert_not_called()


@pytest.mark.parametrize("bounds,lang,required,missing", [
    ([7, 12], "zh", ("179/322", "224/322", "2.67 mph", "7.76 mph", "5.09 mph"), "09:00–10:00"),
    ([4, 9], "en", ("8/14", "4/7", "10/14", "no eligible drop", "Faster by 0.21 mph",
                    "5/7", "Slower by 0.26 mph"), "Peak loss gap"),
    ([18, 21], "vi", ("16/28", "17/28", "56/56", "Nhanh hơn 0.03 mph"), "Chênh lệch"),
])
@pytest.mark.parametrize("draft", [None, "99887 mph"])
def test_candidate_comparison_retains_coverage_after_writer_failure(bounds, lang, required, missing, draft):
    card, _ = render(hours=bounds, sections=["ranking"], limit=3)
    names = [r["name"] for r in card["result"]["items"][:2]]
    out, _ = render(last=card, lang=lang, draft=draft, purpose="peak", operation="inspect",
                    names=names, sections=["hours", "explain"], candidate_hours=[bounds[0]],
                    delivery={"form": "text", "cite": bool(draft)},
                    requirements=["Verify candidate and qualifying peak"])
    assert not out["trace"]["query_executed"]
    assert out["trace"]["composition"] == "verified_hour_detail"
    assert all(x in out["answer"] for x in (*names, *required))
    assert missing not in out["answer"] and "99887" not in out["answer"]
    assert list(out["result"]["road_context"]["hours"]) == bounds


def test_candidate_outside_window_cannot_change_ranking_or_authorize_extra_facts():
    card, _ = render(hours=[12, 16], sections=["ranking"], limit=2)
    out, _ = render(last=card, purpose="peak", operation="inspect", sections=["hours"],
                    candidate_hours=[2], requirements=["Check another time"])
    assert not out["trace"]["query_executed"]
    assert "02:00–03:00" not in out["answer"]
    assert list(out["result"]["road_context"]["hours"]) == [12, 16]


@pytest.mark.parametrize("form", ["table", "text", "normal"])
def test_explicit_candidate_is_not_hidden_by_default_peak_columns(form):
    card, _ = render(hours=[7, 9], sections=["ranking"], limit=3)
    out, llm = render(last=card, purpose="peak", operation="inspect", sections=["hours"],
                      ranks=[1], candidate_hours=[7], delivery={"form":form})
    assert not out["trace"]["query_executed"]
    assert all(x in out["answer"] for x in ("179/322", "55.6%", "3.33", "223/322", "0.57"))
    assert out["answer"].startswith("|") == (form == "table")
    llm.chat.assert_not_called()


@pytest.mark.parametrize("bounds", [[7, 9], [17, 19], [0, 24]])
def test_interval_uses_the_projected_time_grain(bounds):
    base, _ = render(hours=bounds, sections=["ranking"], limit=2)
    hour, _ = render(last=base, sections=["hours"], operation="inspect", ranks=[1],
                     delivery=dict(form="line", fields=["road", "interval", "peak_drop"]))
    row = hour["result"]["items"][0]
    h = row["peak"]["hour"]
    assert f"{h:02d}:00–{h + 1:02d}:00" in hour["answer"]
    whole, _ = render(last=base, sections=["ranking"], operation="inspect", ranks=[1],
                      delivery=dict(form="line", fields=["road", "interval", "window_drop"]))
    assert f"{bounds[0]:02d}:00–{bounds[1]:02d}:00" in whole["answer"]
    assert f"{row['drop']:.2f} mph" in whole["answer"]
