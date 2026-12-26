"""Check the memory and authority boundaries across actual graph invocations."""

from unittest.mock import Mock
import pytest
from engine import reply_state, query_scope, unified_graph
from engine.adapters import from_metr_la
from engine.agent import TrafficAgent


def test_tolerant_display_hints_have_no_tool_authority():
    spec = reply_state.Presentation.model_validate(
        dict(
            format="unknown",
            topic="feedback",
            item_limit=99,
            focus_tools=123,
            tool="query_traffic",
        )
    )
    assert spec.model_dump() == dict(
        format="auto", topic="feedback", item_limit=None, focus_tools=[]
    )
    assert reply_state.Presentation(format="bullet-list").format == "bullets"


def test_context_separates_roles_and_old_metadata():
    history = [
        dict(role="user", content="问题"),
        dict(role="assistant", content="一\n二"),
    ]
    assert reply_state.history_messages(history) == history
    history[-1]["presentation"] = dict(substantive=True, kind="dataset_scope")
    history.extend(
        [dict(role="user", content="..."), dict(role="assistant", content="抱歉")]
    )
    assert reply_state.previous(history)["anchor"]["answer"] == "一\n二"
    assert all(
        set(row) == {"role", "content"} for row in reply_state.history_messages(history)
    )
    assert reply_state.previous([]) == {}


@pytest.mark.parametrize(
    "q",
    [
        "改成5月13日",
        "只看传感器764858",
        "只要上午8点到9点",
        "导出上张卡",
        "这天有事故吗",
    ],
)
def test_cannot_replay_changed_scope_as_a_format_edit(q):
    assert unified_graph.revision_conflict(
        dict(
            question=q,
            signals={},
            scope=query_scope.extract(q),
            previous_reply={"answer": "上次结果", "kind": "observed_speed"},
            plan={"format": "numbered"},
            last={"result": {"date": "2012-05-12"}},
        )
    )


def test_capability_summary_cannot_replace_feedback():
    from engine.conversation import respond

    s = dict(
        question="我很失望",
        lang="zh",
        agent=Mock(),
        previous_reply={"answer": "1. 历史查询", "kind": "dataset_scope"},
    )
    out = respond(
        s,
        dict(
            intent_type="chat",
            topic="feedback",
            format="numbered",
            response="抱歉，我没听懂你的需求。",
        ),
    )
    assert out["answer"] == "抱歉，我没听懂你的需求。"


def test_session_restore_keeps_query_and_rejects_bad_edit(tmp_path, monkeypatch):
    monkeypatch.setenv("SESSION_DB", str(tmp_path / "test.sqlite"))
    ds = from_metr_la("data/METR-LA.h5")
    a = TrafficAgent(ds, llm=Mock())
    daily = dict(
        intent_type="query_tool",
        tool="dashboard_stats",
        confidence=0.99,
        params={"metric": "daily", "date": "2012-05-12"},
    )
    edit = dict(
        intent_type="revise_reply", format="numbered", confidence=0.99, params={}
    )
    a.llm.chat_json.return_value = daily
    assert (
        a.answer("5月12日全网平均速度", session_id="first")["result"]["date"]
        == "2012-05-12"
    )
    b = TrafficAgent(ds, llm=Mock())
    b.llm.chat_json.return_value = edit
    out = b.answer("请把刚才结果编号分行", session_id="first")
    assert out["trace"]["reply_context_supplied"] and not out["trace"]["query_executed"]
    assert "2012-05-12" in out["answer"]
    assert b._session_store.load("first")["last"]["result"]["date"] == "2012-05-12"
    assert b._session_store.load("second") is None
    b.llm.chat_json.side_effect = [
        edit,
        dict(daily, params={"metric": "daily", "date": "2012-05-13"}),
    ]
    out = b.answer("改成5月13日全网平均速度", session_id="first")
    assert out["result"]["date"] == "2012-05-13"
    assert (
        out["trace"]["query_executed"] and "repair_plan" in out["trace"]["graph_nodes"]
    )


def test_rank_selection_uses_card_size_and_disallows_extra_arguments():
    from engine import result_tools as rt

    previous = {"last_read": {"view": "sensors", "op": "gap"}}
    views = {"sensors": [{}] * 7}
    plan = dict(tool="analyze_result", params=dict(view="sensors", op="spread"))
    q = "那第二名和最后一名呢？"
    assert rt.rank_selection(q, views, previous, plan) == dict(
        view="sensors", op="gap", positions=[2, 7]
    )
    plan["params"]["value"] = 99
    assert rt.rank_selection(q, views, previous, plan) is None


def test_rank_and_compare_is_one_query():
    from engine import task_graph

    for q, n in [
        ("查5月均速最低的3天，并算出第1名与第3名差几迈", 3),
        ("4月均速最高的5天，第2名和第5名相差多少", 5),
    ]:
        plan = dict(
            intent_type="query_tool", tool="dashboard_stats", tasks=[dict(op="low")]
        )
        state = dict(question=q, scope=query_scope.extract(q), plan=plan, signals={})
        normalized = task_graph.normalize_ranking(state)
        assert not normalized["plan"]["tasks"]
        assert normalized["plan"]["params"]["select_n"] == n
        blocked = dict(state, signals={"unsupported_condition": True})
        assert task_graph.normalize_ranking(blocked) is blocked


@pytest.mark.parametrize(
    "q",
    [
        "改回全网，分行列出来",
        "重新按全天算，分行列出来",
        "往后一天按原格式",
        "时段提前一小时，还是分行",
    ],
)
def test_revision_cannot_drop_or_shift_filter(q):
    old = dict(
        kind="observed_speed",
        date="2012-05-19",
        sensor_id="717462",
        hours_filter=[8, 10],
    )
    assert unified_graph.revision_conflict(
        dict(
            question=q,
            signals={},
            scope=query_scope.extract(q),
            previous_reply={"answer": "上次结果", "kind": "observed_speed"},
            plan={"format": "numbered"},
            last={"result": old},
        )
    )


def test_explicit_selection_supersedes_prior_comparison():
    from engine import result_tools as rt

    previous = {"last_read": {"view": "days", "op": "gap"}}
    views = {"days": [{}] * 3}
    plan = dict(
        tool="analyze_result", params=dict(view="days", op="pick", positions=[1, 3])
    )
    q = "请分别列出第一名和第三名"
    assert rt.rank_selection(q, views, previous, plan) is None
    assert rt.bind(plan["params"], views, q).op == "pick"
