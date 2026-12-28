"""Conversation transaction boundaries, independent of routing and traffic data."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from engine.agent import TrafficAgent
from engine.session_state import SCHEMA_VERSION


@pytest.fixture
def create_agent(monkeypatch, tmp_path):
    monkeypatch.setenv("SESSION_DB", str(tmp_path / "sessions.sqlite"))
    ds = SimpleNamespace(source="METR-LA", version="fixture", records=[])
    return lambda: TrafficAgent(ds, llm=object())


def card(rid, preview=False):
    return {
        "tool": "weekly_diagnosis",
        "result_id": rid,
        "answer": str(rid),
        "result": {"kind": "road_week", "preview": preview, "items": [rid]},
        "trace": {"effective_params": {"selection": rid}},
    }


def test_one_web_commit_and_detached_snapshot(create_agent):
    agent = create_agent()
    out = card("a")
    with agent.session_turn("sid"):
        agent._focus_set([["sensor", "label"]])
        agent._remember_turn("ask", out)
        agent.remember_result_id("assigned", "ask", "sid")
        assert agent.session_snapshot()["revision"] == 0
        assert agent._session_store.load("sid") is None
    out["result"]["items"].clear()
    snap = agent.session_snapshot("sid")
    assert snap["revision"] == 1
    assert snap["last"]["result_id"] == snap["last"]["active_result_id"] == "assigned"
    assert snap["last"]["result"]["items"] == ["a"]
    assert snap["focus"] == [["sensor", "label"]]
    assert snap["previous_reply"]["answer"] == "a"
    snap["last"].clear()
    snap["history"].clear()
    assert agent._last["sid"]["result_id"] == "assigned"
    assert agent.session_snapshot("sid") == create_agent().session_snapshot("sid")
    assert agent.session_snapshot()["revision"] == 0


@pytest.mark.parametrize("persistent", [False, True])
def test_caught_nested_failure_discards_every_change(create_agent, monkeypatch, persistent):
    if not persistent:
        monkeypatch.delenv("SESSION_DB")
    agent = create_agent()
    with agent.session_turn("s"):
        agent._remember_turn("ask", card("a"))
    original = agent.session_snapshot("s")

    def fail(*args):
        assert agent._sid() == "s"
        agent._last_get()["result"]["items"].clear()
        agent._focus_set([["x", "y"]])
        agent._push_chat("ask", "new")
        agent.remember_result_id("new")
        raise LookupError

    monkeypatch.setattr(agent, "_answer_locked", fail)
    with agent.session_turn("s"), pytest.raises(LookupError):
        agent.answer("ask")
    assert agent.session_snapshot("s") == original
    assert not agent.session_snapshot()["history"]
    assert agent._sid() == "default"


def test_write_failure_does_not_publish(create_agent, monkeypatch):
    agent = create_agent()
    agent._remember_turn("ask", card("a"))
    before = agent.session_snapshot()
    monkeypatch.setattr(agent._session_store, "save", lambda *a, **kw: False)
    with pytest.raises(RuntimeError, match="commit"):
        agent._remember_turn("next", card("b"))
    assert agent._last_get() == before["last"]
    assert create_agent().session_snapshot() == before


def test_legacy_row_preview_history_and_migration(create_agent, monkeypatch, tmp_path):
    path = tmp_path / "old.sqlite"
    monkeypatch.setenv("SESSION_DB", str(path))
    last = {
        "tool": "weekly_diagnosis",
        "active_result_id": "a",
        "result_id": "p",
        "displayed_result_id": "p",
        "displayed_effective_params": {"selection": "p"},
        "result": {"kind": "road_week"},
    }
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "old"}]
    with sqlite3.connect(path) as c:
        c.execute(
            "CREATE TABLE sessions(sid TEXT PRIMARY KEY,last TEXT,focus TEXT,history TEXT,updated_at TEXT)"
        )
        c.execute(
            "INSERT INTO sessions VALUES('s',?,'[]',?,NULL)", (json.dumps(last), json.dumps(history))
        )
    agent = create_agent()
    with agent.session_turn("s"):
        old = agent.session_snapshot()
        assert old["revision"] == 0 and old["last"]["result_id"] == "a"
        assert old["previous_reply"]["answer"] == "old"
        assert old["preview"]["result_id"] == "p"
        agent._remember_turn("preview", card(None, True))
        agent.remember_result_id("p2")
    with sqlite3.connect(path) as c:
        assert c.execute("SELECT schema_version,revision FROM sessions").fetchone() == (
            SCHEMA_VERSION,
            1,
        )
    agent = create_agent()
    with agent.session_turn("s"):
        assert agent.session_snapshot()["preview"]["result_id"] == "p2"
        assert agent._last_get()["result_id"] == "a"
        agent._remember_turn("new", card("b"))
    assert not agent.session_snapshot("s")["preview"]


def test_concurrent_workers_and_session_isolation(create_agent):
    agents = [create_agent(), create_agent()]

    def record(i):
        agent = agents[i % 2]
        sid = str(i % 3)
        with agent.session_turn(sid):
            agent._remember_turn(sid, card(str(i)))
        assert agent._sid() == "default"

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(record, range(24)))
    for i in range(3):
        snap = agents[0].session_snapshot(str(i))
        assert snap["revision"] == 8 and len(snap["history"]) == 12
        assert all(m["content"] == str(i) for m in snap["history"][::2])
        assert snap["previous_reply"]["answer"] == snap["last"]["result_id"]
    with agents[0].session_turn("0"), pytest.raises(ValueError):
        agents[0].remember_result_id("bad", session_id="1")


def test_repeated_replies_advance_revision_even_at_history_limit(create_agent):
    agent = create_agent()
    agent._remember_turn("q", card("a"))
    agent._remember_turn("ack", {"tool": "general", "answer": "ok", "result": {"kind": "conversation"}})
    snap = agent.session_snapshot()
    assert snap["previous_reply"]["anchor"]["answer"] == "a"
    assert snap["last"]["result_id"] == "a"
    for _ in range(8):
        agent._remember_turn("q", card("a"))
    assert agent.session_snapshot()["revision"] == 10


def test_unsupported_schema_cannot_be_overwritten(create_agent):
    agent = create_agent()
    agent._remember_turn("q", card("a"))
    with sqlite3.connect(agent._session_store.path) as c:
        c.execute("UPDATE sessions SET schema_version = ?", (SCHEMA_VERSION + 1,))
    with pytest.raises(ValueError, match="schema"):
        agent._remember_turn("q", card("b"))
    assert agent._last_get()["result_id"] == "a"


def test_preview_resuming_a_suspended_road_keeps_its_source(create_agent):
    agent = create_agent()
    agent._remember_turn("baseline", card("a"))
    agent._remember_turn("other", {"tool": "dashboard_stats", "result_id": "b", "result": {}})
    trial = card("p", preview=True)
    trial["trace"]["source_result_id"] = "a"
    agent._remember_turn("preview", trial)
    agent.remember_result_id("new-preview")
    snap = create_agent().session_snapshot()
    assert snap["last"]["result_id"] == "a"
    assert snap["last"]["effective_params"] == {"selection": "a"}
    assert snap["preview"]["result_id"] == "new-preview"
