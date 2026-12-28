"""End to end with scripted plans, through the production state reducer and action veto."""
from unittest.mock import Mock
from uuid import uuid4

import pytest
from engine.adapters import from_metr_la
from engine.agent import TrafficAgent
from engine.view_goal import ViewGoal


@pytest.fixture(scope="module")
def data():
    return from_metr_la("data/METR-LA.h5")


def view(mode, source="explicit", product="hourly_map"):
    return {"request": {"task":"view","product":product,"mode":mode,"source":source}}


@pytest.mark.parametrize("grant", ["none","open_map","open_dashboard"])
def test_consultation_after_restart_is_data_only(data, monkeypatch, tmp_path, grant):
    monkeypatch.setenv("SESSION_DB",str(tmp_path/"db.sqlite"))
    sid = uuid4().hex
    llm = Mock()
    llm.chat_json.side_effect = [view("ask"),view("execute","consultation"),dict(grant=grant,reuse=True)]
    agent = TrafficAgent(data,llm=llm)
    out = agent.answer("地图能显示 2012年4月16日 13:00 的实测吗？我先了解一下。", session_id=sid)
    assert not out["actions"] and not out["trace"]["query_executed"]
    assert "13:00" in out["answer"]
    assert "_consultation" not in out
    agent = TrafficAgent(data,llm=llm)
    prior = agent.session_snapshot(sid)["last"]["consultation"]
    assert prior["day"] == "2012-04-16" and prior["hour"] == 13
    assert "mode" not in prior and "grant" not in prior
    out = agent.answer("就用刚才咨询的时间，现在打开单日地图", session_id=sid)
    assert "consultation_binding" in out["trace"]["decision"]["reasons"]
    if grant == "open_map":
        assert out["result"]["n_valid"] > 0
        a, = out["actions"]
        assert a["type"] == grant and a["date"] == prior["day"] and a["hour"] == prior["hour"]
    else:
        assert not out["actions"] and not out["trace"]["query_executed"]
    assert "consultation" not in agent.session_snapshot(sid)["last"]


def test_other_session_and_rejected_product_cannot_inherit(data):
    llm = Mock()
    llm.chat_json.side_effect = [view("ask"), view("execute","consultation"),
                                 view("execute","consultation","daily_dashboard"),
                                 view("execute","consultation")]
    agent = TrafficAgent(data,llm=llm)
    sid = uuid4().hex
    agent.answer("4月16日 13:00 的实测地图可以查看吗？",session_id=sid)
    for session in [uuid4().hex, sid, sid]:
        out = agent.answer("立刻打开刚才谈到的视图",session_id=session)
        assert out["trace"]["constraint_error"] == "unbound_view"
        assert not out["actions"] and not out["trace"]["query_executed"]
    assert llm.chat_json.call_count == 4


@pytest.mark.parametrize("question,product",[
    ("请在看板选择4月16日 13:00", "daily_dashboard"),
    ("Open a map of May 1, 2012 from 09:00 to 11:00", "hourly_map"),
    ("直接打开 5月6号下午三点半的地图", "hourly_map"),
    ("打开单日实测图", "hourly_map"),
    ("打开4月16日早上时段的看板","daily_dashboard"),
    ("打开4月16日 Foothill Freeway 的看板","daily_dashboard"),
    ("打开4月16日13:00 测点 76494 地图","hourly_map"),
    ("打开2012年10月12日 14:00 实测图", "hourly_map"),
])
def test_no_silent_widening(data,question,product):
    llm=Mock()
    llm.chat_json.side_effect=[view("execute",product=product),dict(grant="open_map")]
    out=TrafficAgent(data,llm=llm).answer(question,session_id=uuid4().hex)
    assert not out["actions"] and not out["trace"]["query_executed"]
    assert llm.chat_json.call_count == 1


def test_planner_cannot_supply_data_or_grant():
    for k,v in [("grant","open_map"),("sensor","767541"),("hour",9),("day","2012-05-13")]:
        with pytest.raises(ValueError):
            ViewGoal(**view("execute")["request"], **{k:v})


@pytest.mark.parametrize("repaired", [False,True])
def test_day_tool_cannot_consume_single_hour(data,repaired):
    llm=Mock()
    day=dict(intent_type="query_tool",tool="dashboard_stats",params={"metric":"daily"},confidence=.99)
    llm.chat_json.side_effect=[day,view("execute") if repaired else day,dict(grant="open_map")]
    out=TrafficAgent(data,llm=llm).answer("2012年4月15日 14:00 的地图请显示一下。",session_id=uuid4().hex)
    assert out["trace"]["planner_attempts"]==2
    if not repaired:
        assert not out.get("actions") and not out["trace"]["query_executed"]
    else:
        a,=out["actions"]
        assert a["type"]=="open_map" and a["hour"]==14 and a["date"]=="2012-04-15"


def test_mistaken_reference_grant_without_scope_confirmation_does_not_read(data):
    llm=Mock()
    llm.chat_json.side_effect=[view("ask"),view("execute","consultation"),dict(grant="open_map")]
    agent=TrafficAgent(data,llm=llm)
    sid=uuid4().hex
    out=agent.answer("5月11日测点 764949 下午三点的地图能看吗？",session_id=sid)
    assert "764949" in out["answer"] and not out.get("actions")
    out=agent.answer("改成次日再打开地图。",session_id=sid)
    assert not out["actions"] and not out["trace"]["query_executed"]
    assert not agent.session_snapshot(sid)["last"].get("snapshots")


@pytest.mark.parametrize("repair,allowed", [
    ({"turn":{"op":"query","change":{"metric":"speed","day":"2012-04-18","order":"asc"}}},True),
    ({"turn":{"op":"query","change":{"metric":"speed","day":"2012-04-18"},
              "ui":{"mode":"execute","target":"dashboard"}}},False),
    ({"turn":{"op":"query","change":{"metric":"speed","day":"2012-04-19"}}},False),
    ({"turn":{"op":"query","change":{"metric":"speed","day":"2012-04-18","hours":[9,10]}}},False),
    ({"turn":{"op":"query","change":{"metric":"speed","day":"2012-04-18","sensor":"717462"}}},False),
    ({"turn":{"op":"query","change":{"metric":"speed","day":"2012-04-18","order":"asc"},
              "cohort":"selected"}},False),
    ({"turn":{"op":"query","change":{"metric":"speed","day":"2012-04-18","group":"network"},
              "layout":{"grain":"hour"}}},False),
    ({"turn":{"op":"query","change":{"metric":"speed","day":"2012-04-18"}}},False),
    ({"intent_type":"navigate","target":"map"},False),
])
def test_unbound_map_repair_is_same_day_read_only(data,repair,allowed):
    llm = Mock()
    llm.chat_json.side_effect = [view("execute"), repair, dict(grant="open_dashboard")]
    out = TrafficAgent(data,llm=llm).answer("Which locations were slow on April 18, 2012?",session_id=uuid4().hex)
    assert "2012-04-18" in llm.chat_json.call_args_list[0].args[0][0]["content"]
    assert llm.chat_json.call_count == out["trace"]["planner_attempts"] == 2
    assert not out.get("actions") and out["trace"]["query_executed"] is allowed
    if allowed:
        assert "2012-04-18" in out["answer"] and out["tool"] == "dashboard_stats"
        assert out["result"]["top10"]
    else:
        assert out["trace"]["constraint_error"] == "unbound_view"


@pytest.mark.parametrize("prior_card,first_plan", [
    (False,dict(intent_type="query_tool", tool="dashboard_stats", confidence=.99,
                params=dict(metric="top_lowest",date="2012-06-18"))),
    (False,dict(turn=dict(op="query", change=dict(metric="speed",day="2012-06-18",group="sensors",order="asc")))),
    (True,dict(turn=dict(op="query", change=dict(metric="speed",day="2012-06-18",group="sensors",order="asc")))),
])
@pytest.mark.parametrize("follow_plan", [
    dict(intent_type="query_tool", tool="daily_profile", confidence=.99,params=dict(date="2012-06-18")),
    dict(intent_type="query_tool", tool="stat", confidence=.93,
         params=dict(op="hours",stat="min",metric="speed",day="2012-06-18",sensor="771667")),
])
def test_daily_table_followup_inherits_date_without_choosing_first_sensor(data,prior_card,first_plan,follow_plan):
    sid = uuid4().hex
    llm = Mock()
    agent = TrafficAgent(data, llm=llm)
    if prior_card:
        llm.chat_json.return_value = dict(turn=dict(op="query",change=dict(
            metric="speed",day="2012-05-12",sensor="764949",hours=[8,9])))
        agent.answer("5月12日早上8到9点测点764949的速度", session_id=sid)
    llm.chat_json.side_effect = [first_plan,follow_plan]
    first = agent.answer("2012 年 6 月 18 日，洛杉矶哪里比较堵？", session_id=sid)
    assert not first.get("actions")
    if prior_card:
        assert first["result"]["items"][0]["sensor"] == "771667"
    else:
        assert first["result"]["top10"][0]["sensor_id"] == "771667"
    next_turn = agent.answer("那天几点最堵？", session_id=sid)
    result = next_turn["result"]
    assert not next_turn.get("actions") and result["date"] == "2012-06-18"
    assert result["sensor_id"] is None and result["sensors"] == 207
    assert "17:00" in next_turn["answer"] and "44.11" in next_turn["answer"]
