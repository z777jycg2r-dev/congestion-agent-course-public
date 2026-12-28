"""Offline navigation checks at the graph, result-card and browser boundaries."""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from agent_web import Handler, _action_response
from engine import action_plan, geo, turns
from engine.adapters import from_metr_la
from engine.agent import TrafficAgent
from engine.turn_plan import UI


STATIC = Path(__file__).resolve().parents[1] / "static"


@pytest.fixture(scope="module")
def dataset():
    return from_metr_la("data/METR-LA.h5")


@pytest.mark.parametrize("path,active", [
    ("/", "/"), ("/dashboard", "/dashboard"), ("/data", "/data"),
    ("/maps", "/la-real-map"), ("/la-map", "/la-real-map"), ("/la-real-map", "/la-real-map")
])
def test_primary_pages_share_navigation_and_local_language_assets(dataset, path, active):
    handler = Mock(path=path + "?lang=vi", agent=SimpleNamespace(ds=dataset))
    handler._send = Handler._send.__get__(handler)
    Handler.do_GET(handler)
    handler.send_response.assert_called_once_with(200)
    html = handler.wfile.write.call_args.args[0].decode()
    assert html.count('<header class="site-head"') == 1
    header = html.split('<header class="site-head"', 1)[1].split("</header>", 1)[0]
    assert header.count('aria-current="page"') == 1
    assert f'href="{active}" aria-current="page"' in header
    assert 'href="/?view=agent"' in header
    assert header.count('id="langsw"') == 1
    for lang in ("zh", "en", "vi"):
        assert header.count(f'data-lang="{lang}"') == 1
    scripts = [src.split('"', 1)[0] for src in html.split('<script src="')[1:]
               if src.startswith("/vendor/i18next")]
    assert len(set(scripts)) == len(scripts) == 2
    for src in scripts:
        handler.reset_mock()
        handler.path = src
        Handler.do_GET(handler)
        handler.send_response.assert_called_once_with(200)
        assert handler.wfile.write.call_args.args[0] == (STATIC / src[1:]).read_bytes()


@pytest.mark.parametrize("page", ["dashboard", "map"])
def test_page_is_not_a_query_or_result_reference(page):
    outputs = [action_plan.open_view(page, lang) for lang in ("zh", "en", "vi")]
    assert len({out["answer"] for out in outputs}) == 3
    assert len({out["actions"][0]["action_id"] for out in outputs}) == 3
    for out in outputs:
        action, = out["actions"]
        assert action["type"] == out["trace"]["action"] == "open_" + page
        assert set(action) == {"type", "scope", "action_id"}
        assert action["scope"] == "global" and action["action_id"]
        assert out["tool"] == "general" and out["via"] == "action-plan"
        assert out["trace"]["query_executed"] is False
        assert "result_id" not in out
        assert "action_authorized" not in out["trace"]


@pytest.mark.parametrize("target", [None, [], "data", "/dashboard", "map?hour=2"])
def test_only_known_pages(target):
    with pytest.raises(ValueError):
        action_plan.open_view(target, "en")


def test_dashboard_ignores_previous_card_without_granting_map_access(monkeypatch):
    monkeypatch.setattr(Handler, "agent", SimpleNamespace(_local=SimpleNamespace(answer_lang="vi")))
    card = dict(tool="weekly_diagnosis", result_id="weekly")
    command = dict(action="open_dashboard", arguments={})
    for context in [None, card]:
        out = _action_response("", context, command)
        assert out["actions"][0]["type"] == "open_dashboard"
        assert out["trace"]["lang"] == "vi"
        assert "result_id" not in out
        _, error = action_plan.validate_action(dict(command, action="open_map"), context)
        assert error["code"] == ("unsupported_action" if context else "missing_context")
    for args in [dict(result_id="weekly"), dict(sensor_id="123456"), dict(date="2012-04-10")]:
        _, error = action_plan.validate_action(dict(command, arguments=args), card)
        assert error["code"] == "unsupported_field"


def test_graph_requires_independent_page_grant(monkeypatch, dataset):
    monkeypatch.setenv("UNIFIED_GRAPH", "1")
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    session = uuid4().hex
    for page, grant in [("dashboard", "open_dashboard"), ("map", "none"),
                        ("dashboard", "open_map"), ("map", "open_map")]:
        model.reset_mock()
        model.chat_json.side_effect = [
            dict(request=dict(task="navigate", target=page)), dict(grant=grant)
        ]
        executed = Mock()
        out = agent.answer("Open the " + page, lang="en", session_id=session, on_exec=executed)
        executed.assert_not_called()
        assert out["trace"]["query_executed"] is False
        approved = grant == "open_" + page
        assert out["trace"]["task_contract"]["explicit_grant"] is approved
        assert out["trace"]["action_authorized"] is approved
        assert [a["type"] for a in out["actions"]] == ([grant] if approved else [])
        assert model.chat_json.call_count == 2
        check = model.chat_json.call_args
        schema = check.kwargs["schema"].model_json_schema()
        assert set(schema["properties"]["grant"]["enum"]) == {"none", "open_" + page}
        assert schema["additionalProperties"] is False and schema["required"] == ["grant"]
        assert check.args[0][-1]["content"] == "Open the " + page
        assert "export_chat" not in check.args[0][0]["content"]


@pytest.mark.parametrize("verdict", [
    {"grant": "none"}, {"grant": "open_dashboard"}, {"grant": "open_map", "reuse": True},
    TimeoutError(),
])
def test_bound_hour_denied_is_not_a_missing_coordinate(dataset, verdict):
    model = Mock()
    model.chat_json.side_effect = [
        dict(request=dict(task="view", product="hourly_map", mode="execute", source="explicit")),
        verdict,
    ]
    question = "请打开 2012 年 6 月 27 日上午十一点的单日地图。"
    with patch.object(turns.verified_query, "execute", wraps=turns.verified_query.execute) as query:
        out = TrafficAgent(dataset, llm=model).answer(question, session_id=uuid4().hex)
    query.assert_not_called()
    assert out["result"]["kind"] == "action_denied"
    assert not out["trace"]["task_contract"]["explicit_grant"]
    assert not out["actions"] and not out["trace"]["action_authorized"]
    assert not out["trace"]["query_executed"] and not out["trace"].get("constraint_error")
    assert model.chat_json.call_count == 2
    check = model.chat_json.call_args
    assert check.args[0][-1]["content"] == question
    assert check.kwargs["schema"] is action_plan.VIEW_GRANTS["open_map"]
    assert "open_dashboard" not in check.args[0][0]["content"]


def test_bad_page_plan_cannot_drop_a_target(dataset):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    for page, question in [
        ("dashboard", "请打开 2012-05-04 的全网看板"),
        ("dashboard", "打开当天看板"),
        ("dashboard", "看板请切到过去三天"),
        ("dashboard", "只看工作日，打开分析看板"),
        ("map", "请打开地图，保留上次选中的测点和时段"),
        ("map", "请在地图上显示刚查的这个测点"),
        ("map", "沿用上次的结果打开地图"),
        ("map", "在地图上再标一下它"),
        ("map", "请将地图切到八点"),
        ("map", "请打开第二名的地图"),
        ("map", "Open the map at 09:00"),
        ("map", "Open the map for 717462"),
        ("map", "Open a map of Glendale Freeway"),
        ("map", "Đánh dấu điểm này trên bản đồ"),
    ]:
        model.reset_mock()
        model.chat_json.side_effect = [
            dict(request=dict(task="navigate", target=page)), dict(grant="open_" + page)
        ]
        executed = Mock()
        out = agent.answer(question, session_id=uuid4().hex, on_exec=executed,
                           action_context=dict(invalid_reference=True))
        executed.assert_not_called()
        assert not out["actions"] and not out["trace"]["query_executed"], question
        assert out["trace"]["action_authorized"] is False
        assert out["trace"]["constraint_error"] == "unbound_view"
        assert model.chat_json.call_count == 1


def test_global_views_do_not_depend_on_card_validity(dataset):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    for page, question in [
        ("dashboard", "不继续聊建议了，请直接进入看板。"),
        ("dashboard", "顶部分析看板和刚才那份道路结果无关，别去地图，帮我跳过去。"),
        ("dashboard", "现在打开分析看板看全网概况。"),
        ("map", "请转到街道地图主页。"),
    ]:
        model.chat_json.side_effect = [
            dict(request=dict(task="navigate", target=page)), dict(grant="open_" + page)
        ]
        out = agent.answer(question, session_id=uuid4().hex,
                           action_context=dict(invalid_reference=True))
        action, = out["actions"]
        assert action["scope"] == "global" and action["type"] == "open_" + page
        assert "result_id" not in action
        assert out["trace"]["action_authorized"] and not out["trace"]["query_executed"]


def test_scoped_targets_keep_network_and_sensor_separate():
    scope = dict(metric="speed", day="2012-04-10", group="network", hours=None, sensor=None)
    dashboard = UI(mode="execute", target="dashboard")
    assert turns.target(dashboard, dict(scope=scope), []) == dict(
        type="open_dashboard", date=scope["day"]
    )
    point = dict(scope=dict(scope, group="sensors", sensor="717462", hours=[0, 1]),
                 rows=[dict(sensor="717462")])
    with pytest.raises(ValueError):
        turns.target(dashboard, point, [1])
    action = turns.target(UI(mode="execute", target="map"), point, [1])
    assert action["type"] == "open_map" and action["hour"] == 0
    assert action["sensor_id"] == point["scope"]["sensor"]


def test_weekly_map_consultation_reads_only_the_current_ranking(dataset):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    session = uuid4().hex
    model.chat_json.return_value = dict(
        request=dict(task="road_week", road=dict(mode="latest", sections=["ranking"]))
    )
    first = agent.answer("对比两周的道路降速", session_id=session)
    parent = first["result"]
    ranking = parent["ranking"]
    assert len(ranking) >= 2
    window = geo.load_network()["meta"]["window"]
    for rank, lang in [(2, "zh"), (1, "en"), (2, "vi")]:
        model.chat_json.side_effect = [
            dict(request=dict(task="map_ability")),
            dict(turn=dict(op="ui", ui=dict(mode="ask", target="map", position=rank))),
        ]
        execute = Mock()
        out = agent.answer("What could a map show for this road?", session_id=session,
                           action_context=dict(result_id=first["result_id"]),
                           lang=lang, lang_mode="manual", on_exec=execute)
        execute.assert_not_called()
        assert not out["actions"] and not out["trace"]["query_executed"]
        assert out["trace"]["source_result_id"] == first["result_id"]
        assert out["trace"]["road_ranks"] == [rank]
        assert ranking[rank - 1]["name"] in out["answer"]
        assert ranking[2 - rank]["name"] not in out["answer"]
        for value in [parent["previous_start"], parent["current_end"],
                      window["label"], window["start"][:10], window["end"][:10]]:
            assert value in out["answer"]
    for context, rank in [({"invalid_reference": True}, 1), ({"result_id": "wrong"}, 1),
                          (None, len(ranking) + 1)]:
        model.chat_json.side_effect = [dict(turn=dict(
            op="ui", ui=dict(mode="ask", target="map", position=rank)))]
        out = agent.answer("能在地图查看吗？", action_context=context, session_id=session)
        assert not out["actions"] and not out["trace"]["query_executed"]
        assert all(row["name"] not in out["answer"] for row in ranking)


def test_speed_under_veto_and_dashboard_help_preserve_the_sensor(dataset):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    session = uuid4().hex
    model.chat_json.side_effect = [
        dict(turn=dict(op="query", change=dict(metric="speed", day="2012-04-10",
                                               sensor="717462", hours=[8, 9]),
                       ui=dict(mode="forbid", target="dashboard"))),
        dict(turn=dict(op="edit", change=dict(hours=[9, 10]),
                       ui=dict(mode="forbid", target="map"), layout=dict(style="value"))),
        dict(request=dict(task="dashboard_scope")),
        dict(turn=dict(op="ui", ui=dict(mode="ask", target="dashboard", detail="scope"))),
        dict(turn=dict(op="ui", ui=dict(mode="forbid", target="dashboard", detail="cancel"))),
        dict(request=dict(task="navigate", target="map")),
        dict(turn=dict(op="ui", ui=dict(mode="execute", target="map"))),
        dict(grant="open_map"),
    ]
    first = agent.answer("4月10日8点到9点测点717462的均速，不开看板", session_id=session)
    assert not first["actions"] and first["trace"]["query_executed"]
    next_hour = agent.answer("下一小时只看数值，不要地图", session_id=session)
    assert next_hour["trace"]["query_executed"] and not next_hour["actions"]
    assert float(next_hour["answer"]) == pytest.approx(next_hour["result"]["mean_mph"], abs=.005)
    for question in ["看板日期跟测点同步吗？", "看板包含哪些范围？"]:
        out = agent.answer(question, session_id=session)
        assert not out["actions"] and not out["trace"]["query_executed"]
        assert all(s in out["answer"] for s in ("不会自动联动", "全网", "全天", "日期"))
    cancel = agent.answer("取消打开看板", session_id=session)
    assert not cancel["actions"] and "取消" in cancel["answer"]
    # An incorrect global plan cannot consume the active, valid sensor card.
    rejected = agent.answer("打开这次选中的测点地图", session_id=session,
                            action_context=dict(result_id=next_hour["result_id"]))
    assert not rejected["actions"] and rejected["trace"]["constraint_error"] == "unbound_view"
    out = agent.answer("帮我定位这个测点", session_id=session)
    point, = out["actions"]
    assert point["result_id"] == next_hour["result_id"]
    assert point["hour"] == 9 and point["sensor_id"] == "717462"


def run_js(script):
    """Use a local JS runtime if installed. No browser or tile provider required."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not installed")
    subprocess.run([node, "-"], input=script, text=True, check=True, timeout=10)


def test_browser_navigation_accepts_only_explicit_global_or_bound_actions():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    actions = [action_plan.open_view(t, "en")["actions"][0] for t in ("dashboard", "map")]
    script = html[html.index("function observationMapURL"):html.index("function mapLinkHTML")]
    script += html[html.index("const completedActions"):html.index("function addQ(")]
    run_js("""
        const assert=require('node:assert/strict'), sessionStorage=new Map();
        const destinations=[];
        const location={set href(path){destinations.push(path)}};
    """ + script + "const pages=" + json.dumps(actions) + """ ;
        const grant={action_authorized:true,effect_count:1};
        applyActionPlan(pages,grant);
        applyActionPlan([pages[0]]);
        applyActionPlan([pages[0]],{...grant,action_authorized:false});
        assert.deepEqual(destinations,[]);
        for(const a of pages){applyActionPlan([a],grant);applyActionPlan([a],grant);}
        const dated={type:'open_dashboard',action_id:'d',date:'2012-04-10'};
        const point={type:'open_map',action_id:'p',tool:'observed_speed',
                     date:dated.date,hour:0,sensor_id:'717462'};
        for(const a of [dated,point,{...point,scope:'global'},
                         {...pages[0],action_id:null},{...dated,date:null,result_id:'r'}])applyActionPlan([a],grant);
        assert.deepEqual(destinations,['/dashboard','/la-real-map']);
        applyActionPlan([{...dated,result_id:'d1'}],grant);
        applyActionPlan([{...point,result_id:'p1'}],grant);
        assert.equal(destinations[2],'/dashboard?date_from=2012-04-10&date_to=2012-04-10');
        assert.equal(destinations[3],'/la-real-map?observation=2012-04-10&result_id=p1&sensor=717462&hour=0');
        const network={...point,sensor_id:null,result_id:'network',projection:'hour'};
        assert.equal(navigationURL(network),'/la-real-map?observation=2012-04-10&result_id=network&hour=0');
        for(const hour of [null,-1,24,0.5])assert.equal(navigationURL({...network,hour}),null);
        assert.equal(navigationURL({...network,scope:'global'}),null);
    """)


@pytest.mark.parametrize("query", ["", "?observation=2012-04-10&sensor=717462&hour=8"])
def test_map_links_selection_and_fallback_share_state(dataset, query):
    """Run the actual inline map code with local stand-ins for rendering and I/O."""
    handler = SimpleNamespace(agent=SimpleNamespace(ds=dataset), path="/la-real-map" + query, _send=Mock())
    Handler.do_GET(handler)
    status, body, _ = handler._send.call_args.args
    assert status == 200
    html = body.decode("utf-8")
    assert ("const DAY_RESULT = null;" in html) == (not query)
    script = html.split("<script>")[1].split("</script>")[0]
    run_js("""
        const assert=require('node:assert/strict');
        const noop=()=>{}, drawing=new Proxy({measureText:()=>({width:20})},
                                        {get:(obj,k)=>obj[k]||noop});
        function element(){
          return {style:{},classList:{toggle:noop,add:noop},addEventListener(k,f){this[k]=f},
                  append:noop,replaceChildren:noop,setAttribute:noop,getContext:()=>drawing,
                  getBoundingClientRect:()=>({width:660,height:410})};
        }
        const el={hour:{...element(),value:'17'},styleurl:{value:'mock'}};
        const document={documentElement:{},body:element(),querySelector:element,
          querySelectorAll:()=>[],createElement:element,getElementById:id=>el[id]??=element()};
        const window=element(), location={search:'?lang=en'}, fetch=()=>new Promise(noop);
        const maplibregl={Map:class {
          sources={}; layers={};
          on(k,f){this[k]=f} once(k,f){this[k]=f}
          addSource(k,s){this.sources[k]={...s,setData(d){this.data=d}}}
          getSource(k){return this.sources[k]}
          addLayer(l){this.layers[l.id]=l}
          setLayoutProperty(k,p,v){this.layers[k].layout[p]=v}
          resize(){} easeTo(){} jumpTo(){} getZoom(){return 10}
        }};
    """ + script + """
        assert.equal(document.documentElement.lang,'en');
        const map=mlMap;
        map.load();
        assert.equal(mode,'map');
        assert.equal(map.layers.links.layout.visibility,'none');
        if(DAY_RESULT){
          assert.equal(DATA.nodes[selected].id,'717462');
          assert.equal(el.hourbox.textContent,'08:00');
          assert.equal(map.sources.dayHits.data.features[0].properties.id,'717462');
        }else{
          assert.equal(selected,null);
          assert.equal(map.sources.selPoint.data.features.length,0);
          assert.equal(map.sources.dayHits.data.features.length,0);
        }
        edges.checked=true;
        edges.change();
        assert.equal(map.layers.links.layout.visibility,'visible');
        select(2);
        assert.equal(map.sources.selPoint.data.features[0].properties.id,DATA.nodes[2].id);
        el.hour.input({target:{value:'0'}});
        assert.equal(map.sources.dayHits.data.features.length,0);
        assert.equal(map.sources.sensors.data.features[2].properties.v,DATA.nodes[2].v[0]);
        assert.equal(edgeValue({v:[null]},{v:[20]}),null);
        map.error();
        setTimeout(()=>{
          assert.equal(mode,'self');
          assert.equal(selected,2);
          assert.equal(hour,0);
          assert.equal(edges.checked,true);
          assert.equal(basemapStatus,'fallback');
          setLang('vi');
          assert.match(el.status.textContent,/Không tải được/);
          setLang('en');
          assert.match(el.status.textContent,/unavailable/);
          if(DAY_RESULT)assert.match(el.detail.textContent,/00:00/);
          else assert.match(el.detail.innerHTML,/Nearest road/);
          edges.checked=false;
          edges.change();
          assert.match(el.status.textContent,/links off/);
          assert.equal(basemapStatus,'fallback');
        },1);
    """)


def test_edit_can_compare_against_the_observation_it_replaces(dataset):
    model=Mock()
    agent=TrafficAgent(dataset,llm=model)
    session=uuid4().hex
    model.chat_json.side_effect=[
        dict(turn=dict(op="query",change=dict(metric="speed",day="2012-04-10",sensor="717462",hours=[8,9]))),
        dict(turn=dict(op="edit",change=dict(hours=[9,10]),layout=dict(summary="higher",with_gap=True),ui=dict(mode="forbid"))),
    ]
    original=agent.answer("4月10日8点到9点测点717462的均速",session_id=session)
    changed=agent.answer("同点后一小时，跟刚才比差多少？不跳页面",session_id=session)
    assert not changed.get("actions")
    result=changed["result"]
    assert result["parents"]==[changed["result_id"],original["result_id"]]
    now,before=result["items"]
    assert now["sensor"]==before["sensor"]=="717462"
    assert f"{abs(now['speed']-before['speed']):.2f} mph" in changed["answer"]


def test_verified_map_reference_is_checked_against_both_parents(dataset):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    session = uuid4().hex
    model.chat_json.side_effect = [
        dict(turn=dict(op="query", change=dict(metric="speed", day="2012-04-10",
                                               sensor="717462", hours=[8, 9]))),
        dict(turn=dict(op="edit", change=dict(hours=[9, 10]), layout=dict(summary="higher"),
                       ui=dict(mode="forbid"))),
    ]
    first = agent.answer("4月10日8点到9点测点717462的均速", session_id=session)
    second = agent.answer("下一小时和之前比，暂不跳转", session_id=session)
    result = second["result"]
    assert not second["actions"]
    fast, slow = sorted(range(2), key=lambda i: -result["items"][i]["speed"])
    assert result["items"][fast]["speed"] > result["items"][slow]["speed"]
    source = result["parents"][fast]
    last = agent.session_snapshot(session)["last"]
    refs = json.loads(turns.context(last).split("：", 1)[1])["snapshots"]
    assert {ref["id"]: ref["map_reference"] for ref in refs} == {
        source: "faster", result["parents"][slow]: "slower",
    }
    assert "map_reference" not in turns.context(dict(last, snapshots=last["snapshots"][:1]))
    assert "map_reference" not in turns.context(dict(last, projection=None))
    assert "map_reference" not in turns.context(dict(last, pending_scope={"day": "2012-05-01"}))
    model.chat_json.side_effect = [
        dict(turn=dict(op="ui", source=source, ui=dict(mode="execute", target="map"))),
        dict(grant="open_map", reference="faster"),
    ]
    out = agent.answer("请在地图上标出刚才速度更高的那段", session_id=session)
    action, = out["actions"]
    assert action["result_id"] == source
    assert action["hour"] == result["compared_scopes"][fast]["hours"][0]
    assert action["sensor_id"] == "717462" and action["date"] == "2012-04-10"
    assert "reference" in model.chat_json.call_args.args[0][0]["content"]
    ledger = [dict(id=card["result_id"], scope=card["result"]["scope"],
                   rows=[card["result"]["items"][0]], dataset=dataset.source, version=dataset.version)
              for card in (first, second)]
    context = dict(projection=result, snapshots=ledger)
    model.chat_json.side_effect = None

    def grant(verdict, command=action):
        model.chat_json.return_value = verdict
        return action_plan.authorized(model, "map", "open_map", geographic=True,
                                      context=context, command=command)

    allowed = dict(grant="open_map", reference="faster")
    assert grant(allowed)
    condition = dict(comparator="gt", mph=30, met=True)
    for ref, ok in [(None, False), ("slower", False), ("faster", True)]:
        model.chat_json.return_value = dict(grant="open_map", comparator="gt", mph=30)
        if ref:
            model.chat_json.return_value["reference"] = ref
        assert action_plan.authorized(model, "map", "open_map", geographic=True, context=context,
                                      command=action, condition=condition) == ok
    assert not grant(dict(grant="open_map", reference="slower"))
    assert not grant(dict(grant="none"))
    assert not grant(dict(grant="open_map", comparator="gt", mph=20))
    assert not grant(allowed, dict(action, hour=7))
    assert not grant(allowed, dict(action, sensor_id="771667"))
    assert not grant(allowed, dict(action, date="2012-04-11"))
    other = dict(action, result_id=result["parents"][slow],
                 hour=result["compared_scopes"][slow]["hours"][0])
    assert not grant(allowed, other)
    assert grant(dict(grant="open_map", reference="slower"), other)
    assert grant(dict(grant="open_map", reference="direct"))
    result["items"][slow]["speed"] = result["items"][fast]["speed"]
    assert not grant(allowed)
    assert not grant(dict(grant="open_map", reference="slower"), other)
    context["snapshots"] = ledger[:1]
    assert not grant(dict(grant="open_map", reference="direct"))


def test_network_hour_reaches_real_daily_layer(dataset):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    model.chat_json.side_effect = [
        dict(turn=dict(op="query", change=dict(metric="speed", day="2012-04-10",
                                              group="network", hours=[14, 15]),
                       ui=dict(mode="execute", target="map"))),
        dict(grant="open_map"),
    ]
    out = agent.answer("打开4月10日下午两点的全网地图", session_id=uuid4().hex)
    action, = out["actions"]
    assert "sensor_id" not in action and action["hour"] == 14
    assert action["result_id"] == out["result_id"]
    path = f'/la-real-map?observation={action["date"]}&result_id={action["result_id"]}&hour={action["hour"]}'
    handler = SimpleNamespace(agent=SimpleNamespace(ds=dataset), path=path, _send=Mock())
    Handler.do_GET(handler)
    status, body, _ = handler._send.call_args.args
    assert status == 200
    day = json.JSONDecoder().raw_decode(body.decode().split("const DAY_RESULT = ", 1)[1])[0]
    assert day["date"] == "2012-04-10" and day["requested_hour"] == 14
    assert day["matches"] and all(m["hour"] == 14 for m in day["matches"])
    assert len(day["layer"]) == day["sensors"] > 1
    assert sum(slots[14][1] for slots in day["layer"].values()) == out["result"]["n_valid"]


@pytest.mark.parametrize("clock", ["下午三点", "14:30", "14点到16点"])
def test_map_rejects_wrong_or_partial_hour(dataset, clock):
    from engine import query_scope
    from engine.turn_plan import Turn
    q = f"打开4月10日{clock}的全网地图"
    state = dict(agent=SimpleNamespace(ds=dataset), lang="zh", last={}, signals={},
                 question=q, scope=query_scope.extract(q))
    plan = Turn(op="query", change=dict(metric="speed", day="2012-04-10",
                                        group="network", hours=[14, 15]),
                ui=dict(mode="execute", target="map"))
    out = turns.process(state, plan)
    assert not out["actions"] and out["result"]["kind"] == "constraint_error"


def _check_dated_map_authorization(dataset, grant, proposal):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    session = uuid4().hex
    model.chat_json.side_effect = [
        dict(turn=dict(op="query", change=dict(metric="speed", day="2012-04-17",
                                               hours=[17, 19], order="asc", limit=4))),
        proposal, dict(grant=grant),
        dict(turn=dict(op="read", positions=[1], selection_quote="第一名")),
    ]
    original = agent.answer("4月17日17点到19点最慢四个测点", session_id=session)
    assert len(original["result"]["items"]) == 4
    before = agent.session_snapshot(session)["last"]
    assert before["result_id"] == original["result_id"]
    with patch.object(turns.verified_query, "execute", wraps=turns.verified_query.execute) as query:
        out = agent.answer("请打开 2012 年 5 月 14 日下午三点的地图。", session_id=session)
    assert out["trace"]["action_authorized"] is (grant == "open_map")
    assert out["trace"]["task_contract"]["explicit_grant"] is (grant == "open_map")
    assert model.chat_json.call_count == 3
    if grant == "none":
        query.assert_not_called()
        assert out["trace"]["query_executed"] is False
        assert out["trace"]["effect_count"] == 0 and not out["actions"]
        assert "n_valid" not in out["result"] and not out.get("result_id")
        assert agent.session_snapshot(session)["last"] == before
        first = agent.answer("只看第一名。", session_id=session)
        assert not first["trace"]["query_executed"] and not first["actions"]
        assert first["result"]["items"] == original["result"]["items"][:1]
        return
    query.assert_called_once()
    assert out["trace"]["query_executed"] is True
    assert out["result"]["n_valid"] > 0
    action, = out["actions"]
    assert action["type"] == "open_map"
    assert (action["date"], action["hour"]) == ("2012-05-14", 15)
    assert action["result_id"] == out["result_id"]


@pytest.mark.parametrize("grant", ["none", "open_map"])
def test_page_plan_with_concrete_slice_is_checked_as_a_bound_query(dataset, grant):
    _check_dated_map_authorization(dataset, grant, dict(request=dict(task="navigate", target="map")))


@pytest.mark.parametrize("grant", ["none", "open_map"])
@pytest.mark.parametrize("proposal", [
    dict(intent_type="query_tool",tool="visualize_map",params=dict(hour=9),confidence=.97),
    dict(turn=dict(op="ui", ui=dict(target="map",mode="execute",day="2012-05-14"))),
    dict(turn=dict(op="query", change=dict(metric="speed", group="network",
                                            day="2012-05-14", hours=[15, 16]),
                   ui=dict(target="map", mode="execute", day="2012-05-14"))),
])
def test_map_proposal_cannot_drop_a_dated_hour(dataset, grant, proposal):
    _check_dated_map_authorization(dataset, grant, proposal)


@pytest.mark.parametrize("question,target,verdict,clarification", [
    ("能查看4月10日8点的实测地图吗？只问能否，不要打开。", "map", dict(grant="none"), []),
    ("能查看4月10日8点的均速地图吗？只问能否，不要打开。", "map", dict(grant="none"),
     [dict(reply="ability", quote="只问能否")]),
    ("能查看4月10日8点的均速地图吗？只问能否，不要打开。", "map", dict(grant="none"),
     [dict(reply="number", quote="not in the original utterance")]),
    ("Can I view the 2012-04-10 map at 08:00? Don't open it.", "map", TimeoutError(), []),
    ("Có thể xem bản đồ lúc 08:00 ngày 2012-04-10 không? Đừng mở.", "map", dict(grant="open_dashboard"), []),
    ("能查看4月10日的看板吗？不要打开。", "dashboard", dict(grant="none"), []),
    ("能看4月10日8点的地图吗？不要查均速，不要打开。", "map", dict(grant="none"),
     [dict(reply="cancel", quote="")]),
])
def test_mixed_view_denial_preserves_web_ranking(dataset, monkeypatch, question, target, verdict, clarification):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    session = uuid4().hex
    monkeypatch.setattr("agent_web._RESULT_STORE", {})
    monkeypatch.setattr(Handler, "agent", agent)
    handler = Handler.__new__(Handler)
    handler._send = Mock()
    change = dict(metric="speed", group="network", day="2012-04-10")
    if target == "map":
        change["hours"] = [8, 9]
    model.chat_json.side_effect = [
        dict(turn=dict(op="query", change=dict(metric="speed", day="2012-04-17",
                       hours=[17, 19], group="sensors", order="asc", limit=4))),
        dict(turn=dict(op="query", change=change, ui=dict(mode="execute", target=target,
                                                         day="2012-04-10"))),
        *clarification,
        verdict,
        dict(turn=dict(op="read", source="active", positions=[2], selection_quote="原来排第二的那个")),
    ]
    handler._serve_query("4月17日17点到19点最慢的四个测点是哪些？", session, {}, "zh", "manual", False)
    status, original = handler._send.call_args.args
    assert status == 200 and len(original["result"]["items"]) == 4
    context = {"context": {"result_id": original["result_id"]}}
    before = agent.session_snapshot(session)["last"]
    with patch.object(turns.verified_query, "execute", wraps=turns.verified_query.execute) as query:
        handler._serve_query(question, session, context, "zh", "manual", False)
        status, denied = handler._send.call_args.args
        assert status == 200 and denied["trace"]["action_authorized"] is False
        assert query.call_count == 0
        assert denied["trace"]["query_executed"] is False and not denied["actions"]
        assert not denied.get("result_id") and "n_valid" not in denied["result"]
        assert agent.session_snapshot(session)["last"] == before
        assert model.chat_json.call_count == 3 + len(clarification)
        handler._serve_query("原来排第二的那个呢？", session, context, "zh", "manual", False)
        status, second = handler._send.call_args.args
        assert query.call_count == 0
    assert status == 200 and not second["trace"]["query_executed"]
    assert second["result"]["items"] == original["result"]["items"][1:2]
    assert "718045" in second["answer"] and "10.28" in second["answer"]


@pytest.mark.parametrize("question", [
    "只查4月10日8点全网的平均速度，不要打开地图。",
    "Give me the network average speed at 08:00 on 2012-04-10. Don't open a map.",
    "Cho tôi tốc độ trung bình toàn mạng lúc 08:00 ngày 2012-04-10. Đừng mở bản đồ.",
])
def test_mixed_view_veto_keeps_an_independent_measurement(dataset, question):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    model.chat_json.side_effect = [
        dict(turn=dict(op="query", change=dict(metric="speed", day="2012-04-10",
                       group="network", hours=[8, 9]), ui=dict(mode="execute", target="map"))),
        dict(reply="number", quote=question.split(".")[0].split("，")[0]),
        dict(grant="none"),
    ]
    with patch.object(turns.verified_query, "execute", wraps=turns.verified_query.execute) as query:
        out = agent.answer(question, session_id=uuid4().hex)
    query.assert_called_once()
    assert model.chat_json.call_count == 3
    assert not out["actions"] and out["trace"]["action_authorized"] is False
    assert out["trace"]["query_executed"] and out["result"]["n_valid"] == 2402
    assert "49.16" in out["answer"]


@pytest.mark.parametrize("target,question,filters", [
    ("map", "打开4月10日的全网地图", dict(group="network")),
    ("dashboard", "打开4月10日的全网看板", dict(group="network")),
    ("map", "打开4月10日8点测点717462的地图", dict(sensor="717462", hours=[8, 9])),
])
def test_mixed_view_authorizes_once_before_matching_query(dataset, target, question, filters):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    model.chat_json.side_effect = [
        dict(turn=dict(op="query", change=dict(metric="speed", day="2012-04-10", **filters),
                       ui=dict(mode="execute", target=target))),
        dict(grant=action_plan.VIEW_ACTIONS[target]),
    ]
    with patch.object(turns.verified_query, "execute", wraps=turns.verified_query.execute) as query:
        out = agent.answer(question, session_id=uuid4().hex)
    assert query.call_count == 1 and model.chat_json.call_count == 2
    assert out["trace"]["task_contract"]["explicit_grant"] is True
    assert out["trace"]["action_authorized"] is True
    action, = out["actions"]
    assert action["type"] == action_plan.VIEW_ACTIONS[target]
    assert action["result_id"] == out["result_id"] and action["date"] == "2012-04-10"
    assert action.get("sensor_id") == filters.get("sensor")
    assert action.get("hour") == (8 if "hours" in filters else None)


@pytest.mark.parametrize("conflict", [
    dict(day="2012-04-11"), dict(hours=[9, 10]), dict(sensor="717462"),
    dict(group="sensors", limit=4),
])
def test_mixed_view_cannot_rebind_a_network_hour(dataset, conflict):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    change = dict(metric="speed", day="2012-04-10", hours=[8, 9], group="network")
    change.update(conflict)
    model.chat_json.side_effect = [
        dict(turn=dict(op="query", change=change, ui=dict(mode="execute", target="map"))),
        dict(grant="open_map"),
    ]
    with patch.object(turns.verified_query, "execute") as query:
        out = agent.answer("打开4月10日8点全网地图", session_id=uuid4().hex)
    assert query.call_count == 0 and model.chat_json.call_count == 1
    assert not out["actions"] and not out["trace"]["query_executed"]
    assert not out.get("result_id") and out["trace"]["action_authorized"] is False


def test_dated_map_consultation_does_not_reuse_weekly_index(dataset):
    from engine.query_scope import extract
    from engine.turn_plan import Turn
    question="2012年4月21日上午十点的实测地图能看吗？"
    state=dict(agent=SimpleNamespace(ds=dataset), lang="zh", last={"tool":"weekly_diagnosis"},
               question=question, scope=extract(question), signals={})
    out=turns.process(state,Turn(op="ui",ui=dict(mode="ask",target="map")))
    assert "2012-04-21" in out["answer"] and "10:00" in out["answer"]
    assert not out.get("actions") and not out["trace"]["query_executed"]


@pytest.mark.parametrize("plan", [
    dict(intent_type="meta_export", confidence=.99), dict(request=dict(task="export_chat")),
])
@pytest.mark.parametrize("lang,question", [
    ("zh", "请现在把整段对话导出为诊断 JSON。"),
    ("en", "Download the diagnostics for this entire conversation now."),
    ("vi", "Hãy tải xuống bản chẩn đoán JSON của toàn bộ cuộc trò chuyện này."),
])
def test_whole_chat_export_requires_a_separate_grant(dataset, lang, question, plan):
    model = Mock()
    agent = TrafficAgent(dataset, llm=model)
    model.chat_json.side_effect = [plan, dict(grant="export_chat")]
    out = agent.answer(question, lang=lang, lang_mode="manual", session_id=uuid4().hex)
    action, = out["actions"]
    assert action == {"type": "export_chat", "action_id": action["action_id"]}
    assert action["action_id"] and out["trace"]["action_authorized"] is True
    assert out["trace"]["effect_count"] == 1 and not out["trace"]["query_executed"]
    assert model.chat_json.call_count == 2
    assert model.chat_json.call_args.args[0][-1] == {"role": "user", "content": question}


@pytest.mark.parametrize("question,verdict", [
    ("只问是否支持导出对话，不执行。", dict(grant="none")),
    ("Can I download the conversation? Don't do it.", dict(grant="none")),
    ("Tôi chỉ hỏi, đừng tải cuộc trò chuyện xuống.", dict(grant="none")),
    ("只导出这张结果卡。", dict(grant="export_result")),
    ("导出本次对话", TimeoutError()),
    ("导出本次对话", dict(grant="export_chat", extra=True)),
])
def test_chat_export_rejects_stale_or_wrong_grants(question, verdict):
    from engine.intent_decision import decide
    from engine.turn_effects import finalize

    model = Mock()
    model.chat_json.side_effect = [verdict]
    plan = {"intent_type": "meta_export"}
    state = dict(decision=decide(plan, {"validated": plan}, 1, []), lang="zh",
                 agent=SimpleNamespace(llm=model), question=question, confirmed_action="export_chat")
    out = dict(via="meta-export", planner_status="ok", result=dict(kind="meta_export"),
               actions=[dict(type="export_chat")])
    finalize(state, out)
    model.chat_json.assert_called_once()
    assert out["actions"] == [] and not out["trace"]["action_authorized"]
    assert out["via"] == "export-help" and out["result"]["kind"] == "export_help"
    assert out["trace"]["effect_count"] == 0 and "未下载" in out["answer"]


def test_chat_export_cannot_come_from_a_card_or_planner_outage(dataset):
    accepted, error = action_plan.validate_action(
        dict(action="export_chat", arguments={}), dict(result_id="card"))
    assert not accepted and error["code"] == "unknown_action"
    model = Mock()
    model.chat_json.side_effect = TimeoutError()
    agent = TrafficAgent(dataset, llm=model)
    for question in ("只问是否支持导出对话，不执行。", "请下载本次对话历史。"):
        out = agent.answer(question, session_id=uuid4().hex)
        assert not out.get("actions") and out["trace"]["effect_count"] == 0
        assert out["via"] != "meta-export"


def test_browser_chat_export_is_authorized_once_and_separate_from_card_formats():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    script = html[html.index("const completedActions"):html.index("function addQ(")]
    run_js("""
        const assert=require('node:assert/strict'), sessionStorage=new Map();
        const EXPORTS=[{result_id:'card'}], downloads=[];
        function autoDiagnose(){downloads.push('chat')}
        function exportOne(id,kind){downloads.push(kind)}
    """ + script + """
        const chat={type:'export_chat',action_id:'one'};
        const grant={action_authorized:true,effect_count:1};
        applyActionPlan([chat]);
        applyActionPlan([chat],{...grant,action_authorized:false});
        applyActionPlan([chat,chat],grant);
        applyActionPlan([{...chat,action_id:null}],grant);
        applyActionPlan([{...chat,result_id:'card'}],grant);
        const card={type:'export_result',result_id:'card',format:'csv'};
        applyActionPlan([card]);
        applyActionPlan([card],{...grant,action_authorized:false});
        applyActionPlan([card],{...grant,effect_count:0});
        applyActionPlan([card,card],grant);
        applyActionPlan([{type:'export_result',result_id:'card',format:'diagnose'}],grant);
        assert.deepEqual(downloads,[]);
        applyActionPlan([chat],grant);
        applyActionPlan([chat],grant);
        applyActionPlan([{type:'export_result',result_id:'card',format:'csv'}],grant);
        assert.deepEqual(downloads,['chat','csv']);
    """)


def test_attachments_and_late_reads_are_isolated_by_conversation():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    threads = (STATIC / "threads.js").read_text(encoding="utf-8")
    script = threads[threads.index("function threadLabel"):threads.index("async function persistTurn")]
    script += threads[threads.index("async function deleteThread"):threads.index("async function restoreThreads")]
    script += html[html.index("var attachedFiles="):html.index("uploadInput.onchange")]
    script += html[html.index("function autoDiagnose"):html.index("function procPanel")]
    script += html[html.index("const completedActions"):html.index("function addQ(")]
    script += html[html.index("async function ask(q)"):html.index("send.onclick=")]
    run_js("""
        const assert=require('node:assert/strict'), noop=()=>{};
        const uploadInput={},uploadStatus={},send={},t={focus:noop},window={},location={href:'/'};
        const document={body:{classList:{contains:()=>false}}},sessionStorage={setItem:noop,removeItem:noop};
        const selectedDataset=null,LANG='zh',LANG_MODE='manual',languageRevision=0,CURINFO={};
        const lastSave=Promise.resolve(),listThreads=noop,matchMedia=()=>({matches:false});
        const readRecords=async()=>[{q:'old',d:{answer:'saved'}}],historyNotice=assert.fail;
        const redrawConversation=noop,setView=noop,addQ=noop,thinkingHTML=noop;
        const addMsg=()=>({parentNode:{remove:noop}}),addA=d=>HISTORY.push({q:'test',d});
        const apiURL=x=>x,datasetHeaders=()=>({}),currentResultContext=()=>null;
        let SESSION_ID='A',HISTORY=[{q:'A',d:{answer:'first'}}],PENDING_Q='',PENDING_DQ='',roadDraft={};
        const requests=[],downloads=[],dl=(name,body)=>downloads.push(JSON.parse(body));
        const fetch=async(url,opts)=>{
          requests.push(JSON.parse(opts.body));
          return {ok:true,json:async()=>({trace:{action_authorized:true,effect_count:1},
            actions:[{type:'export_chat',action_id:String(requests.length)}]})};
        };
        const confirm=()=>true,IDBKeyRange={only:id=>id},conversationDB={transaction:()=>{
          const tx={objectStore:()=>({delete:noop,index:()=>({openCursor:()=>({})})})};
          queueMicrotask(()=>tx.oncomplete());return tx;
        }};
    """ + script + """
        (async()=>{
          await uploadFiles([{name:'a.txt',text:async()=>'only-A'}]);
          DIAG_JS_ERRORS.push({msg:'error-A'});
          let finish, reject;
          const read=uploadFiles([{name:'late.txt',text:()=>new Promise(ok=>{finish=ok})}]);
          const failed=uploadFiles([{name:'fail.txt',text:()=>new Promise((_,no)=>{reject=no})}]);
          await switchThread(null);
          const b=SESSION_ID;
          reject(Error('late failure'));await failed;
          assert.equal(uploadStatus.textContent,'');
          await ask('empty');
          assert.deepEqual(requests[0].attachments,[]);
          assert.deepEqual(downloads[0].attached_files,[]);
          assert.deepEqual(downloads[0].js_errors,[]);
          await uploadFiles([{name:'b.md',text:async()=>'only-B'}]);
          await ask('B');
          await switchThread('A');
          finish('late-A');await read;
          await ask('A');
          for(const [i,expected] of [[1,'only-B'],[2,'only-A']]){
            assert.deepEqual(requests[i].attachments.map(f=>f.preview),[expected]);
            assert.deepEqual(downloads[i].attached_files.map(f=>f.preview),[expected]);
          }
          assert.deepEqual(downloads[2].js_errors,[{msg:'error-A'}]);
          assert.match(uploadStatus.textContent,/a[.]txt/);
          await deleteThread(b);
          assert(!threadExtras.has(b));
          assert.equal(attachedFiles.length,1);
          await deleteThread('A');
          assert.equal(uploadStatus.textContent,'');
          assert.equal(threadExtras.size,0);
          await ask('new');
          assert.deepEqual(requests[3].attachments,[]);
          assert.deepEqual(downloads[3].attached_files,[]);
          assert.deepEqual(downloads[3].js_errors,[]);
        })().catch(err=>{console.error(err);process.exitCode=1});
    """)


def test_data_request_survives_incompatible_view_without_a_metric_keyword(dataset):
    model = Mock()
    actor = TrafficAgent(dataset, llm=model)
    model.chat_json.side_effect = [
        {"request": {"task": "data", "answer": "number"}},
        dict(turn=dict(op="query", change=dict(metric="speed", day="2012-04-10",
                       group="network", hours=[8, 9]), ui=dict(mode="execute", target="map"))),
        dict(grant="none"),
    ]
    out = actor.answer("只告诉我4月10日8点全网的读数，给一个数字，不要开图。", session_id=uuid4().hex)
    assert out["trace"]["query_executed"] and out["result"]["n_valid"] == 2402
    assert not out.get("actions") and "49.16" in out["answer"]


@pytest.mark.parametrize("winner,reference", [("higher","faster"), ("lower","slower")])
def test_verified_winner_can_bind_a_map_without_copying_an_id(winner, reference):
    from engine.turn_plan import Request, Turn
    proposal = dict(turn=dict(op="ui", source="displayed", ui=dict(mode="execute", target="map")))
    bound = Request(task="data", winner=winner).bind(proposal, "Map the comparison winner.")
    assert Turn.model_validate(bound["turn"]).source == reference
    assert proposal["turn"]["source"] == "displayed"
    with pytest.raises(ValueError):
        Turn(op="ui", source=reference, ui=dict(mode="execute", target="map",
                                                condition=dict(comparator="gt", mph=30)))
