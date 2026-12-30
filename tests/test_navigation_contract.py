"""Offline navigation checks at the graph, result-card and browser boundaries."""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from pydantic import ValidationError
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_deepseek import ChatDeepSeek

import agent_web
from agent_web import Handler, _action_response
from engine import action_plan, evidence, geo, turns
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


def test_full_sensor_cards_map_and_report_use_tool_results(dataset):
    agent = TrafficAgent(dataset, llm=None)
    runtime = SimpleNamespace(context={"agent": agent})
    _, weekly = agent_web.compare_periods.func(runtime)
    _, anomalies = agent_web.detect_anomalies.func(runtime, road_id="METR-773062")
    legacy = [dict(tool=d["tool"], result=agent._trim(d["tool"], d["result"]))
              for d in (weekly, anomalies)]
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    script = html[html.index("const esc=s=>"):html.index("\n\n", html.index("const num="))]
    script += html[html.index("function renderResult("):html.index("function gColor(")]
    script += html[html.index("function flatten("):html.index("function exportAll(")]
    run_js(script + "const cards=" + json.dumps([weekly, anomalies, *legacy]) + r""";
        const assert=require('node:assert/strict'), LANG='zh', L=String, threadLabel=zh=>zh;
        const location={origin:'https://example.invalid'}, HISTORY=[], EXPORTS=[], EXPORT_Q=[];
        let report;
        function dl(name,text){report=text}
        function render(d){
          EXPORTS[0]=d;
          exportOne(0,'report');
          return renderResult(d.tool,d.result);
        }
        const ids=cards[0].result.ranking.slice(0,3).map(x=>x.road_id.replace(/^METR-/,''));
        for(const d of [cards[0],cards[2]]){
          const card=render(d);
          assert.ok(card.includes('>202</div><div class="l">参评测点'));
          assert.ok(card.includes('>0.820</div><div class="l">最大 ΔC'));
          assert.ok(card.includes('data-ids="'+ids.join(',')+'"'));
          assert.ok(report.includes('METR-718045 · ΔC = 0.8197 · 有效配对 665 / 672'));
        }
        for(const d of [cards[1],cards[3]]){
          const card=render(d);
          assert.ok(card.includes('>672</div><div class="l">W1 记录'));
          assert.ok(card.includes('>6</div><div class="l">检出异常'));
          assert.ok(card.includes('>0.89%</div>'));
          assert.ok(card.includes('data-ids="773062"'));
          assert.ok(report.includes('METR-773062 · W1 记录 672 · 检出异常 6 · 异常率 0.89%'));
        }
        const weekly=result=>render({tool:'compare_periods',result});
        assert.ok(weekly({}).includes('>—</div><div class="l">参评测点'));
        const empty=weekly({ranking:[],ranking_top:cards[0].result.ranking});
        assert.ok(empty.includes('>0</div><div class="l">参评测点'));
        assert.ok(!empty.includes('data-ids=') && !report.includes('METR-717462'));
        assert.ok(!weekly({ranking:[{delta_c:null}]}).includes('+0.000'));
        const missing=render({tool:'detect_anomalies',result:{anomaly_rate:null}});
        assert.equal(missing.match(/>—<\/div>/g).length,3);
        assert.ok(!report.includes('0.00%'));
        const zero=render({tool:'detect_anomalies',result:{n_w1_records:1,n_anomalies:0,anomaly_rate:0}});
        assert.ok(zero.includes('>0</div><div class="l">检出异常'));
        assert.ok(zero.includes('>0.00%</div>') && report.includes('0.00%'));
    """)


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


def _native_reply(text, *calls):
    message = AIMessage(content=text, tool_calls=list(calls))
    return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture
def native_navigation(dataset, monkeypatch, request):
    model = Mock(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid")
    agent = TrafficAgent(dataset, llm=model)
    monkeypatch.setattr(agent_web, "_RESULT_STORE", {})
    monkeypatch.setattr(Handler, "agent", agent)
    generate = Mock()
    monkeypatch.setattr(ChatDeepSeek, "_generate", generate)
    structured = ChatDeepSeek.with_structured_output

    def navigation_review(self, schema, **kwargs):
        if schema is agent_web.ScopeVerdict:
            return Mock(invoke=Mock(return_value=schema(supported=True, unstated_assumptions=[])))
        return structured(self, schema, **kwargs)

    monkeypatch.setattr(ChatDeepSeek, "with_structured_output", navigation_review)
    request.addfinalizer(agent_web._web_graph.cache_clear)
    request.addfinalizer(agent_web._web_graph(agent).checkpointer.conn.close)
    handler = Handler.__new__(Handler)
    handler._send = Mock()
    return handler, uuid4().hex, model, generate


def _map_turn(native_navigation, question, name, args, rid=None):
    handler, session, _, generate = native_navigation
    generate.side_effect = [_native_reply("", dict(name=name, id=uuid4().hex, args=args)),
                            _native_reply("已收到。")]
    handler._send.reset_mock()
    handler._serve_query(question, session, {"context": {"result_id": rid}}, "zh", "manual", False)
    handler._send.assert_called_once()
    status, out = handler._send.call_args.args
    assert status == 200, out
    return out


def _assert_map_error(out, name):
    assert out["trace"]["tool_calls"] == [dict(name=name, status="error")]
    assert out["trace"]["evidence"][0]["artifact"] is None
    assert not out["trace"]["action_authorized"] and out["trace"]["effect_count"] == 0
    assert not out["actions"] and not out.get("result_id")


def _sensor_board(native_navigation, date="2012-05-15", hours=(15, 16), order="asc"):
    ranked = _map_turn(native_navigation, f"{date} {hours[0]}到{hours[1]}时测点按均速{order}排前三，只列榜。",
                       "sensor_ranking", dict(date=date, hours=list(hours), order=order, limit=3))
    assert ranked["tool"] == "verified_query" and len(ranked["result"]["items"]) == 3
    assert not ranked["actions"] and not ranked["trace"]["action_authorized"]
    native_navigation[2].chat_json.assert_not_called()
    return ranked


def test_native_sensor_rank_grant_evidence(native_navigation):
    handler, session, model, _ = native_navigation
    ranked = _sensor_board(native_navigation)
    rid = ranked["result_id"]
    second = ranked["result"]["items"][1]
    assert second["sensor"] == "763995"
    stored = agent_web._get_result(rid)
    runtime = SimpleNamespace(
        context=dict(agent=handler.agent, question="只说明第二名在哪里，不要打开地图。", lang="zh",
                     active=rid, cards={rid: stored}),
        state=agent_web._web_graph(handler.agent).get_state({"configurable": {"thread_id": session}}).values)
    model.chat_json.return_value = dict(grant="none")
    with (patch.object(action_plan, "authorized", wraps=action_plan.authorized) as authorize,
          patch.object(agent_web.hourly_speed, "slowest") as slowest,
          patch.object(agent_web.dashboard_data, "query") as dashboard):
        # Direct .func probes bypass ToolCallLimitMiddleware. Each simulates one fresh run.
        runtime.state["run_tool_call_count"] = {"open_day": 1}
        with pytest.raises(ValidationError):
            agent_web.open_day.func(runtime, page="open_map", date="2012-05-15", hour=15, sensor_id="763995")
        assert authorize.call_args.kwargs["observations"] == [ranked["trace"]["evidence"][0]["content"]]
        runtime.state["run_tool_call_count"] = {"map_result": 1}
        with pytest.raises(ValidationError):
            agent_web.map_result.func(runtime, position=2)
        assert authorize.call_count == model.chat_json.call_count == 2
        assert json.loads(authorize.call_args.kwargs["observations"][0]) == dict(
            position=2, items=[second], scope=ranked["result"]["scope"])
        slowest.assert_not_called()
        dashboard.assert_not_called()
    assert agent_web._get_result(rid) == stored


def test_native_sensor_rank_current_turn_precedes_previous_board(native_navigation):
    handler, session, model, generate = native_navigation
    old = _sensor_board(native_navigation, "2012-04-17", (0, 1), "desc")
    model.chat_json.return_value = dict(grant="none")
    generate.side_effect = [
        _native_reply("", dict(name="sensor_ranking", id="latest", args=dict(
            date="2012-05-15", hours=[15, 16], limit=2, order="asc"))),
        _native_reply("", dict(name="open_day", id="attempt", args=dict(
            page="open_map", date="2012-05-15", hour=15, sensor_id="763995"))),
        _native_reply("仅列出排名。"),
    ]
    with (patch.object(action_plan, "authorized", wraps=action_plan.authorized) as authorize,
          patch.object(agent_web.hourly_speed, "slowest") as slowest):
        handler._serve_query("改为5月15日15点最慢两处，不打开地图。", session,
                             {"context": {"result_id": old["result_id"]}}, "zh", "manual", False)
        slowest.assert_not_called()
    status, out = handler._send.call_args.args
    assert status == 200 and not out["actions"] and not out["trace"]["action_authorized"]
    ranked, denied = out["trace"]["evidence"]
    assert ranked["status"] == "success" and denied["status"] == "error"
    authorize.assert_called_once()
    assert authorize.call_args.kwargs["observations"] == [ranked["content"]]
    assert out["result_id"] != old["result_id"] and out["result"]["scope"]["day"] == "2012-05-15"


def test_native_sensor_rank_inline_only(native_navigation):
    _, _, model, _ = native_navigation
    board = _sensor_board(native_navigation)
    selected = _map_turn(native_navigation, "只看第二名", "read_rank", dict(position=2), board["result_id"])
    assert selected["result_id"] == board["result_id"] and not selected["actions"]
    row, = selected["result"]["items"]
    inline = _map_turn(native_navigation, "在对话里显示该点地图，不跳页。", "daily_slowest_sensor",
                       dict(date=row["day"], hour=selected["result"]["scope"]["hours"][0],
                            sensor_id=row["sensor"], show_map=True), selected["result_id"])
    assert inline["result"]["show_map"] and inline["result"]["sensor_id"] == row["sensor"]
    assert inline["result"]["mean_mph"] == pytest.approx(row["speed"])
    assert not inline["actions"] and inline["trace"]["effect_count"] == 0
    model.chat_json.assert_not_called()


@pytest.mark.parametrize("date,hour,order,position", [
    ("2012-05-15", 15, "asc", 2), ("2012-04-17", 0, "desc", 3),
])
def test_native_sensor_rank_map(native_navigation, date, hour, order, position):
    handler, _, model, _ = native_navigation
    board = _sensor_board(native_navigation, date, (hour, hour + 1), order)
    rid = board["result_id"]
    row = board["result"]["items"][position - 1]
    before = json.loads(json.dumps(board["result"]))
    model.chat_json.return_value = dict(grant="open_map")
    with (patch.object(turns.verified_query, "execute") as rank,
          patch.object(agent_web.dashboard_data, "query") as dashboard,
          patch.object(action_plan, "authorized", wraps=action_plan.authorized) as authorize):
        out = _map_turn(native_navigation, f"现在跳到地图定位刚才第{position}名。", "map_result",
                        dict(position=position), rid)
        rank.assert_not_called()
        dashboard.assert_not_called()
    assert out["trace"]["tool_calls"] == [dict(name="map_result", status="success")]
    assert out["trace"]["action_authorized"] and out["trace"]["effect_count"] == 1
    assert not out["trace"]["query_executed"]
    action, = out["actions"]
    assert action["result_id"] == out["result_id"] == rid
    assert (action["type"], action["date"], action["hour"], action["sensor_id"]) == (
        "open_map", date, hour, row["sensor"])
    authorize.assert_called_once()
    model.chat_json.assert_called_once()
    assert authorize.call_args.kwargs["command"] == action
    observation, = authorize.call_args.kwargs["observations"]
    assert json.loads(observation) == dict(position=position, items=[row], scope=before["scope"])
    assert set(agent_web._RESULT_STORE) == {rid}
    assert agent_web._get_result(rid)["result"] == before
    handler.path = f"/la-real-map?observation={date}&result_id={rid}&sensor={row['sensor']}&hour={hour}"
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    script = html[html.index("function observationMapURL"):html.index("function mapLinkHTML")]
    script += html[html.index("function navigationURL"):html.index("function applyActionPlan")]
    run_js(script + f"require('node:assert/strict').equal(navigationURL({json.dumps(action)}), {json.dumps(handler.path)});")
    handler.do_GET()
    status, body, _ = handler._send.call_args.args
    assert status == 200
    day = json.JSONDecoder().raw_decode(body.decode().split("const DAY_RESULT = ", 1)[1])[0]
    assert (day["date"], day["requested_hour"], day["sensor_id"]) == (date, hour, row["sensor"])
    assert day["mean_mph"] == pytest.approx(row["speed"])


@pytest.mark.parametrize("hours,position", [((14, 16), 2), ((15, 16), 4)])
def test_native_sensor_rank_invalid_scope(native_navigation, hours, position):
    _, _, model, _ = native_navigation
    rid = _sensor_board(native_navigation, hours=hours)["result_id"]
    model.chat_json.return_value = dict(grant="open_map")
    with patch.object(agent_web.hourly_speed, "slowest") as slowest:
        denied = _map_turn(native_navigation, f"跳到地图看第{position}名", "map_result", dict(position=position), rid)
        _assert_map_error(denied, "map_result")
        slowest.assert_not_called()
        model.chat_json.assert_not_called()


def test_native_sensor_rank_expired(native_navigation, monkeypatch):
    handler, session, model, generate = native_navigation
    rid = _sensor_board(native_navigation)["result_id"]
    monkeypatch.setattr(agent_web, "_time", Mock(time=Mock(return_value=agent_web._time.time() + agent_web._RESULT_TTL_SEC + 1)))
    generate.reset_mock()
    handler._send.reset_mock()
    with patch.object(agent_web.hourly_speed, "slowest") as slowest:
        handler._serve_query("跳到地图看第二名", session, {"context": {"result_id": rid}}, "zh", "manual", False)
        handler._send.assert_called_once_with(409, {"error": "stale_result"})
        generate.assert_not_called()
        model.chat_json.assert_not_called()
        slowest.assert_not_called()


def test_native_midnight_map_replay(native_navigation):
    handler, _, model, _ = native_navigation
    model.chat_json.side_effect = [dict(grant="open_map"), dict(grant="open_map")]
    first = _map_turn(native_navigation, "打开5月13日零点测点764858的地图", "open_day",
                      dict(page="open_map", date="2012-05-13", hour=0, sensor_id="764858"))
    assert first["tool"] == "dashboard_stats" and first["trace"]["query_executed"]
    replay = _map_turn(native_navigation, "再打开刚才的地图", "map_result", {}, first["result_id"])
    assert not replay["trace"]["query_executed"] and model.chat_json.call_count == 2
    for out in (first, replay):
        assert out["trace"]["action_authorized"] and out["trace"]["effect_count"] == 1
        action, = out["actions"]
        assert action["type"] == "open_map" and action["result_id"] == out["result_id"] == first["result_id"]
        assert (action["date"], action["hour"], action["sensor_id"]) == ("2012-05-13", 0, "764858")
        handler.path = ("/la-real-map?observation={date}&result_id={result_id}"
                        "&sensor={sensor_id}&hour={hour}").format(**action)
        handler.do_GET()
        status, body, _ = handler._send.call_args.args
        assert status == 200
        day = json.JSONDecoder().raw_decode(body.decode().split("const DAY_RESULT = ", 1)[1])[0]
        match, = day["matches"]
        assert (day["date"], day["requested_hour"]) == ("2012-05-13", 0)
        assert (match["sensor_id"], match["hour"]) == ("764858", 0)
        assert day["layer"]["764858"][0] == pytest.approx([65.275463, 12])
    assert first["actions"][0]["action_id"] != replay["actions"][0]["action_id"]


def test_native_daily_map_replay_binds_cached_sensor(native_navigation):
    handler, _, model, _ = native_navigation
    first = _map_turn(native_navigation, "查5月13日零点测点764858的最低车速", "daily_slowest_sensor",
                      dict(date="2012-05-13", hour=0, sensor_id="764858"))
    assert first["tool"] == "daily_slowest_sensor" and first["result"]["available"]
    model.chat_json.return_value = dict(grant="open_map")
    replay = _map_turn(native_navigation, "打开刚才测点的地图", "map_result", {}, first["result_id"])
    assert replay["trace"]["action_authorized"] and not replay["trace"]["query_executed"]
    action, = replay["actions"]
    assert action["type"] == "open_map" and action["result_id"] == replay["result_id"] == first["result_id"]
    assert (action["date"], action["hour"], action["sensor_id"]) == ("2012-05-13", 0, "764858")
    path = "/la-real-map?observation={date}&result_id={result_id}&hour={hour}&sensor=".format(**action)
    handler.path = path + action["sensor_id"]
    handler.do_GET()
    status, body, _ = handler._send.call_args.args
    assert status == 200
    day = json.JSONDecoder().raw_decode(body.decode().split("const DAY_RESULT = ", 1)[1])[0]
    assert (day["date"], day["requested_hour"], day["sensor_id"]) == ("2012-05-13", 0, "764858")
    assert day["matches"] == first["result"]["matches"]
    assert "_trace" not in day and "show_map" not in day
    handler.path = path.split("&sensor=")[0]
    handler.do_GET()
    assert handler._send.call_args.args == (400, {"error": "invalid sensor scope"})
    handler.path = path.replace("&hour=0", "") + action["sensor_id"]
    handler.do_GET()
    assert handler._send.call_args.args == (409, {"error": "result scope mismatch"})

    handler.path = path + "717462"
    handler.do_GET()
    assert handler._send.call_args.args == (400, {"error": "invalid sensor scope"})


@pytest.mark.parametrize("date,hour,sensor,suffix", [
    ("2012-06-01", 3, None, ""), ("2012-05-13", 0, "760987", "&sensor=760987"),
])
def test_native_open_day_without_samples(native_navigation, date, hour, sensor, suffix):
    handler, _, model, _ = native_navigation
    handler.path = f"/la-real-map?observation={date}&hour={hour}{suffix}"
    handler.do_GET()
    assert handler._send.call_args.args == (404, {"error": "no_samples"})
    model.chat_json.return_value = dict(grant="open_map")
    out = _map_turn(native_navigation, f"打开{date} {hour}时{sensor or '全网'}地图", "open_day",
                    dict(page="open_map", date=date, hour=hour, sensor_id=sensor))
    _assert_map_error(out, "open_day")
    assert not agent_web._RESULT_STORE


@pytest.mark.parametrize("source,params", [
    ("daily_slowest_sensor", dict(hour=3)), ("observed_speed", dict(hours=[3, 4])),
])
@pytest.mark.parametrize("date,sensor", [
    ("2012-06-01", None), ("2012-05-13", "760987"),
])
def test_native_map_result_without_samples(native_navigation, source, params, date, sensor):
    _, _, model, _ = native_navigation
    first = _map_turn(native_navigation, f"{date}凌晨3点{sensor or '全网'}有观测吗？", source,
                      dict(date=date, sensor_id=sensor, **params))
    assert first["result"]["available"] is False and not first["actions"]
    assert first["result"].get("sensor_id") == sensor
    model.chat_json.return_value = dict(grant="open_map")
    out = _map_turn(native_navigation, "打开刚才的地图", "map_result", {}, first["result_id"])
    _assert_map_error(out, "map_result")
    assert set(agent_web._RESULT_STORE) == {first["result_id"]}


@pytest.mark.parametrize("name,args", [
    ("open_day", dict(page="open_map", date="2012-05-13", hour=0, sensor_id="764858")),
    ("map_result", {}),
])
def test_native_denied_map_reads_no_observations(native_navigation, name, args):
    _, _, model, _ = native_navigation
    first = _map_turn(native_navigation, "5月13日零点测点764858均速", "observed_speed",
                      dict(date="2012-05-13", hours=[0, 1], sensor_id="764858"))
    rid = first["result_id"]
    before = agent_web._get_result(rid)
    model.chat_json.return_value = dict(grant="none")
    with (patch.object(agent_web.dashboard_data, "query", wraps=agent_web.dashboard_data.query) as dashboard,
          patch.object(agent_web.hourly_speed, "slowest", wraps=agent_web.hourly_speed.slowest) as slowest,
          patch.object(evidence, "hourly_summary", wraps=evidence.hourly_summary) as hourly,
          patch.object(evidence, "day_layer", wraps=evidence.day_layer) as layer):
        out = _map_turn(native_navigation, "这张地图可以看吗？不要打开。", name, args, rid)
        model.chat_json.assert_called_once()
        _assert_map_error(out, name)
        assert not out["trace"]["query_executed"] and agent_web._get_result(rid) == before
        for read in (dashboard, slowest, hourly, layer):
            read.assert_not_called()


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
def test_mixed_view_denial_preserves_web_ranking(
    native_navigation, question, target, verdict, clarification
):
    handler, session, model, generate = native_navigation
    model.chat_json.side_effect = [verdict]
    ranking = "4月17日17点到19点最慢的四个测点是哪些？"
    follow = "原来排第二的那个呢？"
    rank = dict(date="2012-04-17", hours=[17, 19], limit=4, order="asc")
    view = dict(page=action_plan.VIEW_ACTIONS[target], date="2012-04-10",
                hour={"map": 8, "dashboard": None}[target])
    # Even a model-supplied interpretation or invented quote cannot authorize a view.
    interpretation = "".join(json.dumps(c, ensure_ascii=False) for c in clarification)

    def replies():
        yield _native_reply("", dict(name="sensor_ranking", id="rank", args=rank))
        yield _native_reply("已列出四个测点。")
        yield _native_reply(interpretation, dict(name="open_day", id="view", args=view))
        yield _native_reply("未打开页面。")
        yield _native_reply("", dict(name="read_rank", id="second", args=dict(position=2)))
        # The model sees only the text evidence, not the server's result card.
        row, = json.loads(generate.call_args.args[0][-1].content)["items"]
        yield _native_reply("{sensor}，{speed:.2f} mph".format(**row))

    generate.side_effect = replies()
    handler._serve_query(ranking, session, {}, "zh", "manual", False)
    status, original = handler._send.call_args.args
    assert status == 200, original
    assert original["trace"]["query_executed"] and not original["actions"]
    items = original["result"]["items"]
    assert [row["sensor"] for row in items] == ["763995", "718045", "717573", "773939"]
    assert all((row["day"], row["hours"], row["count"]) == ("2012-04-17", "17:00–19:00", 24)
               for row in items)
    assert items[1]["speed"] == pytest.approx(10.28212632275)
    rid = original["result_id"]
    context = {"context": {"result_id": rid}}
    before = agent_web._get_result(rid)
    assert before["session_id"] == session and before["result"] == original["result"]
    with (patch.object(turns.verified_query, "execute", wraps=turns.verified_query.execute) as query,
          patch.object(agent_web.dashboard_data, "query", wraps=agent_web.dashboard_data.query) as dashboard):
        handler._serve_query(question, session, context, "zh", "manual", False)
        status, denied = handler._send.call_args.args
        assert status == 200 and denied["trace"]["action_authorized"] is False
        assert denied["trace"]["tool_calls"] == [dict(name="open_day", status="error")]
        assert denied["trace"]["effect_count"] == 0
        assert denied["trace"]["query_executed"] is False and not denied["actions"]
        assert not denied.get("result_id") and "n_valid" not in denied["result"]
        assert agent_web._get_result(rid) == before and set(agent_web._RESULT_STORE) == {rid}
        model.chat_json.assert_called_once()
        check = model.chat_json.call_args
        assert check.args[0][-1] == {"role": "user", "content": question}
        assert check.kwargs["schema"] is action_plan.VIEW_GRANTS[view["page"]]
        assert generate.call_count == 4
        query.assert_not_called()
        dashboard.assert_not_called()

        handler._serve_query(follow, session, context, "zh", "manual", False)
        status, second = handler._send.call_args.args
        query.assert_not_called()
        dashboard.assert_not_called()
    assert status == 200 and not second["trace"]["query_executed"]
    assert not second["actions"] and not second["trace"]["action_authorized"]
    assert second["trace"]["tool_calls"] == [dict(name="read_rank", status="success")]
    assert second["result_id"] == rid and agent_web._get_result(rid)["result"] == original["result"]
    assert second["result"]["items"] == items[1:2]
    assert second["result"]["scope"] == original["result"]["scope"]
    assert "718045" in second["answer"] and "10.28" in second["answer"]
    assert generate.call_count == 6
    model.chat_json.assert_called_once()
    messages = generate.call_args.args[0]
    assert [m.content for m in messages if m.type == "human"] == [ranking, question, follow]
    ranked, rejected, selected = [m for m in messages if m.type == "tool"]
    assert (ranked.tool_call_id, ranked.name, ranked.status) == ("rank", "sensor_ranking", "success")
    assert ranked.artifact["result"] == original["result"]
    assert ranked.content == original["trace"]["evidence"][0]["content"]
    assert json.loads(ranked.content)["items"] == items
    assert (rejected.tool_call_id, rejected.status, rejected.artifact) == ("view", "error", None)
    assert selected.tool_call_id == "second" and selected.artifact["result"]["items"] == items[1:2]
    assert json.loads(selected.content)["items"] == items[1:2]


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


@pytest.mark.parametrize("draft", ["", "正在查询。"])
def test_native_invalid_tool_call_does_not_replay_previous_export(native_navigation, subtests, draft):
    handler, session, model, generate = native_navigation
    graph = agent_web._web_graph(handler.agent)
    config = {"configurable": {"thread_id": session}}
    model.chat_json.return_value = dict(grant="export_chat")
    broken = AIMessage(content=draft, invalid_tool_calls=[
        dict(name="day_rank", id="broken", args="{", error="invalid JSON")
    ])
    generate.side_effect = [
        _native_reply("", dict(name="export_chat", id="export", args={})),
        _native_reply("已导出本次对话。"),
        ChatResult(generations=[ChatGeneration(message=broken)]),
        _native_reply("不客气。"),
    ]

    def ask(question):
        handler._send.reset_mock()
        handler._serve_query(question, session, {}, "zh", "manual", False)
        handler._send.assert_called_once()
        return handler._send.call_args.args

    def assert_no_analysis(snapshot):
        # The export belongs in this thread's message history only.
        assert snapshot.config["configurable"]["thread_id"] == session
        assert snapshot.values.get("active_result_id") is None
        assert not snapshot.values.get("result_refs")
        assert not agent_web._RESULT_STORE

    status, exported = ask("请立即导出本次完整对话。")
    assert status == 200
    action, = exported["actions"]
    assert action["type"] == "export_chat" and action["action_id"]
    assert exported["trace"]["action_authorized"] and exported["trace"]["effect_count"] == 1
    assert generate.call_count == 2
    model.chat_json.assert_called_once()
    before = graph.get_state(config)
    with subtests.test("export has no analysis result"):
        assert "result_id" not in exported
        assert not exported["trace"]["query_executed"]
        assert_no_analysis(before)
    other = graph.get_state({"configurable": {"thread_id": uuid4().hex}})
    assert not other.values
    history = before.values["messages"]
    assert [m.type for m in history] == ["human", "ai", "tool", "ai"]
    assert history[2].tool_call_id == "export" and history[-1].text == exported["answer"]
    assert not before.next

    status, failure = ask("哪天平均车速最低？")
    failed = graph.get_state(config)
    with subtests.test("malformed proposal fails closed"):
        assert status == 503
        assert failure["error"] == "agent_unavailable"
        assert failure["type"] == "ValueError"
        assert not failure.get("actions") and not failure.get("result_id")
    with subtests.test("failed turn leaves no messages or pending nodes"):
        assert not failed.next
        assert failed.values["messages"] == history
        assert_no_analysis(failed)
    assert generate.call_count == 3

    follow = "谢谢。"
    status, out = ask(follow)
    assert status == 200 and out["answer"] == "不客气。"
    assert generate.call_count == 4
    model.chat_json.assert_called_once()
    with subtests.test("no previous action or evidence is delivered again"):
        assert out["actions"] == [] and not out.get("result_id")
        trace = out["trace"]
        assert trace["tool_calls"] == [] and trace["evidence"] == []
        assert not trace["action_authorized"] and trace["effect_count"] == 0
        assert not trace["query_executed"]
    sent = generate.call_args.args[0]
    assert sent[1:-1] == history and sent[-1].text == follow
    after = graph.get_state(config)
    assert not after.next and after.values["messages"][:-2] == history
    assert_no_analysis(after)
    question, answer = after.values["messages"][-2:]
    assert (question.text, answer.text) == (follow, out["answer"])


@pytest.mark.parametrize("decision", [dict(grant="none"), dict(grant="export_result"), TimeoutError()])
def test_native_chat_export_without_verified_grant(native_navigation, decision):
    handler, session, model, generate = native_navigation
    model.chat_json.side_effect = [decision]
    generate.side_effect = [
        _native_reply("", dict(name="export_chat", id="export", args={})),
        _native_reply("请确认是否导出整段对话。")]
    out = agent_web._ask_graph(handler.agent, "我就想让你导出", session, "zh", "manual")
    event, = out["trace"]["evidence"]
    assert event["status"] == "error" and event["artifact"] is None
    assert "authorization" in event["content"] and "kwargs" not in event["content"]
    assert not out["actions"] and not out["trace"]["action_authorized"]
    assert out["trace"]["effect_count"] == 0 and not out.get("result_id")


def test_image_turn_is_ephemeral(native_navigation):
    import io
    handler, session, _, generate = native_navigation
    handler.path = "/api/ask"
    png = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC"
           "0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    generate.side_effect = [_native_reply("测点 717462。"), _native_reply("Sensor 717462.")]

    def ask(q, lang, **extra):
        data = json.dumps(dict(q=q, lang=lang, lang_mode="manual", session_id=session, **extra)).encode()
        handler.rfile = io.BytesIO(data)
        handler.headers = {"Content-Length": str(len(data))}
        handler._send.reset_mock()
        handler.do_POST()
        handler._send.assert_called_once()
        status, out = handler._send.call_args.args
        assert png not in json.dumps(out)
        return status, out

    for url in ("https://example.org/test.png", {}, None, "data:image/png;base64,***",
                png.replace("png", "jpeg"), png[:-4]):
        assert ask("读图", "zh", image_url=url) == (400, {"error": "invalid_image"})
    assert ask("读图", "zh", image_url=png, dataset_id="user-data")[0] == 400
    assert ask("读图", "zh", image_url=png, inspect_view={})[0] == 400
    assert ask("读图", "zh", image_url="data:image/png;base64," + "a" * 2_000_004)[0] == 413
    assert ask("读图", "zh", image_url="a" * agent_web.ASK_BODY_LIMIT)[0] == 413
    assert ask("读图", "zh", image_url=png) == (400, {"error": "vision_unavailable"})
    generate.assert_not_called()
    handler.agent.llm.model = "deepseek-flash"
    handler.agent.llm.base_url = "https://api.deepseek.com"
    status, out = ask("读图", "zh", image_url=png)
    assert status == 200 and out["trace"]["delivery"]["image_attached"]
    assert generate.call_args.args[0][-1].content == [
        {"type": "text", "text": "读图"}, {"type": "image_url", "image_url": {"url": png}}]
    assert ask("Repeat the number", "en")[0] == 200
    assert png not in repr(generate.call_args.args[0])
    assert generate.call_args.args[0][-2].text == "测点 717462。"
    graph = agent_web._web_graph(handler.agent)
    assert png not in repr(list(graph.get_state_history({"configurable": {"thread_id": session}})))


@pytest.mark.parametrize("batch", [True, False])
def test_denied_export_cannot_repeat_authorization_in_turn(native_navigation, batch):
    handler, session, model, generate = native_navigation
    model.chat_json.side_effect = [dict(grant="none"), dict(grant="export_chat")]
    calls = [dict(name="export_chat", id=i, args={}) for i in ("a", "b")]
    turns = [_native_reply("", *calls)] if batch else [_native_reply("", c) for c in calls]
    generate.side_effect = [*turns, _native_reply("未导出。")]
    out = agent_web._ask_graph(handler.agent, "请导出", session, "zh", "manual")
    assert not out["actions"] and model.chat_json.call_count == 1
    assert [m["status"] for m in out["trace"]["evidence"]] == ["error", "error"]
    generate.side_effect = [_native_reply("", dict(name="export_chat", id="c", args={})), _native_reply("已导出。")]
    out = agent_web._ask_graph(handler.agent, "导出这段完整对话", session, "zh", "manual")
    assert len(out["actions"]) == 1 and model.chat_json.call_count == 2


def test_mixed_navigation_calls_share_the_browser_single_action_contract(native_navigation, monkeypatch):
    handler, session, _, generate = native_navigation
    grant = Mock(return_value=True)
    monkeypatch.setattr(agent_web._action_plan, "authorized", grant)
    page = dict(name="open_page", id="page", args=dict(page="map"))
    day = dict(name="open_day", id="day", args=dict(page="open_map", date="2012-05-13"))
    generate.side_effect = [_native_reply("", page, day), _native_reply("要看哪张地图？")]
    out = agent_web._ask_graph(handler.agent, "开地图", session, "zh", "manual")
    assert not out["actions"] and out["trace"]["effect_count"] == 0
    grant.assert_not_called()
    generate.side_effect = [_native_reply("", dict(day, id="next")), _native_reply("已打开。")]
    out = agent_web._ask_graph(handler.agent, "打开5月13号地图", session, "zh", "manual")
    assert len(out["actions"]) == grant.call_count == 1


def test_werkzeug_bridge_preserves_wire_contract(monkeypatch):
    from werkzeug.test import Client
    from werkzeug.wrappers import Response
    monkeypatch.setenv("SJTU_LLM", "0")
    import wsgi_app
    client = Client(wsgi_app.application, Response)
    for path in ["/healthz", "/", "/api/info", "/dashboard", "/la-real-map"]:
        page = client.get(path)
        assert page.status_code == 200, path
        assert page.headers.getlist("Access-Control-Allow-Origin") == ["*"]
        assert int(page.headers["Content-Length"]) == len(page.data)
        head = client.head(path)
        assert head.status_code == 200 and head.data == b""
        assert head.headers["Content-Type"] == page.headers["Content-Type"]
    assert client.options("/api/ask").status_code == 204
    assert client.put("/api/ask").status_code == 405
    assert client.post("/api/ask", data=b"x" * (agent_web.ASK_BODY_LIMIT + 1)).status_code == 413


def test_result_cache_obeys_creation_time_and_capacity(monkeypatch):
    from copy import deepcopy
    cache = deepcopy(agent_web._RESULT_STORE)
    cache.clear()
    monkeypatch.setattr(agent_web, "_RESULT_STORE", cache)
    clock = Mock()
    monkeypatch.setattr(agent_web, "_time", clock)
    clock.time.return_value = 800
    for i in range(agent_web._RESULT_STORE_MAX + 1):
        agent_web._store_result(dict(result_id=str(i), created_at=700))
    assert len(cache) == agent_web._RESULT_STORE_MAX
    assert not agent_web._get_result("0")
    assert agent_web._get_result("1")
    clock.time.return_value = 700 + agent_web._RESULT_TTL_SEC
    assert not agent_web._get_result("1")
    assert not cache
    agent_web._store_result(dict(result_id="old", created_at=700))
    assert not agent_web._get_result("old")


def test_wsgi_file_only_provider_uses_the_same_client_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("SJTU_LLM", "0")
    import wsgi_app
    for name in ("DEEPSEEK_API_KEY", "LLM_PROVIDER", "DEEPSEEK_MODEL", "SJTU_LLM_PROBE"):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "sample.env"
    config.write_text('LLM_PROVIDER=deepseek\nDEEPSEEK_API_KEY="example"\nDEEPSEEK_MODEL=offline')
    monkeypatch.setattr(wsgi_app, "LLM_SWITCH", {})
    monkeypatch.setattr("socket.socket.connect", Mock(side_effect=AssertionError("offline")))
    assert wsgi_app._build_llm(config) is None
    monkeypatch.delenv("SJTU_LLM")
    client = wsgi_app._build_llm(config)
    assert client.provider == wsgi_app.LLM_SWITCH["provider"] == "deepseek"
    assert client.model == "offline" and "example" not in str(wsgi_app.LLM_SWITCH)
    client._sdk.close()
