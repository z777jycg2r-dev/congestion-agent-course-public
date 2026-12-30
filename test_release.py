import json
import os
import unittest
from unittest.mock import Mock, patch
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_deepseek import ChatDeepSeek
from werkzeug.test import Client
from werkzeug.wrappers import Response
from engine import knowledge, measures, dashboard_data, evidence, road_search
from engine.llm_client import _extract_json
from engine.agent import TrafficAgent, _resolve_answer_lang
from engine.adapters import from_metr_la


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = from_metr_la("data/METR-LA.h5")

    def setUp(self):
        env = patch.dict(os.environ, ALL_VIA_MODEL="1", REQUIRE_MODEL="0", SESSION_DB="", PROD_LA_ONLY="1")
        env.start()
        self.addCleanup(env.stop)
        self.agent = TrafficAgent(self.ds)

    def test_index(self):
        for word,key in zip(["追尾","修路","暴雨","改道","rush hour","tai nạn"],["M03","M04","M05","M02","M01","M03"]):
            self.assertEqual(measures.retrieve_measures(word)["matches"][0]["id"],key)
        self.assertFalse(measures.retrieve_measures(" ")["matches"])
        self.assertEqual(knowledge.search("红圈")[0],"daymap")
        self.assertEqual(knowledge.search("预测误差")[0],"forecast_metrics")

    def test_model_error(self):
        self.agent.llm = Mock()
        for err,kind in [(ValueError("bad"),"parse_error"), (RuntimeError("HTTP 429"),"rate_limited")]:
            self.agent.llm.chat_json.side_effect = err
            result = self.agent.answer("你好")
            self.assertEqual(result["trace"]["fault_type"],kind)
            self.assertFalse(result["trace"]["query_executed"])

    def test_post_failure_fallback_keeps_region_boundary_kind(self):
        self.agent.llm = Mock()
        self.agent.llm.chat_json.side_effect = RuntimeError("model unavailable")
        out = self.agent.answer("芝加哥 2025 年下雨天的事故有多少")
        self.assertEqual(out["result"]["kind"], "region_unavailable")
        self.assertFalse(out["trace"]["model_judged"])
        self.assertEqual(out["planner_status"], "failed")

    def test_generation_length_finish_reason_is_rejected(self):
        self.agent.llm = Mock()
        self.agent.llm.chat.return_value = "这句没有完整结束"
        self.agent.llm.last_finish_reason = "length"
        self.agent.llm.model = "test-model"
        with self.assertRaisesRegex(ValueError, "finish_reason=length"):
            self.agent._generative_reply("你好", "greeting", "zh")
        self.assertEqual(self.agent.llm.chat.call_args.kwargs["max_tokens"], 640)

    def test_capability_scopes_separate_index_map_and_paired_ranking(self):
        self.agent.llm = Mock()
        explanation = "可以在地图和看板查看 207 个测点的历史速度，在 207 个测点上分析拥堵指数。"
        self.agent.llm.chat_json.side_effect = [{
            "request": {
                "task": "capabilities", "list_requested": False,
                "focus_tools": ["visualize_map", "dashboard_stats", "compare_periods"],
                "response": explanation,
            }
        }, {"supported": True, "unstated_assumptions": []}]
        out = self.agent.answer("你能算什么数据")
        scopes = out["result"]["capability_scopes"]
        self.assertIn("visualize_map", scopes["sensor_index_map"][0])
        self.assertNotIn("地图", "；".join(scopes["sensor_congestion_index"]))
        self.assertTrue(out["trace"]["model_judged"])
        self.assertFalse(out["trace"]["query_executed"])
        self.assertFalse(out.get("actions"))
        self.assertTrue(out["result"]["llm"]["single_pass_planner_response"])
        self.assertEqual(self.agent.llm.chat_json.call_count, 2)
        from engine.grounded import ScopeVerdict
        self.assertIs(self.agent.llm.chat_json.call_args.kwargs["schema"], ScopeVerdict)
        self.agent.llm.chat.assert_not_called()
        self.assertEqual(out["answer"], explanation)
        self.assertEqual(out["result"]["listed_tools"], [])
        self.assertNotIn("旧版诊断流程", out["answer"])

    def test_chat_uses_single_pass_planner_response(self):
        self.agent.llm = Mock()
        self.agent.llm.model = "test-model"
        self.agent.llm.last_finish_reason = "stop"
        self.agent.llm.chat_json.return_value = {
            "intent_type": "chat", "tool": None, "params": {},
            "confidence": 0.9, "response": "你好，我在。想聊什么都可以。",
        }
        out = self.agent.answer("你好")
        self.assertEqual(out["answer"], "你好，我在。想聊什么都可以。")
        self.assertTrue(out["trace"]["model_judged"])
        self.assertTrue(out["result"]["llm"]["single_pass_planner_response"])
        self.agent.llm.chat_json.assert_called_once()
        self.agent.llm.chat.assert_not_called()

    def test_system_meta_uses_validated_single_pass_response(self):
        self.agent.llm = Mock()
        self.agent.llm.model = "test-model"
        self.agent.llm.last_finish_reason = "stop"
        self.agent.llm.chat_json.return_value = {
            "intent_type": "system_meta", "tool": None, "params": {},
            "confidence": 0.9,
            "response": "会。每轮都会提供最近消息和上一份结构化结果，数字仍由确定性工具计算。",
        }
        out = self.agent.answer("你能理解上下文吗")
        self.assertEqual(out["answer"], "会。每轮都会提供最近消息和上一份结构化结果，数字仍由确定性工具计算。")
        self.assertEqual(out["synthesis_status"], "ok")
        self.assertEqual(out["result"]["kind"], "system_runtime")
        self.agent.llm.chat_json.assert_called_once()
        self.agent.llm.chat.assert_not_called()

    def test_unified_trace_language_overrides_tool_default(self):
        self.agent.llm = Mock()
        self.agent.llm.chat_json.return_value = {
            "intent_type": "query_tool", "tool": "compare_periods",
            "params": {}, "confidence": 0.9,
        }
        self.agent.llm.chat.return_value = "Sensor 717462 deteriorated the most."
        out = self.agent.answer("Which road deteriorated the most this week?", lang="zh")
        self.assertEqual(out["trace"]["lang"], "en")
        self.assertEqual(out["trace"]["lang_source"], "question")
        self.assertTrue(out["trace"]["lang_match"])
        self.assertTrue(out["trace"]["query_executed"])
        self.assertEqual(out["result"]["_trace"]["lang"], "en")
        self.assertTrue(out["result"]["_trace"]["lang_match"])

    def test_question_language_detection_has_safe_ui_fallback(self):
        cases = [
            ("Which road deteriorated the most this week?", "zh", "en", "question"),
            ("Which roads xuống cấp nhất tuần này?", "zh", "vi", "question"),
            ("你有什么功能", "en", "zh", "question"),
            ("101", "vi", "vi", "ui"),
        ]
        for question, ui, expected, source in cases:
            with self.subTest(question=question, ui=ui):
                self.assertEqual(_resolve_answer_lang(question, ui), (expected, source))

    def test_model_planned_scope_and_boundaries_keep_precise_kinds(self):
        self.agent.llm = Mock()
        cases = [
            ("有哪些城市的数据", "scope_answer", "dataset_scope"),
            ("现在洛杉矶哪里堵", "refuse_out_of_scope", "realtime_unavailable"),
            ("能预测边界后一天吗", "refuse_out_of_scope", "forecast_boundary"),
            ("芝加哥路况", "refuse_out_of_scope", "region_unavailable"),
            ("洛杉矶拥堵是不是天气造成的", "refuse_out_of_scope", "missing_observations"),
            ("2012-05-13的车流量是多少", "refuse_out_of_scope", "missing_observations"),
        ]
        for question, intent, kind in cases:
            with self.subTest(question=question):
                self.agent.llm.chat_json.return_value = {
                    "intent_type": intent, "tool": None,
                    "params": {}, "confidence": 0.9,
                }
                if intent == "scope_answer":
                    self.agent.llm.chat_json.side_effect = [
                        {"intent_type": intent, "topic": "coverage",
                         "response": "仅支持洛杉矶 METR-LA 历史数据。"},
                        {"supported": True, "unstated_assumptions": []},
                    ]
                out = self.agent.answer(question)
                self.agent.llm.chat_json.side_effect = None
                if intent == "scope_answer":
                    self.assertIn("洛杉矶", out["answer"])
                    self.assertFalse(out.get("actions"))
                    self.assertEqual(out["trace"]["decision"]["route"], "conversation")
                self.assertEqual(out["result"]["kind"], kind)
                self.assertFalse(out["trace"]["query_executed"])
                self.assertNotIn("芝加哥", out["answer"] + str(
                    out["result"].get("supported_instead")))
        # A planner can mistake a region request for an ordinary map query.
        # The post-plan region fact check must still win over missing-data text.
        self.agent.llm.chat_json.return_value = {
            "intent_type": "query_tool", "tool": "visualize_map",
            "params": {}, "confidence": 0.9,
        }
        out = self.agent.answer("芝加哥路况")
        self.assertEqual(out["result"]["kind"], "region_unavailable")
        self.assertFalse(out["trace"]["query_executed"])
        self.assertEqual(out["trace"]["unified_execution"], "typed-region-boundary")

    def test_model_clarify_preserves_pending_map_flow(self):
        self.agent.llm = Mock()
        self.agent.llm.chat_json.return_value = {
            "intent_type": "clarify", "tool": None,
            "params": {}, "confidence": 0.9,
        }
        out = self.agent.answer("给我看某一天动态拥堵地图")
        self.assertTrue(out["result"]["pending_map"])
        self.assertFalse(out["trace"]["query_executed"])
        self.agent.llm.chat_json.return_value = {
            "intent_type": "query_tool", "tool": "dashboard_stats",
            "params": {"metric": "daily", "date": "2012-05-13"}, "confidence": 0.9,
        }
        out = self.agent.answer("5月13日")
        self.assertEqual(out["via"], "day-map")
        self.assertEqual(out["result"]["date"], "2012-05-13")

    def test_failed_planner_cannot_replay_stored_actions(self):
        self.agent.llm = Mock()
        self.agent.llm.chat_json.return_value = {"intent": "invalid"}
        calls = []

        def execute(question, context):
            calls.append((question, context["result_id"]))
            return {"tool": "general", "answer": "打开同一份结果",
                    "result": {"kind": "action_plan", "_trace": {}},
                    "trace": {"query_executed": False}, "result_id": "r1",
                    "actions": [{"type": "open_map", "date": "2012-05-12"}]}

        out = self.agent.answer(
            "把它画出来",
            action_context={"result_id": "r1", "tool": "daily_slowest_sensor"},
            action_executor=execute)
        self.assertEqual(calls, [])
        self.assertFalse(out.get("actions"))
        self.assertFalse(out["trace"]["query_executed"])
        self.assertFalse(out["trace"]["model_judged"])
        self.assertEqual(out["trace"]["fault_type"], "invalid_schema")
        self.assertEqual(out["planner_status"], "failed")

    def test_failed_planner_still_reports_real_memory(self):
        self.agent.llm = Mock()
        self.agent.llm.chat_json.return_value = {"intent": "invalid"}
        out = self.agent.answer("你没有上下文吗")
        self.assertEqual(out["result"]["kind"], "memory_facts")
        self.assertFalse(out["trace"]["model_judged"])
        self.assertEqual(out["trace"]["model_unavailable_fallback"], "invalid_schema")

    def test_model_integrity(self):
        """A2 契约变更（2026-12-21）：带模型时理解权交模型，规则只做输出校核。
        本测试拆两段：①no-llm 验证确定性道路答案（业务断言保留）；
        ②带 Mock 模型验证"模型输出 schema 非法被校核层拒绝"——这正是新契约的核心。
        """
        # ① 确定性路径（无模型）：道路候选仍正确
        from engine.agent import TrafficAgent as _TA
        det = _TA(self.ds)
        out = det.answer("洛杉矶101附近哪里比较慢")
        self.assertFalse(out["trace"]["model_judged"])
        self.assertIn("Ventura Freeway", out["answer"])
        # ② 模型输出校核：非法 schema 必须被判 fault_type，不放行
        self.agent.llm = Mock()
        self.agent.llm.chat_json.return_value = {"intent": "invented", "has_date": "false"}
        self.assertEqual(self.agent.answer("你好")["trace"]["fault_type"], "invalid_schema")

    def test_bounds(self):
        for city in ["上海","芝加哥","北京"]:
            out = self.agent.answer(city+"2012-05-01地图")
            self.assertFalse(out["trace"]["query_executed"])
        self.assertNotIn("simulate_options",self.agent.tool_catalog)

    def test_export(self):
        for q in ["给我本次的json","就是本次对话的json文件","下载历史对话"]:
            self.assertTrue(knowledge.is_chat_export(q))
        self.assertFalse(knowledge.is_chat_export("下载此结果 JSON"))

    def test_chat_export_with_existing_card(self):
        chat = dict(intent_type="meta_export", tool=None, params={}, confidence=0.95)
        for question, intent in [("导出本次对话的json", "meta_export"),
                                 ("下载聊天记录", "result_action"),
                                 ("Export this conversation as JSON", "result_action")]:
            self.agent.llm = Mock()
            first = dict(chat, intent_type=intent)
            # A wrong card plan needs a repaired chat plan before authorization.
            plans = [first] if intent == "meta_export" else [first, chat]
            self.agent.llm.chat_json.side_effect = [*plans, {"grant": "export_chat"}]
            executor = Mock()
            out = self.agent.answer(question, action_context={"result_id": "existing"},
                                    action_executor=executor)
            self.assertEqual(out["via"], "meta-export")
            self.assertTrue(out["trace"]["model_judged"])
            self.assertEqual(out["trace"]["decision"]["accepted_intent"], "meta_export")
            self.assertEqual(out["trace"]["planner_attempts"], len(plans))
            self.assertEqual(self.agent.llm.chat_json.call_count, len(plans) + 1)
            self.assertIs(out["trace"]["action_authorized"], True)
            self.assertEqual(out["trace"]["effect_count"], 1)
            self.assertEqual([a["type"] for a in out["actions"]], ["export_chat"])
            self.assertNotIn("result_id", out["actions"][0])
            self.assertFalse(out["trace"]["query_executed"])
            executor.assert_not_called()
            if intent == "result_action":
                self.agent.llm.chat_json.side_effect = [first, first]
                denied = self.agent.answer(question, action_context={"result_id": "existing"},
                                           action_executor=executor)
                self.assertFalse(denied.get("actions"))
                self.assertEqual(denied["trace"]["effect_count"], 0)
                self.assertFalse(denied["trace"]["query_executed"])
                executor.assert_not_called()
        for q in ["下载此结果 JSON", "导出这张结果卡", "如何导出本次对话", "导出 JSON"]:
            self.assertFalse(knowledge.explicit_chat_export(q))

    def test_meta_export_keeps_frontend_download_contract(self):
        self.agent.llm = Mock()
        plan = {
            "intent_type": "meta_export", "tool": None,
            "params": {}, "confidence": 0.9,
        }
        question = "给我本次的json"
        self.agent.llm.chat_json.side_effect = [plan, {"grant": "export_chat"}]
        out = self.agent.answer(question)
        self.assertEqual(out["via"], "meta-export")
        self.assertEqual(out["result"]["kind"], "meta_export")
        self.assertTrue(out["trace"]["model_judged"])
        self.assertEqual(self.agent.llm.chat_json.call_count, 2)
        self.assertEqual(self.agent.llm.chat_json.call_args.args[0][-1],
                         {"role": "user", "content": question})
        self.assertEqual(out["trace"]["planner_attempts"], 1)
        self.assertIs(out["trace"]["action_authorized"], True)
        self.assertFalse(out["trace"]["query_executed"])
        self.assertEqual(out["trace"]["effect_count"], 1)
        action, = out["actions"]
        self.assertEqual(action["type"], "export_chat")
        self.assertTrue(action["action_id"])
        for grant in ({"grant": "none"}, {"grant": "export_result"}, TimeoutError()):
            self.agent.llm.chat_json.reset_mock()
            self.agent.llm.chat_json.side_effect = [plan, grant]
            denied = self.agent.answer(question)
            self.assertEqual(self.agent.llm.chat_json.call_count, 2)
            self.assertIs(denied["trace"]["action_authorized"], False)
            self.assertEqual(denied["trace"]["effect_count"], 0)
            self.assertEqual(denied["actions"], [])
            self.assertNotEqual(denied["via"], "meta-export")

    def test_day(self):
        out = self.agent.answer("给我看2012-05-01的路况地图")
        self.assertEqual(out["result"]["sensors"],207)
        self.assertEqual(out["result"]["date"],"2012-05-01")
        out = self.agent.answer("2012-05-13 8点地图")
        self.assertEqual(out["result"]["matches"][0]["hour"],8)

    def test_raw_vs_index(self):
        from engine.hourly_speed import slowest
        day = "2012-05-13"
        raw = slowest(self.ds, day, road="101")
        series = dashboard_data.query(metric="hourly",date=day,sensor_id="764858")
        self.assertEqual(len(series["hourly"]),24)
        self.assertEqual(series["hourly"][13]["n_valid"],12)
        self.assertAlmostEqual(series["hourly"][13]["mean"],raw["mean_mph"],4)
        self.assertEqual(evidence.day_layer(day)["764858"][13][0],series["hourly"][13]["mean"])
        self.assertEqual(sum(row["n_valid"] for row in evidence.profile("2012-03-01","2012-06-27")),6519002)

    def test_typo(self):
        self.assertEqual(road_search.query_choices("Hollywod 哪段最慢"),["Hollywood Freeway"])

    @patch.object(ChatDeepSeek, "_generate")
    def test_wsgi(self, generate):
        from engine.speed_metrics import SpeedPlan

        with patch.dict(os.environ, SJTU_LLM="0", SJTU_ENV_FILE=os.devnull):
            import wsgi_app as wsgi

        client = Client(wsgi.application, Response)

        def post(q, sid, expected):
            response = client.post("/api/ask", json=dict(q=q, session_id=sid, road_search={}))
            self.assertEqual(response.status_code, expected, response.json)
            return response.json

        def reply(text, *calls):
            message = AIMessage(content=text, tool_calls=list(calls))
            return ChatResult(generations=[ChatGeneration(message=message)])

        with (patch.object(wsgi.web.Handler, "agent", self.agent),
              patch.object(wsgi.web, "_RESULT_STORE", {})):
            with (patch.object(dashboard_data, "query", wraps=dashboard_data.query) as dashboard,
                  patch.object(SpeedPlan, "run", autospec=True, side_effect=SpeedPlan.run) as speed):
                for question in ("能看4月10日上午8点的地图吗？只咨询。", "请打开4月10日上午8点的地图。"):
                    blocked = post(question, "no-planner", 503)
                    self.assertEqual(blocked["error"], "agent_unavailable")
                    self.assertNotIn("AttributeError", json.dumps(blocked))
                    self.assertEqual(blocked["trace"]["fault_type"], "not_configured")
                    self.assertIs(blocked["trace"]["query_executed"], False)
                    self.assertEqual(blocked["actions"], [])
                    self.assertNotIn("result_id", blocked)
                dashboard.assert_not_called()
                speed.assert_not_called()
            self.assertFalse(wsgi.web._RESULT_STORE)
            generate.assert_not_called()

            self.agent.llm = Mock(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid")
            self.addCleanup(wsgi.web._web_graph.cache_clear)
            self.addCleanup(wsgi.web._web_graph(self.agent).checkpointer.conn.close)
            questions = ["洛杉矶101附近哪里比较慢", "101", "2012-05-13"]
            call = dict(name="daily_slowest_sensor", id="road", args=dict(road="101", date=questions[-1]))

            def replies():
                yield reply("请确认道路。")
                yield reply('{"supported": true, "unstated_assumptions": []}')
                yield reply("请指定日期。")
                yield reply('{"supported": true, "unstated_assumptions": []}')
                yield reply("", call)
                facts = json.loads(generate.call_args.args[0][-1].content)
                yield reply("测点 {sensor_id}。".format(**facts["matches"][0]))
                yield reply('{"supported": true, "unstated_assumptions": []}')

            generate.side_effect = replies()
            first, clarified, data = [post(q, "release-check", 200) for q in questions]
            for response in (first, clarified):
                self.assertFalse(response["actions"])
                self.assertFalse(response["trace"]["query_executed"])
            self.assertEqual(wsgi.web._get_result(data["result_id"])["session_id"], "release-check")
        self.assertEqual(generate.call_count, 7)
        self.assertTrue(data["trace"]["delivery"]["checks"][0]["grounded"])
        messages = generate.call_args_list[-2].args[0]
        self.assertEqual([m.content for m in messages if m.type == "human"], questions)
        evidence = messages[-1]
        self.assertEqual((evidence.name, evidence.tool_call_id, evidence.status),
                         ("daily_slowest_sensor", "road", "success"))
        self.assertEqual(json.loads(evidence.content)["matches"], data["result"]["matches"])
        self.assertEqual(data["result"]["road"], "101")
        self.assertEqual(data["result"]["date"], "2012-05-13")
        self.assertAlmostEqual(data["result"]["mean_mph"], 45.56, places=2)
        self.assertEqual(data["result"]["matches"][0]["sensor_id"], "764858")
        self.assertEqual(data["answer"], "测点 764858。")
        self.assertTrue(data["result_id"])
        self.assertTrue(data["trace"]["model_judged"])
        self.assertTrue(data["trace"]["query_executed"])

    @patch.object(ChatDeepSeek, "_generate", side_effect=RuntimeError("model service unavailable"))
    def test_wsgi_model_failure_is_not_missing_configuration(self, generate):
        with patch.dict(os.environ, SJTU_LLM="0", SJTU_ENV_FILE=os.devnull):
            import wsgi_app as wsgi

        self.agent.llm = Mock(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid")
        self.addCleanup(wsgi.web._web_graph.cache_clear)
        self.addCleanup(wsgi.web._web_graph(self.agent).checkpointer.conn.close)
        with (patch.object(wsgi.web.Handler, "agent", self.agent),
              patch.object(wsgi.web, "_RESULT_STORE", {})):
            response = Client(wsgi.application, Response).post(
                "/api/ask", json={"q": "请打开4月10日上午8点的地图。", "session_id": "model-failure"}
            )
            generate.assert_called_once()
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json["error"], "agent_unavailable")
            self.assertEqual(response.json["type"], "RuntimeError")
            self.assertNotIn("not_configured", response.get_data(as_text=True))
            self.assertFalse(response.json.get("actions"))
            self.assertNotIn("result_id", response.json)
            self.assertFalse(wsgi.web._RESULT_STORE)

    @patch("engine.llm_client.OpenAI")
    def test_deepseek_json_only(self, factory):
        """Mock the official SDK boundary; no real network or test credential."""
        from engine.llm_client import SJTUClient
        completions = factory.return_value.with_options.return_value.chat.completions
        response = Mock()
        response.choices = [Mock(message=Mock(content="{}"), finish_reason="stop")]
        completions.create.return_value = response
        client = SJTUClient(api_key="test", base_url="https://api.deepseek.com", model="deepseek-flash")

        def payload():
            return completions.create.call_args.kwargs

        client.chat_json([])
        self.assertEqual(client.last_finish_reason, "stop")
        self.assertEqual(payload()["extra_body"]["thinking"], {"type": "disabled"})
        client.chat([])
        self.assertIsNone(payload()["extra_body"])
        client.base_url = "https://example.org"
        client.chat_json([])
        self.assertIsNone(payload()["extra_body"])
        self.assertEqual(factory.return_value.with_options.call_args.kwargs["max_retries"], 1)
        client.chat([], retries=2)
        self.assertEqual(factory.return_value.with_options.call_args.kwargs["max_retries"], 2)

    def test_road_profile_matches_raw(self):
        import h5py
        import numpy as np
        from datetime import date
        from engine.hourly_speed import road_groups
        for q in ("洛杉矶101附近哪里比较慢", "101", "2012-05-13", "那第二天呢"):
            out = self.agent.answer(q)
        self.assertEqual(out["result"]["date"], "2012-05-14")
        profile = self.agent.answer("画一下这条路当天的速度曲线")["result"]
        self.assertEqual(profile["road"], "101")
        with h5py.File("data/METR-LA.h5") as source:
            df = source["df"]
            ids = [str(x.decode() if isinstance(x, bytes) else x) for x in df["block0_items"][:]]
            offset = (date(2012,5,14)-date(2012,3,1)).days*288
            raw = df["block0_values"][offset:offset+288][:,[ids.index(x) for x in road_groups()["101"]]]
        valid = np.where(np.isfinite(raw) & (raw>0), raw, np.nan)
        self.assertEqual(profile["n_valid"], np.isfinite(valid).sum())
        np.testing.assert_allclose([row["mean"] for row in profile["hourly"]],
                                   np.nanmean(valid.reshape(24,-1),axis=1,dtype=np.float64))
        self.assertEqual(self.agent.answer("换成全网呢")["result"]["sensors"], 207)
        self.assertEqual(self.agent.answer("传感器764858呢")["result"]["sensors"], 1)
        self.assertEqual(self.agent.answer("前一天呢")["result"]["date"], "2012-05-13")

    def test_choose_road_keep_metric(self):
        for q in ("洛杉矶101的速度曲线", "第一个", "5月13日"):
            out = self.agent.answer(q)
        self.assertEqual(out["tool"], "observed_speed")
        self.assertEqual(out["result"]["road"], "101")

    def test_direct_tools_isolated_from_model(self):
        """Explicit offline direct tools still work. Timeout never starts a new query."""
        qs = ["洛杉矶101附近哪里比较慢","101","5月13日","那5月14日呢"]
        for q in qs:
            out = self.agent.answer(q, session_id="same")
        self.assertEqual(out["result"]["road"], "101")
        self.assertEqual(out["result"]["date"], "2012-05-14")
        point = self.agent.answer("这个点的速度曲线", session_id="same")
        self.assertEqual(point["result"]["sensor_id"], "768066")
        self.agent.llm = Mock()
        self.agent.llm.chat_json.side_effect = TimeoutError("timeout")
        with patch.dict(os.environ, REQUIRE_MODEL="1"):
            for q in qs + ["这个点的速度曲线", "你好", "这条路的速度曲线"]:
                out = self.agent.answer(q, session_id="other")
                self.assertEqual(out["trace"]["fault_type"], "timeout")
                self.assertFalse(out["trace"]["query_executed"])
                self.assertFalse(out.get("actions"))
            self.assertEqual(self.agent.answer("你好")["via"], "model_unavailable")

    def test_no_silent_widening(self):
        for scope in ["传感器12345", "405", "传感器999999"]:
            out = self.agent.answer("2012-05-14 " + scope + "的平均速度")
            self.assertFalse(out["trace"]["query_executed"])
            self.assertTrue(out["result"]["needs_user"])

    def test_correct_scope_preserves_requested_day(self):
        self.agent.answer("5月15日全网平均速度")
        for bad in ["12345", "999999"]:
            self.agent.answer("5月14日传感器" + bad + "的均速")
            result = self.agent.answer("764858")["result"]
            self.assertEqual((result["date"],result["sensor_id"]), ("2012-05-14", "764858"))
