# -*- coding: utf-8 -*-
import unittest
from types import SimpleNamespace

from engine import intent_planner
from engine.unified_graph import load_context, run_unified


class FakeLLM:
    def __init__(self, plans):
        self.plans = list(plans)
        self.calls = []

    def chat_json(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        value = self.plans.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


class FakeAgent:
    def __init__(self, plans):
        self.llm = FakeLLM(plans)
        self.tool_catalog = {"dashboard_stats": "test", "visualize_map": "test map"}
        self.dispatched = []
        self._local = SimpleNamespace(action_context=None, action_executor=None)

    def _history(self):
        return [{"role": "user", "content": "最不拥堵那天呢"},
                {"role": "assistant", "content": "2012-05-28"},
                {"role": "user", "content": "换一个问题"},
                {"role": "assistant", "content": "可以"}]

    def _last_get(self):
        return {"tool": "daily_slowest_sensor", "result_id": "r1",
                "result": {"kind": "daily_speed_map", "date": "2012-05-28",
                           "ranked_days": [{"date": "2012-05-28"}]}}

    def _signals(self, question):
        return {"question": question,
                "memory_ask": question in ("你没有上下文吗", "你有上下文吗")}

    def describe_data(self):
        # Real METR-LA profiles exceed the legacy 1200-character slice. Keep
        # the checkpoint beyond that boundary so the test proves it reaches
        # the model instead of merely setting checkpoint_supplied=true.
        return "METR-LA test profile " + ("x" * 5000)

    def _unified_dispatch(self, state):
        self.dispatched.append(state)
        if (state.get("error") or {}).get("code") == "planner_unavailable":
            return {"tool": "general", "via": "model_unavailable", "result": {}, "trace": {}}
        return {"tool": "general", "via": "llm-intent",
                "result": {"kind": "ok"}, "trace": {},
                "validated": state.get("validated")}


class UnifiedGraphTests(unittest.TestCase):
    def test_full_history_and_checkpoint_reach_one_planner(self):
        agent = FakeAgent([{"intent_type": "query_tool", "tool": "dashboard_stats",
                            "params": {"metric": "day_rank", "select_n": 1,
                                       "order": "asc", "output": "map"},
                            "confidence": 0.1}])
        out = run_unified(agent, "最拥堵那天呢", "zh")
        self.assertEqual(out["validated"]["tool"], "dashboard_stats")
        self.assertEqual(out["validated"]["params"]["output"], "map")
        self.assertEqual(out["trace"]["planner_attempts"], 1)
        self.assertEqual(out["trace"]["history_messages"], 4)
        self.assertTrue(out["trace"]["checkpoint_supplied"])
        self.assertTrue(out["trace"]["model_judged"])
        call = agent.llm.calls[0]
        self.assertEqual(call["kwargs"]["timeout"], 12)
        self.assertEqual(call["kwargs"]["retries"], 0)
        self.assertEqual(len(call["messages"]), 6)  # system + four history + current
        self.assertIn("2012-05-28", call["messages"][0]["content"])
        self.assertIn("order=asc", call["messages"][0]["content"])
        self.assertEqual(len(agent.dispatched), 1)

    def test_ordinal_checkpoint_is_forwarded_to_execution(self):
        agent = FakeAgent([])
        state = load_context({"agent": agent, "question": "第一个日期几点最堵",
                              "signals": {"question": "第一个日期几点最堵"}})
        self.assertEqual(state["ordinal_date"], "2012-05-28")
        self.assertIn("2012-05-28", state["profile"])

    def test_low_self_confidence_is_not_semantic_veto(self):
        agent = FakeAgent([{"intent_type": "system_meta", "tool": None,
                            "params": {}, "confidence": 0.01}])
        out = run_unified(agent, "你不是大模型能理解上下文吗", "zh")
        self.assertEqual(out["validated"]["intent_type"], "system_meta")
        self.assertEqual(out["trace"]["planner_attempts"], 1)

    def test_structural_error_gets_one_repair(self):
        agent = FakeAgent([
            {"intent_type": "query_tool", "tool": "invented", "params": {}, "confidence": 0.9},
            {"intent_type": "query_tool", "tool": "dashboard_stats",
             "params": {"metric": "overview"}, "confidence": 0.9},
        ])
        out = run_unified(agent, "查全量数据", "zh")
        self.assertEqual(out["trace"]["planner_attempts"], 2)
        self.assertEqual(out["validated"]["tool"], "dashboard_stats")

    def test_model_failure_cannot_execute_business_tool(self):
        agent = FakeAgent([RuntimeError("rate_limited")])
        out = run_unified(agent, "最拥堵那天呢", "zh")
        self.assertEqual(out["via"], "model_unavailable")
        self.assertFalse(out["trace"]["model_judged"])
        self.assertEqual(len(agent.dispatched), 1)

    def test_map_focus_rejects_boolean_and_normalizes_items(self):
        base = {"intent_type": "query_tool", "tool": "visualize_map",
                "params": {"focus": True}, "confidence": 0.9}
        normalized, error = intent_planner.validate_plan(
            base, {"visualize_map": "test map"}, {"question": "上面那个定位一下"})
        self.assertIsNone(normalized)
        self.assertEqual(error["code"], "invalid_focus")
        base["params"]["focus"] = ["764858", {"id": "717462", "label": "lowest"}]
        normalized, error = intent_planner.validate_plan(
            base, {"visualize_map": "test map"}, {"question": "显示传感器"})
        self.assertIsNone(error)
        self.assertEqual(normalized["params"]["focus"][1]["id"], "717462")

    def test_stored_result_command_cannot_become_new_map_query(self):
        agent = FakeAgent([
            {"intent_type": "query_tool", "tool": "visualize_map",
             "params": {}, "confidence": 0.9},
            {"intent_type": "result_action", "tool": None,
             "params": {}, "confidence": 0.9},
        ])
        agent._local.action_context = {"result_id": "r1", "tool": "daily_slowest_sensor"}
        out = run_unified(agent, "把它画出来", "zh")
        self.assertEqual(out["validated"]["intent_type"], "result_action")
        self.assertEqual(out["trace"]["planner_attempts"], 2)

    def test_road_candidate_reply_cannot_become_chat(self):
        agent = FakeAgent([
            {"intent_type": "chat", "tool": None,
             "params": {}, "confidence": 0.9},
            {"intent_type": "query_tool", "tool": "visualize_map",
             "params": {}, "confidence": 0.9},
        ])
        agent._last_get = lambda: {
            "tool": "general", "result_id": "road-choice",
            "result": {"kind": "intent_clarify",
                       "road_search": {"choices": ["101", "Ventura Freeway"],
                                       "phase": "choose"}},
        }
        out = run_unified(agent, "101", "zh")
        self.assertEqual(out["validated"]["intent_type"], "query_tool")
        self.assertEqual(out["trace"]["planner_attempts"], 2)
        self.assertIn("Ventura Freeway", agent.llm.calls[0]["messages"][0]["content"])

    def test_bare_numeric_reply_cannot_become_chat_or_result_action(self):
        for bad_intent in ("chat", "result_action"):
            with self.subTest(bad_intent=bad_intent):
                agent = FakeAgent([
                    {"intent_type": bad_intent, "tool": None,
                     "params": {}, "confidence": 0.9},
                    {"intent_type": "clarify", "tool": None,
                     "params": {}, "confidence": 0.9},
                ])
                out = run_unified(agent, "101", "zh")
                self.assertEqual(out["validated"]["intent_type"], "clarify")
                self.assertEqual(out["trace"]["planner_attempts"], 2)
                prompt = agent.llm.calls[0]["messages"][0]["content"]
                self.assertIn("没有道路候选时必须选 clarify", prompt)
                self.assertIn("不得因上一轮是导出或标图而选 result_action", prompt)

    def test_new_speed_profile_cannot_become_stored_map_action(self):
        agent = FakeAgent([
            {"intent_type": "result_action", "tool": None,
             "params": {}, "confidence": 0.9},
            {"intent_type": "query_tool", "tool": "dashboard_stats",
             "params": {"metric": "overview"}, "confidence": 0.9},
        ])
        agent._local.action_context = {"result_id": "r1", "tool": "daily_slowest_sensor"}
        out = run_unified(agent, "画一下这条路当天的速度曲线", "zh")
        self.assertEqual(out["validated"]["intent_type"], "query_tool")
        self.assertEqual(out["trace"]["planner_attempts"], 2)

    def test_incident_confirmation_requires_curated_evidence(self):
        agent = FakeAgent([
            {"intent_type": "result_action", "tool": None,
             "params": {}, "confidence": 0.9},
            {"intent_type": "knowledge", "tool": None,
             "params": {}, "confidence": 0.9},
        ])
        out = run_unified(agent, "刚才那里是不是出了车祸", "zh")
        self.assertEqual(out["validated"]["intent_type"], "knowledge")
        self.assertEqual(out["trace"]["planner_attempts"], 2)

    def test_memory_question_is_not_system_capability_answer(self):
        agent = FakeAgent([
            {"intent_type": "system_meta", "tool": None,
             "params": {}, "confidence": 0.9},
            {"intent_type": "memory", "tool": None,
             "params": {}, "confidence": 0.9},
        ])
        out = run_unified(agent, "你没有上下文吗", "zh")
        self.assertEqual(out["validated"]["intent_type"], "memory")
        self.assertEqual(out["trace"]["planner_attempts"], 2)

    def test_full_dashboard_range_in_ranked_map_is_not_inherited_date(self):
        from engine import dashboard_data
        days = (dashboard_data.daily() or {}).get("days") or []
        self.assertGreater(len(days), 1)
        question = "换成最畅通的一天，画地图"
        plan = {"intent_type": "query_tool", "tool": "dashboard_stats",
                "params": {"metric": "day_rank", "select_n": 1, "order": "desc",
                           "output": "map", "date_from": days[0],
                           "date_to": days[-1]},
                "confidence": 0.9}
        validated, error = intent_planner.validate_plan(
            plan, {"dashboard_stats": "test"}, {"question": question})
        self.assertIsNone(error)
        self.assertIsNone(validated["params"].get("date_from"))
        self.assertIsNone(validated["params"].get("date_to"))
        # A partial inherited date must still be rejected.
        plan["params"]["date_from"] = days[5]
        plan["params"]["date_to"] = days[5]
        _, error = intent_planner.validate_plan(
            plan, {"dashboard_stats": "test"}, {"question": question})
        self.assertEqual(error["code"], "rank_map_conflict")


if __name__ == "__main__":
    unittest.main()
