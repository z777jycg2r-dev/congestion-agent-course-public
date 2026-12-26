"""Regression checks for connected datasets. Run python -m unittest test_active_data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from engine.adapters import from_mapped_json
from engine.agent import TrafficAgent
from engine.geo import attach_locations


class ActiveDataTests(unittest.TestCase):
    def setUp(self):
        fields = ("road_id", "road_name", "timestamp", "congestion_index")
        rows = [
            dict(zip(fields, ("X1", "西路", "2024-03-01T08:00:00+08:00", 3))),
            dict(zip(fields, ("X1", "西路", "2024-03-02T08:00:00+08:00", 5))),
        ]
        self.ds = from_mapped_json({"result": rows}, {k: k for k in fields},
                                   records_path="result", city="示例市", source="JSON", version="v1")

    def test_missing_coordinates_and_missing_weather(self):
        agent = TrafficAgent(self.ds)
        self.assertNotIn("dashboard_stats", agent.tool_catalog)
        self.assertNotIn("chicago_query", agent.tool_catalog)
        self.assertFalse(agent.execute("visualize_map", {})["supported"])
        answer = agent.answer("2025年因为天气原因最拥堵的地方，能标记吗？")
        self.assertIn("天气观测", answer["answer"])
        self.assertNotIn("芝加哥", answer["answer"])
        self.assertFalse(answer["trace"]["query_executed"])

    def test_ambiguous_queries_ask_for_the_missing_detail(self):
        cases = (("帮我看看有哪里比较慢", "metric"),
                 ("查一下拥堵", "metric"),
                 ("那段路怎么样", "road"),
                 ("那天最堵的是哪段", "date"))
        for model_enabled in (False, True):
            llm = Mock() if model_enabled else None
            if llm is not None:
                # A bare Mock is not a valid model response: it must produce a
                # parse_error, not a clarification. Supply explicit structured
                # plans so this test checks clarification rather than the mock.
                llm.chat_json.side_effect = [
                    {"intent_type": "clarify", "confidence": 0.9,
                     "missing_fields": ["road_id" if missing == "road" else missing],
                     "reason": "缺少必要条件"}
                    for _, missing in cases
                ]
            agent = TrafficAgent(self.ds, llm=llm)
            for q, missing in cases:
                with self.subTest(q=q, model_enabled=model_enabled):
                    answer = agent.answer(q)
                    expected_code = "needs_user" if model_enabled else "missing_" + missing
                    self.assertEqual(answer["result"]["error"]["code"], expected_code)
                    self.assertFalse(answer["trace"]["query_executed"])
                    if model_enabled:
                        expected_field = "road_id" if missing == "road" else missing
                        self.assertEqual(answer["result"]["plan"]["missing_fields"], [expected_field])
                        self.assertTrue(answer["trace"]["model_judged"])
            if llm is not None:
                # Every typed clarification must first go through model understanding.
                self.assertEqual(llm.chat_json.call_count, len(cases))

    def test_model_clarification_with_low_confidence_needs_only_one_call(self):
        model = Mock()
        model.chat_json.return_value = {
            "intent_type": "clarify", "confidence": 0.4,
            "missing_fields": ["要比较的时段"],
        }
        result = TrafficAgent(self.ds, llm=model).answer("比较这些道路的数据")
        self.assertIn("要比较的时段", result["answer"])
        self.assertFalse(result["trace"]["query_executed"])
        model.chat_json.assert_called_once()

    def test_geojson_uses_only_matching_observations(self):
        geo = {"type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": {"road_id": "X1"},
            "geometry": {"type": "Point", "coordinates": [120.3, 31.1]}}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "locations.json")
            path.write_text(json.dumps(geo))
            attach_locations(self.ds, path)
        agent = TrafficAgent(self.ds)
        result = agent.execute("visualize_map", {"hour": 8, "focus": ["X1"]})
        self.assertEqual([p["id"] for p in result["focus"]], ["X1"])
        self.assertEqual(result["hour_stats"]["mean"], 4)
        self.assertIsNone(result["nodes"][0]["hourly"][9])
