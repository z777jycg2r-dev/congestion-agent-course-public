"""Regression checks for connected datasets. Run python -m unittest test_active_data."""
import json
import tempfile
import unittest
from pathlib import Path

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
