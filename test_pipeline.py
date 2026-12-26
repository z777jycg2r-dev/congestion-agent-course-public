"""Release gate for state transitions, metric definitions and ambiguous inputs."""

import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from engine.agent import TrafficAgent
from engine.adapters import from_metr_la
from engine.road_flow import RoadFlow
from engine.speed_metrics import Metric, SpeedPlan
from engine import road_search


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = from_metr_la("data/METR-LA.h5")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(
            os.environ,
            SESSION_DB=tmp.name + "/sessions.db",
            REQUIRE_MODEL="1",
            ALL_VIA_MODEL="1",
        )
        env.start()
        self.addCleanup(env.stop)
        self.agent = TrafficAgent(self.ds)

    def test_restart_then_date(self):
        self.agent.answer("洛杉矶101哪里慢", session_id="A")
        self.agent.answer("第一个", session_id="A")
        restored = TrafficAgent(self.ds)
        out = restored.answer("5月13日", session_id="A")
        self.assertEqual(out["result"]["evidence"]["sensor_id"], "764858")
        self.assertFalse(
            restored.answer("5月13日", session_id="B")["trace"]["query_executed"]
        )

    def test_date_before_choice(self):
        self.agent.answer("101平均车速")
        draft = self.agent.answer("5月14日")["result"]["road_search"]
        self.assertEqual(draft["phase"], "choose")
        with patch(
            "engine.hourly_speed.slowest", side_effect=AssertionError("double lookup")
        ):
            out = self.agent.answer("101")
        self.assertEqual(out["trace"]["grain"], "hour")
        self.assertEqual(out["result"]["n_valid"], 840)

    def test_joined_reply_and_callback(self):
        self.agent.answer("洛杉矶101附近哪里比较慢")
        callback = Mock()
        out = self.agent.answer("选第一个，5月13日", on_exec=callback)
        callback.assert_called_once()
        self.assertEqual(out["trace"]["grain"], "sensor,hour")
        self.assertAlmostEqual(out["result"]["mean_mph"], 45.56, places=2)

    def test_typo_only_proposes(self):
        self.assertIn(
            "Hollywood Freeway", road_search.query_choices("Hollywod average speed")
        )
        self.assertFalse(
            self.agent.answer("Hollywod average speed 2012-05-13")["trace"][
                "query_executed"
            ]
        )

    def test_bad_plan(self):
        with self.assertRaises(ValueError):
            SpeedPlan(Metric.PROFILE, "2012-05-13", road="101", sensor="764858")
        flow = RoadFlow(["101"], Metric.SLOWEST)
        with self.assertRaises(ValueError):
            flow.pick("Hollywood Freeway")
        with self.assertRaises(ValueError):
            flow.plan()

    def test_retry_profile_date(self):
        self.agent.answer("101速度曲线")
        self.agent.answer("第一个")
        retry = self.agent.answer("2012-02-30")["result"]["road_search"]
        self.assertEqual((retry["phase"], retry["road"]), ("date", "101"))
        self.assertEqual(self.agent.answer("5月13日")["tool"], "observed_speed")

    def test_one_record_per_map(self):
        callback = Mock()
        self.agent.answer("给我看2012-05-01的路况地图", on_exec=callback)
        callback.assert_called_once()

    def test_unknown_or_mixed_scope_never_becomes_network(self):
        for subject in ["彩虹路", "foo street", "传感器764858和768066", "101和405"]:
            with self.subTest(subject=subject):
                out = self.agent.answer("2012-05-13 " + subject + "平均速度")
                self.assertFalse(out["trace"]["query_executed"])
                self.assertTrue(out["result"]["needs_user"])
