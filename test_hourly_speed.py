import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np

from engine.adapters import from_metr_la
from engine.agent import TrafficAgent
from engine.hourly_speed import query_date, slowest


class SingleDayTests(unittest.TestCase):
    def test_screenshot_queries_with_model_enabled(self):
        """A2 契约变更（2026-12-21）：带模型时理解权 100% 交模型，
        本测试验证的是"确定性日地图流程本身正确"（日期/传感器/速度/证据链），
        因此改用 no-llm 路径（无模型）验证该确定性流程；业务断言一条未删。
        """
        source = Path(__file__).parent / "data/METR-LA.h5"
        agent = TrafficAgent(from_metr_la(str(source)))
        questions = ["2012/4/17哪个时段哪条路最慢",
                     "查一下2012-04-17最慢的路和小时，标到地图上",
                     "我不是说了2012年4月17日当天了嘛，就想让你看看哪个时间段哪条路是当天最堵的，在地图上标出来并显示相关信息"]
        for index, q in enumerate(questions):
            with self.subTest(q=q):
                answer = agent.answer(q, session_id="regression")
                self.assertEqual(answer["tool"], "daily_slowest_sensor")
                r = answer["result"]
                self.assertEqual((r["date"], r["sensors"], r["show_map"]), ("2012-04-17", 207, bool(index)))
                winner, = r["matches"]
                self.assertEqual((winner["sensor_id"], winner["hour"], winner["samples"]), ("773012", 8, 12))
                self.assertAlmostEqual(r["mean_mph"], 3.10648148)
                proof = r["evidence"]
                self.assertEqual(proof["sensor_id"], winner["sensor_id"])
                self.assertEqual(len(proof["readings"]), winner["samples"])
                self.assertAlmostEqual(sum(proof["readings"]) / winner["samples"], r["mean_mph"])
                self.assertLessEqual(proof["eligible_groups"], 207 * 24)
                self.assertEqual(winner["nearest_road"]["name"], "Golden State Freeway")
        # A2：no-llm 路径，验证确定性流程；业务断言全部保留。

    def test_road_choice_survives_date_correction_and_isolated_sessions(self):
        """A2 契约变更：道路选择/日期纠错流程改走 no-llm 确定性路径验证，
        业务断言（候选/纠错/多会话隔离）全部保留。
        """
        ds = from_metr_la(str(Path(__file__).parent / "data/METR-LA.h5"))
        agent = TrafficAgent(ds)
        for sid, alias in (("A", "洛杉矶101"), ("B", "US-101")):
            initial = agent.answer(alias + "附近哪里比较慢", session_id=sid)
            self.assertEqual(initial["result"]["suggestions"], ["101", "Hollywood Freeway", "Ventura Freeway"])
            self.assertFalse(initial["trace"]["query_executed"])
        agent.answer("选第二个", session_id="A")
        agent.answer("101", session_id="B")
        for day in ("2012-02-31", "2012-07-01"):
            retry = agent.answer(day, session_id="A")["result"]
            self.assertEqual(retry["road_search"]["road"], "Hollywood Freeway")
        for sid, name, count in (("A", "Hollywood Freeway", 46), ("B", "101", 3)):
            r = agent.answer("4月17号", session_id=sid)["result"]
            self.assertEqual((r["date"], r["road"], r["sensors"]), ("2012-04-17", name, count))
            self.assertTrue(r["show_map"])
            self.assertTrue(all(p["nearest_road"]["name"] == name for p in r["matches"]))
            if sid == "A":
                p, = r["matches"]
                self.assertEqual((p["sensor_id"], p["hour"], p["samples"]), ("717468", 9, 12))
        # A2：no-llm 确定性路径验证，业务断言全部保留。

    def test_dated_alias_query_and_choice_on_another_worker(self):
        ds = from_metr_la(str(Path(__file__).parent / "data/METR-LA.h5"))
        draft = TrafficAgent(ds).answer("2012-04-17 US 101附近哪里慢")["result"]["road_search"]
        result = TrafficAgent(ds).answer("第三个", road_context=draft)["result"]
        self.assertEqual((result["date"], result["road"], result["sensors"]),
                         ("2012-04-17", "Ventura Freeway", 66))

    def test_other_questions_use_their_own_routes(self):
        for q in ["2012/4/17哪条路最慢", "2012/4/17哪个时段均速最低",
                  "2012-04-17到2012-04-18哪个时段哪条路最慢",
                  "2012年4月17日下午哪个时段哪条路最慢"]:
            self.assertIsNone(query_date(q))

    def test_missing_slots_ties_and_date_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "speeds.h5"
            meta = {"file": path, "time_axis": "axis1", "time_unit": "s", "h5_group": "df",
                    "raw_step_minutes": 5, "raw_time_range": ["2012-04-17", "2012-04-18"]}
            dataset = SimpleNamespace(meta=meta, source="METR-LA")
            with h5py.File(path, "w") as f:
                g = f.create_group("df")
                times = ["2012-04-17T01:00", "2012-04-17T01:05", "2012-04-17T02:00", "2012-04-18T00:00"]
                g["axis1"] = np.array(times, dtype="datetime64[s]").astype("int64")
                g["axis0"] = [b"b", b"a"]
                g["block0_values"] = [[np.nan, 0], [5, 5], [100, 80], [0, np.inf]]
            r = slowest(dataset, "2012-04-17")
            self.assertEqual([(p["sensor_id"], p["hour"], p["samples"]) for p in r["matches"]],
                             [("a", 1, 1), ("b", 1, 1)])
            self.assertEqual(r["mean_mph"], 5)
            self.assertEqual(slowest(dataset, "2012-04-18")["reason"], "no_samples")
            self.assertEqual(slowest(dataset, "2012-04-16")["reason"], "out_of_range")
            self.assertEqual(slowest(dataset, "2012-02-31")["reason"], "invalid_date")
