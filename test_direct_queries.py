"""Run from the project root: python -m unittest test_direct_queries test_active_data."""
import unittest
from pathlib import Path
from engine.adapters import from_metr_la
from engine.agent import TrafficAgent
from engine import direct_queries


@unittest.skipUnless(Path('data/METR-LA.h5').is_file() and Path('data/dashboard_daily.json').is_file() and Path('data/dashboard_stats.json').is_file(), 'METR-LA and derived dashboard files required')
class DirectQueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = TrafficAgent(from_metr_la('data/METR-LA.h5'))

    def ask(self, q):
        return self.agent.answer(q, lang='zh')

    def test_full_network_count(self):
        r = self.ask('How many sensors are included in the dataset?')
        self.assertEqual(r['result']['kpi']['total_sensors'], 207)
        self.assertIn('METR-LA contains', r['answer'])

    def test_date_english_vietnamese(self):
        for q in ('What is the average traffic speed on May 7, 2012?', 'Tốc độ trung bình ngày 07/05/2012 là bao nhiêu?'):
            r = self.ask(q)
            self.assertEqual(r['result']['date_from'], '2012-05-07')
            self.assertAlmostEqual(r['result']['kpi']['average_observed_speed'], 59.22, places=2)
            self.assertEqual(r['via'], 'deterministic-direct')

    def test_lowest_sensor(self):
        r = self.ask('Which sensor recorded the lowest average speed on March 1, 2012?')
        self.assertEqual(r['result']['sensor_id'], '771667')

    def test_sensor_hour(self):
        r = self.ask('Which sensor and hour recorded the lowest average speed on April 17, 2012?')
        self.assertEqual(r['result']['matches'][0]['sensor_id'], '773012')
        self.assertEqual(r['result']['matches'][0]['hour'], 8)

    def test_weekly_distinct_metrics(self):
        r = self.ask('Compare traffic conditions between the two weeks.')
        self.assertEqual(r['result']['ranking_top'][0]['road_id'], 'METR-717462')
        self.assertEqual(r['result']['absolute_top'][0]['road_id'], 'METR-717804')

    def test_unsupported_and_invalid(self):
        for q in ('How many accidents occurred on May 7, 2012?', '2012年5月7日发生了多少起交通事故？', 'What is the average speed on May 7, 2026?', 'What is the average speed on 05/07/2012?'):
            r = self.ask(q)
            self.assertFalse(r['trace']['query_executed'])
            self.assertEqual(r['tool'], 'capability')

    def test_no_silent_parameter_drop(self):
        q = 'What is the average speed on May 7, 2012 for sensor 773012?'
        self.assertIsNone(direct_queries.answer(self.agent,q,'en'))
        self.assertFalse(direct_queries.is_map_followup('Show me this sensor on the map at 17:00.'))

if __name__ == '__main__':
    unittest.main()
