import os
import unittest
from unittest.mock import MagicMock, patch

from engine.volume_compute import answer


class VolumeTests(unittest.TestCase):
    counts = "\n每5分钟车流量：18,21,19,23,25"

    def test_baseline_and_backtest(self):
        _, result = answer("预测下一时刻交通量" + self.counts, None)
        self.assertEqual(result["prediction"], 25)
        self.assertEqual(result["mae"], 2.75)

    def test_generated(self):
        model = MagicMock()
        model.chat_json.return_value = {"expression": "mean(2)"}
        _, result = answer("按最近两个时段的均值预测" + self.counts, model)
        self.assertEqual(result["prediction"], 24)
        self.assertEqual(result["backtest_slots"], 3)
        self.assertNotIn("18,21", str(model.chat_json.call_args))

    def test_reject_bad_formula_and_missing_history(self):
        for source in ("log(3)", "lag(10)", "mean(0)", "lag(1)/0"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                answer("公式：" + source + self.counts, None)

    @patch.dict(os.environ, TRAFFIC_VOLUME_SERVICE="https://forecast.example/predict")
    @patch("engine.volume_compute.build_opener")
    def test_remote_contract(self, opener):
        response = opener.return_value.open.return_value.__enter__.return_value
        response.read.return_value = b'{"prediction":24}'
        _, result = answer("在线服务" + self.counts, None)
        self.assertEqual(result["path"], "online")
        self.assertEqual(result["prediction"], 24)
