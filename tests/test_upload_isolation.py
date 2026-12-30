import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_deepseek import ChatDeepSeek
from werkzeug.test import Client
from werkzeug.wrappers import Response

import agent_web
from engine import upload_service as uploads
from engine.agent import TrafficAgent

with patch.dict(os.environ, SJTU_LLM="0", SJTU_ENV_FILE=os.devnull):
    import wsgi_app as wsgi


class UploadTests(TestCase):
    csv = b"road_id,road_name,timestamp,congestion_index\n1,A,2024-01-12,4\n"

    def setUp(self):
        for registry in (uploads.GLOBAL_DATASETS, uploads._agents):
            self.enterContext(patch.dict(registry, clear=True))
        self.client = Client(wsgi.application, Response)

    def upload(self, raw):
        response = self.client.post(
            "/api/upload", data={"file": (BytesIO(raw), "roads.csv")}
        )
        response.request.environ["wsgi.input"].close()
        return response

    @patch.object(ChatDeepSeek, "_generate")
    def test_isolated_queries(self, generate):
        prefix = b"road_id,road_name,timestamp,congestion_index\n"
        first = self.upload(prefix + b"001,A,2024-01-12,4\n,broken,2024-01-12,4\n").json
        second = self.upload(prefix + b"002,B,2025-02-23,8\n").json
        self.assertEqual(first["report"]["errors"][0]["line"], 3)
        self.assertEqual(
            uploads.GLOBAL_DATASETS[first["dataset_id"]].records[0].road_id, "001"
        )

        question = {"session_id": "same", "q": "这份数据覆盖什么时间？"}

        def ask(dataset, token):
            return self.client.post(
                "/api/ask",
                headers={"X-Dataset-Token": token},
                json=dict(question, dataset_id=dataset["dataset_id"]),
            )

        agent = TrafficAgent(wsgi._ds)
        with patch.object(agent_web.Handler, "agent", agent):
            blocked = self.client.post("/api/ask", json=question)
            self.assertEqual(blocked.status_code, 503)
            self.assertEqual(blocked.json["error"], "agent_unavailable")
            self.assertNotIn("AttributeError", blocked.get_data(as_text=True))
            self.assertEqual(blocked.json["trace"]["fault_type"], "not_configured")
            self.assertIs(blocked.json["trace"]["query_executed"], False)
            self.assertEqual(blocked.json["actions"], [])
            self.assertNotIn("dataset_id", blocked.json)
            self.assertNotIn("result_id", blocked.json)
            generate.assert_not_called()

            agent.llm = SimpleNamespace(model="deepseek-chat", api_key="offline", base_url="https://offline.invalid")
            self.addCleanup(agent_web._web_graph.cache_clear)
            self.addCleanup(agent_web._web_graph(agent).checkpointer.conn.close)
            for dataset, date, other in [(first, "2024-01-12", "2025-02-23"), (second, "2025-02-23", "2024-01-12")]:
                response = ask(dataset, dataset["access_token"])
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["dataset_id"], dataset["dataset_id"])
                self.assertEqual(response.json["tool"], "csv_summary")
                self.assertIn(date, response.json["answer"])
                self.assertNotIn(other, response.json["answer"])
            self.assertEqual(ask(first, second["access_token"]).status_code, 404)
            generate.assert_not_called()

            answer = "2012-03-01 至 2012-06-27"
            generate.side_effect = [
                ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
                for text in (answer, '{"supported": true, "unstated_assumptions":[]}')
            ]
            default = self.client.post("/api/ask", json=question)
        self.assertEqual(default.status_code, 200)
        self.assertNotIn("dataset_id", default.json)
        self.assertEqual(default.json["answer"], answer)
        self.assertEqual(default.json["data_version"], wsgi._ds.version)
        self.assertEqual(generate.call_count, 2)
        system, user = generate.call_args_list[0].args[0]
        review = generate.call_args.args[0][-1].content
        self.assertNotIn("2024-01-12", review)
        self.assertIn("2012-06-27", review)
        self.assertEqual(user.content, question["q"])
        for date in ("2012-03-01", "2012-06-27"):
            self.assertIn(date, system.content)
        for date in ("2024-01-12", "2025-02-23"):
            self.assertNotIn(date, system.content)

    @patch.object(uploads, "monotonic", return_value=0)
    def test_expiry_is_per_upload_and_reads_do_not_extend_it(self, clock):
        first = self.upload(self.csv).json
        clock.return_value = 60
        others = [self.upload(self.csv).json for _ in range(4)]
        clock.return_value = 1799
        self.assertEqual(self.upload(self.csv).status_code, 429)
        agent = uploads.resolve(first["dataset_id"], first["access_token"])
        self.assertIs(agent.ds, uploads.GLOBAL_DATASETS[first["dataset_id"]])
        self.assertIsNone(agent.llm)
        self.assertFalse(agent._session_store.enabled)

        clock.return_value = 1800
        self.assertNotIn(first["dataset_id"], uploads.GLOBAL_DATASETS)
        self.assertEqual(self.upload(self.csv).status_code, 201)
        with self.assertRaises(uploads.UploadError) as error:
            uploads.resolve(first["dataset_id"], first["access_token"])
        self.assertEqual(error.exception.status, 404)
        for item in others:
            uploads.resolve(item["dataset_id"], item["access_token"])
        clock.return_value = 1860
        expired = self.client.post(
            "/api/ask",
            headers={"X-Dataset-Token": others[0]["access_token"]},
            json={"q": "概览", "dataset_id": others[0]["dataset_id"]},
        )
        self.assertEqual(expired.status_code, 404)
        uploads.expire()
        self.assertEqual(len(uploads.GLOBAL_DATASETS), 1)

    def test_compatibility_lookup_does_not_grant_access(self):
        item = self.upload(self.csv).json
        dataset_id, token = item["dataset_id"], item["access_token"]
        with patch.dict(uploads.GLOBAL_DATASETS, clear=True):
            self.assertEqual(uploads.resolve(dataset_id, token).ds.version, dataset_id)
        with patch.dict(uploads._agents, clear=True):
            self.assertIn(dataset_id, uploads.GLOBAL_DATASETS)
            with self.assertRaises(uploads.UploadError) as error:
                uploads.resolve(dataset_id, token)
            self.assertEqual(error.exception.status, 404)

    def test_pending_upload_reserves_last_slot_until_failure(self):
        for _ in range(4):
            self.assertEqual(self.upload(self.csv).status_code, 201)
        started, release = Event(), Event()
        clean = uploads.clean

        def paused(stream, dataset_id):
            started.set()
            self.assertTrue(release.wait(5))
            return clean(stream, dataset_id)

        with patch.object(uploads, "clean", paused), ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.upload, b"bad,header\n")
            try:
                self.assertTrue(started.wait(5))
                self.assertEqual(self.upload(self.csv).status_code, 429)
            finally:
                release.set()
            self.assertEqual(pending.result().status_code, 422)
        self.assertEqual(self.upload(self.csv).status_code, 201)

    def test_finite_csv_fields_and_timestamp_semantics(self):
        response = self.upload((
            "road_id,road_name,timestamp,congestion_index,speed,congestion_mileage\n"
            "001,A,2024-01-12T20:00:00Z,１２.５, ,\n"
            "002,B,2024-01-12,-1.5,0,2e-1\n"
            "003,C,2024-01-12,NaN,,\n"
            "004,D,2024-01-12,2,-inf,\n"
            "005,E,2024-01-12,2,3,1e999\n"
            "006,F,2024-01-12,2,bad,\n"
            "007,G,2024-01-12,,3,4\n"
        ).encode())
        self.assertEqual(response.status_code, 201)
        data = response.json
        self.assertEqual(data["report"]["errors"], [
            {"line": 4, "reason": "congestion_index 需要有限数值"},
            {"line": 5, "reason": "speed 需要有限数值"},
            {"line": 6, "reason": "congestion_mileage 需要有限数值"},
            {"line": 7, "reason": "speed 需要有限数值"},
            {"line": 8, "reason": "congestion_index 为空"},
        ])
        a, b = uploads.GLOBAL_DATASETS[data["dataset_id"]].records
        self.assertEqual((a.congestion_index, a.speed, a.congestion_mileage), (12.5, None, None))
        self.assertEqual((b.congestion_index, b.speed, b.congestion_mileage), (-1.5, 0, 0.2))
        self.assertEqual(a.timestamp.isoformat(), "2024-01-13T04:00:00+08:00")
        self.assertEqual(b.timestamp.isoformat(), "2024-01-12T00:00:00+08:00")

    def test_limits(self):
        self.assertEqual(self.upload(b"x,y\n1,2\n").status_code, 422)
        self.assertEqual(self.upload(b"x" * (uploads.FILE_LIMIT + 1)).status_code, 413)
        with ThreadPoolExecutor(max_workers=6) as pool:
            statuses = sorted(
                pool.map(lambda _: self.upload(self.csv).status_code, range(6))
            )
        self.assertEqual(statuses, [201] * 5 + [429])
