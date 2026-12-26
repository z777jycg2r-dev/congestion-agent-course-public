from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from werkzeug.test import Client
from werkzeug.wrappers import Response
from wsgi_app import application
from engine import upload_service as uploads


class UploadTests(TestCase):
    def setUp(self):
        for registry in (uploads.GLOBAL_DATASETS, uploads._agents):
            replacement = patch.dict(registry, clear=True)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.client = Client(application, Response)

    def upload(self, raw):
        response = self.client.post(
            "/api/upload", data={"file": (BytesIO(raw), "roads.csv")}
        )
        response.request.environ["wsgi.input"].close()
        return response

    def test_isolated_queries(self):
        prefix = b"road_id,road_name,timestamp,congestion_index\n"
        first = self.upload(prefix + b"001,A,2024-01-12,4\n,broken,2024-01-12,4\n").json
        second = self.upload(prefix + b"002,B,2025-02-23,8\n").json
        self.assertEqual(first["report"]["errors"][0]["line"], 3)
        self.assertEqual(
            uploads.GLOBAL_DATASETS[first["dataset_id"]].records[0].road_id, "001"
        )

        def ask(dataset, token):
            return self.client.post(
                "/api/ask",
                headers={"X-Dataset-Token": token},
                json={
                    "dataset_id": dataset["dataset_id"],
                    "session_id": "same",
                    "q": "这份数据覆盖什么时间？",
                },
            )

        self.assertIn("2024-01-12", ask(first, first["access_token"]).json["answer"])
        self.assertIn("2025-02-23", ask(second, second["access_token"]).json["answer"])
        self.assertEqual(ask(first, second["access_token"]).status_code, 404)
        default = self.client.post("/api/ask", json={"q": "这份数据覆盖什么时间？"})
        self.assertEqual(default.status_code, 200)
        self.assertNotIn("dataset_id", default.json)

    def test_limits(self):
        self.assertEqual(self.upload(b"x,y\n1,2\n").status_code, 422)
        self.assertEqual(self.upload(b"x" * (uploads.FILE_LIMIT + 1)).status_code, 413)
        csv = b"road_id,road_name,timestamp,congestion_index\n1,A,2024-01-12,4\n"
        with ThreadPoolExecutor(max_workers=6) as pool:
            statuses = sorted(
                pool.map(lambda _: self.upload(csv).status_code, range(6))
            )
        self.assertEqual(statuses, [201] * 5 + [429])
