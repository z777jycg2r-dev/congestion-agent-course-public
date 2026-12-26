"""Topic relevance regression set. Not a measure of open-world accuracy."""

import unittest
from unittest.mock import Mock, patch
from contextlib import closing
from engine import knowledge, retrieval, evidence
from engine.agent import TrafficAgent
from engine.adapters import from_metr_la

QUESTIONS = [
    ("为什么这条路开起来这么慢", "cause"),
    ("该路段发生交通拥堵的潜在诱因有哪些", "cause"),
    ("速度低一定是发生交通事故吗", "incident"),
    ("刚才那里是不是出了车祸", "incident"),
    ("什么是交通拥堵", "congestion"),
    ("这个点的速度是怎么算的", "speed"),
    ("没有数据就是车速为零吗", "speed"),
    ("图上的灰点说明什么", "daymap"),
    ("红圈是什么意思", "daymap"),
    ("如何计算日均速度", "pooled"),
    ("有多少个传感器", "coverage"),
    ("数据来自哪里", "dataset"),
    ("PeMS是什么", "pems"),
    ("PeMS如何识别瓶颈", "bottleneck"),
    ("怎么计算拥堵延误", "delay"),
    ("传感器坏了怎么判断", "health"),
    ("什么叫插补", "imputation"),
    ("阈值怎么选", "threshold"),
    ("什么是交通流量", "flow"),
    ("DCRNN和Graph WaveNet有什么区别", "graphwave"),
    ("什么是DCRNN", "dcrnn"),
    ("信号配时有什么用", "timing"),
    ("匝道控制有什么用", "ramp"),
    ("早高峰如何缓解拥堵", "recurring"),
    ("Why is the highway so slow?", "cause"),
    ("What is VMT?", "vmt"),
    ("What is SAITS?", "saits"),
    ("What is a bottleneck?", "bottleneck"),
    ("Vì sao kẹt xe?", "cause"),
    ("Tốc độ trung bình là gì?", "speed"),
]

QUESTIONS.extend(
    [
        ("下班时段一到就塞车，该怎么疏导", "recurring"),
        ("为什么车子突然都跑不快了", "cause"),
        ("单凭低速能断言撞车了吗", "incident"),
        ("坏掉的检测器会影响什么", "health"),
        ("一整天的速度按什么权重算", "pooled"),
        ("比较道路前后两个监测站能找出瓶颈吗", "bottleneck"),
        ("感应控制依赖什么设备", "detectors"),
        ("能用车速推算车流量吗", "flow"),
        ("what do gray markers mean", "daymap"),
        ("How can I measure vehicle miles traveled?", "vmt"),
        ("How does ramp metering work?", "ramp"),
        ("Tại sao xe đi chậm?", "cause"),
    ]
)


class KnowledgeChecks(unittest.TestCase):
    def test_questions(self):
        for q, key in QUESTIONS:
            with self.subTest(q=q):
                out = knowledge.answer(q)
                self.assertIsNotNone(out)
                self.assertEqual(out["result"]["sources"][0], key)
                self.assertIn("#" + key, out["answer"])

    def test_sources(self):
        with closing(evidence.connection()) as db:
            self.assertEqual(
                {k for k, in db.execute("SELECT key FROM docs WHERE category='note'")},
                set(knowledge.NOTES),
            )
        self.assertEqual(set(retrieval.load()[4]), set(knowledge.NOTES))
        for lang in ("zh", "en", "vi"):
            page = knowledge.page("", lang)
            for key, note in knowledge.NOTES.items():
                self.assertIn(lang, note["i18n"])
                self.assertIn('id="' + key + '"', page)
                if note["href"].startswith("/knowledge/source?id="):
                    self.assertTrue(knowledge.source(note["href"].split("=")[-1]))

    def test_incident_without_event_feed(self):
        out = knowledge.answer("2012-05-13 101那里是出了事故吗")
        self.assertEqual(out["result"]["sources"], ["incident"])
        self.assertFalse(out["trace"]["query_executed"])
        self.assertIn("不能确认", out["answer"])

    def test_empty_results(self):
        self.assertEqual(
            knowledge.answer("知识库：我想买一个苹果")["result"]["sources"], []
        )
        self.assertEqual(
            knowledge.answer("知识库：明天股市走势")["result"]["sources"], []
        )
        for q in [
            "画出这条路的平均速度",
            "洛杉矶101附近哪里比较慢",
            "那第二天呢",
            "2012-05-13传感器764858的平均速度",
            "北京天气如何",
        ]:
            self.assertIsNone(knowledge.answer(q))

    def test_model_constraints(self):
        llm = Mock()
        llm.chat_json.return_value = {"sources": ["graphwave", "dcrnn"]}
        q = "DCRNN和Graph WaveNet有什么区别"
        self.assertEqual(knowledge.answer(q, llm=llm)["synth_via"], "model-extractive")
        llm.chat_json.return_value = {
            "sources": ["graphwave"],
            "quotes": {"graphwave": "故意伪造的结论。"},
        }
        self.assertEqual(knowledge.answer(q, llm=llm)["synth_via"], "local-fallback")
        llm.chat_json.return_value = {"sources": ["fake"], "answer": "unverified"}
        out = knowledge.answer(q, llm=llm)
        self.assertEqual(out["synth_via"], "local-fallback")
        self.assertNotIn("unverified", out["answer"])
        llm.chat_json.side_effect = TimeoutError()
        self.assertEqual(knowledge.answer(q, llm=llm)["synth_via"], "local-fallback")

    def test_thread(self):
        with patch.dict("os.environ", SESSION_DB="", REQUIRE_MODEL="1"):
            agent = TrafficAgent(from_metr_la("data/METR-LA.h5"))
            for q in ["洛杉矶101附近哪里比较慢", "101", "红圈是什么意思", "5月13日"]:
                out = agent.answer(q, session_id="a")
            self.assertEqual(out["result"]["road"], "101")
            explanation = agent.answer("刚才那里是不是出了车祸", session_id="a")
            self.assertIn("不能确认", explanation["answer"])
            self.assertIn("45.56", explanation["answer"])
            self.assertNotIn(
                "45.56",
                agent.answer("刚才那里是不是出了车祸", session_id="b")["answer"],
            )
            self.assertEqual(
                agent.answer("那第二天呢", session_id="a")["result"]["date"],
                "2012-05-14",
            )


if __name__ == "__main__":
    for name, fn in [
        ("BM25", lambda q: evidence.search("note", q)),
        ("Hybrid", knowledge.search),
    ]:
        hits = [fn(q)[:3] for q, k in QUESTIONS]
        print(
            name,
            "top1",
            sum(bool(ids) and ids[0] == k for ids, (_, k) in zip(hits, QUESTIONS)),
            "top3",
            sum(k in ids for ids, (_, k) in zip(hits, QUESTIONS)),
            "total",
            len(QUESTIONS),
        )
