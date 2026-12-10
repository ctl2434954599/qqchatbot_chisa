import json
import tempfile
import unittest
from pathlib import Path

import learning as learning_module


class LearningStoreV2Tests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = str(Path(self.directory.name) / "learned.json")
        self.config = {"learning_enabled": True, "learning_min_repeats": 3}
        self.store = learning_module.LearningStore(
            self.path, config_getter=lambda key, default=None: self.config.get(key, default))

    def tearDown(self):
        self.directory.cleanup()

    def feed(self, texts, group="45"):
        for text in texts:
            self.store.record(group, "1", "A", text, False)

    # ---------------------------------------------------------- 候选与权重
    def test_ascii_garbage_is_ignored(self):
        self.feed(["56j6j5dhc", "6j6 j6j", "abc123xyz"])
        self.assertEqual(self.store._cand, {})
        self.assertEqual(self.store.data["entries"], {})

    def test_cjk_candidate_promoted_with_weight(self):
        self.feed(["这波操作很顶", "昨天那波操作真顶", "他这波操作有点东西"])
        self.store.promote()
        entries = self.store.data["entries"]
        self.assertIn("这波操作", entries)
        entry = entries["这波操作"]
        self.assertEqual(entry["status"], "pending")
        self.assertGreater(entry["weight"], 4.0)

    def test_short_run_not_candidate(self):
        self.feed(["哈哈", "哈哈", "哈哈"])
        self.store.promote()
        self.assertEqual(self.store.data["entries"], {})

    # ---------------------------------------------------------- 模型判断
    def test_judge_applies_meaning(self):
        self.feed(["这波操作很顶", "昨天那波操作真顶", "他这波操作有点东西"])
        self.store.promote()

        def fake_llm(messages, **kwargs):
            return json.dumps([{"term": "这波操作", "literal": "不能", "is_slang": True,
                                "meaning": "这波操作指这次的做法", "usage": "夸人时用",
                                "confidence": 0.9}], ensure_ascii=False)

        applied = self.store.judge_with(fake_llm)
        self.assertEqual(applied, 1)
        entry = self.store.data["entries"]["这波操作"]
        self.assertEqual(entry["status"], "slang")
        self.assertIn("做法", entry["meaning"])
        hint = self.store.search("他这波操作怎么样")
        self.assertIn("这波操作", hint)
        self.assertIn("做法", hint)

    def test_judge_marks_not_slang(self):
        self.feed(["今天天气不错", "今天天气真好", "今天天气一般"])
        self.store.promote()

        def fake_llm(messages, **kwargs):
            term = self.store.pending_terms(1)[0]["term"]
            return json.dumps([{"term": term, "literal": "能", "is_slang": False,
                                "meaning": "", "usage": "", "confidence": 0.8}], ensure_ascii=False)

        self.store.judge_with(fake_llm)
        self.assertTrue(any(e["status"] == "not_slang" for e in self.store.data["entries"].values()))
        self.assertEqual(self.store.search("今天天气不错"), "")

    def test_search_fallback_when_model_unsure(self):
        self.feed(["这个叫狠狠宰", "昨天又被狠狠宰了", "他天天狠狠宰"])
        self.store.promote()
        calls = {"llm": 0, "search": 0}

        def fake_llm(messages, **kwargs):
            calls["llm"] += 1
            if calls["llm"] == 1:
                return "[]"
            term = self.store.pending_terms(1)[0]["term"]
            return json.dumps([{"term": term, "literal": "不能", "is_slang": True,
                                "meaning": "价格很贵", "usage": "吐槽价格",
                                "confidence": 0.7}], ensure_ascii=False)

        def fake_search(query):
            calls["search"] += 1
            return "网络说法：狠狠宰 = 价格贵得离谱"

        applied = self.store.judge_with(fake_llm, fake_search)
        self.assertGreaterEqual(calls["search"], 1)
        self.assertEqual(applied, 1)
        self.assertTrue(any(e["status"] == "slang" for e in self.store.data["entries"].values()))

    def test_literal_readable_is_not_slang_even_if_model_claims(self):
        self.feed(["一直烦真的很烦", "他一直烦我", "别一直烦了"])
        self.store.promote()
        term = self.store.pending_terms(1)[0]["term"]

        def fake_llm(messages, **kwargs):
            return json.dumps([{"term": term, "literal": "能", "is_slang": True,
                                "meaning": "错误判断", "usage": "", "confidence": 0.9}],
                              ensure_ascii=False)

        self.store.judge_with(fake_llm)
        entry = self.store.data["entries"][term]
        self.assertEqual(entry["status"], "not_slang")
        self.assertEqual(entry["meaning"], "")

    def test_literal_unclear_without_meaning_goes_unknown_then_search(self):
        self.feed(["这波串不串", "你串不串啊", "到底串不串"])
        self.store.promote()
        calls = {"llm": 0, "search": 0}

        def fake_llm(messages, **kwargs):
            calls["llm"] += 1
            term = self.store.pending_terms(1)[0]["term"]
            if calls["llm"] == 1:
                return json.dumps([{"term": term, "literal": "不能", "is_slang": True,
                                    "meaning": "", "usage": "", "confidence": 0.2}],
                                  ensure_ascii=False)
            return json.dumps([{"term": term, "literal": "不能", "is_slang": True,
                                "meaning": "串=串通/联合", "usage": "问对方是否一伙的",
                                "confidence": 0.8}], ensure_ascii=False)

        def fake_search(query):
            calls["search"] += 1
            return "串不串：指是否串通、一伙"

        self.store.judge_with(fake_llm, fake_search)
        self.assertGreaterEqual(calls["search"], 1)
        self.assertTrue(any(e["status"] == "slang" for e in self.store.data["entries"].values()))
    # ---------------------------------------------------------- 动态核对
    def _seed_slang(self, meaning="指是否合谋/串通"):
        self.feed(["这波串不串", "你串不串啊", "到底串不串"])
        self.store.promote()

        def fake_llm(messages, **kwargs):
            return json.dumps([{"term": "串不串", "literal": "不能", "is_slang": True,
                                "meaning": meaning, "usage": "问是否一伙",
                                "confidence": 0.9}], ensure_ascii=False)

        self.store.judge_with(fake_llm)
        entry = self.store.data["entries"]["串不串"]
        self.assertEqual(entry["status"], "slang")
        return entry

    def test_verify_match_reinforces(self):
        entry = self._seed_slang()
        before = entry["weight"]
        self.store.record("45", "1", "A", "他们俩肯定串不串", False)
        self.assertTrue(self.store.pending_checks())

        def fake_llm(messages, **kwargs):
            return json.dumps([{"term": "串不串", "match": True, "reason": "讲得通",
                                "new_meaning": "", "usage": "", "confidence": 0.9}],
                              ensure_ascii=False)

        applied = self.store.verify_with(fake_llm)
        self.assertEqual(applied, 1)
        entry = self.store.data["entries"]["串不串"]
        self.assertEqual(entry["hits"], 1)
        self.assertGreater(entry["weight"], before)
        self.assertEqual(entry["observations"], [])

    def test_verify_mismatch_needs_two_distinct_contexts(self):
        entry = self._seed_slang()
        self.store.record("45", "1", "A", "这串不串到别的地方去了", False)

        def fake_llm(messages, **kwargs):
            return json.dumps([{"term": "串不串", "match": False, "reason": "语境不同",
                                "new_meaning": "串=串门、跑到别处", "usage": "说人乱跑",
                                "confidence": 0.8}], ensure_ascii=False)

        self.store.verify_with(fake_llm)
        entry = self.store.data["entries"]["串不串"]
        self.assertIn("合谋", entry["meaning"])
        self.store.record("46", "2", "B", "他天天串不串到我们这", False)
        self.store.verify_with(fake_llm)
        self.assertIn("串门", entry["meaning"])
        self.assertEqual(len(entry["revisions"]), 1)
        self.assertIn("合谋", entry["revisions"][0]["old"])

    def test_verify_mismatch_without_meaning_preserves_confirmed_entry(self):
        self._seed_slang()
        self.store.record("45", "1", "A", "这个人串不串的", False)

        def fake_llm(messages, **kwargs):
            return json.dumps([{"term": "串不串", "match": False, "reason": "不确定",
                                "new_meaning": "", "usage": "", "confidence": 0.2}],
                              ensure_ascii=False)

        self.store.verify_with(fake_llm)
        entry = self.store.data["entries"]["串不串"]
        self.assertEqual(entry["status"], "slang")

    def propose(self, sentence, meaning="串=串门、跑到别处", confidence=0.9):
        self.store.record("45", "1", "A", sentence, False)
        return self.store.verify_with(lambda *a, **kw: json.dumps([
            {"term": "串不串", "match": False, "new_meaning": meaning,
             "confidence": confidence}]))

    def test_replaying_same_context_cannot_confirm_revision(self):
        entry = self._seed_slang()
        for _ in range(3):
            self.propose("他天天串不串到我们这")
        self.assertIn("合谋", entry["meaning"])
        self.assertEqual(entry.get("revisions", []), [])

    def test_different_proposals_need_two_supporting_contexts_each(self):
        entry = self._seed_slang()
        self.propose("这串不串到别的地方去了", "串门")
        self.propose("他天天串不串到我们这", "串台")
        self.assertIn("合谋", entry["meaning"])
        self.propose("这两路串不串到一起了", "串台")
        self.assertEqual(entry["meaning"], "串台")
        self.assertEqual(len(entry["revisions"]), 1)

    def test_low_confidence_second_context_does_not_confirm(self):
        entry = self._seed_slang()
        self.propose("这串不串到别的地方去了")
        self.propose("他天天串不串到我们这", confidence=0.4)
        self.assertIn("合谋", entry["meaning"])
        self.propose("隔壁串不串到这边来了")
        self.assertIn("串门", entry["meaning"])

    def test_revision_candidate_survives_restart_without_early_promotion(self):
        self._seed_slang()
        self.propose("这串不串到别的地方去了")
        self.store = learning_module.LearningStore(
            self.path, config_getter=lambda key, default=None: self.config.get(key, default))
        entry = self.store.data["entries"]["串不串"]
        self.assertIn("合谋", entry["meaning"])
        self.propose("他天天串不串到我们这")
        self.assertIn("串门", entry["meaning"])
    # ---------------------------------------------------------- 删除与拉黑
    def test_forget_removes_and_blocks(self):
        self.feed(["这波操作很顶", "昨天那波操作真顶", "他这波操作有点东西"])
        self.store.promote()

        def fake_llm(messages, **kwargs):
            return json.dumps([{"term": "这波操作", "literal": "不能", "is_slang": True,
                                "meaning": "做法", "usage": "", "confidence": 0.9}], ensure_ascii=False)

        self.store.judge_with(fake_llm)
        result = self.store.forget("这波操作")
        self.assertEqual(result["removed"], "entry")
        self.assertNotIn("这波操作", self.store.data["entries"])
        # 拉黑后不会被重新收集
        self.feed(["这波操作很顶", "昨天那波操作真顶", "他这波操作有点东西"])
        self.assertNotIn("这波操作", self.store._cand)

    # ---------------------------------------------------------- 问答配对
    def test_answer_pair_needs_repeats(self):
        for _ in range(3):
            self.store.record("45", "1", "A", "这个多少钱", True)
            self.store.record("45", "1", "A", "三十块", False)
        entry = list(self.store.data["answers"].values())[0]
        self.assertEqual(entry["count"], 3)
        self.assertTrue(entry["ready"])

    def test_new_question_replaces_pending(self):
        # 新提问会顶掉旧待配对，回答只跟最新问题配对
        self.store.record("45", "1", "A", "这个多少钱", True)
        self.store.record("45", "2", "B", "另一个问题呢", True)
        self.store.record("45", "1", "A", "三十块", False)
        answers = self.store.data["answers"]
        self.assertEqual(len(answers), 1)
        self.assertIn("另一个问题", "".join(answers))

    # ---------------------------------------------------------- 其它
    def test_privacy_filter(self):
        self.feed(["我电话 13800138000", "我的电话是13800138000"])
        self.assertNotIn("13800138000", json.dumps(self.store.data, ensure_ascii=False))

    def test_persistence_roundtrip(self):
        self.feed(["这波操作很顶", "昨天那波操作真顶", "他这波操作有点东西"])
        self.store.promote()
        self.store.flush()
        reopened = learning_module.LearningStore(
            self.path, config_getter=lambda key, default=None: self.config.get(key, default))
        self.assertIn("这波操作", reopened.data["entries"])

    def test_disabled_records_nothing(self):
        self.config["learning_enabled"] = False
        self.feed(["这波操作很顶", "昨天那波操作真顶", "他这波操作有点东西"])
        self.store.promote()
        self.assertEqual(self.store.data["entries"], {})


if __name__ == "__main__":
    unittest.main()
