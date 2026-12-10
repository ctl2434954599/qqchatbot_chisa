import json
import sqlite3
from contextlib import closing
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import brain
from database import DatabaseManager


class LongTermMemoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = str(Path(self.directory.name) / "test.db")
        self.db = DatabaseManager(self.path)
        self.agent = brain.BrainAgent()
        self.patch = patch.object(brain, "db", self.db)
        self.patch.start()
        self.db.set_config("growth_interval", 0); self.db.set_config("async_memory", False)

    def tearDown(self):
        self.patch.stop()
        self.directory.cleanup()

    def chat_with_summary(self, message, notes):
        payload = json.dumps({"member_memory": notes}, ensure_ascii=False)
        with patch.object(self.agent, "_call_llm", side_effect=["收到。", payload]):
            self.assertEqual(self.agent.chat("test-user", message), "收到。")

    def test_chat_persists_and_corrects_memory(self):
        self.chat_with_summary("我喜欢喝红茶。", "- 用户喜欢红茶")
        reopened = DatabaseManager(self.path)
        self.assertEqual(reopened.get_memory_notes("test-user"), "- 用户喜欢红茶")
        self.assertIn("红茶", self.agent.build_system_prompt("test-user"))
        self.chat_with_summary("更正一下，我现在喜欢绿茶。", "- 用户喜欢绿茶")
        self.assertEqual(self.db.get_memory_notes("test-user"), "- 用户喜欢绿茶")
        self.assertEqual(len(self.db.get_recent_memories("test-user")), 4)
        self.assertEqual(self.db.get_memory_notes("another-user"), "")
        self.chat_with_summary("忘记我的喝茶偏好。", "")
        self.assertEqual(self.db.get_memory_notes("test-user"), "")

    def test_follow_up_lifecycle_uses_own_conversation_only(self):
        scope = "test-user"
        message = "我周五出考试成绩"
        opened = {"member_memory": "", "thread": {"action": "open", "topic": "考试成绩", "evidence": message}}
        with patch.object(self.agent, "_call_llm", side_effect=["记着呢。", json.dumps(opened)]):
            self.agent.chat(scope, message, message_id="42")
        thread, = self.db.active_threads(scope)
        self.assertEqual(self.db.active_threads("another-user"), [])
        response = '{"text":"考试成绩出了没？","expression":"追问","used_follow_up":true}'
        with patch.object(self.agent, "_call_llm", return_value=response) as model:
            reply = self.agent.chat(scope, "说起来那次考试成绩", defer_reply=True)
        self.assertEqual(reply.follow_up_id, thread["id"])
        self.assertIn("该对象的一条待续事项", model.call_args.args[0][0]["content"])
        self.agent.record_reply(scope, None, "qq", "说起来那次考试成绩", reply,
                                follow_up_id=reply.follow_up_id, learn=False)
        with patch.object(self.agent, "_call_llm", return_value=response):
            self.assertIsNone(self.agent.chat(scope, "说起来那次考试成绩", defer_reply=True).follow_up_id)
        closed = {"thread": {"action": "close", "id": thread["id"], "evidence": "考试成绩出来了"}}
        with patch.object(self.agent, "_call_llm", side_effect=["辛苦了。", json.dumps(closed)]):
            self.agent.chat(scope, "考试成绩出来了")
        self.assertEqual(self.db.active_threads(scope), [])

    def test_deleted_source_cannot_recreate_follow_up(self):
        source_id = self.db.add_memory("private-a", "qq", "user", "我周五出考试成绩")
        self.db.clear_memories("private-a")
        self.db.save_thread("private-a", "考试成绩", "周五出成绩", None, source_id)
        self.assertEqual(self.db.active_threads("private-a"), [])

    def test_closed_topic_can_recur_with_new_id_and_old_receipt_cannot_close_it(self):
        scope = "private-a"
        first = self.db.add_memory(scope, "qq", "user", "我明天考试")
        self.db.save_thread(scope, "考试", "我明天考试", "1", first)
        original, = self.db.active_threads(scope)
        self.db.close_thread(scope, original["id"], first)
        # 延迟返回的旧提取任务不能把完成事项重新开启。
        self.db.save_thread(scope, "考试", "我明天考试", "1", first)
        self.assertEqual(self.db.active_threads(scope), [])
        second = self.db.add_memory(scope, "qq", "user", "我下周又有考试")
        self.db.save_thread(scope, "考试", "我下周又有考试", "2", second)
        current, = self.db.active_threads(scope)
        self.assertGreater(current["id"], original["id"])
        self.assertEqual(current["detail"], "我下周又有考试")
        self.assertIsNone(current["last_mentioned_at"])
        self.db.close_thread(scope, original["id"], first)
        self.db.mark_thread_mentioned(scope, original["id"])
        self.assertEqual(self.db.active_threads(scope), [current])

    def test_open_topic_is_idempotent_and_scopes_are_independent(self):
        for scope in ("a", "b"):
            source = self.db.add_memory(scope, "qq", "user", "我明天考试")
            self.db.save_thread(scope, "考试", "我明天考试", None, source)
            self.db.save_thread(scope, "考试", "重复提取", None, source)
            self.assertEqual(len(self.db.active_threads(scope)), 1)
            self.assertEqual(self.db.active_threads(scope)[0]["detail"], "我明天考试")
        self.assertNotEqual(self.db.active_threads("a")[0]["id"], self.db.active_threads("b")[0]["id"])
        self.db.save_thread("wrong-scope", "考试", "跨对象", None, source)
        self.assertEqual(self.db.active_threads("wrong-scope"), [])

    def test_cleared_thread_ids_are_not_reused(self):
        source = self.db.add_memory("a", "qq", "user", "我明天考试")
        self.db.save_thread("a", "考试", "我明天考试", None, source)
        old = self.db.active_threads("a")[0]["id"]
        self.db.clear_memories("a")
        source = self.db.add_memory("a", "qq", "user", "我下周考试")
        self.db.save_thread("a", "考试", "我下周考试", None, source)
        self.assertGreater(self.db.active_threads("a")[0]["id"], old)

    def test_legacy_thread_migration_preserves_rows_and_is_repeatable(self):
        path = str(Path(self.directory.name) / "legacy.db")
        now = time.time()
        rows = [(7, "a", "考试", "旧证据", "100", now-100, now+86400, now-50, None),
                (11, "a", "报名", "已完成", "101", now-100, now+86400, None, now-30)]
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("""CREATE TABLE conversation_threads (
                id INTEGER PRIMARY KEY, scope TEXT NOT NULL, topic TEXT NOT NULL,
                detail TEXT NOT NULL, source_message_id TEXT, created_at REAL NOT NULL,
                expires_at REAL NOT NULL, last_mentioned_at REAL, closed_at REAL,
                UNIQUE(scope, topic))""")
            conn.executemany("INSERT INTO conversation_threads VALUES (?,?,?,?,?,?,?,?,?)", rows)
        migrated = DatabaseManager(path)
        DatabaseManager(path)
        with closing(sqlite3.connect(path)) as conn:
            self.assertEqual(conn.execute("SELECT * FROM conversation_threads ORDER BY id").fetchall(), rows)
        source = migrated.add_memory("a", "qq", "user", "我准备再次报名")
        migrated.save_thread("a", "报名", "我准备再次报名", "102", source)
        self.assertEqual(len(migrated.active_threads("a")), 2)
        self.assertGreater(migrated.active_threads("a")[0]["id"], 11)

    def test_thread_extraction_sensitive_digit_boundaries(self):
        cases = [("我明天领取12345号试卷", True), ("我明天使用123456登录", False),
                 ("下周使用123456789012345678", False), ("明天使用１２３４５６登录", False),
                 ("我周五出考试成绩", True), ("我的验证码是1234", False),
                 ("明天用SK-example登录", False)]
        for index, (message, allowed) in enumerate(cases):
            with self.subTest(message=message):
                scope = f"digits-{index}"
                source = self.db.add_memory(scope, "qq", "user", message)
                self.agent._apply_thread_update(scope, [], {
                    "action": "open", "topic": "待办", "evidence": message}, message, source, None)
                self.assertEqual(bool(self.db.active_threads(scope)), allowed)

    def test_invalid_extraction_keeps_memory_and_reply(self):
        self.db.update_long_term_memory("test-user", "用户喜欢红茶")
        with patch.object(self.agent, "_call_llm", side_effect=["正常回复", "服务超时"]):
            self.assertEqual(self.agent.chat("test-user", "你好"), "正常回复")
        self.assertEqual(self.db.get_memory_notes("test-user"), "- 用户喜欢红茶")

    def test_updates_create_profiles_and_preserve_concurrent_edits(self):
        self.assertTrue(self.db.update_long_term_memory("new", "偏好"))
        self.db.update_long_term_memory("new", "偏好")
        self.assertEqual(self.db.get_memory_notes("new"), "- 偏好")
        self.assertFalse(self.db.update_long_term_memory("new", "旧摘要", expected_notes=""))
        self.assertEqual(self.db.get_memory_notes("new"), "- 偏好")

    def test_history_keeps_message_roles(self):
        self.chat_with_summary("今天有点累。", "- 用户最近很累")
        history = self.db.get_recent_memories("test-user")
        self.assertEqual([m["role"] for m in history], ["user", "assistant"])
        prompt = self.agent.build_system_prompt("test-user")
        self.assertIn("最近很累", prompt)


if __name__ == "__main__":
    unittest.main()
