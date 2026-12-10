import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import memes as memes_module
import qq_adapter.adapter as adapter_module
from database import DatabaseManager

# 真实可解码的 1x1 PNG（补零到 600 字节，避免触发下载体积门槛）
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
) + b"\x00" * 600


class FakeResponse:
    def __init__(self, content=PNG):
        self.body = content
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def iter_content(self, chunk_size):
        for start in range(0, len(self.body), chunk_size):
            yield self.body[start:start + chunk_size]

    def raise_for_status(self):
        pass


class MemeStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.store = memes_module.MemeStore(
            self.directory.name,
            config_getter=lambda key, default=None: {"memes_enabled": True,
                                                     "meme_min_count": 2}.get(key, default))

    def tearDown(self):
        self.directory.cleanup()

    def test_collect_dedupes_by_hash(self):
        with patch.object(memes_module.requests, "get", return_value=FakeResponse()):
            first = self.store.collect("http://x/a.png", "45", "哈哈")
            second = self.store.collect("http://x/a.png", "45", "笑死")
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(second["count"], 2)
        self.assertEqual(len(self.store.data["memes"]), 1)
        files = list(Path(self.directory.name).glob("*.png"))
        self.assertEqual(len(files), 1)

    def test_collect_rejects_non_image(self):
        with patch.object(memes_module.requests, "get",
                          return_value=FakeResponse(b"#!/bin/sh\n" + b"x" * 600)):
            self.assertIsNone(self.store.collect("http://x/a.bin", "45", ""))
        self.assertEqual(self.store.data["memes"], {})

    def test_stream_rejects_oversize_without_saving_truncated_image(self):
        with patch.object(memes_module, "MAX_BYTES", len(PNG) - 1):
            with patch.object(memes_module.requests, "get", return_value=FakeResponse()):
                self.assertIsNone(self.store.collect("http://x/a.png", "45", "哈哈"))
        self.assertEqual(self.store.stats()["total"], 0)

    def test_analyze_with_tags(self):
        with patch.object(memes_module.requests, "get", return_value=FakeResponse()):
            self.store.collect("http://x/a.png", "45", "哈哈笑死")
            self.store.collect("http://x/a.png", "45", "哈哈")
        self.assertEqual(len(self.store.pending_analysis()), 1)

        def vision(data_url, context):
            return "一只猫在笑"

        def classify(description, context):
            return '["笑"]'

        done = self.store.analyze_with(vision, classify)
        self.assertEqual(done, 1)
        entry = list(self.store.data["memes"].values())[0]
        self.assertTrue(entry["analyzed"])
        self.assertEqual(entry["tags"], ["笑"])
        self.assertEqual(self.store.stats()["analyzed"], 1)

    def test_pick_prefers_matching_tag(self):
        self.store.data["memes"] = {
            "a": {"id": "a", "file": "a.png", "count": 1, "analyzed": True, "tags": ["无语"]},
            "b": {"id": "b", "file": "b.png", "count": 1, "analyzed": True, "tags": ["笑"]},
        }
        picked = self.store.pick("笑死我了哈哈")
        self.assertEqual(picked["id"], "b")

    def test_pick_returns_none_when_empty(self):
        self.assertIsNone(self.store.pick("哈哈"))

    def test_cq_image_format(self):
        entry = {"id": "a", "file": "a.png"}
        (Path(self.directory.name) / "a.png").write_bytes(PNG)
        cq = self.store.cq_image(entry)
        self.assertTrue(cq.startswith("[CQ:image,file=file://"))
        self.assertIn("a.png", cq)

    def test_tag_hints(self):
        self.assertIn("笑", self.store.tags_for("哈哈哈哈笑死"))
        self.assertIn("无语", self.store.tags_for("我真无语了"))
        self.assertEqual(self.store.tags_for("今天开会"), [])


    def test_single_occurrence_is_eligible_at_default_threshold(self):
        store = memes_module.MemeStore(
            self.directory.name,
            config_getter=lambda key, default=None: {"memes_enabled": True}.get(key, default))
        with patch.object(memes_module.requests, "get", return_value=FakeResponse()):
            store.collect("http://x/once.png", "45", "笑死")
        self.assertEqual(len(store.pending_analysis()), 1)

    def test_unanalyzable_is_skipped(self):
        with patch.object(memes_module.requests, "get", return_value=FakeResponse()):
            self.store.collect("http://x/a.png", "45", "笑死")
            self.store.collect("http://x/a.png", "45", "笑死")
        entry = list(self.store.data["memes"].values())[0]
        entry["unanalyzable"] = True
        self.assertEqual(self.store.pending_analysis(), [])

    def test_repeated_failure_schedules_retry_not_permanent(self):
        with patch.object(memes_module.requests, "get", return_value=FakeResponse()):
            self.store.collect("http://x/a.png", "45", "笑死")
            self.store.collect("http://x/a.png", "45", "笑死")

        def broken(data_url, context):
            return ""

        self.store.analyze_with(broken, lambda d, c: '["笑"]')
        entry = list(self.store.data["memes"].values())[0]
        self.assertFalse(entry.get("unanalyzable"))
        self.assertEqual(entry["analyze_fail"], 1)
        self.assertGreater(entry["next_attempt_at"], memes_module._now())
        # 退避期内不再排进队列
        self.assertEqual(self.store.pending_analysis(), [])
        # 退避到期后重新可分析
        entry["next_attempt_at"] = memes_module._now() - 1
        self.assertEqual(len(self.store.pending_analysis()), 1)

    def test_decode_error_is_permanent(self):
        with patch.object(memes_module.requests, "get", return_value=FakeResponse()):
            self.store.collect("http://x/a.png", "45", "笑死")
            self.store.collect("http://x/a.png", "45", "笑死")

        def invalid(data_url, context):
            raise RuntimeError("415 Unsupported Media Type")

        self.store.analyze_with(invalid, lambda d, c: '["笑"]')
        entry = list(self.store.data["memes"].values())[0]
        self.assertTrue(entry.get("unanalyzable"))
        self.assertEqual(self.store.pending_analysis(), [])

    def test_session_cooldown_then_recovers(self):
        with patch.object(memes_module.requests, "get", return_value=FakeResponse()):
            self.store.collect("http://x/a.png", "45", "笑死")
        entry = list(self.store.data["memes"].values())[0]
        entry.update({"analyzed": True, "tags": ["笑"]})
        self.store._recent = {}
        first = self.store.pick("哈哈哈笑死", session="s1")
        self.assertIsNotNone(first)
        self.store.mark_sent(first, session="s1")
        # 同会话冷却期内：唯一候选也不返回空，而是挑最久未发的
        again = self.store.pick("哈哈哈笑死", session="s1")
        self.assertIsNotNone(again)
        # 另一个会话不受影响
        other = self.store.pick("哈哈哈笑死", session="s2")
        self.assertIsNotNone(other)

    def test_blank_tags_stay_pending_with_cached_description(self):
        with patch.object(memes_module.requests, "get", return_value=FakeResponse()):
            self.store.collect("http://x/a.png", "45", "今天开会")
            self.store.collect("http://x/a.png", "45", "今天开会")
        self.store.analyze_with(lambda u, c: "一张会议照片", lambda d, c: "[]")
        entry = list(self.store.data["memes"].values())[0]
        self.assertFalse(entry["analyzed"])
        self.assertEqual(entry["description"], "一张会议照片")
        self.assertTrue(entry["described"])
        self.assertGreater(entry["analyze_fail"], 0)
        self.assertEqual(self.store.pending_analysis(), [])  # 退避中
        entry["next_attempt_at"] = memes_module._now() - 1
        self.assertTrue(self.store.pending_analysis())

    def test_cached_description_skips_vision(self):
        with patch.object(memes_module.requests, "get", return_value=FakeResponse()):
            self.store.collect("http://x/a.png", "45", "今天开会")
            self.store.collect("http://x/a.png", "45", "今天开会")
        calls = {"vision": 0}

        def vision(data_url, context):
            calls["vision"] += 1
            return "一张会议照片"

        self.store.analyze_with(vision, lambda d, c: "[]")
        entry = list(self.store.data["memes"].values())[0]
        entry["next_attempt_at"] = memes_module._now() - 1  # 退避到期
        self.store.analyze_with(vision, lambda d, c: '["无语"]')
        self.assertEqual(calls["vision"], 1)
        entry = list(self.store.data["memes"].values())[0]
        self.assertTrue(entry["analyzed"])
        self.assertEqual(entry["tags"], ["无语"])
    def test_gif_is_converted_to_png(self):
        import base64
        gif = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7") + b"\x00" * 600
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow 未安装")
        with patch.object(memes_module.requests, "get", return_value=FakeResponse(gif)):
            entry = self.store.collect("http://x/a.gif", "45", "笑死")
        self.assertIsNotNone(entry)
        self.assertTrue(entry["file"].endswith(".png"))
        data_url = self.store.data_url(entry)
        self.assertTrue(data_url.startswith("data:image/png;base64,"))


class MemeSendingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(str(Path(self.directory.name) / "t.db"))
        self.db_patch = patch.object(adapter_module, "db", self.db)
        self.db_patch.start()
        self.adapter = adapter_module.QQAdapter()
        self.adapter.send_group_msg = AsyncMock(return_value=True)
        self.adapter.send_private_msg = AsyncMock(return_value=True)

        self.meme_dir = tempfile.TemporaryDirectory()
        self.store = memes_module.MemeStore(
            self.meme_dir.name,
            config_getter=lambda key, default=None: {"memes_enabled": True}.get(key, default))
        (Path(self.meme_dir.name) / "a.png").write_bytes(PNG)
        self.store.data["memes"] = {
            "a": {"id": "a", "file": "a.png", "count": 3, "analyzed": True,
                  "tags": ["笑"], "description": "猫在笑"},
        }
        self.store_patch = patch.object(adapter_module, "memes", self.store)
        self.store_patch.start()

        self.chat = patch.object(adapter_module.agent_brain, "chat", return_value="哈哈，行。")
        self.chat_mock = self.chat.start()
        recorder = patch.object(adapter_module.agent_brain, "record_reply")
        self.reply_record = recorder.start()
        self.addCleanup(recorder.stop)
        recorder = patch.object(adapter_module.agent_brain, "record_meme_reply")
        recorder.start()
        self.addCleanup(recorder.stop)

    async def asyncTearDown(self):
        self.chat.stop()
        self.store_patch.stop()
        self.db_patch.stop()
        self.directory.cleanup()
        self.meme_dir.cleanup()

    def event(self, **overrides):
        base = {"post_type": "message", "message_type": "group",
                "self_id": 99, "user_id": 12, "group_id": 45,
                "sender": {"nickname": "小明"}, "raw_message": "哈哈哈哈"}
        base.update(overrides)
        return base

    async def test_meme_only_reply_skips_model(self):
        self.db.set_scope_setting("qq:group:45", "reply_probability", 1.0)
        self.db.set_config("meme_only_prob", 1.0)
        self.db.set_config("meme_after_reply_prob", 0.0)
        await self.adapter.on_message_received(self.event())
        await self.adapter.drain()
        self.assertEqual(self.chat_mock.call_count, 0)
        sent = self.adapter.send_group_msg.await_args.kwargs["message"]
        self.assertTrue(sent.startswith("[CQ:image"))

    async def test_direct_at_question_gets_text_even_with_meme_probability_one(self):
        self.db.set_config("meme_only_prob", 1.0)
        self.db.set_config("meme_after_reply_prob", 1.0)
        await self.adapter.on_message_received(self.event(raw_message="[CQ:at,qq=99]哈哈，怎么解这题？"))
        await self.adapter.drain()
        self.chat_mock.assert_called_once()
        self.adapter.send_group_msg.assert_awaited_once()
        self.assertEqual(self.adapter.send_group_msg.await_args.kwargs["message"], "哈哈，行。")

    async def test_meme_after_text(self):
        self.db.set_scope_setting("qq:group:45", "reply_probability", 1.0)
        self.db.set_config("meme_only_prob", 0.0)
        self.db.set_config("meme_after_reply_prob", 1.0)
        await self.adapter.on_message_received(self.event())
        await self.adapter.drain()
        texts = [c.kwargs["message"] for c in self.adapter.send_group_msg.await_args_list]
        self.assertGreaterEqual(len(texts), 2)
        self.assertFalse(texts[0].startswith("[CQ:image"))
        self.assertTrue(texts[-1].startswith("[CQ:image"))

    async def test_private_meme_only(self):
        self.db.set_config("meme_only_prob", 1.0)
        self.db.set_config("meme_after_reply_prob", 0.0)
        event = self.event(message_type="private", raw_message="哈哈哈哈")
        event.pop("group_id")
        await self.adapter.on_message_received(event)
        await self.adapter.drain()
        self.assertEqual(self.chat_mock.call_count, 0)
        sent = self.adapter.send_private_msg.await_args.kwargs["message"]
        self.assertTrue(sent.startswith("[CQ:image"))

    async def test_private_meme_after_text(self):
        self.db.set_config("meme_only_prob", 0.0)
        self.db.set_config("meme_after_reply_prob", 1.0)
        event = self.event(message_type="private", raw_message="哈哈哈哈")
        event.pop("group_id")
        await self.adapter.on_message_received(event)
        await self.adapter.drain()
        texts = [c.kwargs["message"] for c in self.adapter.send_private_msg.await_args_list]
        self.assertGreaterEqual(len(texts), 2)
        self.assertFalse(texts[0].startswith("[CQ:image"))
        self.assertTrue(texts[-1].startswith("[CQ:image"))

    async def test_no_meme_when_disabled(self):
        self.db.set_scope_setting("qq:group:45", "reply_probability", 1.0)
        self.store.enabled = lambda: False
        self.db.set_config("meme_only_prob", 1.0)
        await self.adapter.on_message_received(self.event())
        await self.adapter.drain()
        texts = [c.kwargs["message"] for c in self.adapter.send_group_msg.await_args_list]
        self.assertTrue(texts)
        self.assertFalse(any(t.startswith("[CQ:image") for t in texts))


if __name__ == "__main__":
    unittest.main()
