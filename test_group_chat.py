import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import qq_adapter.adapter as adapter_module
import brain as brain_module
from database import DatabaseManager


class FixedRng:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


class GroupPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(str(Path(self.directory.name) / "test.db"))
        self.db_patch = patch.object(adapter_module, "db", self.db)
        self.db_patch.start()
        # brain 模块有自己的一份 db 引用，测试里必须一起替换，否则主人判定会读到全局库
        self.brain_db_patch = patch.object(brain_module, "db", self.db)
        self.brain_db_patch.start()
        self.addCleanup(self.brain_db_patch.stop)
        self.adapter = adapter_module.QQAdapter()
        self.adapter.send_group_msg = AsyncMock()
        self.adapter.send_private_msg = AsyncMock()
        # 名字触发依赖 name_keywords；默认取自人设名，这里显式固定便于测试
        self.db.set_config("name_keywords", ["小千", "千咲", "朽叶千咲"])
        self.db.set_config("owner_qq", ["200000001"])
        self.db.set_config("primary_owner", "200000001")
        self.chat = patch.object(adapter_module.agent_brain, "chat", return_value="嗯，我在。")
        self.chat_mock = self.chat.start()
        recorder = patch.object(adapter_module.agent_brain, "record_reply")
        self.reply_record = recorder.start()
        self.addCleanup(recorder.stop)
        self.directive = patch.object(adapter_module.agent_brain, "apply_owner_directive",
                                      return_value=False)
        self.directive_mock = self.directive.start()

    async def asyncTearDown(self):
        self.directive.stop()
        self.chat.stop()
        self.db_patch.stop()
        self.directory.cleanup()

    def base_event(self, **overrides):
        event = {"post_type": "message", "message_type": "group",
                 "self_id": 99, "user_id": 12, "group_id": 45,
                 "sender": {"nickname": "小明"}, "raw_message": "今天吃过饭了"}
        event.update(overrides)
        return event

    async def send(self, event):
        self.chat_mock.reset_mock()
        await self.adapter.on_message_received(event)
        await self.adapter.drain()
        return self.chat_mock.called

    async def test_plain_chat_is_silent_below_probability(self):
        self.db.set_config("group_reply_probability", 0.05)
        self.adapter._rng = FixedRng(0.9)
        self.assertFalse(await self.send(self.base_event()))

    async def test_random_reply_within_probability(self):
        self.db.set_config("group_reply_probability", 0.05)
        self.adapter._rng = FixedRng(0.01)
        self.assertTrue(await self.send(self.base_event()))

    async def test_probability_zero_disables_random_reply(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.adapter._rng = FixedRng(0.0)
        self.assertFalse(await self.send(self.base_event()))

    async def test_question_replies_even_at_zero_probability(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.adapter._rng = FixedRng(0.99)
        self.assertTrue(await self.send(self.base_event(raw_message="这题怎么做？")))

    async def test_question_can_be_disabled(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.db.set_config("group_question_reply", False)
        self.adapter._rng = FixedRng(0.99)
        self.assertFalse(await self.send(self.base_event(raw_message="这题怎么做？")))

    async def test_at_always_replies(self):
        self.db.set_config("group_reply_probability", 0.0)
        event = self.base_event(raw_message="[CQ:at,qq=99] 你好")
        self.assertTrue(await self.send(event))

    async def test_at_other_and_at_all_do_not_trigger(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.adapter._rng = FixedRng(0.99)
        self.assertFalse(await self.send(self.base_event(raw_message="[CQ:at,qq=100] 你好")))
        self.assertFalse(await self.send(self.base_event(raw_message="[CQ:at,qq=all] 你好")))

    async def test_group_context_records_silent_messages(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.adapter._rng = FixedRng(0.99)
        await self.send(self.base_event(raw_message="第一条"))
        await self.send(self.base_event(user_id=13, raw_message="第二条"))
        messages = [m["content"] for m in self.db.get_group_context("45", 10)]
        self.assertEqual(messages, ["第一条", "第二条"])

    async def test_reply_writes_bot_message_into_context(self):
        self.db.set_config("group_reply_probability", 0.0)
        await self.send(self.base_event(raw_message="[CQ:at,qq=99] 在吗"))
        roles = [(m["role"], m["content"]) for m in self.db.get_group_context("45", 10)]
        self.assertIn(("assistant", "嗯，我在。"), roles)

    async def test_owner_at_required_in_group(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.adapter._rng = FixedRng(0.99)
        owner_event = self.base_event(user_id=200000001, raw_message="以后说话简短点")
        self.assertFalse(await self.send(owner_event))
        self.assertTrue(await self.send(self.base_event(
            user_id=200000001, raw_message="[CQ:at,qq=99] 以后说话简短点")))

    async def test_private_message_always_replies(self):
        self.db.set_config("group_reply_probability", 0.0)
        event = self.base_event(message_type="private", raw_message="你好")
        event.pop("group_id")
        self.assertTrue(await self.send(event))

    async def test_short_question_mark_is_ignored(self):
        # 纯问号属于噪音：不回，避免对着"？"反复应答
        self.db.set_config("group_reply_probability", 1.0)
        self.adapter._rng = FixedRng(0.0)
        self.assertFalse(await self.send(self.base_event(raw_message="？")))

    async def test_colloquial_question_replies(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.adapter._rng = FixedRng(0.99)
        for text in ("这啥意思啊", "咋办", "在吗", "是什么意思", "帮我看看"):
            self.assertTrue(await self.send(self.base_event(raw_message=text)), text)

    async def test_group_probability_override_beats_global(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.db.set_scope_setting("qq:group:45", "reply_probability", 1.0)
        self.adapter._rng = FixedRng(0.99)
        self.assertTrue(await self.send(self.base_event()))
        self.assertFalse(await self.send(self.base_event(group_id=46)))

    async def test_owner_follows_group_probability_without_at(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.db.set_scope_setting("qq:group:45", "reply_probability", 1.0)
        self.adapter._rng = FixedRng(0.99)
        self.assertTrue(await self.send(self.base_event(user_id=200000001, raw_message="在做什么")))

    async def test_owner_silent_when_probability_zero(self):
        self.db.set_scope_setting("qq:group:45", "reply_probability", 0.0)
        self.adapter._rng = FixedRng(0.0)
        self.assertFalse(await self.send(self.base_event(user_id=200000001, raw_message="在做什么")))

    async def test_noise_only_message_is_skipped(self):
        self.db.set_scope_setting("qq:group:45", "reply_probability", 1.0)
        self.adapter._rng = FixedRng(0.0)
        self.assertFalse(await self.send(self.base_event(user_id=200000001, raw_message="？")))
        self.assertFalse(await self.send(self.base_event(user_id=200000001, raw_message="。。。")))
        self.assertTrue(await self.send(self.base_event(user_id=200000001, raw_message="？这进矩阵啊")))
    async def test_at_only_group_ignores_plain_messages(self):
        self.db.set_scope_setting("qq:group:45", "at_only", True)
        self.db.set_config("group_reply_probability", 1.0)
        self.adapter._rng = FixedRng(0.0)
        self.assertFalse(await self.send(self.base_event(raw_message="这题怎么做")))
        self.assertTrue(await self.send(self.base_event(raw_message="[CQ:at,qq=99] 这题怎么做")))

    async def test_face_disabled_skips_face_even_when_at(self):
        self.db.set_scope_setting("qq:group:45", "reply_to_faces", False)
        face = [{"type": "face", "data": {"id": "1"}},
                {"type": "at", "data": {"qq": "3556315335"}}]
        self.db.set_config("group_reply_probability", 1.0)
        self.adapter._rng = FixedRng(0.0)
        self.assertFalse(await self.send(self.base_event(raw_message="[CQ:face,id=1]", message=face)))
        self.assertTrue(await self.send(self.base_event(raw_message="[CQ:face,id=1] 你看这个")))
    async def test_group_reply_has_no_at_prefix(self):
        self.db.set_scope_setting("qq:group:45", "reply_probability", 1.0)
        self.adapter._rng = FixedRng(0.0)
        await self.adapter.on_message_received(
            self.base_event(raw_message="[CQ:at,qq=99] 这题怎么做"))
        await self.adapter.drain()
        text = self.adapter.send_group_msg.await_args_list[0].kwargs["message"]
        self.assertFalse(text.startswith("[CQ:at"))
    async def test_name_mention_triggers_reply(self):
        self.db.set_config("group_reply_probability", 0.0)
        for text in ("小千在吗", "千咲今天怎么没说话", "朽叶千咲在不在"):
            self.assertTrue(await self.send(self.base_event(raw_message=text)), text)

    async def test_name_blocked_under_strict_preset(self):
        # 严格@ = 四条通道全 0，名字也不会回
        self.db.set_scope_setting("qq:group:45", "at_only", True)
        self.assertFalse(await self.send(self.base_event(raw_message="今天吃什么")))
        self.assertFalse(await self.send(self.base_event(raw_message="小千你说呢")))

    async def test_name_channel_can_be_raised(self):
        self.db.set_scope_setting("qq:group:45", "at_only", True)
        self.db.set_scope_setting("qq:group:45", "p_name", 1.0)
        self.assertFalse(await self.send(self.base_event(raw_message="今天吃什么")))
        self.assertTrue(await self.send(self.base_event(raw_message="小千在吗")))
        # 第三人称提及不触发
        self.assertFalse(await self.send(self.base_event(raw_message="小千昨天说的那个配置")))

    async def test_owner_command_bypasses_at_only(self):
        self.db.set_scope_setting("qq:group:45", "at_only", True)
        self.assertTrue(await self.send(self.base_event(
            user_id=200000001, raw_message="/显示限制")))

    async def test_default_at_only_still_blocks_plain_chat(self):
        self.db.set_config("group_at_only", True)
        self.assertFalse(await self.send(self.base_event(raw_message="这游戏真好玩")))
        self.assertTrue(await self.send(self.base_event(raw_message="[CQ:at,qq=99]这游戏真好玩")))

    async def test_owner_command_receipt_private(self):
        self.db.set_scope_setting("qq:group:45", "at_only", True)
        self.db.set_config("owner_command_receipt", "private")
        self.adapter._rng = FixedRng(0.0)
        await self.adapter.on_message_received(self.base_event(
            user_id=200000001, raw_message="/显示限制"))
        await self.adapter.drain()
        self.assertTrue(self.adapter.send_private_msg.await_count >= 1)
        self.assertEqual(self.adapter.send_group_msg.await_count, 0)

    async def test_question_channel_zero_blocks_questions(self):
        self.db.set_scope_setting("qq:group:45", "p_question", 0.0)
        self.assertFalse(await self.send(self.base_event(raw_message="这题怎么解？")))

    async def test_ambient_channel_zero_blocks_chat(self):
        self.db.set_scope_setting("qq:group:45", "p_ambient", 0.0)
        self.db.set_scope_setting("qq:group:45", "question_reply", False)
        self.assertFalse(await self.send(self.base_event(raw_message="这游戏真好玩")))
    async def test_structured_text_cannot_count_as_an_at_segment(self):
        self.db.set_scope_setting("qq:group:45", "at_only", True)
        event = self.base_event(raw_message="[CQ:at,qq=99]你好",
                                message=[{"type": "text", "data": {"text": "[CQ:at,qq=99]你好"}}])
        self.assertFalse(await self.send(event))

    async def test_reply_resolves_quote_only_inside_current_group(self):
        self.db.set_config("group_at_only", True)
        self.db.add_group_message("45", "71", "甲", "user", "在聊数学考试", message_id="50")
        self.db.add_group_message("46", "72", "乙", "user", "另一个群的内容", message_id="50")
        event = self.base_event(message_id=51, raw_message="[CQ:reply,id=50][CQ:at,qq=99]你怎么看")
        self.assertTrue(await self.send(event))
        self.assertEqual(self.chat_mock.call_args.kwargs["reference"]["content"], "在聊数学考试")
        self.assertFalse(await self.send(event))  # 重放相同消息不能再次回复
        self.assertTrue(await self.send(dict(event, message_id=52, raw_message="[CQ:at,qq=99]继续",
                                             message=[{"type":"at","data":{"qq":"99"}},
                                                      {"type":"reply","data":{"id":"50"}},
                                                      {"type":"text","data":{"text":"继续"}}])))
        self.assertEqual(self.chat_mock.call_args.kwargs["reference"]["nickname"], "甲")

    async def test_other_text_still_respects_probability(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.assertFalse(await self.send(self.base_event(raw_message="今天真热")))
    def test_probability_reader_falls_back_to_global(self):
        self.db.set_config("group_reply_probability", 0.03)
        self.assertAlmostEqual(self.db.get_group_reply_probability("45"), 0.03)
        self.db.set_scope_setting("qq:group:45", "reply_probability", 0.5)
        self.assertAlmostEqual(self.db.get_group_reply_probability("45"), 0.5)
        self.assertAlmostEqual(self.db.get_group_reply_probability("46"), 0.03)

    async def test_image_only_message_does_not_random_reply(self):
        self.db.set_config("group_reply_probability", 1.0)
        event = self.base_event(raw_message="[CQ:image,file=a.jpg]",
                                message=[{"type": "image", "data": {"file": "a.jpg", "url": "http://x/a.jpg"}}])
        self.assertFalse(await self.send(event))

    async def test_alias_name_with_question_words_is_not_a_question(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.db.set_scope_setting("qq:group:45", "aliases", {"全速怕什么怕": "猪"})
        self.adapter._rng = FixedRng(0.99)
        self.assertFalse(await self.send(self.base_event(raw_message="id为全速怕什么怕的人是猪")))

    async def test_owner_question_without_at_gets_reply(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.assertTrue(await self.send(self.base_event(user_id=200000001, raw_message="这题怎么做")))

    async def test_group_card_preferred_over_qq_nickname(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.adapter._rng = FixedRng(0.99)
        await self.send(self.base_event(sender={"nickname": "QQ昵称", "card": "群名片"},
                                        raw_message="随口的陈述"))
        context = self.db.get_group_context("45", 5)
        self.assertEqual(context[0]["nickname"], "群名片")

    async def test_owner_without_at_still_applies_directive_silently(self):
        self.db.set_config("group_reply_probability", 0.0)
        self.adapter._rng = FixedRng(0.99)
        with patch.object(adapter_module.agent_brain, "apply_owner_directive", return_value=True) as directive:
            replied = await self.send(self.base_event(user_id=200000001,
                                                      raw_message="本群回复率调成 10%"))
        self.assertFalse(replied)
        self.assertTrue(directive.called)
        self.assertEqual(directive.call_args.args[0], "qq:group:45")


class OneBotReceiptTests(unittest.IsolatedAsyncioTestCase):
    async def test_socket_write_requires_matching_success_receipt(self):
        from websockets.asyncio.client import connect
        adapter = adapter_module.QQAdapter(port=0)
        adapter._greeted = True
        with patch.object(adapter, "_learning_reporter", new=AsyncMock()):
            async with adapter.serve() as server:
                port = server.sockets[0].getsockname()[1]
                async with connect(f"ws://127.0.0.1:{port}") as client:
                    for status, code in (("failed", 1200), ("ok", 0)):
                        task = asyncio.create_task(adapter.send_private_msg(12, "你好"))
                        outgoing = json.loads(await asyncio.wait_for(client.recv(), 2))
                        self.assertFalse(task.done())
                        await client.send(json.dumps({
                            "echo": outgoing["echo"], "status": status, "retcode": code,
                        }))
                        self.assertEqual(bool(await asyncio.wait_for(task, 2)), code == 0)
        self.assertEqual(adapter._pending_actions, {})


if __name__ == "__main__":
    unittest.main()
