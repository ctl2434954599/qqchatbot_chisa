import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import speech
import qq_adapter.adapter as adapter_module
from database import DatabaseManager


class SplitTests(unittest.TestCase):
    def test_three_sentences(self):
        self.assertEqual(
            speech.split_reply("先别急。把窗户开一下。要我陪你一会儿吗？", 3),
            ["先别急。", "把窗户开一下。", "要我陪你一会儿吗？"],
        )

    def test_single_short(self):
        self.assertEqual(speech.split_reply("嗯。", 3), ["嗯。"])

    def test_respects_max_lines(self):
        text = "一。二。三。四。五。"
        parts = speech.split_reply(text, 2)
        self.assertEqual(len(parts), 2)
        self.assertEqual("".join(parts), text)

    def test_empty(self):
        self.assertEqual(speech.split_reply(""), [])

    def test_long_line_split_by_comma(self):
        text = "这个问题的原因在于回调里没有处理异常而且超时时间也设得太短了，建议先加 try/catch 再把超时提到 30 秒。"
        lines = speech.split_reply(text, 3)
        self.assertTrue(all(len(line) <= 40 for line in lines), lines)


class LongAnswerTests(unittest.TestCase):
    def test_short_reply_is_split(self):
        self.assertEqual(len(speech.split_reply("先别急。把窗户开一下。", 3)), 2)

    def test_long_answer_stays_single_message(self):
        text = ("这个问题可以从三个层面看：第一，注意力的计算复杂度是序列长度的平方，"
                "所以长上下文必然更贵；第二，KV 缓存把重复计算降下来了，但显存占用随长度线性增长；"
                "第三，工程上常用分块、稀疏注意力和量化来折中。")
        self.assertGreater(len(text), speech.SINGLE_MESSAGE_CHARS)
        self.assertEqual(speech.split_reply(text, 3), [text])

    def test_paragraph_answer_stays_single_message(self):
        text = "两句话。\n另起一段。"
        self.assertEqual(speech.split_reply(text, 3), [text])

class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(str(Path(self.directory.name) / "t.db"))

    def tearDown(self):
        self.directory.cleanup()

    def test_defaults(self):
        settings = speech.speech_settings(self.db)
        self.assertTrue(settings["multiturn_enabled"])
        self.assertEqual(settings["multiturn_max_lines"], 3)
        self.assertEqual(settings["multiturn_min_gap_ms"], 600)

    def test_gap_in_range(self):
        settings = speech.speech_settings(self.db)
        for _ in range(50):
            gap = speech.gap_seconds(settings)
            self.assertGreaterEqual(gap, 0.6)
            self.assertLessEqual(gap, 1.2)


class MultiTurnSendTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(str(Path(self.directory.name) / "t.db"))
        self.db_patch = patch.object(adapter_module, "db", self.db)
        self.db_patch.start()
        self.adapter = adapter_module.QQAdapter()
        self.adapter.send_group_msg = AsyncMock()
        self.adapter.send_private_msg = AsyncMock()
        self.chat = patch.object(adapter_module.agent_brain, "chat",
                                 return_value="先别急。把窗户开一下。要我陪你一会儿吗？")
        self.chat.start()
        recorder = patch.object(adapter_module.agent_brain, "record_reply")
        self.reply_record = recorder.start()
        self.addCleanup(recorder.stop)
        self.sleep = patch.object(adapter_module.asyncio, "sleep", new=AsyncMock())
        self.sleep_mock = self.sleep.start()

    async def asyncTearDown(self):
        self.sleep.stop()
        self.chat.stop()
        self.db_patch.stop()
        self.directory.cleanup()

    def event(self, **overrides):
        base = {"post_type": "message", "message_type": "private",
                "self_id": 3556315335, "user_id": 12,
                "sender": {"nickname": "小明", "card": "小明"},
                "raw_message": "有点烦"}
        base.update(overrides)
        return base

    async def test_private_reply_sent_as_three_messages(self):
        await self.adapter.on_message_received(self.event())
        await self.adapter.drain()
        self.assertEqual(self.adapter.send_private_msg.await_count, 3)
        texts = [c.kwargs["message"] for c in self.adapter.send_private_msg.await_args_list]
        self.assertEqual(texts, ["先别急。", "把窗户开一下。", "要我陪你一会儿吗？"])
        self.assertEqual(self.sleep_mock.await_count, 2)

    async def test_group_first_message_has_no_at(self):
        self.db.set_config("group_reply_probability", 0.0)
        await self.adapter.on_message_received(
            self.event(message_type="group", group_id=45, raw_message="[CQ:at,qq=3556315335] 在吗"))
        await self.adapter.drain()
        texts = [c.kwargs["message"] for c in self.adapter.send_group_msg.await_args_list]
        self.assertTrue(texts)
        self.assertFalse(any(t.startswith("[CQ:at") for t in texts))

    async def test_multiturn_can_be_disabled(self):
        self.db.set_config("multiturn_enabled", False)
        await self.adapter.on_message_received(self.event())
        await self.adapter.drain()
        self.assertEqual(self.adapter.send_private_msg.await_count, 1)


    async def test_technical_question_sends_one_message(self):
        await self.adapter.on_message_received(self.event(raw_message="这题怎么解？"))
        await self.adapter.drain()
        self.adapter.send_private_msg.assert_awaited_once()
        self.sleep_mock.assert_not_awaited()

    async def test_no_send_when_model_returns_empty(self):
        with patch.object(adapter_module.agent_brain, "chat", return_value=""):
            await self.adapter.on_message_received(self.event())
            await self.adapter.drain()
        self.assertEqual(self.adapter.send_private_msg.await_count, 0)
        self.assertEqual(self.adapter.send_group_msg.await_count, 0)

    async def test_send_failure_aborts_remaining_segments(self):
        self.adapter.send_private_msg = AsyncMock(side_effect=[True, False, True])
        await self.adapter.on_message_received(self.event())
        await self.adapter.drain()
        self.assertEqual(self.adapter.send_private_msg.await_count, 2)
        first = self.adapter.send_private_msg.await_args_list[0].kwargs["message"]
        self.assertEqual(self.reply_record.call_args.args[4], first)

if __name__ == "__main__":
    unittest.main()
