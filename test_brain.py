import json
import sqlite3
from contextlib import closing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import brain
from database import DatabaseManager


class BrainFeatureTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = str(Path(self.directory.name) / "test.db")
        self.db = DatabaseManager(self.path)
        self.agent = brain.BrainAgent()
        self.patch = patch.object(brain, "db", self.db)
        self.patch.start()
        self.db.set_config("growth_interval", 0); self.db.set_config("async_memory", False); self.db.set_config("owner_directive_async", False)
        self.owner = "200000001"
        self.db.set_config("owner_qq", [self.owner])
        self.db.set_config("primary_owner", self.owner)

    def tearDown(self):
        self.patch.stop()
        self.directory.cleanup()

    def chat(self, user_id, message, replies, group_id=None):
        with patch.object(self.agent, "_call_llm", side_effect=replies):
            return self.agent.chat(user_id, message, group_id=group_id)

    # ---------------------------------------------------------------- 长期记忆
    def test_empty_final_answer_does_not_fall_back_to_reasoning(self):
        response = unittest.mock.Mock()
        response.json.return_value = {"choices": [{
            "finish_reason": "stop",
            "message": {"content": "", "reasoning_content": "不应发送的推理内容"},
        }]}
        with patch.object(brain.requests, "post", return_value=response):
            self.assertEqual(self.agent._call_llm([], retries=0), "")

    def test_private_memory_written_and_injected(self):
        reply = self.chat("u1", "我喜欢绿茶", ["收到。", json.dumps({"member_memory": "- 用户喜欢绿茶"}, ensure_ascii=False)])
        self.assertEqual(reply, "收到。")
        self.assertEqual(self.db.get_memory_notes("u1"), "- 用户喜欢绿茶")
        self.assertIn("用户喜欢绿茶", self.agent.build_system_prompt("u1"))

    def test_group_memory_keeps_member_and_group_separate(self):
        payload = json.dumps({"member_memory": "- 成员喜欢红茶",
                              "group_memory": "- 本群约定：晚上十点后不谈学习"}, ensure_ascii=False)
        self.chat("12", "我喜欢红茶", ["记住啦。", payload], group_id="45")
        self.assertEqual(self.db.get_memory_notes("qq:group:45:user:12"), "- 成员喜欢红茶")
        self.assertEqual(self.db.get_memory_notes("qq:group:45"), "- 本群约定：晚上十点后不谈学习")
        self.assertEqual(self.db.get_memory_notes("12"), "")
        self.assertEqual(self.db.get_memory_notes("qq:group:46"), "")

    # ---------------------------------------------------------------- 主人权限
    def test_owner_private_message_rewrites_memory(self):
        payload = json.dumps({"notes": "- 主人要求称呼他为「主人」", "style": "称呼对方为主人",
                              "global_directives": ""}, ensure_ascii=False)
        self.chat(self.owner, "以后叫我主人", [payload, "好的。"])
        self.assertEqual(self.db.get_memory_notes(self.owner), "- 主人要求称呼他为「主人」")
        self.assertEqual(self.db.get_user_style(self.owner), "称呼对方为主人")

    def test_owner_group_at_message_rewrites_group_memory(self):
        payload = json.dumps({"notes": "- 本群只谈比赛安排", "style": "", "global_directives": ""},
                             ensure_ascii=False)
        self.chat(self.owner, "这个群只聊比赛安排", [payload, "明白。"], group_id="45")
        self.assertEqual(self.db.get_memory_notes("qq:group:45"), "- 本群只谈比赛安排")

    def test_owner_global_directive_applies_everywhere(self):
        payload = json.dumps({"notes": "", "style": "",
                              "global_directives": "所有群回复不超过十个字"}, ensure_ascii=False)
        self.chat(self.owner, "以后所有群都简短点", [payload, "好。"])
        self.assertEqual(self.db.get_config("owner_directives"), "所有群回复不超过十个字")
        prompt = self.agent.build_system_prompt("anyone")
        self.assertIn("【全局指令", prompt)
        self.assertIn("所有群回复不超过十个字", prompt)

    def test_owner_skips_plain_memory_extraction(self):
        payload = json.dumps({"notes": "- 旧内容", "style": "", "global_directives": ""},
                             ensure_ascii=False)
        with patch.object(self.agent, "_call_llm", side_effect=[payload, "好的。"]) as llm:
            self.agent.chat(self.owner, "记住这条", group_id=None)
        self.assertEqual(llm.call_count, 2)  # 回复 + 主人指令，不走普通提炼
        self.assertEqual(self.db.get_memory_notes(self.owner), "- 旧内容")

    def test_owner_plain_chat_updates_own_memory(self):
        payload = json.dumps({"member_memory": "- 喜欢绿茶"}, ensure_ascii=False)
        self.chat(self.owner, "我喜欢绿茶", ["那就喝绿茶。", payload])
        self.assertEqual(self.db.get_memory_notes(self.owner), "- 喜欢绿茶")

    def test_non_owner_cannot_write_global_directive(self):
        payload = json.dumps({"member_memory": ""}, ensure_ascii=False)
        self.chat("12", "以后所有群都听我的", ["嗯。", payload])
        self.assertEqual(self.db.get_config("owner_directives", ""), "")

    def test_owner_directive_sets_probability_rules_and_aliases(self):
        payload = json.dumps({
            "notes": "- 本群只聊比赛",
            "style": "",
            "rules": "称呼「全速怕什么怕」为「猪」，不要解释原因",
            "aliases": {"全速怕什么怕": "猪"},
            "reply_probability": 0.05,
            "global_directives": "",
        }, ensure_ascii=False)
        self.chat(self.owner, "本群回复率5%，把全速怕什么怕叫成猪", [payload, "好。"], group_id="100000003")
        group = "qq:group:100000003"
        self.assertAlmostEqual(self.db.get_group_reply_probability("100000003"), 0.05)
        self.assertIn("猪", self.db.get_scope_rules(group))
        self.assertEqual(self.db.get_scope_aliases(group), {"全速怕什么怕": "猪"})
        self.assertEqual(self.db.get_memory_notes(group), "- 本群只聊比赛")
        prompt = self.agent.build_system_prompt(group + ":user:1", group_scope=group)
        self.assertIn("【当前位置的强制设定", prompt)
        self.assertIn("全速怕什么怕", prompt)
        self.assertEqual(self.db.apply_aliases(group, "全速怕什么怕挺菜"), "猪挺菜")

    def test_owner_alias_applied_to_reply_text(self):
        self.db.set_scope_setting("qq:group:45", "aliases", {"老王": "老王八"})
        payload = json.dumps({"notes": "", "style": "", "rules": "", "aliases": {"老王": "老王八"},
                              "reply_probability": None, "global_directives": ""}, ensure_ascii=False)
        reply = self.chat(self.owner, "把老王叫成老王八", [payload, "老王今天没来。"], group_id="45")
        self.assertEqual(reply, "老王八今天没来。")

    # ---------------------------------------------------------------- 群聊上下文
    def test_group_context_injected_into_prompt(self):
        self.db.add_group_message("45", "12", "小明", "user", "今天下雨了")
        self.db.add_group_message("45", "13", "小红", "user", "那就别出门")
        recent = self.db.get_group_context("45", 12)
        prompt = self.agent.build_system_prompt("qq:group:45:user:12", group_scope="qq:group:45",
                                                recent_group=recent)
        self.assertIn("【本群最近对话】", prompt)
        self.assertIn("小明：今天下雨了", prompt)
        self.assertIn("小红：那就别出门", prompt)

    def test_group_context_not_shared_across_groups(self):
        self.db.add_group_message("45", "12", "小明", "user", "只在45群")
        self.assertEqual(self.db.get_group_context("46", 12), [])

    # ---------------------------------------------------------------- 独立人设
    def test_persona_override_and_fallback(self):
        persona_id = self.db.create_persona("阿尔法", identity="你是阿尔法，冷静的分析者。", tone="简短直接。")
        self.db.set_scope_persona("u9", persona_id)
        prompt = self.agent.build_system_prompt("u9")
        self.assertIn("你是【阿尔法】", prompt)
        self.assertIn("冷静的分析者", prompt)
        other = self.agent.build_system_prompt("u10")
        self.assertNotIn("阿尔法", other)
        self.assertIn("你是【小灵】", other)

    def test_persona_unassign_restores_global(self):
        persona_id = self.db.create_persona("贝塔", identity="贝塔设定")
        self.db.set_scope_persona("u11", persona_id)
        self.db.set_scope_persona("u11", None)
        self.assertNotIn("贝塔", self.agent.build_system_prompt("u11"))

    def test_global_persona_edit_still_used_after_migration(self):
        self.db.update_global_persona(bot_name="千咲", base_identity="朽叶千咲", base_tone="平静")
        prompt = self.agent.build_system_prompt("u12")
        self.assertIn("你是【千咲】", prompt)
        self.assertIn("朽叶千咲", prompt)

    # ---------------------------------------------------------------- 成长
    def test_growth_reflection_writes_notes(self):
        self.db.add_memory("u1", "qq", "user", "我喜欢喝茶")
        payload = json.dumps({"points": ["对熟人可以更随意一些"]}, ensure_ascii=False)
        with patch.object(self.agent, "_call_llm", return_value=payload):
            self.agent._grow("u1")
        notes = self.db.get_growth_notes("u1", 5)
        self.assertEqual([n["content"] for n in notes], ["对熟人可以更随意一些"])
        self.assertIn("对熟人可以更随意一些", self.agent.build_system_prompt("u1"))
        self.assertNotIn("对熟人可以更随意一些", self.agent.build_system_prompt("u2"))

    def test_growth_skips_duplicates_and_respects_toggle(self):
        self.db.add_growth_note("同一条经验")
        self.assertEqual(self.db.add_growth_note("同一条经验"), 0)
        self.db.set_config("growth_enabled", False)
        with patch.object(self.agent, "_call_llm") as llm:
            self.agent._maybe_grow("u1")
        llm.assert_not_called()

    def test_growth_counter_queues_only_at_interval(self):
        self.db.set_config("growth_interval", 3)
        self.db.set_config("growth_counter", 0)
        with patch.object(self.agent, "_submit_memory", return_value=True) as submit:
            self.agent._maybe_grow("u1")
            self.agent._maybe_grow("u1")
            self.assertEqual(submit.call_count, 0)
            self.agent._maybe_grow("u1")
            self.assertEqual(submit.call_count, 1)

    # ---------------------------------------------------------------- 迁移修复
    def test_orphan_memory_scopes_get_profiles(self):
        self.db.add_memory("orphan-user", "qq", "user", "孤立记忆")
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("DELETE FROM user_profiles WHERE user_id = 'orphan-user'")
        reopened = DatabaseManager(self.path)
        self.assertTrue(reopened.get_memory_notes("orphan-user") == "")


if __name__ == "__main__":
    unittest.main()

class OwnerVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = str(Path(self.directory.name) / 'test.db')
        self.db = DatabaseManager(self.path)
        self.agent = brain.BrainAgent()
        self.patch = patch.object(brain, 'db', self.db)
        self.patch.start()
        self.db.set_config('growth_interval', 0)
        self.owner = "200000001"
        self.db.set_config("owner_qq", [self.owner])
        self.db.set_config("primary_owner", self.owner)

    def tearDown(self):
        self.patch.stop()
        self.directory.cleanup()

    def chat(self, user_id, message, replies, group_id=None):
        with patch.object(self.agent, '_call_llm', side_effect=replies):
            return self.agent.chat(user_id, message, group_id=group_id)
    def test_parse_probability_deterministic(self):
        self.assertEqual(self.agent.parse_probability("回复概率改为1"), 1.0)
        self.assertEqual(self.agent.parse_probability("本群回复率 10%"), 0.1)
        self.assertEqual(self.agent.parse_probability("概率 0.3"), 0.3)
        self.assertIsNone(self.agent.parse_probability("今天吃什么"))

    def test_owner_probability_applied_even_if_model_json_is_empty(self):
        payload = json.dumps({"notes": "", "style": "", "rules": "", "aliases": {},
                              "reply_probability": None, "global_directives": ""}, ensure_ascii=False)
        self.chat(self.owner, "回复概率改为1", [payload, "已经改成 100% 了。"], group_id="100000002")
        self.assertEqual(self.db.get_group_reply_probability("100000002"), 1.0)

    def test_runtime_section_shows_real_settings(self):
        self.db.set_scope_setting("qq:group:100000002", "reply_probability", 1.0)
        prompt = self.agent.build_system_prompt(
            "qq:group:100000002:user:1", group_scope="qq:group:100000002", owner=True)
        self.assertIn("【运行环境与当前设置】", prompt)
        self.assertIn("本群回复概率：100%", prompt)
        self.assertIn("不能执行系统命令", prompt)
        self.assertIn(self.db.get_primary_owner_name(), prompt)

    def test_primary_owner_name_is_configurable(self):
        self.db.set_config("primary_owner_name", "老板")
        self.db.set_config("owner_qq", ["200000001"])
        self.db.set_config("primary_owner", "200000001")
        prompt = self.agent.build_system_prompt("200000001", owner=True)
        self.assertIn("老板", prompt)
        self.assertIn("称呼上叫他老板", prompt)

    def test_runtime_identifies_bot_and_shows_mention_rule(self):
        self.db.set_scope_setting("qq:group:45", "at_only", True)
        prompt = self.agent.build_system_prompt("qq:group:45:user:1", group_scope="qq:group:45", owner=False)
        self.assertIn("以当前人设交流的 QQ 机器人", prompt)
        self.assertIn("本群只回复单独 @", prompt)
        self.assertNotIn("真实的人", prompt)

    def test_runtime_section_for_non_owner(self):
        prompt = self.agent.build_system_prompt("123456")
        self.assertIn("当前发言者不是主人", prompt)
