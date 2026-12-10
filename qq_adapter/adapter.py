import asyncio
import contextvars
import html
import json
import logging
import os
import random
import re
from typing import Any, Dict, Optional, Set, Tuple
from uuid import uuid4

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from brain import agent_brain
from conversation import ReplyText
from database import db, learning, memes
import search as web_search
import speech

logger = logging.getLogger("QQBot")
_actor = contextvars.ContextVar('qq_actor', default='')

# 提问判定：强疑问词 + 句末语气助词 + 问号。
# 注意不要写裸的「什么」「吗」：群名片/ID 里可能本来就含这些字（例如「全速怕什么怕」），
# 会把一句陈述误判成提问。
QUESTION_PATTERN = re.compile(
    r"怎么|怎样|为什么|为啥|如何|啥意思|什么意思|咋|是不是|有没有|能不能|可不可以|"
    r"会不会|要不要|行不行|好不好|对不对|多少|几点|哪位|哪个|哪儿|哪里|谁|请问|求问|求解|"
    r"帮我|这题|这道|咋办|咋整|干嘛|干啥|在吗|在不在|有人吗|回事"
)
QUESTION_END = re.compile(r"(吗|呢|嘛)[。.!！~～…\s]*$")
SHORT_QUESTION = {"?", "？", "??", "？？", "???", "？？？"}
# 纯 emoji 文本（没有任何文字/数字）：视作表情
EMOJI_ONLY = re.compile(
    r"^[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\s]+$")


class QQAdapter:
    """
    基于 OneBot v11 反向 WebSocket 协议的 QQ 消息处理器。

    群聊回复策略：被 @ 必回；提问直接回；其余按 group_reply_probability（默认 5%）随机回。
    主人（system_config.owner_qq）的 @ 发言会当作对该位置记忆库的提示词改写。
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 8080):
        self.host = host
        self.port = port
        self.active_connection = None
        self._tasks: Set[asyncio.Task] = set()
        self._scope_locks = [asyncio.Lock() for _ in range(64)]
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._greeted = False
        self._rng = random.Random()
        self._pending_actions = {}
        self._reporter = None
        self._downloads: Set[asyncio.Task] = set()
        self._actions = None
        self._action_worker = None

    @property
    def actions(self):
        if self._actions is None:
            from action_runtime import Actions
            self._actions = Actions(self, db, agent_brain)
        return self._actions

    # ------------------------------------------------------------------ 连接
    def serve(self):
        logger.info("OneBot listening on %s:%d", self.host, self.port)
        return serve(self.handle_connection, self.host, self.port)

    async def handle_connection(self, websocket, path=None):
        logger.info("QQ 客户端已成功连接到反向 WebSocket: %s", websocket.remote_address)
        self.active_connection = websocket
        if not self._greeted:
            self._greeted = True
            greeting = db.get_config("startup_greeting", {}) or {}
            if greeting.get("enabled") and greeting.get("text"):
                asyncio.create_task(self._send_startup_greeting(greeting))
        if self._reporter is None or self._reporter.done():
            self._reporter = asyncio.create_task(self._learning_reporter())
        if self._action_worker is None or self._action_worker.done():
            self._action_worker = asyncio.create_task(self.actions.run())

        try:
            async for raw_message in websocket:
                try:
                    data = json.loads(raw_message)
                except (TypeError, ValueError):
                    logger.warning("收到无法解析的 WebSocket 消息")
                    continue
                if not isinstance(data, dict):
                    continue
                echo = data.get("echo")
                pending = self._pending_actions.get(echo) if isinstance(echo, str) else None
                if pending and pending[0] is websocket:
                    if not pending[1].done():
                        pending[1].set_result(data)
                    continue
                if websocket is self.active_connection:
                    await self.on_message_received(data)
        except ConnectionClosed:
            logger.warning("QQ 客户端连接断开")
        finally:
            if self.active_connection is websocket:
                self.active_connection = None
            for connection, future in self._pending_actions.values():
                if connection is websocket and not future.done():
                    future.set_result({})

    async def _send_startup_greeting(self, greeting: Dict[str, Any]):
        try:
            await asyncio.sleep(2.0)
            await self.send_private_msg(int(greeting.get("target") or db.get_owner_qq()),
                                        str(greeting.get("text")))
        except Exception as error:
            logger.error("发送上线通知失败: %s", error)

    # ------------------------------------------------------------------ 调度
    async def _learning_reporter(self):
        """后台学习：晋升候选 → 让模型判断黑话（不确定时搜索兜底）→ 定期衰减。

        不再私聊问主人；判断不了就标记 unknown。
        """
        ticks = 0
        while True:
            await asyncio.sleep(180)
            try:
                learning.promote()
                ticks += 1
                if ticks % 20 == 0:
                    learning.decay()
                llm = (lambda messages, **kwargs: agent_brain._call_llm(
                    messages, model=db.get_config("judge_model", None), **kwargs))
                if learning.pending_terms():
                    applied = await asyncio.to_thread(
                        learning.judge_with, llm, lambda query: web_search.search(query, db))
                    if applied:
                        logger.info("学习库判定完成 %d 条", applied)
                if learning.pending_checks():
                    verified = await asyncio.to_thread(
                        learning.verify_with, llm)
                    if verified:
                        logger.info("学习库动态核对 %d 条", verified)
                # 表情包理解：视觉描述 + 标签分类
                if memes.pending_analysis():
                    batch = int(db.get_config("meme_analyze_batch", 8) or 8)
                    analyzed = await asyncio.to_thread(
                        memes.analyze_with,
                        lambda data_url, ctx: agent_brain.describe_image(data_url, ctx),
                        lambda description, ctx: self._meme_tags(llm, description, ctx),
                        batch,
                    )
                    if analyzed:
                        logger.info("表情包理解完成 %d 张", analyzed)
            except Exception as error:
                logger.warning("后台学习失败: %s", type(error).__name__)

    def _meme_tags(self, llm, description: str, context: str) -> str:
        from memes import TAGS
        messages = [
            {"role": "system", "content":
                "根据表情包描述和它出现的语境，从这些标签里选 1-3 个最贴切的："
                + "、".join(TAGS) +
                "。只输出 JSON 数组，例如 [\"笑\"]，不要解释。"},
            {"role": "user", "content": json.dumps(
                {"description": description, "context": context}, ensure_ascii=False)},
        ]
        return llm(messages, temperature=0, max_tokens=60)


    async def drain(self):
        """等待所有已派发的回复任务结束（测试与优雅退出用）。"""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task):
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error("QQ 任务失败: %s", type(task.exception()).__name__)

    async def shutdown(self):
        if self._action_worker:
            self._action_worker.cancel()
            await asyncio.gather(self._action_worker, return_exceptions=True)
        if self._reporter:
            self._reporter.cancel()
            await asyncio.gather(self._reporter, return_exceptions=True)
        if self._tasks:
            logger.info("正在结束 %d 个 QQ 任务", len(self._tasks))
            for task in tuple(self._tasks):
                task.cancel()
            await self.drain()
        await asyncio.to_thread(agent_brain.shutdown)
        await asyncio.to_thread(learning.flush)

    def _lock_for(self, scope: str) -> asyncio.Lock:
        return self._scope_locks[hash(scope) % len(self._scope_locks)]

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(4)
        return self._semaphore

    # ------------------------------------------------------------------ 判定
    def _parse_event(self, event: Dict[str, Any]) -> Optional[Dict[str, str]]:
        if event.get("post_type") != "message":
            return None
        message_type = event.get("message_type")
        if message_type not in {"private", "group"} or event.get("user_id") is None:
            return None
        user_id = str(event.get("user_id"))
        if user_id == str(event.get("self_id")):
            return None
        raw_text = (event.get("raw_message") or "").strip()
        segments = event.get("message")
        has_media = False
        image_url = ""
        reference_id = None
        if isinstance(segments, list):
            plain_text = "".join(
                str(part.get("data", {}).get("text", ""))
                for part in segments if part.get("type") == "text"
            ).strip()
            has_media = any(part.get("type") in {"image", "mface", "face", "record", "video"}
                            for part in segments)
            reference_id = next(
                (part.get("data", {}).get("id") for part in segments if part.get("type") == "reply"), None)
            for part in segments:
                if part.get("type") in ("image", "mface"):
                    data = part.get("data", {}) or {}
                    image_url = str(data.get("url") or data.get("file") or "")
                    if image_url.startswith("http"):
                        break
                    image_url = ""
        else:
            reference = re.search(r"\[CQ:reply,id=(-?\d+)(?:,|\])", raw_text)
            if reference:
                reference_id = reference.group(1)
            plain_text = html.unescape(re.sub(r"\[CQ:[^\]]*\]", "", raw_text)).strip()
            has_media = bool(re.search(r"\[CQ:(image|mface|face|record|video)", raw_text))
            match = re.search(r"\[CQ:image,[^\]]*?url=([^,\]]+)", raw_text)
            if match:
                image_url = html.unescape(match.group(1))
        if not raw_text and not segments:
            return None
        # 纯表情：只有 face/mface 这类表情段、没有文字；或文字本身全是 emoji
        face_types = {"face", "mface"}
        if isinstance(segments, list):
            is_face = (has_media and not plain_text
                       and any(part.get("type") in face_types for part in segments))
        else:
            is_face = bool(re.search(r"\[CQ:(face|mface)", raw_text)) and not plain_text
        if not plain_text and not is_face and not has_media:
            is_face = False
        if plain_text and EMOJI_ONLY.match(plain_text):
            is_face = True
        sender = event.get("sender", {}) or {}
        # 群名片优先，其次 QQ 昵称：上下文里用群里实际显示的名字更自然
        nickname = sender.get("card") or sender.get("nickname") or ""
        if plain_text:
            display = plain_text
        elif has_media:
            display = "[图片或表情]"
        else:
            display = raw_text
        return {
            "message_type": message_type,
            "user_id": user_id,
            "group_id": str(event.get("group_id")) if event.get("group_id") is not None else "",
            "self_id": str(event.get("self_id", "")),
            "raw_text": raw_text,
            "plain_text": plain_text,
            "display": display,
            "image_url": image_url,
            "is_face": bool(is_face),
            "nickname": nickname,
            "message_id": self._message_id(event.get("message_id")),
            "reference_id": self._message_id(reference_id),
        }

    @staticmethod
    def _message_id(value):
        if type(value) not in (int, str):
            return None
        text = str(value)
        return text if re.fullmatch(r"-?[0-9]{1,24}", text) else None

    def _is_at_bot(self, event: Dict[str, Any], self_id: str) -> bool:
        segments = event.get("message")
        if self_id and isinstance(segments, list):
            return any(part.get("type") == "at" and str(part.get("data", {}).get("qq")) == self_id
                       for part in segments)
        if self_id and re.search(r"\[CQ:at,qq=" + re.escape(self_id) + r"(?:,|\])",
                                 event.get("raw_message", "")):
            return True
        return False

    NOISE_CHARS = set("?？!！。.,，、~～…：:;；/\\|_-—+*#@ \u3000\t")

    def is_noise(self, text: str) -> bool:
        """纯标点/空白/单个符号：不回复（避免对着"？"反复应答）。"""
        cleaned = (text or "").strip()
        if not cleaned:
            return True
        if cleaned == "[图片或表情]":
            return False
        return all(ch in self.NOISE_CHARS for ch in cleaned)

    @staticmethod
    def is_question(text: str) -> bool:
        cleaned = (text or "").strip()
        if not cleaned:
            return False
        if cleaned in SHORT_QUESTION:
            return True
        if "?" in cleaned or "？" in cleaned:
            return True
        if QUESTION_END.search(cleaned):
            return True
        if len(cleaned) < 2:
            return False
        return bool(QUESTION_PATTERN.search(cleaned))

    @staticmethod
    def _mask_aliases(text: str, scope: Optional[str]) -> str:
        """把主人设定的称呼先替换掉，避免名字里的「什么/咋」被当成提问。"""
        masked = text or ""
        if scope:
            for source, target in db.get_scope_aliases(scope).items():
                for name in {source, target}:
                    if name:
                        masked = masked.replace(name, "某人")
        return masked

    def _mentions_bot_name(self, text: str) -> str:
        """消息里出现她自己的名字（小千/千咲/朽叶千咲）时返回命中的名字。"""
        cleaned = (text or "").strip()
        if not cleaned:
            return ""
        keywords = db.get_name_keywords()
        for keyword in keywords:
            if keyword and keyword in cleaned:
                return keyword
        return ""

    # 名字触发时的"叫她/提她"判定：正分=呼叫，负分=提及
    NAME_CALL_WORDS = ("在吗", "在不在", "出来", "理我", "回答我", "帮我", "问你",
                       "你说", "你觉得", "你怎么", "你看", "过来", "醒醒")
    NAME_MENTION_WORDS = ("说的", "讲过", "说过", "觉得的", "一样", "似的", "那种",
                          "这种", "那样的", "呗")

    def _addressing_score(self, text: str, reference_id: str = "") -> int:
        """粗略判断这句是在叫她还是在提她；>=3 视为呼叫。名字取自 name_keywords。"""
        cleaned = (text or "").strip()
        names = [keyword for keyword in db.get_name_keywords() if keyword]
        if not names:
            return 0
        names_re = "|".join(map(re.escape, names))
        score = 0
        # 整句就是名字（可带语气标点）→ 明确呼叫
        if cleaned.strip(" ，,。.！!？?～~…") in names:
            score += 10
        if any(word in cleaned for word in self.NAME_CALL_WORDS):
            score += 3
        if re.search(r"(你|您)", cleaned):
            score += 2
        if any(word in cleaned for word in self.NAME_MENTION_WORDS):
            score -= 3
        if re.search(r"(?:她|它)(?:的|说|讲|觉|会|是|在)", cleaned):
            score -= 3
        # 引号里提到名字（有明确引号边界）
        if re.search(r"[\"“「『][^\"”」』]{0,20}(?:" + names_re + ")", cleaned):
            score -= 2
        # 比喻用法
        if re.search(r"(?:像|跟|和)\s*(?:" + names_re + ")", cleaned):
            score -= 2
        if reference_id:
            score -= 2
        # 名字贴边（句首/句尾/后接标点）通常是呼叫
        if (re.match(r"^\s*(?:" + names_re + ")", cleaned)
                or re.search(r"(?:" + names_re + r")\s*[？?！!。，,～~…]*\s*$", cleaned)):
            score += 1
        # 名字 + 明确请求动词
        if re.search(r"(?:" + names_re + r")[，,：:]?\s*(?:帮我|过来|看看|说说|讲讲|陪我)", cleaned):
            score += 3
        return score

    def decide_group_reply(self, event: Dict[str, Any], parsed: Dict[str, str],
                           rng: Optional[random.Random] = None) -> Tuple[bool, str]:
        """返回 (是否回复, 触发原因)。

        四条通道各自掷骰，任一命中即回：@（固定回）→ 主人命令（固定执行）→
        名字 → 提问 → 闲聊。strict@ 只是把这四条设成 0 的预设。
        """
        rng = rng or self._rng
        if self._is_at_bot(event, parsed["self_id"]):
            at_bot = True
        else:
            at_bot = False
        # 显式 @ 优先于表情开关：被 @ 时纯表情也回（用户确认的行为）
        if at_bot:
            return True, "at"
        if parsed.get("is_face") and not db.get_group_reply_to_faces(parsed["group_id"]):
            # 本群关闭表情回复：只针对没有 @ 的纯表情
            return False, "skip-face"
        # 主人的 / 命令：必须执行，且不受任何概率/模式限制
        if agent_brain.is_owner_command(parsed["user_id"], parsed["display"]):
            return True, "owner-command"
        if not parsed["plain_text"]:
            # 只有图片/表情、没有文字：不随机搭话，避免凭空评论
            return False, "media-no-text"
        scope = f"qq:group:{parsed['group_id']}"
        channels = db.get_group_channels(parsed["group_id"])
        text = self._mask_aliases(parsed["display"], scope)
        # 名字通道：先判定是不是在叫她，再由 p_name 决定回不回
        name_hit = self._mentions_bot_name(parsed["plain_text"])
        if name_hit and db.get_config("group_name_always_reply", False):
            return True, f"name-call:{name_hit}"
        if name_hit and self._addressing_score(text, parsed.get("reference_id", "")) >= 3:
            if rng.random() < channels["p_name"]:
                return True, f"name-call:{name_hit}"
            return False, "name-miss"
        if self.is_noise(parsed["display"]):
            return False, "skip-noise"
        # 每条消息只归属一个通道：问句看 p_question，其余看 p_ambient
        if self.is_question(text):
            if rng.random() < channels["p_question"]:
                return True, "question"
            return False, "question-miss"
        if rng.random() < channels["p_ambient"]:
            return True, "random"
        return False, "skip"

    # ------------------------------------------------------------------ 入口
    async def on_message_received(self, event: Dict[str, Any]):
        if event.get('post_type') == 'notice':
            await self.actions.notice(event)
            return
        parsed = self._parse_event(event)
        if parsed is None:
            return

        group_id = parsed["group_id"]
        input_scope = f"qq:group:{group_id}:user:{parsed['user_id']}" if group_id else parsed['user_id']
        self.actions.store.input(input_scope)
        parsed['input_version'] = self.actions.store.last_input(input_scope)
        is_group = parsed["message_type"] == "group"
        logger.info("收到 QQ [%s] 消息来自 %s(%s): %s", parsed["message_type"], parsed["nickname"], parsed["user_id"], parsed["raw_text"])

        if is_group:
            if not group_id:
                return
            # 群聊上下文：所有成员的发言都记入滚动上下文（即使机器人不回复）
            added = db.add_group_message(group_id, parsed["user_id"], parsed["nickname"],
                                         "user", parsed["display"], message_id=parsed["message_id"])
            if not added:
                return
            # 学习库旁路采集：每条群消息都统计，不调模型、不影响是否回复
            if parsed["plain_text"]:
                try:
                    learning.record(group_id, parsed["user_id"], parsed["nickname"],
                                    parsed["plain_text"],
                                    agent_brain.looks_like_question(parsed["plain_text"]))
                except Exception as error:
                    logger.warning("学习库采集失败: %s", type(error).__name__)
            # 表情包采集：图片消息旁路下载、按 hash 计频
            if parsed.get("image_url") and len(self._downloads) < 4:
                task = self._spawn(asyncio.to_thread(
                    memes.collect, parsed["image_url"], str(group_id),
                    parsed["plain_text"] or parsed["display"]))
                self._downloads.add(task)
                task.add_done_callback(self._downloads.discard)
            reply, reason = self.decide_group_reply(event, parsed)
            if not reply:
                # 主人未 @ 的发言不打扰群，但仍然要能改设定（只执行指令、不发言）
                if (reason != "at-only" and len(self._tasks) < 36 and db.is_owner(parsed["user_id"])
                        and agent_brain.looks_like_directive(parsed["plain_text"])):
                    self._spawn(self._apply_owner_only(f"qq:group:{group_id}",
                                                      parsed["plain_text"]))
                logger.info("群 %s 不回复（%s，当前概率 %.0f%%）",
                            group_id, reason, db.get_group_reply_probability(group_id) * 100)
                return
            logger.info("群 %s 触发回复（%s）", group_id, reason)
            parsed["at_bot"] = reason == "at"
            self._queue_reply(parsed, group_id)
        else:
            # 私聊图片也进共享表情包库；不带私聊文字，避免把私人上下文带进共享索引
            if parsed.get("image_url") and len(self._downloads) < 4:
                task = self._spawn(asyncio.to_thread(
                    memes.collect, parsed["image_url"], "private", ""))
                self._downloads.add(task)
                task.add_done_callback(self._downloads.discard)
            self._queue_reply(parsed, None)

    def _queue_reply(self, parsed, group_id):
        if len(self._tasks) >= 36:
            logger.warning("QQ 回复队列已满")
            return
        self._spawn(self._respond(parsed, group_id))

    async def _apply_owner_only(self, scope: str, message: str):
        """主人未 @ 时的指令通道：只改设定，不发消息。"""
        try:
            async with self._get_semaphore():
                await asyncio.to_thread(agent_brain._safe_directive, scope, message)
        except Exception as error:
            logger.error("主人指令执行失败: %s", error)

    async def _respond(self, parsed: Dict[str, str], group_id: Optional[str]):
        scope = f"qq:group:{group_id}:user:{parsed['user_id']}" if group_id else parsed["user_id"]
        token = _actor.set(parsed['user_id'])
        try:
            async with self._lock_for(scope):
                await self._respond_in_order(parsed, group_id, scope)
        finally:
            _actor.reset(token)

    async def _respond_in_order(self, parsed, group_id, scope):
        context = parsed["plain_text"] or parsed["display"]
        if not parsed.get('poke_event'):
            result = await self.actions.explicit(context, parsed['user_id'], group_id)
            if result is not None:
                from action_runtime import escape
                if group_id:
                    receipt = await self.send_group_msg(int(group_id), escape(result))
                else:
                    receipt = await self.send_private_msg(int(parsed['user_id']), escape(result))
                if receipt:
                    if group_id:
                        db.add_group_message(group_id, parsed['self_id'], '', 'assistant', result,
                                             message_id=self._receipt_id(receipt))
                    db.add_memory(scope, 'qq', 'user', context)
                    memory_id = await asyncio.to_thread(agent_brain.record_reply, scope, f'qq:group:{group_id}' if group_id else None, 'qq', context, result, learn=False)
                    self.actions.store.link(f'group:{group_id}' if group_id else f"private:{parsed['user_id']}", [(self._receipt_id(receipt),result)], memory_id)
                return
        if not context.startswith('/') and await self._media_request(parsed, group_id, scope, context):
            return
        is_command = context.startswith("/")
        casual = not (is_command or parsed.get("image_url") or self.is_question(context)
                      or agent_brain.looks_like_directive(context))
        reference = None
        if group_id and parsed["reference_id"]:
            reference = db.find_group_message(group_id, parsed["reference_id"])
            if reference:
                reference["content"] = reference["content"][:2000]
        use_memes = (casual and not parsed["reference_id"] and memes.enabled()
                     and bool(db.get_config("memes_enabled", True)))
        if use_memes and not parsed.get("at_bot") and memes.tags_for(context):
            if self._rng.random() < float(db.get_config("meme_only_prob", 0.2) or 0):
                meme = memes.pick(context, self._rng, require_match=True, session=scope)
                if meme:
                    if group_id:
                        receipt = await self.send_group_msg(group_id=int(group_id),
                                                            message=memes.cq_image(meme))
                    else:
                        receipt = await self.send_private_msg(user_id=int(parsed["user_id"]),
                                                              message=memes.cq_image(meme))
                    if receipt:
                        memes.mark_sent(meme, session=scope)
                        if group_id:
                            db.add_group_message(group_id, parsed["self_id"], "", "assistant", "[表情包]",
                                                 message_id=self._receipt_id(receipt))
                        await asyncio.to_thread(agent_brain.record_meme_reply, scope, context, parsed["nickname"])
                    return

        async with self._get_semaphore():
            reply = await asyncio.to_thread(
                agent_brain.chat, user_id=parsed["user_id"], message=context, source="qq",
                nickname=parsed["nickname"], image_url=parsed.get("image_url") or None,
                group_id=group_id, defer_reply=True, reference=reference, message_id=parsed["message_id"],
                force_reply=bool(group_id and db.get_config("group_name_always_reply", False)
                                 and self._mentions_bot_name(context)),
                poke_event=bool(parsed.get('poke_event')),
            )
        if not reply or not reply.strip():
            return

        for action in getattr(reply, 'actions', [])[:1]:
            if parsed.get('input_version') and self.actions.store.last_input(scope) > parsed['input_version']:
                continue
            result = await self.actions.execute(action, parsed['user_id'], group_id)
            logger.info('Behavior executed action=%s result=%s', action.get('action'), result)
            previous = reply
            reply = ReplyText(result, source_row_id=getattr(previous, 'source_row_id', None))

        lines = [reply]
        settings = speech.speech_settings(db)
        # 只有闲聊短句才分条；技术问答、带图、引用、指令一律整条发，避免长答案被拆成一串
        if settings.get("multiturn_enabled") and casual:
            limit = max(1, int(settings.get("multiturn_max_lines", 3)))
            lines = speech.sentence_messages(reply, limit) or [reply]

        delivered = []
        sent_ids = []
        mention = group_id and bool(db.get_config("mention_on_reply", False))
        # 主人的 / 命令：回执走私聊，群里静默执行（避免打扰"只 @"的群）
        receipt_private = (bool(group_id) and is_command and db.is_owner(parsed["user_id"])
                           and (getattr(reply, "private_receipt", False)
                                or str(db.get_config("owner_command_receipt", "private")) == "private"))
        for index, line in enumerate(lines):
            if index:
                await asyncio.sleep(speech.gap_seconds(settings))
            safe_text = line.replace("&", "&amp;").replace("[", "&#91;").replace("]", "&#93;")
            if receipt_private:
                ok = await self.send_private_msg(user_id=int(parsed["user_id"]), message=safe_text)
            elif group_id:
                prefix = f"[CQ:at,qq={parsed['user_id']}] " if index == 0 and mention else ""
                ok = await self.send_group_msg(group_id=int(group_id), message=prefix + safe_text)
            else:
                ok = await self.send_private_msg(user_id=int(parsed["user_id"]), message=safe_text)
            if not ok:
                break
            delivered.append(line)
            sent_ids.append((self._receipt_id(ok), line))
            if group_id and not receipt_private:
                db.add_group_message(group_id, parsed["self_id"], "", "assistant", line,
                                     message_id=self._receipt_id(ok))

        if not delivered:
            return
        actual_reply = "\n".join(delivered)
        group_scope = f"qq:group:{group_id}" if group_id else None
        memory_id = await asyncio.to_thread(
            agent_brain.record_reply, scope, group_scope, "qq", context, actual_reply,
            learn=not is_command, source_row_id=getattr(reply, "source_row_id", None),
            message_id=parsed["message_id"],
            follow_up_id=getattr(reply, "follow_up_id", None) if len(delivered) == len(lines) else None,
        )
        transport_scope = f'group:{group_id}' if group_id and not receipt_private else f"private:{parsed['user_id']}"
        self.actions.store.link(transport_scope, sent_ids, memory_id)

        if use_memes and len(delivered) == len(lines):
            if self._rng.random() < float(db.get_config("meme_after_reply_prob", 0.3) or 0):
                meme = memes.pick(reply, self._rng, require_match=True, session=scope)
                if meme:
                    await asyncio.sleep(speech.gap_seconds(settings))
                    if group_id:
                        receipt = await self.send_group_msg(group_id=int(group_id),
                                                            message=memes.cq_image(meme))
                    else:
                        receipt = await self.send_private_msg(user_id=int(parsed["user_id"]),
                                                              message=memes.cq_image(meme))
                    if receipt:
                        memes.mark_sent(meme, session=scope)
                        if group_id:
                            db.add_group_message(group_id, parsed["self_id"], "", "assistant", "[表情包]",
                                                 message_id=self._receipt_id(receipt))

    async def _media_request(self, parsed, group_id, scope, context):
        from functools import partial
        from media_tools import plan, image_url
        history = db.get_recent_memories(scope, limit=4)
        previous = any(m['role'] == 'assistant' and m['content'] == '[表情包]' for m in history)
        async with self._get_semaphore():
            action = await asyncio.to_thread(plan, context,
                partial(agent_brain._call_llm, model=db.get_config('judge_model', None)), previous)
        if action is None:
            return False
        async def send(message):
            if group_id:
                return await self.send_group_msg(int(group_id), message)
            return await self.send_private_msg(int(parsed['user_id']), message)
        if action['action'] == 'save_meme':
            if not db.is_owner(parsed['user_id']) or (group_id and not parsed.get('at_bot')):
                await send('收藏需要主人发起，群里请先@我')
                return True
            url = parsed.get('image_url') or ''
            if not url and parsed.get('reference_id'):
                receipt = await self._send_action('get_msg', {'message_id':int(parsed['reference_id'])})
                data = (receipt or {}).get('data') or {}
                if group_id:
                    allowed = str(data.get('group_id','')) == str(group_id)
                else:
                    allowed = (data.get('message_type') == 'private' and
                               str((data.get('sender') or {}).get('user_id','')) == str(parsed['user_id']))
                if allowed:
                    url = image_url(data.get('message'))
            if not url:
                await send('把图片一起发来，或引用那张图再让我收藏')
                return True
            if not memes.enabled():
                await send('表情库开关关着，先开启才能收藏')
                return True
            entry = await asyncio.to_thread(memes.collect, url, str(group_id or 'private'), '')
            await send('收进表情库了，识别分类后就能用了' if entry else '这张没存成功，换张小一点的图再试试')
            return True
        if not memes.enabled():
            await send('表情库开关现在关着')
            return True
        sent = 0
        selected = set()
        for _ in range(action['count']):
            entry = memes.pick(action['query'], self._rng, require_match=False, session=scope, exclude=selected)
            if not entry:
                break
            selected.add(entry['id'])
            receipt = await send(memes.cq_image(entry))
            if not receipt:
                break
            sent += 1
            memes.mark_sent(entry, session=scope)
            if group_id:
                db.add_group_message(group_id, parsed['self_id'], '', 'assistant', '[表情包]',
                                     message_id=self._receipt_id(receipt))
            if sent < action['count']:
                await asyncio.sleep(0.6)
        if sent:
            await asyncio.to_thread(agent_brain.record_meme_reply, scope, context, parsed.get('nickname',''))
        if sent < action['count']:
            await send(f'这次发成功{sent}张，剩下的没发成' if sent else '这次没发成，可能没有可用图片或发送未确认')
        return True

    @classmethod
    def _receipt_id(cls, receipt):
        if isinstance(receipt, dict) and isinstance(receipt.get("data"), dict):
            return cls._message_id(receipt["data"].get("message_id"))
        return None

    async def send_private_msg(self, user_id: int, message: str) -> Optional[dict]:
        result = await self._send_action("send_private_msg", {"user_id": user_id, "message": message})
        self.actions.store.sent(f'private:{user_id}', self._receipt_id(result), str(user_id), message)
        return result

    async def send_group_msg(self, group_id: int, message: str) -> Optional[dict]:
        result = await self._send_action("send_group_msg", {"group_id": group_id, "message": message})
        self.actions.store.sent(f'group:{group_id}', self._receipt_id(result), _actor.get(), message)
        return result

    async def _send_action(self, action: str, params: dict) -> Optional[dict]:
        connection = self.active_connection
        if connection is None:
            logger.warning("无法发送 QQ 消息：客户端未连接")
            return None
        echo = uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self._pending_actions[echo] = (connection, future)
        try:
            async with asyncio.timeout(12):
                await connection.send(json.dumps({"action": action, "params": params, "echo": echo}))
                result = await future
            if result.get("status") == "ok" and result.get("retcode") == 0:
                return result
            logger.warning("QQ 发送未确认 action=%s retcode=%s", action, result.get("retcode"))
        except Exception as error:
            logger.warning("QQ 发送未确认 action=%s error=%s", action, type(error).__name__)
        finally:
            self._pending_actions.pop(echo, None)
        return None


qq_adapter = QQAdapter(host=os.environ.get("QQBOT_WS_HOST", "127.0.0.1"))
