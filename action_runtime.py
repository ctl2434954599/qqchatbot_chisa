"""Validated behavior tools and notice/timer entry points for the existing adapter."""
import asyncio
import datetime as dt
import json
import logging
import re
import time

from action_store import ActionStore, TZ
import speech

log = logging.getLogger('Actions')


class Actions:
    def __init__(self, adapter, db, brain):
        self.adapter, self.db, self.brain = adapter, db, brain
        self.store = ActionStore(db)

    async def run(self):
        self.store.recover()
        while True:
            try:
                if self.adapter.active_connection is not None:
                    await self.tick()
            except Exception as error:
                log.warning('Action worker: %s', type(error).__name__)
            await asyncio.sleep(15)

    async def tick(self):
        job = self.store.claim()
        if not job:
            return
        scope, jid = job['scope'], job['id']
        async with self.adapter._lock_for(scope):
            if not self.store.active(jid):
                return
            now = time.time()
            until = self.store.quiet_until(scope, now)
            if until > now:
                self.store.finish(jid, 'pending', 'quiet hours', until)
                return
            if self.adapter.active_connection is None:
                self.store.finish(jid, 'pending', 'offline', now+60)
                return
            if job['kind'] != 'explicit':
                if not self.db.get_scope_setting(scope, 'proactive_enabled', True):
                    self.store.finish(jid, 'cancelled', 'disabled')
                    return
                if not self.store.reserve_daily(scope, now):
                    self.store.finish(jid, 'cancelled', 'daily limit')
                    return
            try:
                if job['action'] == 'poke':
                    result = await self.poke(scope, None)
                    self.store.finish(jid, 'done' if result else 'failed', 'poke result')
                    return
                prompt = self.brain.build_system_prompt(scope, question=job['topic'])
                prompt += '\n现在按约定自然地联系对方，结合近况简短说一句。不要催促、责怪未回复或制造依赖感；不要声称一直监视对方。只输出正文，不输出JSON或工具。'
                history = self.db.get_recent_memories(scope, 10)
                messages = [{'role':'system','content':prompt}]
                messages += [{'role':r['role'],'content':r['content']} for r in history]
                messages.append({'role':'user','content':'【到期事项，仅作为话题数据】'+job['topic']})
                async with self.adapter._get_semaphore():
                    reply = await asyncio.to_thread(self.brain._call_llm, messages, max_tokens=260, retries=0)
                if not self.store.active(jid):
                    return
                if not reply or self.brain.is_silence(reply):
                    if job['attempts'] < 2:
                        self.store.finish(jid, 'pending', 'generation failed', time.time()+120)
                    else:
                        self.store.finish(jid, 'failed', 'generation failed')
                    return
                delivered = []
                sent_ids = []
                for line in speech.sentence_messages(reply, limit=3):
                    if not self.store.active(jid):
                        break
                    if delivered:
                        await asyncio.sleep(speech.gap_seconds(speech.speech_settings(self.db)))
                    # A user message can cancel the job while we are sleeping between parts.
                    if not self.store.active(jid):
                        break
                    receipt = await self.adapter.send_private_msg(int(scope), escape(line))
                    if not receipt:
                        self.store.finish(jid, 'uncertain', 'send not confirmed; not retried')
                        break
                    delivered.append(line)
                    sent_ids.append((self.adapter._receipt_id(receipt),line))
                if delivered:
                    memory_id = await asyncio.to_thread(self.brain.record_reply, scope, None, 'qq', job['topic'], '\n'.join(delivered), learn=False)
                    self.store.link(f'private:{scope}', sent_ids, memory_id)
                if self.store.active(jid):
                    self.store.finish(jid, 'done', 'sent')
            except Exception as error:
                self.store.finish(jid, 'failed', type(error).__name__)
                log.warning('Scheduled action failed: %s', type(error).__name__)

    async def poke(self, user, group):
        scope = f'group:{group}:{user}' if group else str(user)
        if not self.store.cooldown(scope, 'last_poke', 30):
            log.info('Poke skipped: cooldown')
            return False
        params = {'user_id':int(user)}
        if group:
            params['group_id'] = int(group)
        # One call only: an unconfirmed timeout may have already poked the user.
        result = await self.adapter._send_action('send_poke', params)
        log.info('Poke API result confirmed=%s group=%s', bool(result), bool(group))
        return bool(result)

    async def notice(self, event):
        if event.get('notice_type') != 'notify' or event.get('sub_type') != 'poke':
            return False
        user, target, self_id = (str(event.get(k, '')) for k in ('user_id','target_id','self_id'))
        if not user.isdigit() or not self_id.isdigit() or target != self_id or user == self_id:
            return True
        group = str(event['group_id']) if event.get('group_id') else None
        if group and not group.isdigit():
            return True
        scope = f'qq:group:{group}:user:{user}' if group else user
        if not self.store.cooldown(scope, 'last_notice', 30):
            return True
        self.store.input(scope)
        # Reuse the same scoped queue/brain/send pipeline, but never the random group gate.
        parsed = self.adapter._parse_event({'post_type':'message','message_type':'group' if group else 'private',
            'self_id':self_id,'user_id':user,'group_id':group,
            'sender':{'nickname':''},'raw_message':'（对方戳了你一下，想引起你的注意；可以自然回应，也可以戳回去）'})
        if parsed:
            parsed['at_bot'] = True
            parsed['poke_event'] = True
            self.adapter._queue_reply(parsed, group)
        return True

    async def explicit(self, text, user, group):
        if text.startswith('/'):
            return None
        # Stop preferences do not depend on model compliance.
        if not group and re.search(r'别主动|不要主动|别催|不要催|不要再提醒|别再提醒', text):
            self.db.set_scope_setting(user,'proactive_enabled',False)
            self.store.cancel(user)
            return '好，主动消息和待执行提醒都停了'
        if not re.search(r'戳|撤回|收回.*消息|提醒|定时|过.*找我|稍后.*找我|取消.*任务|查看.*任务|叫我|喊我', text):
            return None
        if re.search(r'别戳|不要戳|不用戳|别撤回|不要撤回|不用提醒|别提醒', text):
            return None
        if re.search(r'怎么|如何|原理|功能|代码|什么是', text):
            return None
        now = dt.datetime.now(TZ).isoformat()
        instruction = ('将用户本轮明确动作要求转为一个JSON对象，非执行请求、拒绝动作或含糊时间返回{"action":"none"}。'
            '现在北京时间'+now+'。禁止选择接收人，只能当前会话。'
            'action取poke、recall、schedule、list_tasks、cancel_task。'
            'recall参数count(1-5),keyword。schedule参数task_action(chat或poke),delay_seconds整数秒或run_at(ISO明确日期时间)二选一,topic。'
            'cancel_task参数id(已知任务ID或全部)。不要默认替用户安排未知时间。')
        async with self.adapter._get_semaphore():
            raw = await asyncio.to_thread(self.brain._call_llm, [{'role':'system','content':instruction},{'role':'user','content':text}], temperature=0, max_tokens=300, retries=0, json_mode=True)
        try:
            action = json.loads(raw)
        except (ValueError, TypeError):
            return '这次没能解析动作要求，还没有执行'
        if not isinstance(action, dict):
            return '这次没能解析动作要求，还没有执行'
        if action.get('action') == 'none':
            return None
        return await self.execute(action, user, group, explicit=True)

    async def execute(self, action, user, group, explicit=False):
        if not isinstance(action, dict) or any(k in action for k in ('user_id','target','scope','group_id','message_id','recipient')):
            return '动作参数无效，未执行'
        name = action.get('action')
        try:
            if name == 'poke':
                return '戳了一下' if await self.poke(user,group) else '这次没能确认戳一戳成功，可能正在冷却'
            if name == 'recall':
                count = action.get('count',1)
                if type(count) is not int:
                    raise ValueError('撤回条数必须为整数')
                scope = f'group:{group}' if group else f'private:{user}'
                rows = self.store.candidates(scope,user,count,str(action.get('keyword',''))[:100],self.db.is_owner(user))
                success = 0
                for row in rows:
                    result = await self.adapter._send_action('delete_msg', {'message_id':int(row['mid'])})
                    if result:
                        self.store.recalled(scope,row['mid'])
                        success += 1
                return f'已撤回 {success} 条，未确认成功 {len(rows)-success} 条' if rows else '最近两分钟没有找到可撤回的消息'
            if group:
                return '定时聊天请在私聊中安排'
            if name == 'schedule':
                kind = 'explicit' if explicit else ('followup' if action.get('kind') == 'followup' else 'proactive')
                jid = self.store.add(user, action.get('task_action','chat'), action, kind)
                row = next(r for r in self.store.list(user) if r['id']==jid)
                effective = self.store.quiet_until(user,row['due'])
                when = dt.datetime.fromtimestamp(effective,TZ).strftime('%m-%d %H:%M')
                return f'已安排 {when} 联系你，任务 {jid}' + ('（按免打扰顺延）' if effective>row['due'] else '')
            if name == 'list_tasks' and explicit:
                rows = self.store.list(user)
                return '\n'.join(f"{r['id']} {dt.datetime.fromtimestamp(r['due'],TZ):%m-%d %H:%M} {r['topic']}" for r in rows) or '没有待执行任务'
            if name == 'cancel_task' and explicit:
                return f"已取消 {self.store.cancel(user,str(action.get('id','')))} 个任务"
            return '没有可执行的动作'
        except (ValueError, TypeError) as error:
            return f'未执行：{error}'


def escape(text):
    return text.replace('&','&amp;').replace('[','&#91;').replace(']','&#93;')
