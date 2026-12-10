"""Persistent tasks and transport receipts. No model-selected recipient or SQL."""
import datetime as dt
import html
import json
import re
import time
import uuid

TZ = dt.timezone(dt.timedelta(hours=8))


class ActionStore:
    def __init__(self, db):
        self.db = db
        with db._get_connection() as c:
            c.executescript('''
            CREATE TABLE IF NOT EXISTS bot_tasks (
              id TEXT PRIMARY KEY, scope TEXT NOT NULL, action TEXT NOT NULL,
              kind TEXT NOT NULL, topic TEXT NOT NULL, due REAL NOT NULL,
              expires REAL NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
              attempts INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL,
              detail TEXT NOT NULL DEFAULT '');
            CREATE INDEX IF NOT EXISTS bot_tasks_due ON bot_tasks(state,due);
            CREATE TABLE IF NOT EXISTS bot_action_state (
              scope TEXT PRIMARY KEY, last_input REAL NOT NULL DEFAULT 0,
              last_poke REAL NOT NULL DEFAULT 0, last_notice REAL NOT NULL DEFAULT 0,
              day TEXT NOT NULL DEFAULT '', used INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS bot_sent (
              scope TEXT NOT NULL, mid TEXT NOT NULL, actor TEXT NOT NULL,
              content TEXT NOT NULL, created REAL NOT NULL, recalled INTEGER NOT NULL DEFAULT 0,
              PRIMARY KEY(scope,mid));
            ''')
            columns = {r[1] for r in c.execute('PRAGMA table_info(bot_sent)')}
            if 'memory_id' not in columns:
                c.execute('ALTER TABLE bot_sent ADD COLUMN memory_id INTEGER')
                c.execute('ALTER TABLE bot_sent ADD COLUMN part INTEGER')

    def input(self, scope, now=None):
        now = time.time() if now is None else now
        with self.db._get_connection() as c:
            c.execute('INSERT INTO bot_action_state(scope,last_input) VALUES (?,?) ON CONFLICT(scope) DO UPDATE SET last_input=excluded.last_input', (scope, now))
            c.execute("UPDATE bot_tasks SET state='cancelled',detail='new input' WHERE scope=? AND kind IN ('proactive','followup') AND state IN ('pending','running')", (scope,))

    def last_input(self, scope):
        with self.db._get_connection() as c:
            row = c.execute('SELECT last_input FROM bot_action_state WHERE scope=?', (scope,)).fetchone()
        return row[0] if row else 0

    def cooldown(self, scope, field, seconds, now=None):
        assert field in ('last_poke', 'last_notice')
        now = time.time() if now is None else now
        with self.db._get_connection() as c:
            c.execute('INSERT OR IGNORE INTO bot_action_state(scope) VALUES (?)', (scope,))
            return c.execute(f'UPDATE bot_action_state SET {field}=? WHERE scope=? AND {field}<=?', (now, scope, now-seconds)).rowcount == 1

    def quiet_until(self, scope, now):
        hours = str(self.db.get_scope_setting(scope, 'quiet_hours', '23-8'))
        match = re.fullmatch(r'(\d{1,2})-(\d{1,2})', hours)
        start, end = map(int, match.groups()) if match else (23, 8)
        if start == end:
            return now
        moment = dt.datetime.fromtimestamp(now, TZ)
        quiet = start <= moment.hour < end if start < end else moment.hour >= start or moment.hour < end
        if not quiet:
            return now
        until = moment.replace(hour=end, minute=0, second=0, microsecond=0)
        if until <= moment:
            until += dt.timedelta(days=1)
        return until.timestamp()

    def add(self, scope, action, args, kind='explicit', now=None):
        now = time.time() if now is None else now
        if not re.fullmatch(r'[1-9][0-9]{4,11}', scope):
            raise ValueError('定时任务仅支持当前QQ私聊')
        if action not in ('chat', 'poke') or kind not in ('explicit', 'proactive', 'followup'):
            raise ValueError('无效任务类型')
        if kind != 'explicit' and not self.db.get_scope_setting(scope, 'proactive_enabled', True):
            raise ValueError('此对话主动聊天已关闭')
        if ('delay_seconds' in args) == ('run_at' in args):
            raise ValueError('需要相对秒数或明确时间，二选一')
        if 'delay_seconds' in args:
            if type(args['delay_seconds']) is not int:
                raise ValueError('延迟必须为整数秒')
            due = now + args['delay_seconds']
        else:
            try:
                moment = dt.datetime.fromisoformat(str(args['run_at']))
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=TZ)
                due = moment.timestamp()
            except ValueError:
                raise ValueError('时间格式无效')
        if not now < due <= now + 7*86400:
            raise ValueError('任务时间须在未来7天内')
        if kind != 'explicit':
            due = max(due, now + 600)
        topic = str(args.get('topic', ''))[:200]
        jid = uuid.uuid4().hex[:12]
        with self.db._get_connection() as c:
            c.execute('BEGIN IMMEDIATE')
            if c.execute("SELECT COUNT(*) FROM bot_tasks WHERE scope=? AND state IN ('pending','running')", (scope,)).fetchone()[0] >= 5:
                raise ValueError('此对话已有5个待执行任务')
            if kind != 'explicit' and c.execute("SELECT 1 FROM bot_tasks WHERE scope=? AND kind IN ('proactive','followup') AND state IN ('pending','running')", (scope,)).fetchone():
                raise ValueError('此对话已有自动关心任务，不重复安排')
            c.execute('INSERT INTO bot_tasks(id,scope,action,kind,topic,due,expires,created) VALUES (?,?,?,?,?,?,?,?)', (jid,scope,action,kind,topic,due,due+86400,now))
        return jid

    def list(self, scope):
        with self.db._get_connection() as c:
            return [dict(r) for r in c.execute("SELECT * FROM bot_tasks WHERE scope=? AND state IN ('pending','running') ORDER BY due", (scope,))]

    def cancel(self, scope, jid='全部'):
        with self.db._get_connection() as c:
            return c.execute("UPDATE bot_tasks SET state='cancelled',detail='cancelled by user' WHERE scope=? AND state IN ('pending','running') AND (?='全部' OR id=?)", (scope,jid,jid)).rowcount

    def recover(self):
        # A process may have died after sending but before recording success. Never blindly resend.
        with self.db._get_connection() as c:
            c.execute("UPDATE bot_tasks SET state='uncertain',detail='interrupted; not resent' WHERE state='running'")

    def claim(self, now=None):
        now = time.time() if now is None else now
        with self.db._get_connection() as c:
            c.execute('BEGIN IMMEDIATE')
            c.execute("UPDATE bot_tasks SET state='expired' WHERE state='pending' AND expires<?", (now,))
            row = c.execute("SELECT * FROM bot_tasks WHERE state='pending' AND due<=? ORDER BY due LIMIT 1", (now,)).fetchone()
            if not row:
                return None
            c.execute("UPDATE bot_tasks SET state='running',attempts=attempts+1 WHERE id=?", (row['id'],))
            return dict(row)

    def active(self, jid):
        with self.db._get_connection() as c:
            row = c.execute('SELECT state FROM bot_tasks WHERE id=?', (jid,)).fetchone()
        return bool(row and row[0] == 'running')

    def finish(self, jid, state, detail='', due=None):
        with self.db._get_connection() as c:
            c.execute("UPDATE bot_tasks SET state=?,detail=?,due=COALESCE(?,due) WHERE id=? AND state='running'", (state,detail[:200],due,jid))

    def reserve_daily(self, scope, now):
        day = dt.datetime.fromtimestamp(now, TZ).strftime('%Y-%m-%d')
        with self.db._get_connection() as c:
            c.execute('INSERT OR IGNORE INTO bot_action_state(scope) VALUES (?)', (scope,))
            return c.execute('UPDATE bot_action_state SET day=?,used=CASE WHEN day=? THEN used+1 ELSE 1 END WHERE scope=? AND (day<>? OR used<2)', (day,day,scope,day)).rowcount == 1

    def sent(self, scope, mid, actor, content):
        if not mid:
            return
        with self.db._get_connection() as c:
            c.execute('DELETE FROM bot_sent WHERE created<?', (time.time()-86400,))
            c.execute('INSERT OR IGNORE INTO bot_sent(scope,mid,actor,content,created,recalled) VALUES (?,?,?,?,?,0)', (scope,str(mid),str(actor),html.unescape(content),time.time()))

    def link(self, scope, sent, memory_id):
        if type(memory_id) is not int:
            return
        with self.db._get_connection() as c:
            for index, (mid, text) in enumerate(sent):
                c.execute('UPDATE bot_sent SET memory_id=?,part=?,content=? WHERE scope=? AND mid=?', (memory_id,index,text,scope,str(mid)))

    def candidates(self, scope, actor, count=1, keyword='', owner=False):
        with self.db._get_connection() as c:
            rows = c.execute('SELECT * FROM bot_sent WHERE scope=? AND recalled=0 AND created>=? AND (? OR actor=?) ORDER BY created DESC LIMIT 20', (scope,time.time()-120,int(owner),str(actor)))
            return [dict(r) for r in rows if keyword.casefold() in r['content'].casefold()][:max(1,min(count,5))]

    def recalled(self, scope, mid):
        with self.db._get_connection() as c:
            row = c.execute('SELECT * FROM bot_sent WHERE scope=? AND mid=?', (scope,str(mid))).fetchone()
            if not row:
                return
            c.execute('UPDATE bot_sent SET recalled=1 WHERE scope=? AND mid=?', (scope,str(mid)))
            content = re.sub(r'^\[CQ:at,[^\]]+\]\s*', '', row['content'])
            if scope.startswith('group:'):
                gid = scope.split(':')[1]
                c.execute("UPDATE group_history SET content='[这条机器人消息已撤回]' WHERE group_id=? AND message_id=? AND role='assistant'", (gid,str(mid)))
            if row['memory_id'] is not None:
                parts = c.execute('SELECT content,recalled FROM bot_sent WHERE memory_id=? ORDER BY part', (row['memory_id'],)).fetchall()
                text = '\n'.join('[这条消息已撤回]' if p['recalled'] else p['content'] for p in parts)
                c.execute("UPDATE memories SET content=? WHERE id=? AND role='assistant'", (text,row['memory_id']))


def management(db, scope, body):
    names = ('查看定时任务','取消定时任务','主动聊天','免打扰')
    if not body.startswith(names):
        return None
    if not re.fullmatch(r'[1-9][0-9]{4,11}', scope):
        return '请先 /切换到对话 QQ号，再管理该私聊的主动任务。'
    store = ActionStore(db)
    if body == '查看定时任务':
        rows = store.list(scope)
        with db._get_connection() as c:
            errors = c.execute("SELECT id,state FROM bot_tasks WHERE scope=? AND state IN ('failed','uncertain','expired') ORDER BY created DESC LIMIT 5",(scope,)).fetchall()
        labels={'failed':'失败','uncertain':'结果不确定，未自动重发','expired':'已过期'}
        report = '待执行任务：\n' + ('\n'.join(f"{r['id']} | {dt.datetime.fromtimestamp(store.quiet_until(scope,r['due']),TZ):%m-%d %H:%M} | {r['kind']} | {r['topic'] or r['action']}" for r in rows) or '暂无')
        if errors:
            report += '\n最近异常：\n'+'\n'.join(f"{r['id']}：{labels[r['state']]}" for r in errors)
        return report
    if body.startswith('取消定时任务'):
        jid = body[len('取消定时任务'):].strip()
        return f'已取消 {store.cancel(scope,jid)} 个任务。' if jid else '用法：/取消定时任务 任务ID（或 全部）'
    if body.startswith('主动聊天'):
        arg = body[len('主动聊天'):].strip()
        if arg not in ('开','关','开启','关闭'):
            return '用法：/主动聊天 开 或 /主动聊天 关'
        enabled = arg in ('开','开启')
        db.set_scope_setting(scope,'proactive_enabled',enabled)
        if not enabled:
            with db._get_connection() as c:
                c.execute("UPDATE bot_tasks SET state='cancelled' WHERE scope=? AND kind<>'explicit' AND state IN ('pending','running')", (scope,))
        return '主动聊天已' + ('开启' if enabled else '关闭') + '；明确约定的定时任务单独管理。'
    if body.startswith('免打扰'):
        hours = body[len('免打扰'):].strip()
        match = re.fullmatch(r'(\d{1,2})-(\d{1,2})',hours)
        if not match or any(int(x)>23 for x in match.groups()):
            return '用法：/免打扰 23-8（北京时间；0-0 表示关闭）'
        db.set_scope_setting(scope,'quiet_hours',hours)
        return f'免打扰已设为 {hours} 点；期间到期的任务顺延。'
    return '指令格式不正确。'
