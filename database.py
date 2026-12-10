import os
import re
import sqlite3
import json
import time
from contextlib import contextmanager, closing
from typing import Dict, List, Optional, Any

# 使用绝对路径定位当前文件同目录下的数据库文件，无论在哪个工作目录下启动都不会出错
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("QQBOT_DATA_DIR") or os.path.join(CURRENT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "memory_nexus.db")

# 最高权限主人（可用 system_config.owner_qq 覆盖，也可用环境变量 QQBOT_OWNER_QQ 指定）
# 留空表示"还没配置"，首次使用请在 Web 控制台或 /api/config/general 里填自己的 QQ 号。
DEFAULT_OWNER_QQ = (os.environ.get("QQBOT_OWNER_QQ") or "").strip()
# 称呼上唯一的主人：默认与第一个主人相同；其它 owner 只有管理权限
DEFAULT_PRIMARY_OWNER = (os.environ.get("QQBOT_PRIMARY_OWNER") or DEFAULT_OWNER_QQ).strip()
DEFAULT_GROUP_REPLY_PROBABILITY = 0.05


class DatabaseManager:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _get_connection(self):
        with closing(sqlite3.connect(self.db_path, timeout=10)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000")
            yield conn

    # ------------------------------------------------------------------ 初始化
    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA journal_mode = WAL")
            cursor.execute("BEGIN IMMEDIATE")

            # 1. 机器人配置与模型 API 凭据（同时保存各类运行时开关）
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS system_config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """)

            # 2. 全局基础性格与认知（Base Persona）
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS global_persona (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bot_name TEXT NOT NULL,
                base_identity TEXT NOT NULL,      -- 核心身份设定
                base_tone TEXT NOT NULL,          -- 核心说话语气风格
                evolved_notes TEXT DEFAULT '',    -- 认知流动演化出的全局经验/心智
                updated_at REAL NOT NULL
            )
            """)

            # 3. 用户特化画像（User-Specific Persona & Style）
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,         -- QQ号 / 群作用域标识
                nickname TEXT DEFAULT '',
                relationship TEXT DEFAULT '朋友',  -- 关系深度（朋友、伙伴、主人等）
                specific_style TEXT DEFAULT '',   -- 对该用户特有的说话风格/语调
                custom_notes TEXT DEFAULT '',     -- 专门针对该用户的认知备忘
                interact_count INTEGER DEFAULT 0,
                last_seen REAL NOT NULL
            )
            """)

            # 4. 聊天记录
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,            -- 作用域标识
                source TEXT NOT NULL,             -- 消息来源
                role TEXT NOT NULL,               -- 'user' | 'assistant' | 'system' | 'reflection'
                content TEXT NOT NULL,            -- 原始记忆或提炼出的事实/观点
                importance INTEGER DEFAULT 1,     -- 1~5 记忆权重
                timestamp REAL NOT NULL
            )
            """)

            # 5. 群聊滚动上下文（所有成员的最近发言，供机器人在群里理解上下文）
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS group_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                group_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                nickname TEXT DEFAULT '',
                role TEXT NOT NULL,               -- 'user' | 'assistant'
                content TEXT NOT NULL,
                timestamp REAL NOT NULL
            )
            """)
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_group_history_group ON group_history(group_id, id)"
            )

            group_columns = {row["name"] for row in cursor.execute("PRAGMA table_info(group_history)")}
            if "message_id" not in group_columns:
                cursor.execute("ALTER TABLE group_history ADD COLUMN message_id TEXT")
            cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_group_message ON group_history(group_id, message_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(user_id, source, id DESC)")
            self._init_conversation_threads(cursor)

            # 6. 自动成长：反思提炼出的经验/认知（不覆盖角色原始背景）
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS growth_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope TEXT NOT NULL DEFAULT 'global',
                content TEXT NOT NULL,
                source TEXT DEFAULT '',
                created_at REAL NOT NULL
            )
            """)
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_growth_scope ON growth_notes(scope, id)"
            )

            # 7. 独立人设库（每个聊天对象/群可以绑定不同角色）
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS personas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                identity TEXT NOT NULL DEFAULT '',
                tone TEXT NOT NULL DEFAULT '',
                background TEXT DEFAULT '',
                memory_file TEXT DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """)

            # 8. 迁移：老库补 persona_id 列
            columns = {row["name"] for row in cursor.execute("PRAGMA table_info(user_profiles)")}
            if "persona_id" not in columns:
                cursor.execute("ALTER TABLE user_profiles ADD COLUMN persona_id INTEGER")

            # 初始化默认全局人设（如果为空）
            cursor.execute("SELECT COUNT(*) as cnt FROM global_persona")
            if cursor.fetchone()["cnt"] == 0:
                cursor.execute("""
                INSERT INTO global_persona (bot_name, base_identity, base_tone, evolved_notes, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """, (
                    "小灵",
                    "你是一个兼具温暖陪伴感与专业执行力的智能体助手。你在 QQ 上与用户日常沟通。",
                    "自然、真诚、灵活、带有轻微好奇心，懂得依据不同的人变换亲切感和专业感，不死板像机器。",
                    "这是我的初生认知。在与用户的交互中，我会逐步加深对世界和每位朋友的理解。",
                    time.time()
                ))

            # 初始化默认配置
            defaults = {
                "api_config": {
                    "base_url": "https://api.deepseek.com",
                    "api_key": "",
                    "model": "deepseek-chat",
                },
                "owner_qq": DEFAULT_OWNER_QQ,
                "group_reply_probability": DEFAULT_GROUP_REPLY_PROBABILITY,
                "group_question_reply": True,
                "growth_enabled": True,
                "async_memory": True,
                "owner_directive_async": True,
                "owner_command_receipt": "private",
                # 默认保持非流式兼容；启用后记录首个可见文本片段延迟。
                "llm_stream_metrics": False,
                "growth_interval": 12,
                "growth_counter": 0,
                "group_context_limit": 12,
                "startup_greeting": {"enabled": False, "target": DEFAULT_OWNER_QQ, "text": ""},
                "owner_directives": "",
                # 多轮发言（2026-11-29）：最多 3 段、节奏偏快 600–1200ms
                "multiturn_enabled": True,
                "multiturn_max_lines": 3,
                "multiturn_min_gap_ms": 600,
                "multiturn_max_gap_ms": 1200,
                # 视觉：留空表示当前模型看不了图（DeepSeek 官方 chat 是纯文本）
                "vision_model": "",
                "vision_base_url": "",
                "vision_api_key": "",
                # 称呼上唯一的主人（其余 owner 只有权限）；名字可自定义
                "primary_owner": DEFAULT_PRIMARY_OWNER,
                "primary_owner_name": "主人",
                # 群内学习库（旁路采集 + 检索注入）
                "learning_enabled": True,
                "learning_min_repeats": 3,
                "learning_max_answers": 300,
                "learning_max_slang": 150,
                # 学习库 / 表情包判断用的模型；留空 = 跟随主模型
                "judge_model": "",
                # 表情包：采集、理解、发送概率
                "memes_enabled": True,
                "meme_min_count": 1,
                "meme_analyze_batch": 8,
                "meme_cooldown_seconds": 900,
                "meme_after_reply_prob": 0.3,
                "meme_only_prob": 0.2,
                # 搜索（留空则"不懂就查"不出网，直接老实说不知道）
                "search_api_url": "",
                "search_api_key": "",
            }
            for key, value in defaults.items():
                cursor.execute(
                    "INSERT OR IGNORE INTO system_config (key, value, updated_at) VALUES (?, ?, ?)",
                    (key, json.dumps(value, ensure_ascii=False), time.time()),
                )

            # 修复历史遗留：有记忆却没有画像的作用域（如 11/25 的三个私聊用户）
            cursor.execute("""
            INSERT OR IGNORE INTO user_profiles
                (user_id, nickname, relationship, specific_style, custom_notes, interact_count, last_seen)
            SELECT DISTINCT user_id, '', '初识的新朋友', '', '', 0, :now
            FROM memories
            WHERE user_id NOT IN (SELECT user_id FROM user_profiles)
            """, {"now": time.time()})
            conn.commit()

    @staticmethod
    def _init_conversation_threads(cursor):
        """只约束未关闭事项的主题；保留历史 ID，避免旧回执命中新事项。"""
        schema = """CREATE TABLE IF NOT EXISTS conversation_threads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scope TEXT NOT NULL, topic TEXT NOT NULL, detail TEXT NOT NULL,
            source_message_id TEXT, created_at REAL NOT NULL, expires_at REAL NOT NULL,
            last_mentioned_at REAL, closed_at REAL
        )"""
        cursor.execute(schema)
        indexes = cursor.execute("PRAGMA index_list(conversation_threads)").fetchall()
        legacy = any(
            index["unique"] and not index["partial"] and
            [col["name"] for col in cursor.execute(
                "SELECT name FROM pragma_index_info(?) ORDER BY seqno", (index["name"],)
            ).fetchall()] == ["scope", "topic"]
            for index in indexes
        )
        if legacy:
            # 调用方事务包含建表、复制、替换与索引；失败可完整回滚。
            cursor.execute(schema.replace("conversation_threads", "conversation_threads_v2"))
            cursor.execute("""INSERT INTO conversation_threads_v2
                (id, scope, topic, detail, source_message_id, created_at, expires_at,
                 last_mentioned_at, closed_at)
                SELECT id, scope, topic, detail, source_message_id, created_at, expires_at,
                       last_mentioned_at, closed_at FROM conversation_threads""")
            cursor.execute("DROP TABLE conversation_threads")
            cursor.execute("ALTER TABLE conversation_threads_v2 RENAME TO conversation_threads")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_threads_scope ON conversation_threads(scope, expires_at)")
        cursor.execute("""CREATE UNIQUE INDEX IF NOT EXISTS idx_threads_open_topic
            ON conversation_threads(scope, topic) WHERE closed_at IS NULL""")

    # ------------------------------------------------------------------ 通用配置
    def get_config(self, key: str, default: Any = None) -> Any:
        with self._get_connection() as conn:
            row = conn.execute("SELECT value FROM system_config WHERE key = ?", (key,)).fetchone()
            if not row:
                return default
            try:
                return json.loads(row["value"])
            except (TypeError, ValueError):
                return row["value"]

    def set_config(self, key: str, value: Any):
        with self._get_connection() as conn:
            conn.execute("""
            INSERT INTO system_config (key, value, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """, (key, json.dumps(value, ensure_ascii=False), time.time()))
            conn.commit()

    def get_owner_list(self) -> List[str]:
        """全部主人 QQ（支持 owner_qq 存字符串/列表，逗号或空格分隔）。"""
        raw = self.get_config("owner_qq", DEFAULT_OWNER_QQ)
        if isinstance(raw, (list, tuple, set)):
            values = [str(v) for v in raw]
        else:
            values = re.split(r"[,，;；\s]+", str(raw or ""))
        owners = []
        for value in values:
            value = str(value).strip()
            if value and value not in owners:
                owners.append(value)
        return owners

    def get_owner_qq(self) -> str:
        """首个主人（兼容旧代码/展示用）。未配置时返回空字符串。"""
        owners = self.get_owner_list()
        return owners[0] if owners else ""

    def is_owner(self, user_id: str) -> bool:
        value = str(user_id or "").strip()
        return bool(value) and value in self.get_owner_list()

    def get_primary_owner(self) -> str:
        """称呼上唯一的主人（"主人"这个身份只给他）。未配置时退回首个主人。"""
        configured = str(self.get_config("primary_owner", DEFAULT_PRIMARY_OWNER) or "").strip()
        return configured or self.get_owner_qq()

    def is_primary_owner(self, user_id: str) -> bool:
        primary = self.get_primary_owner()
        return bool(primary) and str(user_id or "").strip() == primary

    def get_primary_owner_name(self) -> str:
        """如何称呼这位主人（默认「主人」，可改成昵称）。"""
        name = str(self.get_config("primary_owner_name", "") or "").strip()
        return name or "主人"

    def get_name_keywords(self) -> List[str]:
        """她的名字/称呼：消息里出现就当作在叫她。默认取人设的名字。"""
        raw = self.get_config("name_keywords", None)
        if raw is None:
            persona_name = str(self.get_global_persona().get("bot_name") or "").strip()
            return [persona_name] if persona_name else []
        if isinstance(raw, str):
            raw = re.split(r"[,，;；\s]+", raw)
        values = [str(v).strip() for v in (raw or []) if str(v).strip()]
        return values

    def get_group_reply_probability(self, group_id: Optional[str] = None) -> float:
        """群聊回复概率：优先用该群的覆盖值（主人可在群里直接改），否则用全局值。"""
        value: Any = None
        if group_id is not None:
            value = self.get_scope_setting(f"qq:group:{group_id}", "reply_probability", None)
        if value is None:
            value = self.get_config("group_reply_probability", DEFAULT_GROUP_REPLY_PROBABILITY)
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = DEFAULT_GROUP_REPLY_PROBABILITY
        return min(max(number, 0.0), 1.0)

    # ------------------------------------------------------------------ 作用域级设置
    def get_scope_setting(self, scope: str, key: str, default: Any = None) -> Any:
        return self.get_config(f"scope:{scope}:{key}", default)

    def set_scope_setting(self, scope: str, key: str, value: Any):
        self.set_config(f"scope:{scope}:{key}", value)

    def clear_scope_setting(self, scope: str, key: str):
        with self._get_connection() as conn:
            conn.execute("DELETE FROM system_config WHERE key = ?", (f"scope:{scope}:{key}",))
            conn.commit()

    def get_scope_aliases(self, scope: str) -> Dict[str, str]:
        value = self.get_scope_setting(scope, "aliases", {}) or {}
        return {str(k): str(v) for k, v in value.items()} if isinstance(value, dict) else {}

    def apply_aliases(self, scope: str, text: str) -> str:
        """把主人规定的称呼机械落地（只替换明确指定的名字）。"""
        result = text or ""
        for source, target in self.get_scope_aliases(scope).items():
            if source and source in result:
                result = result.replace(source, target)
        return result

    def get_scope_rules(self, scope: str) -> str:
        return str(self.get_scope_setting(scope, "rules", "") or "").strip()

    def get_group_question_reply(self, group_id: Optional[str] = None) -> bool:
        """群内提问是否直接回：优先该群覆盖值，否则用全局开关。"""
        if group_id is not None:
            value = self.get_scope_setting(f"qq:group:{group_id}", "question_reply", None)
            if value is not None:
                return bool(value)
        return bool(self.get_config("group_question_reply", True))

    def get_group_at_only(self, group_id: Optional[str] = None) -> bool:
        """该群是否"只回复 @ 自己的消息"。"""
        if group_id is not None:
            override = self.get_scope_setting(f"qq:group:{group_id}", "at_only", None)
            if override is not None:
                return bool(override)
        return bool(self.get_config("group_at_only", False))

    def get_group_reply_to_faces(self, group_id: Optional[str] = None) -> bool:
        """该群是否回复表情（默认回）。"""
        if group_id is None:
            return True
        value = self.get_scope_setting(f"qq:group:{group_id}", "reply_to_faces", None)
        return True if value is None else bool(value)

    def get_group_channels(self, group_id: Optional[str] = None) -> Dict[str, float]:
        """四条触发通道的概率：名字 / 提问 / 闲聊（@ 固定 1.0，不走概率）。

        解析优先级：单群显式 p_* 覆盖 > 严格@ 预设(全 0) > 旧开关(question_reply) > 全局值。
        """
        scope = f"qq:group:{group_id}"
        strict = self.get_group_at_only(group_id)
        if strict:
            base = {"p_name": 0.0, "p_question": 0.0, "p_ambient": 0.0}
        else:
            base = {
                "p_name": 1.0,
                "p_question": 1.0 if self.get_group_question_reply(group_id) else 0.0,
                "p_ambient": float(self.get_group_reply_probability(group_id)),
            }
        channels: Dict[str, float] = {}
        for key, default in base.items():
            value = self.get_scope_setting(scope, key, None)
            try:
                channels[key] = min(1.0, max(0.0, float(value))) if value is not None else default
            except (TypeError, ValueError):
                channels[key] = default
        return channels


    # ------------------------------------------------------------------ API 配置
    def get_api_config(self) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM system_config WHERE key = 'api_config'")
            row = cursor.fetchone()
            if row:
                return json.loads(row["value"])
            return {"base_url": "https://api.deepseek.com", "api_key": "", "model": "deepseek-chat"}

    def set_api_config(self, base_url: str, api_key: str, model: str):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            val = json.dumps({"base_url": base_url, "api_key": api_key, "model": model})
            cursor.execute("""
            INSERT INTO system_config (key, value, updated_at)
            VALUES ('api_config', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """, (val, time.time()))
            conn.commit()

    # ------------------------------------------------------------------ 全局人设
    def get_global_persona(self) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM global_persona ORDER BY id DESC LIMIT 1")
            row = cursor.fetchone()
            return dict(row) if row else {}

    def update_global_persona(self, bot_name: Optional[str] = None, base_identity: Optional[str] = None,
                              base_tone: Optional[str] = None, evolved_notes: Optional[str] = None):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            curr = self.get_global_persona()
            name = bot_name or curr.get("bot_name", "小灵")
            ident = base_identity or curr.get("base_identity", "")
            tone = base_tone or curr.get("base_tone", "")
            notes = evolved_notes if evolved_notes is not None else curr.get("evolved_notes", "")

            cursor.execute("""
            UPDATE global_persona SET bot_name=?, base_identity=?, base_tone=?, evolved_notes=?, updated_at=?
            WHERE id = ?
            """, (name, ident, tone, notes, time.time(), curr.get("id", 1)))
            conn.commit()

    # ------------------------------------------------------------------ 独立人设库
    def list_personas(self) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute("SELECT * FROM personas ORDER BY id").fetchall()
            return [dict(r) for r in rows]

    def get_persona(self, persona_id: Optional[int]) -> Optional[Dict[str, Any]]:
        if persona_id is None:
            return None
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM personas WHERE id = ?", (int(persona_id),)).fetchone()
            return dict(row) if row else None

    def create_persona(self, name: str, identity: str = "", tone: str = "",
                       background: str = "", memory_file: str = "") -> int:
        now = time.time()
        with self._get_connection() as conn:
            cursor = conn.execute("""
            INSERT INTO personas (name, identity, tone, background, memory_file, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (name, identity, tone, background, memory_file, now, now))
            conn.commit()
            return int(cursor.lastrowid)

    def update_persona(self, persona_id: int, **fields):
        allowed = {"name", "identity", "tone", "background", "memory_file"}
        updates = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if not updates:
            return
        assignments = ", ".join(f"{key} = ?" for key in updates)
        values = list(updates.values()) + [time.time(), int(persona_id)]
        with self._get_connection() as conn:
            conn.execute(f"UPDATE personas SET {assignments}, updated_at = ? WHERE id = ?", tuple(values))
            conn.commit()

    def delete_persona(self, persona_id: int):
        with self._get_connection() as conn:
            conn.execute("UPDATE user_profiles SET persona_id = NULL WHERE persona_id = ?", (int(persona_id),))
            conn.execute("DELETE FROM personas WHERE id = ?", (int(persona_id),))
            conn.commit()

    def set_scope_persona(self, user_id: str, persona_id: Optional[int]):
        self.get_or_create_user_profile(user_id)
        with self._get_connection() as conn:
            conn.execute("UPDATE user_profiles SET persona_id = ? WHERE user_id = ?",
                         (None if persona_id is None else int(persona_id), str(user_id)))
            conn.commit()

    def resolve_persona(self, user_id: str) -> Optional[Dict[str, Any]]:
        """返回该作用域绑定的自定义人设；未绑定则返回 None（使用全局人设）。"""
        with self._get_connection() as conn:
            row = conn.execute("SELECT persona_id FROM user_profiles WHERE user_id = ?",
                               (str(user_id),)).fetchone()
        if not row or row["persona_id"] is None:
            return None
        return self.get_persona(row["persona_id"])

    # ------------------------------------------------------------------ 用户特化画像 (User-Aware)
    def get_or_create_user_profile(self, user_id: str, nickname: str = "") -> Dict[str, Any]:
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM user_profiles WHERE user_id = ?", (str(user_id),))
            row = cursor.fetchone()
            if row:
                cursor.execute("""
                UPDATE user_profiles SET interact_count = interact_count + 1, last_seen = ?
                WHERE user_id = ?
                """, (time.time(), str(user_id)))
                conn.commit()
                return dict(row)
            else:
                cursor.execute("""
                INSERT INTO user_profiles (user_id, nickname, relationship, specific_style, custom_notes, interact_count, last_seen)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                """, (str(user_id), nickname, "初识的新朋友", "", "", time.time()))
                conn.commit()
                cursor.execute("SELECT * FROM user_profiles WHERE user_id = ?", (str(user_id),))
                return dict(cursor.fetchone())

    def update_user_profile(self, user_id: str, relationship: Optional[str] = None,
                            specific_style: Optional[str] = None, custom_notes: Optional[str] = None,
                            nickname: Optional[str] = None):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            fields = []
            values = []
            for name, value in (("relationship", relationship), ("specific_style", specific_style),
                                ("custom_notes", custom_notes), ("nickname", nickname)):
                if value is not None:
                    fields.append(f"{name} = ?")
                    values.append(value)

            if fields:
                values.append(str(user_id))
                cursor.execute(f"UPDATE user_profiles SET {', '.join(fields)} WHERE user_id = ?", tuple(values))
                conn.commit()

    def get_user_style(self, user_id: str) -> str:
        with self._get_connection() as conn:
            row = conn.execute("SELECT specific_style FROM user_profiles WHERE user_id = ?",
                               (str(user_id),)).fetchone()
            style = (row["specific_style"] or "") if row else ""
            return "" if style == "礼貌、亲切、探索对方的喜好" else style

    def get_relationship(self, user_id: str) -> str:
        with self._get_connection() as conn:
            row = conn.execute("SELECT relationship FROM user_profiles WHERE user_id = ?",
                               (str(user_id),)).fetchone()
        return (row["relationship"] or "朋友") if row else "朋友"

    # ------------------------------------------------------------------ 记忆存取
    def add_memory(self, user_id: str, source: str, role: str, content: str, importance: int = 1):
        with self._get_connection() as conn:
            row = conn.execute("""
            INSERT INTO memories (user_id, source, role, content, importance, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """, (str(user_id), source, role, content, importance, time.time()))
            return row.lastrowid

    def update_long_term_memory(self, user_id: str, summary: str, *, expected_notes: Optional[str] = None):
        """将高权重信息更新至长期偏好库（replace 语义，带并发校验）"""
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR IGNORE INTO user_profiles (user_id, custom_notes, last_seen)
                VALUES (?, '', ?)
            """, (str(user_id), time.time()))
            current = cursor.execute(
                "SELECT custom_notes FROM user_profiles WHERE user_id = ?", (str(user_id),)
            ).fetchone()["custom_notes"] or ""
            if expected_notes is not None:
                if current != expected_notes:
                    return False
                updated = summary.strip()
            else:
                entry = "- " + summary.strip()
                if not summary.strip() or entry in current.splitlines():
                    return True
                updated = (current + "\n" + entry).strip()
            cursor.execute("UPDATE user_profiles SET custom_notes = ? WHERE user_id = ?",
                           (updated, str(user_id)))
            return True

    def replace_memory_notes(self, user_id: str, summary: str) -> bool:
        """主人级直接改写：不做过滤，整段替换该位置的记忆库。"""
        self.get_or_create_user_profile(user_id)
        with self._get_connection() as conn:
            conn.execute("UPDATE user_profiles SET custom_notes = ?, last_seen = ? WHERE user_id = ?",
                         (summary.strip(), time.time(), str(user_id)))
            conn.commit()
        return True

    def get_memory_notes(self, user_id: str) -> str:
        """Read raw notes, including an empty value, for conflict-safe updates."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT custom_notes FROM user_profiles WHERE user_id = ?",
                               (str(user_id),)).fetchone()
            return (row["custom_notes"] or "") if row else ""

    def clear_memory_notes(self, user_id: str) -> int:
        """清空该位置的记忆条目，返回清掉的条目数。"""
        current = self.get_memory_notes(user_id)
        entries = [line for line in current.splitlines() if line.strip()]
        self.replace_memory_notes(user_id, "")
        return len(entries)

    def clear_memories(self, user_id: str) -> int:
        """删除该位置的对话记忆行（memories 表），返回删除条数。"""
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM memories WHERE user_id = ?", (str(user_id),))
            conn.execute("DELETE FROM conversation_threads WHERE scope = ?", (str(user_id),))
            conn.commit()
            return cursor.rowcount or 0

    def get_core_memories(self, user_id: str) -> str:
        """获取长期权重记忆（用户画像中的精简摘要）"""
        with self._get_connection() as conn:
            row = conn.execute("SELECT custom_notes FROM user_profiles WHERE user_id = ?",
                               (str(user_id),)).fetchone()
            return row["custom_notes"] if row and row["custom_notes"] else "尚未建立深度认知。"

    def get_recent_memories(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute("""
            SELECT * FROM memories
            WHERE user_id = ? AND source = 'qq' AND role IN ('user', 'assistant')
            ORDER BY id DESC LIMIT ?
            """, (str(user_id), limit)).fetchall()
            return [dict(r) for r in reversed(rows)]

    # ------------------------------------------------------------------ 群聊滚动上下文
    def add_group_message(self, group_id: str, user_id: str, nickname: str, role: str,
                          content: str, keep: int = 400, *, message_id: Optional[str] = None):
        gid = str(group_id)
        with self._get_connection() as conn:
            row = conn.execute("""
            INSERT OR IGNORE INTO group_history (group_id, user_id, nickname, role, content, timestamp, message_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (gid, str(user_id), nickname or "", role, content, time.time(), message_id))
            if not row.rowcount:
                return False
            conn.execute("""
            DELETE FROM group_history WHERE group_id = ? AND id < (
                SELECT id FROM group_history WHERE group_id = ? ORDER BY id DESC LIMIT 1 OFFSET ?
            )
            """, (gid, gid, max(1, keep) - 1))
            return True

    def find_group_message(self, group_id: str, message_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute("""
                SELECT user_id, nickname, role, content FROM group_history
                WHERE group_id = ? AND message_id = ?
            """, (group_id, message_id)).fetchone()
            return dict(row) if row else None

    def has_memory(self, scope: str, memory_id: int) -> bool:
        with self._get_connection() as conn:
            return conn.execute("SELECT 1 FROM memories WHERE user_id = ? AND id = ?",
                                (scope, memory_id)).fetchone() is not None

    def active_threads(self, scope: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT id, topic, detail, last_mentioned_at FROM conversation_threads
                WHERE scope = ? AND closed_at IS NULL AND expires_at > ?
                ORDER BY created_at DESC LIMIT 12
            """, (scope, time.time()))
            return [dict(row) for row in rows]

    def save_thread(self, scope: str, topic: str, detail: str, message_id: Optional[str],
                    source_row_id: int):
        now = time.time()
        with self._get_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            latest = conn.execute("""
                SELECT timestamp FROM memories WHERE user_id = ? AND id = ? AND role = 'user'
            """, (scope, source_row_id)).fetchone()
            if not latest:
                return
            closed = conn.execute("""SELECT MAX(closed_at) FROM conversation_threads
                WHERE scope = ? AND topic = ?""", (scope, topic)).fetchone()[0]
            if closed is not None and latest["timestamp"] <= closed:
                return  # 已完成事项的旧提取任务不得重新开启它。
            conn.execute("DELETE FROM conversation_threads WHERE scope = ? AND expires_at <= ?", (scope, now))
            conn.execute("""
                INSERT INTO conversation_threads(scope, topic, detail, source_message_id, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope, topic) WHERE closed_at IS NULL DO NOTHING
            """, (scope, topic, detail, message_id, now, now + 30 * 86400))
            conn.execute("""
                DELETE FROM conversation_threads WHERE scope = ? AND id NOT IN (
                    SELECT id FROM conversation_threads WHERE scope = ? ORDER BY id DESC LIMIT 24
                )
            """, (scope, scope))

    def close_thread(self, scope: str, thread_id: int, source_row_id: int):
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE conversation_threads SET closed_at = ?
                WHERE scope = ? AND id = ? AND closed_at IS NULL
                  AND EXISTS (SELECT 1 FROM memories WHERE user_id = ? AND id = ? AND role = 'user')
            """, (time.time(), scope, thread_id, scope, source_row_id))

    def mark_thread_mentioned(self, scope: str, thread_id: int):
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE conversation_threads SET last_mentioned_at = ?
                WHERE scope = ? AND id = ? AND closed_at IS NULL
            """, (time.time(), scope, thread_id))

    def get_group_context(self, group_id: str, limit: int = 12) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute("""
            SELECT * FROM group_history WHERE group_id = ? ORDER BY id DESC LIMIT ?
            """, (str(group_id), int(limit))).fetchall()
            return [dict(r) for r in reversed(rows)]

    def get_group_history(self, group_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """控制台查看用：与 get_group_context 相同，保留旧命名。"""
        return self.get_group_context(group_id, limit)

    # ------------------------------------------------------------------ 自动成长
    def add_growth_note(self, content: str, scope: str = "global", source: str = "reflection") -> int:
        text = (content or "").strip()
        if not text:
            return 0
        with self._get_connection() as conn:
            # 去重：同样的条目不再重复写入
            exists = conn.execute("SELECT 1 FROM growth_notes WHERE scope = ? AND content = ?",
                                  (scope, text)).fetchone()
            if exists:
                return 0
            cursor = conn.execute("""
            INSERT INTO growth_notes (scope, content, source, created_at) VALUES (?, ?, ?, ?)
            """, (scope, text, source, time.time()))
            conn.commit()
            return int(cursor.lastrowid)

    def get_growth_notes(self, scope: str = "global", limit: int = 8) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute("""
            SELECT * FROM growth_notes WHERE scope = ? ORDER BY id DESC LIMIT ?
            """, (scope, int(limit))).fetchall()
            return [dict(r) for r in rows]

    def growth_text(self, scope: str = "global", limit: int = 8) -> str:
        notes = self.get_growth_notes(scope, limit)
        if not notes:
            return ""
        return "\n".join(f"- {n['content']}" for n in reversed(notes))

    # ------------------------------------------------------------------ 统计
    def recent_all_memories(self, limit: int = 30) -> List[Dict[str, Any]]:
        """跨作用域取最近的对话，供自动成长做阶段性反思。"""
        with self._get_connection() as conn:
            rows = conn.execute("""
            SELECT role, content FROM memories
            WHERE source = 'qq' AND role IN ('user', 'assistant')
            ORDER BY id DESC LIMIT ?
            """, (int(limit),)).fetchall()
            return [dict(r) for r in reversed(rows)]
    def stats(self) -> Dict[str, Any]:
        with self._get_connection() as conn:
            def count(sql, params=()):
                return conn.execute(sql, params).fetchone()[0]

            return {
                "memories": count("SELECT COUNT(*) FROM memories"),
                "profiles": count("SELECT COUNT(*) FROM user_profiles"),
                "personas": count("SELECT COUNT(*) FROM personas"),
                "growth": count("SELECT COUNT(*) FROM growth_notes"),
                "group_messages": count("SELECT COUNT(*) FROM group_history"),
                "groups": count("SELECT COUNT(DISTINCT group_id) FROM group_history"),
            }

# 单例实例
db = DatabaseManager()

# 群内学习库：旁路采集，JSON 持久化；配置项从 system_config 读取
from learning import LearningStore  # noqa: E402  (放在 db 之后，避免循环导入)

learning = LearningStore(
    os.path.join(DATA_DIR, "learned_slang.json"),
    config_getter=lambda key, default=None: db.get_config(key, default),
)

# 表情包仓库：采集/理解/发送
from memes import MemeStore  # noqa: E402

memes = MemeStore(
    os.path.join(DATA_DIR, "memes"),
    config_getter=lambda key, default=None: db.get_config(key, default),
)

