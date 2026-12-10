"""表情包仓库：采集、理解、分类、挑选（2026-12-01 新增）。

流程：
1. 群里有图片消息 → 下载 → 按内容 hash 去重 → 计数（频率）
2. 同一张图出现达到阈值（默认 2 次）→ 调视觉模型描述内容
   → 再让判断模型按固定标签集做初步分类（结合出现时的上下文文字）
3. 发送时：按当前上下文推断标签 → 挑选标签最匹配、且不太久没发的表情包

数据：
  data/memes/<sha1>.<ext>       图片文件
  data/memes/index.json         索引
"""
import hashlib
import json
import logging
import os
import random
import re
import time
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger("Memes")

TAGS = ["无语", "笑", "生气", "疑惑", "赞同", "尴尬", "招呼", "卖萌", "嘲讽", "震惊"]
MAX_BYTES = 3 * 1024 * 1024
MAX_MEMES = 300
URL_TIMEOUT = 10
ANALYZE_BASE_DELAY = 300        # 失败后首次重试延迟（秒）
ANALYZE_MAX_DELAY = 6 * 3600    # 退避上限
PREVIEW_MAX_PX = 768            # 分析用缩略图长边
PREVIEW_MAX_BYTES = 800 * 1024  # 分析用缩略图字节上限

# 上下文 → 标签 的关键词表
TAG_HINTS = {
    "无语": ("无语", "服了", "罢了", "摆烂", "麻了", "算了", "随便"),
    "笑": ("哈哈", "笑死", "逗", "乐", "草", "乐死", "绷"),
    "生气": ("气死", "生气", "烦", "滚", "别烦", "火大"),
    "疑惑": ("为什么", "什么", "怎么", "？", "?", "不懂", "啥"),
    "赞同": ("确实", "同意", "支持", "对", "有道理", "正确"),
    "尴尬": ("尴尬", "汗", "额", "这…", "这...", "无语凝噎"),
    "招呼": ("你好", "在吗", "早", "晚上好", "拜拜", "晚安"),
    "卖萌": ("可爱", "萌", "贴贴", "抱抱", "喜欢"),
    "嘲讽": ("就这", "菜", "拉", "呵呵", "笑你"),
    "震惊": ("卧槽", "真的假的", "震惊", "离谱", "不可能"),
}


def _now() -> float:
    return time.time()


def _clean(text: str) -> str:
    return re.sub(r"\[CQ:[^\]]*\]", "", text or "").strip()


class MemeStore:
    def __init__(self, directory: str, config_getter=None):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self.config_getter = config_getter or (lambda key, default=None: default)
        self._lock = threading.RLock()
        # 发送冷却：按会话记录 (meme_id, 时间戳)，避免同一张反复发
        self._recent: Dict[str, List[tuple]] = {}
        self.data: Dict[str, Any] = {"memes": {}}
        self._load()

    def _cfg_int(self, key: str, default: int) -> int:
        try:
            return int(self.config_getter(key, default) or default)
        except (TypeError, ValueError):
            return default

    def enabled(self) -> bool:
        return bool(self.config_getter("memes_enabled", True))

    # ------------------------------------------------------------ 持久化
    def _load(self) -> None:
        with self._lock:
            try:
                if self.index_path.exists():
                    raw = json.loads(self.index_path.read_text(encoding="utf-8"))
                    if isinstance(raw.get("memes"), dict):
                        self.data = raw
            except (OSError, ValueError) as error:
                logger.warning("表情包索引读取失败: %s", type(error).__name__)

    def _save(self) -> None:
        with self._lock:
            try:
                tmp = self.index_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, self.index_path)
            except OSError as error:
                logger.warning("表情包索引写入失败: %s", type(error).__name__)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            memes = {key: dict(m) for key, m in self.data["memes"].items()}
        return {
            "enabled": self.enabled(),
            "total": len(memes),
            "analyzed": sum(1 for m in memes.values() if m.get("tags")),
            "described": sum(1 for m in memes.values() if m.get("description")),
            "pending": sum(1 for m in memes.values() if not m.get("tags")),
            "unanalyzable": sum(1 for m in memes.values() if m.get("unanalyzable")),
            "by_tag": {tag: sum(1 for m in memes.values() if tag in (m.get("tags") or []))
                       for tag in TAGS},
        }

    # ------------------------------------------------------------ 采集
    def collect(self, url: str, group_id: str, context: str) -> Optional[Dict[str, Any]]:
        """下载并登记一张图；同一内容按 hash 去重、累加频率。"""
        if not self.enabled() or not url or not url.startswith("http"):
            return None
        content = bytearray()
        try:
            deadline = time.monotonic() + URL_TIMEOUT
            with requests.get(url, timeout=(3, 3), stream=True) as response:
                response.raise_for_status()
                if int(response.headers.get("Content-Length") or 0) > MAX_BYTES:
                    return None
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if len(content) + len(chunk) > MAX_BYTES or time.monotonic() > deadline:
                        return None
                    content.extend(chunk)
        except (requests.RequestException, ValueError) as error:
            logger.warning("表情包下载失败: %s", type(error).__name__)
            return None
        if len(content) < 512:
            return None
        kind = self._sniff(content)
        if not kind:
            return None
        if kind in ("gif", "webp"):
            # 视觉模型不收 GIF/WebP（实测 415），转首帧 PNG；转不了就标记为不可分析
            converted = self._to_png(content)
            if converted:
                content = converted
                kind = "png"
            else:
                kind = kind
        digest = hashlib.sha1(content).hexdigest()
        with self._lock:
            entry = self.data["memes"].get(digest)
            if entry:
                entry["count"] = int(entry.get("count", 1)) + 1
                entry["last"] = _now()
                if context and len(entry.get("contexts", [])) < 5:
                    entry.setdefault("contexts", []).append(_clean(context)[:40])
            else:
                if len(self.data["memes"]) >= MAX_MEMES:
                    self._evict_oldest()
                filename = f"{digest}.{kind}"
                (self.dir / filename).write_bytes(content)
                entry = {
                    "id": digest, "file": filename, "count": 1,
                    "first": _now(), "last": _now(), "group": str(group_id),
                    "contexts": [_clean(context)[:40]] if context else [],
                    "description": "", "tags": [], "analyzed": False,
                    "described": False, "analyze_fail": 0, "next_attempt_at": 0,
                }
                self.data["memes"][digest] = entry
            self._save()
            return entry

    @staticmethod
    def _to_png(raw: bytes) -> bytes:
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(raw)) as img:
                frame = img.convert("RGBA" if img.mode in ("RGBA", "P") else "RGB")
                out = io.BytesIO()
                frame.save(out, format="PNG")
                return out.getvalue()
        except Exception:
            return b""


    @staticmethod
    def _sniff(content: bytes) -> str:
        if content.startswith(b"\x89PNG"):
            return "png"
        if content.startswith(b"\xff\xd8"):
            return "jpg"
        if content.startswith(b"GIF8"):
            return "gif"
        if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
            return "webp"
        return ""

    def _evict_oldest(self) -> None:
        memes = self.data["memes"]
        oldest = sorted(memes.items(), key=lambda kv: kv[1].get("last", 0))[:10]
        for key, entry in oldest:
            path = self.dir / entry.get("file", "")
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
            memes.pop(key, None)

    # ------------------------------------------------------------ 理解与分类
    def _schedule_retry(self, entry: Dict[str, Any], permanent: bool = False) -> None:
        """失败记录：永久错误（解码失败）才隔离，其它按指数退避重排。"""
        with self._lock:
            stored = self.data["memes"].get(entry.get("id"))
            if not stored:
                return
            stored["analyze_fail"] = int(stored.get("analyze_fail", 0)) + 1
            if permanent:
                stored["unanalyzable"] = True
                stored["next_attempt_at"] = 0
            else:
                fails = min(stored["analyze_fail"], 5)
                stored["next_attempt_at"] = _now() + min(
                    ANALYZE_MAX_DELAY, ANALYZE_BASE_DELAY * (2 ** max(0, fails - 1)))
            entry.update(stored)
            self._save()

    @staticmethod
    def _permanent_error(error: Exception) -> bool:
        text = f"{type(error).__name__} {error}".lower()
        markers = ("415", "unsupported media", "cannot identify", "unidentifiedimage",
                   "truncated", "image file is truncated")
        return any(marker in text for marker in markers)

    def pending_analysis(self, limit: int = 5) -> List[Dict[str, Any]]:
        threshold = max(1, self._cfg_int("meme_min_count", 1))
        now = _now()
        with self._lock:
            out = [dict(m) for m in self.data["memes"].values()
                   if not m.get("tags") and not m.get("unanalyzable")
                   and int(m.get("next_attempt_at", 0) or 0) <= now
                   and int(m.get("count", 1)) >= threshold]
        out.sort(key=lambda m: (int(m.get("analyze_fail", 0)),
                                int(m.get("next_attempt_at", 0)),
                                -int(m.get("count", 1))))
        return out[:limit]

    def preview_path(self, entry: Dict[str, Any]) -> Path:
        return self.dir / f"{entry.get('id', '')}.preview.png"

    def _preview_bytes(self, entry: Dict[str, Any]) -> bytes:
        """分析用缩略图：限制长边与字节，缓存到磁盘；原图保留用于发送。"""
        cache = self.preview_path(entry)
        try:
            if cache.exists() and cache.stat().st_size > 0:
                return cache.read_bytes()
        except OSError:
            pass
        raw = b""
        try:
            raw = (self.dir / entry.get("file", "")).read_bytes()
        except OSError:
            return b""
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(raw)) as img:
                img = img.convert("RGB")
                img.thumbnail((PREVIEW_MAX_PX, PREVIEW_MAX_PX))
                out = io.BytesIO()
                img.save(out, format="PNG", optimize=True)
                data = out.getvalue()
            if len(data) > PREVIEW_MAX_BYTES:
                # 太大再压成 JPEG
                with Image.open(io.BytesIO(data)) as img:
                    out = io.BytesIO()
                    img.save(out, format="JPEG", quality=80)
                    data = out.getvalue()
            if len(data) > PREVIEW_MAX_BYTES:
                return b""
            try:
                cache.write_bytes(data)
            except OSError:
                pass
            return data
        except Exception:
            return b""

    def data_url(self, entry: Dict[str, Any]) -> str:
        data = self._preview_bytes(entry)
        if not data:
            return ""
        import base64
        return "data:image/png;base64," + base64.b64encode(data).decode()

    def apply_analysis(self, meme_id: str, description: str, tags: List[str]) -> None:
        with self._lock:
            entry = self.data["memes"].get(meme_id)
            if not entry:
                return
            entry["description"] = (description or "").strip()[:120]
            entry["described"] = True
            cleaned = [t for t in (tags or []) if t in TAGS][:4]
            entry["tags"] = cleaned
            entry["analyzed"] = bool(cleaned)
            entry["analyzed_at"] = _now()
            entry["analyze_fail"] = 0
            entry["next_attempt_at"] = 0
            self._save()

    def analyze_with(self, vision_fn, classify_fn, limit: int = 5) -> int:
        """视觉描述 + 标签分类；两态分离：描述成功即缓存，只重试失败的步骤。

        - 解码失败（415/坏图）→ 永久隔离
        - 网络/接口错误 → 指数退避后重试，不永久丢弃
        - 描述成功但标不上标签 → 保留描述，下轮只重试分类
        """
        done = 0
        for entry in self.pending_analysis(limit):
            data_url = self.data_url(entry)
            if not data_url:
                self._schedule_retry(entry, permanent=True)
                continue
            context = "；".join((entry.get("contexts") or [])[:2])
            description = str(entry.get("description") or "").strip()
            if not description:
                try:
                    description = vision_fn(data_url, context)
                except Exception as error:
                    self._schedule_retry(entry, permanent=self._permanent_error(error))
                    continue
            if not description:
                self._schedule_retry(entry)
                continue
            tags: List[str] = []
            try:
                raw = classify_fn(description, context)
                tags = self.parse_tags(raw)
            except Exception:
                tags = []
            if not tags:
                tags = self.tags_for(context)
            if not tags:
                # 描述有了但标不上：缓存描述，下轮只重试分类
                with self._lock:
                    stored = self.data["memes"].get(entry["id"])
                    if stored:
                        stored["description"] = description[:120]
                        stored["described"] = True
                self._schedule_retry(entry)
                continue
            self.apply_analysis(entry["id"], description, tags)
            done += 1
        return done

    @staticmethod
    def parse_tags(text: str) -> List[str]:
        content = (text or "").strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0]
        try:
            data = json.loads(content)
        except ValueError:
            start, end = content.find("["), content.rfind("]")
            if start < 0 or end <= start:
                return []
            try:
                data = json.loads(content[start:end + 1])
            except ValueError:
                return []
        if isinstance(data, dict):
            data = data.get("tags") or []
        return [str(t) for t in data if str(t) in TAGS]

    # ------------------------------------------------------------ 挑选
    @staticmethod
    def tags_for(text: str) -> List[str]:
        cleaned = _clean(text)
        hits = []
        for tag, words in TAG_HINTS.items():
            if any(word in cleaned for word in words):
                hits.append(tag)
        return hits

    def pick(self, context: str, rng: Optional[random.Random] = None,
             *, require_match: bool = False,
             session: str = "", exclude=()) -> Optional[Dict[str, Any]]:
        """按上下文标签挑一张；同会话冷却期内的图降权，全冷却时挑最久没发的。"""
        if not self.enabled():
            return None
        with self._lock:
            candidates = [dict(m) for m in self.data["memes"].values()
                          if m.get("analyzed") and not m.get("unanalyzable") and m.get("id") not in exclude]
            recent = list(self._recent.get(session or "", []))
        if not candidates:
            return None
        rng = rng or random
        now = _now()
        try:
            cooldown = float(self.config_getter("meme_cooldown_seconds", 900) or 900)
        except (TypeError, ValueError):
            cooldown = 900.0
        last_sent: Dict[str, float] = {}
        for meme_id, stamp in recent:
            last_sent[meme_id] = max(last_sent.get(meme_id, 0.0), float(stamp))
        want = set(self.tags_for(context))
        scored = []
        for meme in candidates:
            tags = set(meme.get("tags") or [])
            overlap = len(want & tags)
            if require_match and not overlap:
                continue
            score = overlap * 4 + min(int(meme.get("count", 1)), 10) * 0.3
            if want and overlap == 0:
                score -= 2
            last = last_sent.get(meme["id"], 0.0)
            age = now - last if last else 86400 * 2
            if last and age < cooldown:
                score -= 3.0 * (1.0 - age / cooldown)   # 冷却中重罚
            score += min(age / 86400, 1.0) * 0.5        # 越久没发越容易被选
            scored.append((score, meme, last))
        if not scored:
            return None
        available = [item for item in scored if (not item[2]) or (now - item[2] >= cooldown)]
        pool = available or sorted(scored, key=lambda item: item[2])[:3]
        top_score = max(item[0] for item in pool)
        top = [meme for score, meme, _ in pool if score >= top_score - 0.01]
        return dict(rng.choice(top or [pool[0][1]]))

    def cq_image(self, entry: Dict[str, Any]) -> str:
        path = (self.dir / entry.get("file", "")).resolve()
        return f"[CQ:image,file=file://{path}]"

    def mark_sent(self, entry: Dict[str, Any], session: str = "") -> None:
        with self._lock:
            meme = self.data["memes"].get(entry.get("id"))
            if meme:
                meme["sent"] = int(meme.get("sent", 0)) + 1
                meme["last_sent"] = _now()
                bucket = self._recent.setdefault(session or "", [])
                bucket.append((meme["id"], _now()))
                del bucket[:-20]
                self._save()
