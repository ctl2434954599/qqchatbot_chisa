"""可选的联网搜索：配置了 search_api_url 才启用，查不到就老实说不知道。

支持的协议（二选一，按 URL 判断）：
- Tavily 风格：POST {api_key, query} → {"results":[{"title","content"}]}
- Bing/Serper 风格：POST {q} + header X-API-KEY → {"organic":[{"title","snippet"}]}

没有配置时返回空字符串，调用方安静跳过。
"""
import json
import logging
import re
import time
import urllib.request
from typing import List

logger = logging.getLogger("Search")

_CACHE: dict = {}
_CACHE_TTL = 600


def needs_search(text: str) -> bool:
    text = (text or "").strip()
    if not text or text.startswith("/"):
        return False
    if re.search(r"帮我查|麻烦查|查一下|搜一下|搜一搜|查资料|给出来源", text):
        return True
    time_sensitive = re.search(r"天气|时事|汇率|报价|股价|实时|最新|新闻|公告|赛程|票价|政策", text)
    return bool(time_sensitive and re.search(r"[?？]|多少|哪里|如何|怎么|吗$|什么|今天|明天|现在|最新", text))


def search(query: str, db, limit: int = 3, timeout: float = 8.0) -> str:
    """返回可注入提示词的检索摘要；未配置/失败时返回空串。"""
    url = str(db.get_config("search_api_url", "") or "").strip()
    key = str(db.get_config("search_api_key", "") or "").strip()
    query = (query or "").strip()
    if not url or not key or len(query) < 2:
        return ""

    ck = (url, query.lower())
    cached = _CACHE.get(ck)
    if cached and time.time() - cached[0] < _CACHE_TTL:
        return cached[1]

    payload = {"query": query, "q": query, "api_key": key, "max_results": limit}
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-API-KEY": key,
                 "Authorization": f"Bearer {key}"},
        method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read(512 * 1024).decode(errors="replace"))
    except Exception as error:  # 网络/解析失败都不打扰用户
        logger.warning("搜索失败: %s", type(error).__name__)
        return ""

    if not isinstance(body, dict):
        return ""
    items: List[dict] = body.get("results") or body.get("organic") or body.get("data") or []
    if not isinstance(items, list):
        return ""
    lines = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("name") or "").strip()
        text = str(item.get("content") or item.get("snippet") or item.get("description") or "").strip()
        text = text.replace("\n", " ")[:180]
        if text:
            link = str(item.get("url") or item.get("link") or "").strip()
            source = f" ({link})" if link.startswith(("https://", "http://")) else ""
            lines.append(f"- {title}：{text}{source}" if title else f"- {text}{source}")
    if lines:
        logger.info("搜索命中 %d 条", len(lines))
    result = "\n".join(lines)
    if len(_CACHE) >= 256:
        _CACHE.clear()
    _CACHE[ck] = (time.time(), result)
    return result
