"""QQ 机器人的多轮发言：把一次回复拆成 2–3 条短消息，按节奏逐条发。

用户在 2026-11-29 选定：最多 3 段、节奏偏快（600–1200ms）。
后续调整：说话不再 @ 对方；学术/知识类长答案不拆，一次发完整长文。
"""
import random
import re

MIN_LINE = 3
MAX_LINE = 40
# 超过这个长度就当作"一段长文"整条发送，不再拆段（学术问题常见）
SINGLE_MESSAGE_CHARS = 90
DEFAULTS = {
    "multiturn_enabled": True,
    "multiturn_max_lines": 3,
    "multiturn_min_gap_ms": 600,
    "multiturn_max_gap_ms": 1200,
}


def split_reply(text: str, max_lines: int = 3) -> list:
    """按换行 / 句末标点 / 逗号切成最多 max_lines 段短句。

    长文（>SINGLE_MESSAGE_CHARS）或含多段换行时视为"需要完整说完的答案"，
    整条发送，避免学术内容被拆碎或被截断。
    """
    raw = (text or "").replace("\r", "").strip()
    if not raw:
        return []
    if len(raw) > SINGLE_MESSAGE_CHARS or "\n" in raw:
        return [raw]

    parts = [p.strip() for p in re.split(r"\n+", raw) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r"(?<=[。！？!?…；;])\s*", raw) if p.strip()]

    merged = []
    for part in parts:
        if merged and len(merged[-1]) < MIN_LINE:
            merged[-1] = merged[-1] + part
        else:
            merged.append(part)

    out = []
    for part in merged:
        if len(part) <= MAX_LINE:
            out.append(part)
            continue
        current = ""
        for piece in re.split(r"(?<=[，,、])", part):
            if current and len(current + piece) > MAX_LINE:
                out.append(current)
                current = piece
            else:
                current += piece
        if current:
            out.append(current)

    cleaned = [re.sub(r"^[-*·\d.\s]+", "", s).strip() for s in out]
    cleaned = [part for part in cleaned if part]
    limit = max(1, max_lines)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit - 1] + ["".join(cleaned[limit - 1:])]


def speech_settings(db) -> dict:
    settings = dict(DEFAULTS)
    for key in DEFAULTS:
        value = db.get_config(key, DEFAULTS[key])
        if value is not None:
            settings[key] = value
    try:
        settings["multiturn_max_lines"] = max(1, int(settings["multiturn_max_lines"]))
        settings["multiturn_min_gap_ms"] = max(0, int(settings["multiturn_min_gap_ms"]))
        settings["multiturn_max_gap_ms"] = max(
            settings["multiturn_min_gap_ms"], int(settings["multiturn_max_gap_ms"]))
    except (TypeError, ValueError):
        settings.update(DEFAULTS)
    return settings


def sentence_messages(text: str, limit: int = 12) -> list:
    """按句末或换行分条；保留短句、原标点、网址、数字与代码。超限合并尾部。"""
    raw = (text or '').replace('\r', '').strip()
    if not raw:
        return []
    if '```' in raw or re.search(r'^\s*\|.*\|\s*$', raw, re.M):
        return [raw]
    protected = [(m.start(), m.end()) for m in re.finditer(r'https?://[^\s。！？]+', raw)]
    parts, start, quotes = [], 0, []
    closing = {'“':'”', '「':'」', '『':'』', '‘':'’'}
    for i, char in enumerate(raw):
        if any(a <= i < b for a, b in protected):
            continue
        if char in closing:
            quotes.append(closing[char])
        elif quotes and char == quotes[-1]:
            quotes.pop()
        if quotes:
            continue
        boundary = char == '\n' or char in '。！？!?'
        if char in '”」』’' and i and raw[i-1] in '。！？!?':
            boundary = True
        if char == '.' and (i+1 == len(raw) or raw[i+1].isspace()) and i and not raw[i-1].isdigit():
            boundary = True
        if boundary and i+1 < len(raw) and raw[i+1] in '。！？!?”」』’':
            continue
        if boundary:
            part = raw[start:i+1].strip()
            if part:
                parts.append(part)
            start = i+1
    if raw[start:].strip():
        parts.append(raw[start:].strip())
    limit = max(1, limit)
    return parts if len(parts) <= limit else parts[:limit-1] + ['\n'.join(parts[limit-1:])]


def gap_seconds(settings: dict) -> float:
    low = settings["multiturn_min_gap_ms"] / 1000
    high = settings["multiturn_max_gap_ms"] / 1000
    return low + random.random() * max(0.0, high - low)
