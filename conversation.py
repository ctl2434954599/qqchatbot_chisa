"""角色示例检索和待续事项选择。"""
import json
import re
import time
from functools import lru_cache
from pathlib import Path

_SCENES = {
    "关心": r"好累|累死|难受|烦|搞砸|委屈|撑不住|想哭",
    "接梗": r"哈哈|笑死|绷|离谱|你真行|开玩笑",
    "安慰": r"别急|没事|别怕|慢慢|没关系",
    "夸赞": r"厉害|好棒|真好|好可爱|谢谢",
    "解答": r"为什么|怎么|如何|解释|什么是|什么意思|原理",
    "熟人": r"之前|上次|又来|还记得|老样子",
}


def terms(text):
    runs = re.findall(r"[\u4e00-\u9fff]+", text)
    return set(re.findall(r"[a-z0-9]+", text.lower())) | {
        run[i:i + 2] for run in runs for i in range(len(run) - 1)
    }


def scenes(text):
    return {name for name, pattern in _SCENES.items() if re.search(pattern, text)}


@lru_cache(maxsize=8)
def _load_examples(path, modified):
    examples = []
    seen = set()
    with open(path, encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
                question = row["question"].strip()
                answer = row["answer"].strip()
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            if not question or not answer or (question, answer) in seen:
                continue
            seen.add((question, answer))
            examples.append((question[:240], answer[:360], terms(question),
                             scenes(question + answer), row.get("origin")))
    return examples


def select_examples(path: Path, message: str, context: str = "", limit: int = 5):
    if not message:
        return []
    try:
        examples = _load_examples(path, path.stat().st_mtime_ns)
    except (OSError, UnicodeError):
        return []
    common = terms(message)
    nearby = terms(context[-800:])
    tags = scenes(message)
    ranked = []
    for question, answer, keys, types, origin in examples:
        score = 3 * len(keys & common) + len(keys & nearby) + 4 * len(tags & types)
        if origin in ("source", "editorial"):
            score *= 1.2
        if score:
            ranked.append((score, origin in ("source", "editorial"), question, answer))
    result = []
    answers = set()
    for _, _, question, answer in sorted(ranked, reverse=True):
        if answer not in answers:
            answers.add(answer)
            result.append({"对方": question, "角色": answer})
            if len(result) >= limit:
                break
    return result


def select_thread(threads, message):
    now = time.time()
    keys = terms(message) - {"今天", "明天", "昨天", "什么", "这个", "那个", "怎么样", "怎么", "最近"}
    candidates = [
        (len(terms(thread["topic"] + " " + thread["detail"]) & keys), thread)
        for thread in threads
        if now - (thread["last_mentioned_at"] or 0) >= 86400
    ]
    score, thread = max(candidates, key=lambda item: item[0], default=(0, None))
    return thread if score >= 2 or (thread and thread["topic"] in message) else None


class ReplyText(str):
    """仍可作为字符串使用，额外携带经校验的发送信息。"""
    def __new__(cls, text, follow_up_id=None, expression="", source_row_id=None):
        value = super().__new__(cls, text)
        value.follow_up_id = follow_up_id
        value.expression = expression
        value.source_row_id = source_row_id
        return value
