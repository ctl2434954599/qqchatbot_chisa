from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from dashboard import DASHBOARD_HTML
from database import db, learning, memes
from qq_adapter.adapter import qq_adapter


@asynccontextmanager
async def lifespan(app):
    try:
        async with qq_adapter.serve():
            yield
    finally:
        await qq_adapter.shutdown()


import logging
import re
import sys

# 统一日志：INFO 级别 + 行缓冲，保证 journalctl 能实时看到
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, ValueError):
    pass
app = FastAPI(title="QQ 机器人", lifespan=lifespan)


# --- 请求数据结构 ---
class ApiConfigRequest(BaseModel):
    base_url: str
    api_key: str
    model: str


class PersonaUpdateRequest(BaseModel):
    bot_name: Optional[str] = None
    base_identity: Optional[str] = None
    base_tone: Optional[str] = None
    evolved_notes: Optional[str] = None


class UserProfileUpdateRequest(BaseModel):
    user_id: str
    relationship: Optional[str] = None
    specific_style: Optional[str] = None
    custom_notes: Optional[str] = None
    nickname: Optional[str] = None


class SendQQMessageRequest(BaseModel):
    target_type: str  # 'private' 或 'group'
    target_id: int    # user_id 或 group_id
    message: str


class GeneralConfigRequest(BaseModel):
    owner_qq: Optional[Union[str, List[str]]] = None
    owners: Optional[List[str]] = None
    primary_owner_name: Optional[str] = None
    name_keywords: Optional[List[str]] = None
    judge_model: Optional[str] = None
    group_reply_probability: Optional[float] = None
    group_question_reply: Optional[bool] = None
    growth_enabled: Optional[bool] = None
    growth_interval: Optional[int] = None
    group_context_limit: Optional[int] = None
    owner_directives: Optional[str] = None
    primary_owner: Optional[str] = None
    learning_enabled: Optional[bool] = None
    learning_min_repeats: Optional[int] = None
    search_api_url: Optional[str] = None
    search_api_key: Optional[str] = None


class PersonaRequest(BaseModel):
    name: str
    identity: str = ""
    tone: str = ""
    background: str = ""
    memory_file: str = ""


class PersonaAssignRequest(BaseModel):
    user_id: str
    persona_id: Optional[int] = None


class GrowthRequest(BaseModel):
    content: str
    scope: str = "global"


class ScopeSettingsRequest(BaseModel):
    reply_probability: Optional[float] = None
    rules: Optional[str] = None
    aliases: Optional[Dict[str, str]] = None


# --- 1. 模型 API 设置 ---
@app.get("/api/config")
async def get_config():
    """读取机器人模型配置（密钥做遮蔽）"""
    config = dict(db.get_api_config())
    key = config.get("api_key") or ""
    config["api_key_masked"] = (key[:6] + "…" + key[-4:]) if len(key) > 12 else "（未配置）"
    config.pop("api_key", None)
    return config


@app.post("/api/config")
async def update_config(req: ApiConfigRequest):
    """设置 API 凭据，自动同步给所有模块"""
    db.set_api_config(req.base_url, req.api_key, req.model)
    return {"status": "success", "message": "API 配置已同步更新"}


# --- 2. 运行时开关（主人、群聊概率、成长） ---
@app.get("/api/config/general")
async def get_general_config():
    return {
        "owner_qq": db.get_owner_qq(),
        "owners": db.get_owner_list(),
        "primary_owner": db.get_primary_owner(),
        "primary_owner_name": db.get_primary_owner_name(),
        "name_keywords": db.get_name_keywords(),
        "judge_model": str(db.get_config("judge_model", "") or ""),
        "group_reply_probability": db.get_group_reply_probability(),
        "group_question_reply": bool(db.get_config("group_question_reply", True)),
        "growth_enabled": bool(db.get_config("growth_enabled", True)),
        "growth_interval": int(db.get_config("growth_interval", 12) or 0),
        "growth_counter": int(db.get_config("growth_counter", 0) or 0),
        "group_context_limit": int(db.get_config("group_context_limit", 12) or 12),
        "owner_directives": db.get_config("owner_directives", ""),
    }


@app.post("/api/config/general")
async def update_general_config(req: GeneralConfigRequest):
    owners = None
    if req.owners is not None:
        owners = req.owners
    elif req.owner_qq is not None:
        owners = req.owner_qq if isinstance(req.owner_qq, list) else [req.owner_qq]
    if owners is not None:
        cleaned = []
        for value in owners:
            for item in re.split(r"[,，;；\s]+", str(value)):
                item = item.strip()
                if item and item not in cleaned:
                    cleaned.append(item)
        if cleaned:
            db.set_config("owner_qq", cleaned)
    if req.group_reply_probability is not None:
        db.set_config("group_reply_probability", min(max(req.group_reply_probability, 0.0), 1.0))
    if req.group_question_reply is not None:
        db.set_config("group_question_reply", bool(req.group_question_reply))
    if req.growth_enabled is not None:
        db.set_config("growth_enabled", bool(req.growth_enabled))
    if req.growth_interval is not None:
        db.set_config("growth_interval", max(0, int(req.growth_interval)))
    if req.group_context_limit is not None:
        db.set_config("group_context_limit", max(0, int(req.group_context_limit)))
    if req.owner_directives is not None:
        db.set_config("owner_directives", req.owner_directives)
    if req.primary_owner is not None:
        db.set_config("primary_owner", str(req.primary_owner).strip())
    if req.primary_owner_name is not None:
        db.set_config("primary_owner_name", str(req.primary_owner_name).strip() or "主人")
    if req.name_keywords is not None:
        cleaned_names = [str(item).strip() for item in req.name_keywords if str(item).strip()]
        db.set_config("name_keywords", cleaned_names)
    if req.judge_model is not None:
        db.set_config("judge_model", str(req.judge_model).strip())
    if req.learning_enabled is not None:
        db.set_config("learning_enabled", bool(req.learning_enabled))
    if req.learning_min_repeats is not None:
        db.set_config("learning_min_repeats", max(1, int(req.learning_min_repeats)))
    if req.search_api_url is not None:
        db.set_config("search_api_url", req.search_api_url.strip())
    if req.search_api_key is not None:
        db.set_config("search_api_key", req.search_api_key.strip())
    return {"status": "success", "data": await get_general_config()}


# --- 2.1 群内学习库 ---
@app.get("/api/learning")
async def get_learning():
    data = learning.stats()
    entries = sorted(learning.data["entries"].values(), key=lambda e: -float(e.get("weight", 0)))
    data["entries_sample"] = entries[:10]
    data["answers_sample"] = list(learning.data["answers"].values())[:5]
    return data


# --- 2.2 表情包 ---
@app.get("/api/memes")
async def get_memes():
    data = memes.stats()
    data["sample"] = sorted(memes.data["memes"].values(),
                            key=lambda m: -int(m.get("count", 1)))[:10]
    return data


# --- 3. 全局人设 ---
@app.get("/api/persona/global")
async def get_global_persona():
    return db.get_global_persona()


@app.post("/api/persona/global")
async def update_global_persona(req: PersonaUpdateRequest):
    db.update_global_persona(req.bot_name, req.base_identity, req.base_tone, req.evolved_notes)
    return {"status": "success", "data": db.get_global_persona()}


@app.get("/api/persona/user/{user_id}")
async def get_user_profile(user_id: str):
    return db.get_or_create_user_profile(user_id)


@app.post("/api/persona/user")
async def update_user_profile(req: UserProfileUpdateRequest):
    db.update_user_profile(req.user_id, req.relationship, req.specific_style,
                           req.custom_notes, req.nickname)
    return {"status": "success", "data": db.get_or_create_user_profile(req.user_id)}


# --- 4. 独立人设库 ---
@app.get("/api/personas")
async def list_personas():
    return db.list_personas()


@app.post("/api/personas")
async def create_persona(req: PersonaRequest):
    persona_id = db.create_persona(req.name, req.identity, req.tone, req.background, req.memory_file)
    return {"status": "success", "persona_id": persona_id}


@app.post("/api/personas/{persona_id}")
async def update_persona(persona_id: int, req: PersonaRequest):
    db.update_persona(persona_id, name=req.name, identity=req.identity, tone=req.tone,
                      background=req.background, memory_file=req.memory_file)
    return {"status": "success", "data": db.get_persona(persona_id)}


@app.delete("/api/personas/{persona_id}")
async def delete_persona(persona_id: int):
    db.delete_persona(persona_id)
    return {"status": "success"}


@app.post("/api/personas/assign")
async def assign_persona(req: PersonaAssignRequest):
    db.set_scope_persona(req.user_id, req.persona_id)
    return {"status": "success", "data": db.resolve_persona(req.user_id) or {"persona_id": None}}


# --- 5. 成长笔记 ---
@app.get("/api/growth")
async def list_growth(limit: int = 20):
    return db.get_growth_notes("global", limit)


@app.post("/api/growth")
async def add_growth(req: GrowthRequest):
    note_id = db.add_growth_note(req.content, scope=req.scope, source="manual")
    return {"status": "success", "id": note_id}


# --- 6. 记忆与群聊上下文 ---
@app.get("/api/memory/recent/{user_id}")
async def get_recent_memory(user_id: str, limit: int = 15):
    return db.get_recent_memories(user_id, limit)


@app.get("/api/group/{group_id}/context")
async def get_group_context(group_id: str, limit: int = 20):
    return db.get_group_history(group_id, limit)


@app.get("/api/stats")
async def get_stats():
    return db.stats()


@app.get("/api/scope/{scope}/settings")
async def get_scope_settings(scope: str):
    parts = scope.split(":")
    group_id = parts[2] if len(parts) >= 3 and parts[0] == "qq" and parts[1] == "group" else None
    return {
        "scope": scope,
        "reply_probability": db.get_scope_setting(scope, "reply_probability", None),
        "effective_probability": db.get_group_reply_probability(group_id),
        "rules": db.get_scope_rules(scope),
        "aliases": db.get_scope_aliases(scope),
    }


@app.post("/api/scope/{scope}/settings")
async def update_scope_settings(scope: str, req: ScopeSettingsRequest):
    if req.reply_probability is not None:
        db.set_scope_setting(scope, "reply_probability", min(max(req.reply_probability, 0.0), 1.0))
    if req.rules is not None:
        db.set_scope_setting(scope, "rules", req.rules.strip())
    if req.aliases is not None:
        db.set_scope_setting(scope, "aliases", req.aliases)
    return await get_scope_settings(scope)


# --- 7. 运行状态（QQ 是否在线） ---
@app.get("/api/status")
async def get_status():
    """一眼看机器人是否真的在服务：QQ 客户端有没有连上。"""
    return {
        "qq_connected": qq_adapter.active_connection is not None,
        "owner_qq": db.get_owner_qq(),
        "owners": db.get_owner_list(),
        "group_reply_probability": db.get_group_reply_probability(),
        "multiturn": {
            "enabled": bool(db.get_config("multiturn_enabled", True)),
            "max_lines": int(db.get_config("multiturn_max_lines", 3) or 3),
            "gap_ms": [int(db.get_config("multiturn_min_gap_ms", 600) or 600),
                       int(db.get_config("multiturn_max_gap_ms", 1200) or 1200)],
        },
        "stats": db.stats(),
    }


# --- 8. QQ 主动发消息接口 ---
@app.post("/api/qq/send")
async def send_qq_msg(req: SendQQMessageRequest):
    if req.target_type == "private":
        sent = await qq_adapter.send_private_msg(req.target_id, req.message)
    else:
        sent = await qq_adapter.send_group_msg(req.target_id, req.message)
    if not sent:
        raise HTTPException(status_code=502, detail="QQ 未确认发送结果")
    return {"status": "success", "message": "QQ 已确认发送"}


# --- 8. Web 控制台 ---
@app.get("/", response_class=HTMLResponse)
async def web_dashboard():
    return DASHBOARD_HTML


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
