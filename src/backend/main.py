"""
HTTP-мост ассистента «Александра» (FastAPI).

Назначение:
- Раздаёт минималистичный интерфейс (src/ui/index.html).
- Принимает запросы чата, вызывает AlexandraRouter (открытые API без ключей).
- По возможности сохраняет обезличенную историю и память в Supabase через MemoryManager.
- Отдаёт манифест открытых API для панели интерфейса.
- Если Supabase не настроен, работает в локальном режиме без облачной записи.

Запуск:
    uvicorn src.backend.main:app --host 127.0.0.1 --port 8000 --reload
или:
    python src/backend/main.py
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

try:
    from .router import AlexandraRouter, BrainResponse
    from .memory_manager import MemoryManager, make_device_hash, sanitize_for_cloud
except ImportError:
    from router import AlexandraRouter, BrainResponse
    from memory_manager import MemoryManager, make_device_hash, sanitize_for_cloud

ROOT = Path(__file__).resolve().parents[2]
UI_PATH = ROOT / "src" / "ui" / "index.html"
MANIFEST_PATH = ROOT / "data" / "apis" / "manifest.json"
BRAIN_PATH = ROOT / "config" / "brain.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("alexandra.main")

app = FastAPI(
    title="Александра API",
    version="2.4.0",
    description="Локальный мост для минималистичного ассистента Александры.",
)

allowed_origins = os.environ.get("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins if o.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Инициализация ядра. Роутер работает всегда, память — если заданы ключи Supabase.
router = AlexandraRouter()
brain_cfg = json.loads(BRAIN_PATH.read_text(encoding="utf-8"))

memory: Optional[MemoryManager] = None
if os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY"):
    try:
        memory = MemoryManager()
        logger.info("Режим памяти: Supabase подключён (облачная обезличенная история).")
    except Exception as exc:
        logger.warning("Не удалось подключить Supabase (%s). Работаю в локальном режиме.", exc)
else:
    logger.info("Режим памяти: локальный (Supabase не настроен, история не пишется в облако).")


# ---------------------------------------------------------------------------
# Pydantic-модели
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    device_hash: Optional[str] = Field(default=None, description="Хэш устройства (без ПДн)")
    device_seed: Optional[str] = Field(default=None, description="Локальный seed для расчёта хэша")
    chat_id: Optional[str] = Field(default=None, description="ID текущего диалога")
    mode: str = Field(default="Чат", description="Чат / Поиск / Анализ")
    web_search: bool = Field(default=False)


class ChatResponse(BaseModel):
    chat_id: Optional[str]
    intent: str
    text: str
    tools_used: List[str]
    widget: Optional[str] = None
    privacy_note: str
    anonymized_log: Dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    message_id: Optional[str] = None
    device_hash: Optional[str] = None
    device_seed: Optional[str] = None
    rating: int = Field(..., ge=-1, le=1)
    correction_text: Optional[str] = None


def resolve_device_hash(device_hash: Optional[str], device_seed: Optional[str]) -> str:
    if device_hash and len(device_hash) >= 16:
        return device_hash[:64]
    if device_seed:
        return make_device_hash(device_seed)
    return make_device_hash("anonymous-local-device")


def infer_widget(intent: str, text: str) -> Optional[str]:
    if intent in ("weather", "forecast"):
        return "weather"
    if intent == "image_generation":
        return "image"
    if intent == "routing_and_poi" and any(w in text.lower() for w in ("ресторан", "кафе", "столик")):
        return "restaurant"
    return None


# ---------------------------------------------------------------------------
# Служебные и статические маршруты
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "assistant": brain_cfg.get("assistant", {}).get("name", "Александра"),
        "gender": brain_cfg.get("assistant", {}).get("gender", "female"),
        "version": app.version,
        "memory_mode": "supabase" if memory else "local",
        "privacy": "user_files_stay_on_device",
    }


@app.get("/")
async def serve_ui():
    if not UI_PATH.exists():
        raise HTTPException(status_code=404, detail="Интерфейс index.html не найден")
    return FileResponse(UI_PATH)


@app.get("/api/apis")
async def list_apis(q: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    apis = raw.get("apis", [])
    if q:
        ql = q.lower()
        apis = [
            a for a in apis
            if ql in str(a.get("name", "")).lower()
            or ql in str(a.get("category", "")).lower()
            or ql in str(a.get("id", "")).lower()
        ]
    return {"total": len(apis), "apis": apis}


# ---------------------------------------------------------------------------
# Чат и память
# ---------------------------------------------------------------------------

@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    device_hash = resolve_device_hash(req.device_hash, req.device_seed)
    user_context: Dict[str, Any] = {
        "mode": req.mode,
        "web_search": req.web_search,
        "device_hash": device_hash,
    }

    # Подтягиваем обезличенную память, если облако доступно
    if memory is not None:
        try:
            mem = await memory.get_memory(device_hash)
            user_context["memory"] = mem
        except Exception as exc:
            logger.warning("Не удалось прочитать agent_memory: %s", exc)

    # Вызов ядра Александры
    brain_resp: BrainResponse = await router.process_message(req.message, user_context=user_context)
    widget = infer_widget(brain_resp.intent, req.message)

    chat_id = req.chat_id
    assistant_msg_id: Optional[str] = None

    if memory is not None:
        try:
            if not chat_id:
                title = req.message[:34] + ("…" if len(req.message) > 34 else "")
                chat_id = await memory.create_chat(device_hash, title)

            await memory.append_message(
                chat_id=chat_id,
                role="user",
                text=req.message,
                intent=brain_resp.intent,
            )
            a_msg = await memory.append_message(
                chat_id=chat_id,
                role="assistant",
                text=brain_resp.text,
                intent=brain_resp.intent,
                tools_used=brain_resp.tools_used,
            )
            assistant_msg_id = a_msg.id

            await memory.enqueue_training_pair(
                source_message_id=assistant_msg_id,
                intent=brain_resp.intent,
                user_text=req.message,
                assistant_text=brain_resp.text,
            )
        except Exception as exc:
            logger.warning("Ошибка записи в Supabase: %s", exc)

    return ChatResponse(
        chat_id=chat_id,
        intent=brain_resp.intent,
        text=brain_resp.text,
        tools_used=brain_resp.tools_used,
        widget=widget,
        privacy_note=brain_resp.privacy_note,
        anonymized_log={
            **brain_resp.anonymized_log,
            "assistant_message_id": assistant_msg_id,
            "mode": req.mode,
            "web_search": req.web_search,
        },
    )


@app.get("/api/chats")
async def list_chats(
    device_hash: Optional[str] = None,
    device_seed: Optional[str] = None,
) -> Dict[str, Any]:
    if memory is None:
        return {"mode": "local", "chats": []}
    dh = resolve_device_hash(device_hash, device_seed)
    try:
        import httpx

        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(
                f"{memory.url}/rest/v1/chats",
                headers=memory._headers({"Accept": "application/json"}),
                params={
                    "device_hash": f"eq.{dh}",
                    "select": "id,title,created_at,updated_at",
                    "order": "updated_at.desc",
                    "limit": "50",
                },
            )
            r.raise_for_status()
            return {"mode": "supabase", "chats": r.json()}
    except Exception as exc:
        logger.warning("Не удалось получить список чатов: %s", exc)
        return {"mode": "supabase", "chats": [], "error": str(exc)}


@app.get("/api/chats/{chat_id}")
async def get_chat(chat_id: str) -> Dict[str, Any]:
    if memory is None:
        return {"mode": "local", "messages": []}
    try:
        msgs = await memory.get_chat_messages(chat_id)
        return {
            "mode": "supabase",
            "chat_id": chat_id,
            "messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "content_text": m.content_text,
                    "intent": m.intent,
                    "tools_used": m.tools_used,
                    "created_at": m.created_at,
                }
                for m in msgs
            ],
        }
    except Exception as exc:
        logger.warning("Не удалось получить сообщения чата: %s", exc)
        return {"mode": "supabase", "chat_id": chat_id, "messages": [], "error": str(exc)}


@app.post("/api/feedback")
async def post_feedback(req: FeedbackRequest) -> Dict[str, Any]:
    if memory is None:
        return {"saved": False, "mode": "local"}
    dh = resolve_device_hash(req.device_hash, req.device_seed)
    try:
        await memory.add_feedback(
            message_id=req.message_id,
            device_hash=dh,
            rating=req.rating,
            correction_text=req.correction_text,
        )
        return {"saved": True, "mode": "supabase"}
    except Exception as exc:
        logger.warning("Не удалось сохранить feedback: %s", exc)
        return {"saved": False, "error": str(exc)}


@app.post("/api/memory")
async def set_memory(
    key: str,
    value: str,
    device_hash: Optional[str] = None,
    device_seed: Optional[str] = None,
    category: str = "preference",
    confidence: float = 0.85,
) -> Dict[str, Any]:
    if memory is None:
        return {"saved": False, "mode": "local"}
    dh = resolve_device_hash(device_hash, device_seed)
    try:
        await memory.upsert_memory(dh, key, sanitize_for_cloud(value), category=category, confidence=confidence)
        return {"saved": True, "mode": "supabase", "key": key}
    except Exception as exc:
        logger.warning("Не удалось сохранить память: %s", exc)
        return {"saved": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# Точка входа для локального запуска
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("src.backend.main:app", host=host, port=port, reload=False)
