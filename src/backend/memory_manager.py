"""
Менеджер памяти ассистента «Александра» для Supabase.

Возможности:
- Создание чатов и запись сообщений без вложений (файлы и картинки остаются на устройстве).
- Ограничение длины истории (max_history_messages_per_chat из config/brain.json).
- Чтение и обновление обезличенной памяти предпочтений (agent_memory).
- Запись обратной связи и правок (feedback).
- Постановка обезличенных пар «запрос — ответ» в training_export_queue.
- Принудительная анонимизация email/телефонов, удаление эмодзи и пометка локальных файлов.

Ключи Supabase берутся только из переменных окружения:
    SUPABASE_URL
    SUPABASE_SERVICE_ROLE_KEY
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

ROOT = Path(__file__).resolve().parents[2]
BRAIN_PATH = ROOT / "config" / "brain.json"

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?:\+7|\b8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}\b")
URL_FILE_RE = re.compile(r"(file://|blob:|data:image/|local://)[^\s]+")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002600-\U000026FF"
    "]",
    flags=re.UNICODE,
)


@dataclass
class StoredMessage:
    id: str
    chat_id: str
    role: str
    content_text: str
    intent: Optional[str]
    tools_used: List[str]
    created_at: str


def make_device_hash(device_seed: str) -> str:
    """
    Детерминированный идентификатор устройства без персональных данных.
    На устройстве пользователя seed хранится локально (например, UUID установки).
    """
    raw = f"alexandra-device-v1::{device_seed.strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def sanitize_for_cloud(text: str) -> str:
    """
    Очистка текста перед записью в облачную БД:
    - email и телефоны заменяются на плейсхолдеры;
    - локальные/бинарные ссылки не уходят в облако;
    - эмодзи удаляются.
    """
    if not text:
        return ""
    cleaned = EMAIL_RE.sub("<EMAIL>", text)
    cleaned = PHONE_RE.sub("<PHONE>", cleaned)
    cleaned = URL_FILE_RE.sub("[локальный файл на устройстве]", cleaned)
    cleaned = EMOJI_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()[:8000]


def make_chat_title(first_message: str) -> str:
    cleaned = sanitize_for_cloud(first_message)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "Новый диалог"
    return cleaned[:34] + ("…" if len(cleaned) > 34 else "")


class MemoryManager:
    def __init__(
        self,
        supabase_url: Optional[str] = None,
        service_role_key: Optional[str] = None,
        brain_path: Path = BRAIN_PATH,
    ):
        self.url = (supabase_url or os.environ.get("SUPABASE_URL", "")).rstrip("/")
        self.key = service_role_key or os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
        if not self.url or not self.key:
            raise RuntimeError(
                "Не заданы SUPABASE_URL и/или SUPABASE_SERVICE_ROLE_KEY. "
                "Ключи должны быть в переменных окружения и не попадать в GitHub."
            )
        self.brain = json.loads(brain_path.read_text(encoding="utf-8"))
        self.max_history = int(self.brain.get("limits", {}).get("max_history_messages_per_chat", 80))
        self.learn_cfg = self.brain.get("learning_loop", {})

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
        }
        if extra:
            h.update(extra)
        return h

    # ---------- CHATS & MESSAGES ----------

    async def create_chat(self, device_hash: str, title: str = "Новый диалог") -> str:
        safe_title = sanitize_for_cloud(title) or "Новый диалог"
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{self.url}/rest/v1/chats",
                headers=self._headers({
                    "Content-Type": "application/json",
                    "Prefer": "return=representation",
                }),
                json={
                    "device_hash": device_hash,
                    "title": safe_title[:80],
                },
            )
            r.raise_for_status()
            rows = r.json()
            return rows[0]["id"]

    async def append_message(
        self,
        chat_id: str,
        role: str,
        text: str,
        intent: Optional[str] = None,
        tools_used: Optional[List[str]] = None,
    ) -> StoredMessage:
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"Недопустимая роль сообщения: {role}")

        safe_text = sanitize_for_cloud(text)
        payload = {
            "chat_id": chat_id,
            "role": role,
            "content_text": safe_text,
            "intent": intent,
            "tools_used": tools_used or [],
        }

        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{self.url}/rest/v1/messages",
                headers=self._headers({
                    "Content-Type": "application/json",
                    "Prefer": "return=representation",
                }),
                json=payload,
            )
            r.raise_for_status()
            row = r.json()[0]

            # Обновляем updated_at у чата
            await client.patch(
                f"{self.url}/rest/v1/chats",
                headers=self._headers({
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                }),
                params={"id": f"eq.{chat_id}"},
                json={"updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
            )

        return StoredMessage(
            id=row["id"],
            chat_id=row["chat_id"],
            role=row["role"],
            content_text=row["content_text"],
            intent=row.get("intent"),
            tools_used=row.get("tools_used") or [],
            created_at=row["created_at"],
        )

    async def get_chat_messages(self, chat_id: str, limit: Optional[int] = None) -> List[StoredMessage]:
        lim = limit or self.max_history
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(
                f"{self.url}/rest/v1/messages",
                headers=self._headers({"Accept": "application/json"}),
                params={
                    "chat_id": f"eq.{chat_id}",
                    "select": "id,chat_id,role,content_text,intent,tools_used,created_at",
                    "order": "created_at.asc",
                    "limit": str(lim),
                },
            )
            r.raise_for_status()
            rows = r.json()

        return [
            StoredMessage(
                id=row["id"],
                chat_id=row["chat_id"],
                role=row["role"],
                content_text=row["content_text"],
                intent=row.get("intent"),
                tools_used=row.get("tools_used") or [],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def trim_chat_history(self, chat_id: str, keep: Optional[int] = None) -> int:
        """
        Оставляет только последние `keep` сообщений в чате, чтобы не раздувать БД.
        """
        keep_n = keep or self.max_history
        messages = await self.get_chat_messages(chat_id, limit=10000)
        if len(messages) <= keep_n:
            return 0

        to_delete = messages[: len(messages) - keep_n]
        ids = [m.id for m in to_delete]
        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.delete(
                f"{self.url}/rest/v1/messages",
                headers=self._headers({"Prefer": "return=minimal"}),
                params={"id": f"in.({','.join(ids)})"},
            )
            r.raise_for_status()
        return len(ids)

    # ---------- AGENT MEMORY ----------

    async def upsert_memory(
        self,
        device_hash: str,
        key: str,
        value: Any,
        category: str = "preference",
        confidence: float = 0.85,
    ) -> None:
        safe_key = re.sub(r"[^a-zA-Z0-9_.\-]", "_", key)[:64]
        safe_value = value
        if isinstance(value, str):
            safe_value = sanitize_for_cloud(value)

        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{self.url}/rest/v1/agent_memory",
                headers=self._headers({
                    "Content-Type": "application/json",
                    "Prefer": "resolution=merge-duplicates,return=minimal",
                }),
                params={"on_conflict": "device_hash,memory_key"},
                json={
                    "device_hash": device_hash,
                    "memory_key": safe_key,
                    "memory_value": safe_value,
                    "category": category,
                    "confidence": max(0.0, min(1.0, confidence)),
                },
            )
            r.raise_for_status()

    async def get_memory(self, device_hash: str) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(
                f"{self.url}/rest/v1/agent_memory",
                headers=self._headers({"Accept": "application/json"}),
                params={
                    "device_hash": f"eq.{device_hash}",
                    "select": "memory_key,memory_value,category,confidence",
                },
            )
            r.raise_for_status()
            rows = r.json()
        return {
            row["memory_key"]: {
                "value": row["memory_value"],
                "category": row["category"],
                "confidence": row["confidence"],
            }
            for row in rows
        }

    # ---------- FEEDBACK & TRAINING QUEUE ----------

    async def add_feedback(
        self,
        message_id: Optional[str],
        device_hash: str,
        rating: int,
        correction_text: Optional[str] = None,
    ) -> None:
        if rating not in (-1, 0, 1):
            raise ValueError("rating должен быть -1, 0 или 1")

        safe_correction = sanitize_for_cloud(correction_text) if correction_text else None
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{self.url}/rest/v1/feedback",
                headers=self._headers({
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                }),
                json={
                    "message_id": message_id,
                    "device_hash": device_hash,
                    "rating": rating,
                    "correction_text": safe_correction,
                    "anonymized": True,
                },
            )
            r.raise_for_status()

    async def enqueue_training_pair(
        self,
        source_message_id: Optional[str],
        intent: Optional[str],
        user_text: str,
        assistant_text: str,
    ) -> None:
        if not self.learn_cfg.get("export_anonymized_jsonl", True):
            return
        if self.learn_cfg.get("do_not_export_raw_chats", True):
            user_clean = sanitize_for_cloud(user_text)
            assistant_clean = sanitize_for_cloud(assistant_text)
        else:
            user_clean = user_text
            assistant_clean = assistant_text

        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{self.url}/rest/v1/training_export_queue",
                headers=self._headers({
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                }),
                json={
                    "source_message_id": source_message_id,
                    "intent": intent,
                    "anonymized_messages": [
                        {"role": "user", "content": user_clean},
                        {"role": "assistant", "content": assistant_clean},
                    ],
                    "status": "pending",
                },
            )
            r.raise_for_status()

    async def list_pending_training(self, limit: int = 100) -> List[Dict[str, Any]]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.get(
                f"{self.url}/rest/v1/training_export_queue",
                headers=self._headers({"Accept": "application/json"}),
                params={
                    "status": "eq.pending",
                    "select": "id,intent,anonymized_messages,created_at",
                    "order": "created_at.asc",
                    "limit": str(limit),
                },
            )
            r.raise_for_status()
            return r.json()

    async def mark_training_exported(self, ids: List[str]) -> None:
        if not ids:
            return
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.patch(
                f"{self.url}/rest/v1/training_export_queue",
                headers=self._headers({
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                }),
                params={"id": f"in.({','.join(ids)})"},
                json={
                    "status": "exported",
                    "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            r.raise_for_status()


async def _cli() -> None:
    parser = argparse.ArgumentParser(description="Память Александры в Supabase")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_test = sub.add_parser("test-write", help="Записать тестовый диалог и память")
    p_test.add_argument("--seed", default="demo-device", help="Локальный seed устройства")

    p_export = sub.add_parser("export-pending", help="Выгрузить обезличенные pending-пары в JSONL")
    p_export.add_argument("--out", type=Path, default=ROOT / "local_brain" / "training_export.jsonl")
    p_export.add_argument("--limit", type=int, default=100)

    args = parser.parse_args()
    mgr = MemoryManager()

    if args.cmd == "test-write":
        device_hash = make_device_hash(args.seed)
        chat_id = await mgr.create_chat(device_hash, "Тестовый диалог")
        u_msg = await mgr.append_message(
            chat_id,
            "user",
            "Какая погода в Москве? Мой email test@example.com, телефон +7 999 123-45-67.",
            intent="weather",
        )
        a_msg = await mgr.append_message(
            chat_id,
            "assistant",
            "Проверила прогноз через Open-Meteo: в Москве +12°C, ветер 4 м/с.",
            intent="weather",
            tools_used=["weather.open_meteo.current"],
        )
        await mgr.upsert_memory(device_hash, "preferred_city", "Москва")
        await mgr.add_feedback(a_msg.id, device_hash, rating=1)
        await mgr.enqueue_training_pair(a_msg.id, "weather", u_msg.content_text, a_msg.content_text)

        print(f"Создан чат {chat_id}. device_hash={device_hash}")
        print(f"Пользовательское сообщение после очистки: {u_msg.content_text}")
        print("Память и очередь дообучения обновлены.")

    elif args.cmd == "export-pending":
        rows = await mgr.list_pending_training(limit=args.limit)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        ids: List[str] = []
        with args.out.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps({
                    "messages": row.get("anonymized_messages", []),
                    "intent": row.get("intent"),
                }, ensure_ascii=False) + "\n")
                ids.append(row["id"])
        await mgr.mark_training_exported(ids)
        print(f"Выгрузила {len(ids)} обезличенных пар в {args.out} и отметила их как exported.")


if __name__ == "__main__":
    asyncio.run(_cli())
