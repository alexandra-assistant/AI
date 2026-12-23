"""
Синхронизация «мозга» ассистента «Александра» с Supabase.
- Загружает модели, адаптеры, RAG-корпус и индексы в приватные бакеты Storage.
- Ведёт реестр версий в public.brain_registry.
- Проверяет бюджеты: Storage <= 1024 МБ, БД <= 512 МБ.
- Обезличивает данные перед записью в training_export_queue и feedback.
- Не хранит пользовательские файлы и сгенерированные изображения в облаке.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

ROOT = Path(__file__).resolve().parents[2]
BRAIN_PATH = ROOT / "config" / "brain.json"

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?:\+7|\b8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}\b")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002600-\U000026FF"
    "]",
    flags=re.UNICODE,
)

BUCKET_MAP = {
    "model": "brain-models",
    "router": "brain-models",
    "adapter": "brain-adapters",
    "corpus": "brain-rag-corpus",
    "vector": "brain-vectors",
    "schema": "brain-routing",
}


@dataclass
class BudgetStatus:
    db_used_mb: float
    db_limit_mb: float
    db_remaining_mb: float
    storage_used_mb: float
    storage_limit_mb: float
    storage_remaining_mb: float
    ok: bool


def anonymize_text(text: str) -> str:
    text = EMAIL_RE.sub("<EMAIL>", text)
    text = PHONE_RE.sub("<PHONE>", text)
    text = EMOJI_RE.sub("", text)
    return text.strip()


def sha256_file(path: Path) -> Tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


class SupabaseSync:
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
                "Проверьте переменные окружения, ключи не хранятся в GitHub."
            )
        self.brain = json.loads(brain_path.read_text(encoding="utf-8"))
        self.limits = self.brain.get("limits", {})
        self.storage_limit_mb = float(self.limits.get("supabase_storage_mb", 1024))
        self.db_limit_mb = float(self.limits.get("supabase_db_mb", 512))

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
        }
        if extra:
            h.update(extra)
        return h

    # ---------- BUDGET ----------

    async def check_budget(self) -> BudgetStatus:
        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.get(
                f"{self.url}/rest/v1/db_budget_check",
                headers=self._headers({"Accept": "application/json"}),
                params={"select": "*"},
            )
            r.raise_for_status()
            rows = r.json()
            row = rows[0] if isinstance(rows, list) and rows else {}
            db_used = float(row.get("used_mb", 0) or 0)
            db_limit = float(row.get("limit_mb", self.db_limit_mb) or self.db_limit_mb)

            storage_used_bytes = 0
            for bucket in sorted(set(BUCKET_MAP.values())):
                total = await self._bucket_size_bytes(client, bucket)
                storage_used_bytes += total

            storage_used_mb = round(storage_used_bytes / (1024 * 1024), 2)
            storage_remaining = round(self.storage_limit_mb - storage_used_mb, 2)
            db_remaining = round(db_limit - db_used, 2)
            ok = db_remaining > 20 and storage_remaining > 20

            return BudgetStatus(
                db_used_mb=round(db_used, 2),
                db_limit_mb=db_limit,
                db_remaining_mb=db_remaining,
                storage_used_mb=storage_used_mb,
                storage_limit_mb=self.storage_limit_mb,
                storage_remaining_mb=storage_remaining,
                ok=ok,
            )

    async def _bucket_size_bytes(self, client: httpx.AsyncClient, bucket: str) -> int:
        total = 0
        offset = 0
        limit = 1000
        while True:
            r = await client.post(
                f"{self.url}/storage/v1/object/list/{bucket}",
                headers=self._headers({"Content-Type": "application/json"}),
                json={
                    "prefix": "",
                    "limit": limit,
                    "offset": offset,
                    "sortBy": {"column": "name", "order": "asc"},
                },
            )
            if r.status_code == 404:
                return total
            r.raise_for_status()
            items = r.json()
            if not isinstance(items, list) or not items:
                break
            for item in items:
                meta = item.get("metadata") or {}
                size = meta.get("size") or item.get("size") or 0
                total += int(size)
            if len(items) < limit:
                break
            offset += limit
        return total

    # ---------- STORAGE UPLOAD ----------

    async def upload_file(
        self,
        client: httpx.AsyncClient,
        bucket: str,
        remote_path: str,
        local_path: Path,
        content_type: str = "application/octet-stream",
    ) -> Dict[str, Any]:
        data = local_path.read_bytes()
        r = await client.post(
            f"{self.url}/storage/v1/object/{bucket}/{remote_path}",
            headers=self._headers({
                "Content-Type": content_type,
                "x-upsert": "true",
                "Cache-Control": "3600",
            }),
            content=data,
        )
        r.raise_for_status()
        return r.json()

    # ---------- REGISTRY ----------

    async def deactivate_previous(
        self,
        client: httpx.AsyncClient,
        artifact_type: str,
        name: str,
    ) -> None:
        r = await client.patch(
            f"{self.url}/rest/v1/brain_registry",
            headers=self._headers({
                "Content-Type": "application/json",
                "Prefer": "return=minimal",
            }),
            params={
                "artifact_type": f"eq.{artifact_type}",
                "name": f"eq.{name}",
                "is_active": "eq.true",
            },
            json={"is_active": False},
        )
        r.raise_for_status()

    async def upsert_registry_row(
        self,
        client: httpx.AsyncClient,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        r = await client.post(
            f"{self.url}/rest/v1/brain_registry",
            headers=self._headers({
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=representation",
            }),
            params={
                "on_conflict": "artifact_type,name,version,storage_path",
            },
            json=payload,
        )
        r.raise_for_status()
        rows = r.json()
        return rows[0] if isinstance(rows, list) and rows else {}

    async def publish_artifact(
        self,
        client: httpx.AsyncClient,
        artifact_type: str,
        name: str,
        version: str,
        local_path: Path,
        remote_path: Optional[str] = None,
        quantization: Optional[str] = None,
        runtime: Optional[str] = None,
        content_type: str = "application/octet-stream",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not local_path.exists():
            raise FileNotFoundError(f"Локальный артефакт не найден: {local_path}")

        bucket = BUCKET_MAP.get(artifact_type)
        if not bucket:
            raise ValueError(f"Неизвестный тип артефакта: {artifact_type}")

        digest, size_bytes = sha256_file(local_path)
        remote = remote_path or f"{name}/{version}/{local_path.name}"

        await self.upload_file(client, bucket, remote, local_path, content_type=content_type)
        await self.deactivate_previous(client, artifact_type, name)

        row = await self.upsert_registry_row(
            client,
            {
                "artifact_type": artifact_type,
                "name": name,
                "version": version,
                "storage_bucket": bucket,
                "storage_path": remote,
                "sha256": digest,
                "size_bytes": size_bytes,
                "quantization": quantization,
                "runtime": runtime,
                "is_active": True,
                "metadata": metadata or {},
            },
        )
        return {
            "artifact_type": artifact_type,
            "name": name,
            "version": version,
            "bucket": bucket,
            "path": remote,
            "sha256": digest,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "registry_id": row.get("id"),
        }

    async def sync_from_local_brain_dir(self, local_dir: Path) -> List[Dict[str, Any]]:
        """
        Ожидаемая структура local_dir (игнорируется git):
          local_brain/
            models/intent-router-q4.onnx
            models/multilingual-minilm-q8.onnx
            models/alexandra-small-q4.gguf
            adapters/alexandra-style-lora.safetensors
            rag/open_apis_guide.jsonl.gz
            vectors/open_apis_guide.faiss
            routing/tool_schema.json
        """
        mapping = [
            ("router", "intent-router", "1.0.0", local_dir / "models" / "intent-router-q4.onnx", "q4", "onnxruntime"),
            ("model", "multilingual-minilm", "1.0.0", local_dir / "models" / "multilingual-minilm-q8.onnx", "q8", "onnxruntime"),
            ("model", "alexandra-small", "1.0.0", local_dir / "models" / "alexandra-small-q4.gguf", "Q4_K_M", "llama.cpp"),
            ("adapter", "alexandra-style-lora", "1.0.0", local_dir / "adapters" / "alexandra-style-lora.safetensors", None, "peft"),
            ("corpus", "open_apis_guide", "1.0.0", local_dir / "rag" / "open_apis_guide.jsonl.gz", None, "gzip-jsonl"),
            ("vector", "open_apis_guide", "1.0.0", local_dir / "vectors" / "open_apis_guide.faiss", None, "faiss"),
            ("schema", "tool_schema", "1.0.0", local_dir / "routing" / "tool_schema.json", None, "json"),
        ]

        results: List[Dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=120.0) as client:
            for artifact_type, name, version, path, quant, runtime in mapping:
                if not path.exists():
                    continue
                ctype = "application/json" if path.suffix == ".json" else (
                    "application/gzip" if path.suffix == ".gz" else "application/octet-stream"
                )
                res = await self.publish_artifact(
                    client=client,
                    artifact_type=artifact_type,
                    name=name,
                    version=version,
                    local_path=path,
                    quantization=quant,
                    runtime=runtime,
                    content_type=ctype,
                    metadata={"source": "local_brain_sync"},
                )
                results.append(res)
        return results

    # ---------- RAG METADATA ----------

    async def sync_rag_metadata_from_jsonl(self, jsonl_gz: Path, category: str = "open_apis") -> int:
        import gzip

        if not jsonl_gz.exists():
            return 0

        rows: List[Dict[str, Any]] = []
        with gzip.open(jsonl_gz, "rt", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                text = anonymize_text(str(item.get("text", "")))
                if not text:
                    continue
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                rows.append({
                    "chunk_uid": item.get("chunk_uid") or f"{category}-{idx:06d}",
                    "source_url": item.get("source_url"),
                    "source_title": item.get("source_title"),
                    "category": item.get("category", category),
                    "language": item.get("language", "ru"),
                    "content_hash": digest,
                    "token_count": int(item.get("token_count", max(1, len(text) // 4))),
                    "vector_index_path": item.get("vector_index_path"),
                    "vector_offset": item.get("vector_offset"),
                    "is_active": True,
                })

        if not rows:
            return 0

        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                f"{self.url}/rest/v1/rag_metadata",
                headers=self._headers({
                    "Content-Type": "application/json",
                    "Prefer": "resolution=merge-duplicates,return=minimal",
                }),
                params={"on_conflict": "chunk_uid"},
                json=rows,
            )
            r.raise_for_status()
        return len(rows)

    # ---------- ANONYMIZED LOGS & TRAINING QUEUE ----------

    async def log_api_call(
        self,
        device_hash: str,
        api_id: str,
        intent: str,
        status_code: int,
        latency_ms: int,
        ok: bool,
        error_code: Optional[str] = None,
    ) -> None:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{self.url}/rest/v1/api_call_log",
                headers=self._headers({
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                }),
                json={
                    "device_hash": device_hash,
                    "api_id": api_id,
                    "intent": intent,
                    "status_code": status_code,
                    "latency_ms": latency_ms,
                    "ok": ok,
                    "error_code": error_code,
                },
            )
            r.raise_for_status()

    async def enqueue_training_pair(
        self,
        intent: str,
        user_text: str,
        assistant_text: str,
        tools_used: Optional[List[str]] = None,
    ) -> None:
        payload = {
            "intent": intent,
            "anonymized_messages": [
                {"role": "user", "content": anonymize_text(user_text)},
                {"role": "assistant", "content": anonymize_text(assistant_text)},
            ],
            "tools_used": tools_used or [],
            "status": "pending",
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{self.url}/rest/v1/training_export_queue",
                headers=self._headers({
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                }),
                json=payload,
            )
            r.raise_for_status()

    # ---------- PRUNE ----------

    async def prune_old_data(self, days_keep: int = 90) -> None:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{self.url}/rest/v1/rpc/prune_old_data",
                headers=self._headers({"Content-Type": "application/json"}),
                json={"days_keep": days_keep},
            )
            r.raise_for_status()


async def _cli() -> None:
    parser = argparse.ArgumentParser(description="Синхронизация мозга Александры с Supabase")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("budget", help="Проверить лимиты БД и Storage")

    p_upload = sub.add_parser("upload-brain", help="Загрузить артефакты из локальной папки в Storage")
    p_upload.add_argument("--dir", type=Path, default=ROOT / "local_brain")

    p_rag = sub.add_parser("sync-rag", help="Загрузить метаданные RAG-чанков из JSONL.GZ")
    p_rag.add_argument("--file", type=Path, required=True)

    p_prune = sub.add_parser("prune", help="Очистить старые логи и сообщения")
    p_prune.add_argument("--days", type=int, default=90)

    args = parser.parse_args()
    sync = SupabaseSync()

    if args.cmd == "budget":
        status = await sync.check_budget()
        print(
            f"БД: {status.db_used_mb} / {status.db_limit_mb} МБ (осталось {status.db_remaining_mb} МБ). "
            f"Storage: {status.storage_used_mb} / {status.storage_limit_mb} МБ "
            f"(осталось {status.storage_remaining_mb} МБ). "
            f"Статус: {'OK' if status.ok else 'ТРЕБУЕТСЯ ОЧИСТКА'}."
        )
    elif args.cmd == "upload-brain":
        uploaded = await sync.sync_from_local_brain_dir(args.dir)
        if not uploaded:
            print("В указанной папке не найдено артефактов для загрузки.")
        for item in uploaded:
            print(
                f"Загрузила {item['artifact_type']} «{item['name']}» v{item['version']} "
                f"в {item['bucket']}/{item['path']} ({item['size_mb']} МБ)."
            )
    elif args.cmd == "sync-rag":
        count = await sync.sync_rag_metadata_from_jsonl(args.file)
        print(f"Синхронизировала метаданные RAG: {count} чанков.")
    elif args.cmd == "prune":
        await sync.prune_old_data(args.days)
        print(f"Очистила данные старше {args.days} дней.")


if __name__ == "__main__":
    asyncio.run(_cli())
