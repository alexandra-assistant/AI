"""
Сборка RAG-корпуса и векторного индекса для ассистента «Александра».

Источники:
- data/apis/manifest.json        (86 открытых API и функций)
- config/brain.json              (политики, цепочки инструментов, style guard)
- config/persona.md              (персона и правила стиля)
- data/rag/open_apis_guide.md    (дополнительные заметки, если есть)
- data/training/few_shot.jsonl   (обезличенные примеры)

Результат (в local_brain/, не коммитится в GitHub):
- local_brain/rag/open_apis_guide.jsonl.gz
- local_brain/vectors/open_apis_guide.faiss
- local_brain/vectors/open_apis_guide.meta.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "apis" / "manifest.json"
BRAIN_PATH = ROOT / "config" / "brain.json"
PERSONA_PATH = ROOT / "config" / "persona.md"
EXTRA_GUIDE_PATH = ROOT / "data" / "rag" / "open_apis_guide.md"
FEW_SHOT_PATH = ROOT / "data" / "training" / "few_shot.jsonl"

DEFAULT_OUT_DIR = ROOT / "local_brain"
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
class RagChunk:
    chunk_uid: str
    source_title: str
    source_url: Optional[str]
    category: str
    language: str
    text: str
    token_count: int
    content_hash: str
    vector_index_path: str
    vector_offset: int


def clean_text(text: str) -> str:
    text = EMOJI_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Источники чанков
# ---------------------------------------------------------------------------

def load_manifest_chunks(brain: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    apis = raw.get("apis", [])
    chains = brain.get("tool_chains", {})

    api_to_intents: Dict[str, List[str]] = {}
    for intent, ids in chains.items():
        for api_id in ids:
            api_to_intents.setdefault(api_id, []).append(intent)

    chunks: List[Dict[str, Any]] = []
    for api in apis:
        api_id = api.get("id", "")
        intents = api_to_intents.get(api_id, [])
        auth = api.get("auth", "none")
        no_key = auth in ("none", "none_limited", "demo_key")

        text = (
            f"Открытый источник данных: {api.get('name', api_id)}.\n"
            f"Идентификатор инструмента: {api_id}.\n"
            f"Категория: {api.get('category', 'general')}.\n"
            f"Метод: {api.get('method', 'GET')}.\n"
            f"Эндпоинт: {api.get('endpoint', '')}.\n"
            f"Авторизация: {auth} ({'без ключа' if no_key else 'требуется бесплатный ключ'}).\n"
            f"Назначение: {api.get('description', '')}.\n"
            f"Связанные интенты Александры: {', '.join(intents) if intents else 'не заданы'}.\n"
            f"Правило: использовать только при уверенности в интенте, не передавать персональные данные пользователя без необходимости."
        )
        chunks.append({
            "source_title": api.get("name", api_id),
            "source_url": api.get("endpoint"),
            "category": f"api:{api.get('category', 'general')}",
            "language": "ru",
            "text": clean_text(text),
        })
    return chunks


def load_text_file_chunks(path: Path, category: str, source_title: str) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    content = clean_text(path.read_text(encoding="utf-8"))
    if not content:
        return []

    # Режем по заголовкам markdown или по абзацам до ~900 символов
    parts = re.split(r"\n(?=#{1,3}\s)", content)
    result: List[Dict[str, Any]] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= 1100:
            result.append({
                "source_title": source_title,
                "source_url": None,
                "category": category,
                "language": "ru",
                "text": part,
            })
        else:
            paragraphs = part.split("\n\n")
            buf = ""
            for p in paragraphs:
                if len(buf) + len(p) > 900 and buf:
                    result.append({
                        "source_title": source_title,
                        "source_url": None,
                        "category": category,
                        "language": "ru",
                        "text": buf.strip(),
                    })
                    buf = p
                else:
                    buf = (buf + "\n\n" + p).strip()
            if buf:
                result.append({
                    "source_title": source_title,
                    "source_url": None,
                    "category": category,
                    "language": "ru",
                    "text": buf.strip(),
                })
    return result


def load_policy_chunks(brain: Dict[str, Any]) -> List[Dict[str, Any]]:
    assistant = brain.get("assistant", {})
    policy = brain.get("routing_policy", {})
    style = brain.get("style_guard", {})
    privacy = brain.get("privacy_compliance", {})

    texts = [
        (
            "Персона и стиль Александры",
            f"Имя: {assistant.get('name', 'Александра')}. Род: женский. "
            f"Тон: {assistant.get('tone', 'краткий и спокойный')}. "
            f"Правила: {'; '.join(assistant.get('grammar_rules', []))}. "
            "Запрещены эмодзи, смайлы и фразы вроде «как языковая модель»."
        ),
        (
            "Политика вызова инструментов",
            f"Максимум вызовов за один ход: {policy.get('max_tool_calls_per_turn', 3)}. "
            f"Таймаут: {policy.get('timeout_ms', 7000)} мс. "
            f"Приоритет API без ключа: {policy.get('prefer_no_key_apis', True)}. "
            "Перед бронированием или изменяющим действием требуется подтверждение пользователя."
        ),
        (
            "Приватность и 152-ФЗ",
            f"Файлы пользователя остаются на устройстве: {privacy.get('device_only_user_files', True)}. "
            f"Сгенерированные изображения не хранятся в облаке: {privacy.get('device_only_generated_images', True)}. "
            "В облачных хранилищах хранится только «мозг» ассистента и обезличенные метаданные."
        ),
        (
            "Ограничения стиля",
            f"Иконки только SVG: {style.get('ui_icons_only', 'SVG')}. "
            f"Без буквенных аватарок: {style.get('no_avatar_letters', True)}. "
            f"Максимум абзацев: {style.get('max_paragraphs', 3)}. "
            f"Максимум пунктов списка: {style.get('max_bullets', 5)}."
        ),
    ]
    return [
        {
            "source_title": title,
            "source_url": None,
            "category": "policy",
            "language": "ru",
            "text": clean_text(text),
        }
        for title, text in texts
    ]


def load_few_shot_chunks() -> List[Dict[str, Any]]:
    if not FEW_SHOT_PATH.exists():
        return []
    chunks: List[Dict[str, Any]] = []
    with FEW_SHOT_PATH.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = obj.get("messages", [])
            if len(msgs) < 2:
                continue
            user = msgs[0].get("content", "")
            assistant = msgs[1].get("content", "")
            text = f"Пример диалога.\nЗапрос: {user}\nОтвет Александры: {assistant}"
            chunks.append({
                "source_title": f"few_shot_{idx:03d}",
                "source_url": None,
                "category": "few_shot",
                "language": "ru",
                "text": clean_text(text),
            })
    return chunks


# ---------------------------------------------------------------------------
# 2. Эмбеддинги: ONNX MiniLM или детерминированный fallback
# ---------------------------------------------------------------------------

class Embedder:
    def __init__(self, model_path: Optional[Path], dimension: int = 384):
        self.model_path = model_path
        self.dimension = dimension
        self.session = None
        self.tokenizer = None

        if model_path and model_path.exists():
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                tokenizer_path = model_path.with_suffix(".tokenizer.json")
                if tokenizer_path.exists():
                    self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
                self.session = ort.InferenceSession(
                    str(model_path),
                    providers=["CPUExecutionProvider"],
                )
            except Exception as exc:
                print(f"[warn] Не удалось загрузить ONNX-эмбеддер ({exc}). Использую fallback.")
                self.session = None
                self.tokenizer = None

    def encode(self, texts: List[str]) -> List[List[float]]:
        if self.session is not None and self.tokenizer is not None:
            return self._encode_onnx(texts)
        return [self._fallback_vector(t) for t in texts]

    def _encode_onnx(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for t in texts:
            enc = self.tokenizer.encode(t)
            ids = enc.ids[:512]
            mask = enc.attention_mask[:512]
            input_names = {i.name for i in self.session.get_inputs()}
            feeds: Dict[str, Any] = {}
            if "input_ids" in input_names:
                feeds["input_ids"] = [ids]
            if "attention_mask" in input_names:
                feeds["attention_mask"] = [mask]
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = [[0] * len(ids)]
            out = self.session.run(None, feeds)[0]
            vec = out[0] if hasattr(out[0], "__iter__") else out
            vec = list(map(float, vec))
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            vectors.append([x / norm for x in vec])
        return vectors

    def _fallback_vector(self, text: str) -> List[float]:
        # Детерминированный хэш-эмбеддинг: без внешних моделей, воспроизводим офлайн.
        vec = [0.0] * self.dimension
        tokens = re.findall(r"[\w\-]+", text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dimension
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


# ---------------------------------------------------------------------------
# 3. Построение индекса (FAISS или JSON fallback)
# ---------------------------------------------------------------------------

def build_faiss_index(vectors: List[List[float]], out_path: Path) -> str:
    try:
        import faiss
        import numpy as np

        arr = np.array(vectors, dtype="float32")
        dim = arr.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(arr)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(out_path))
        return "faiss"
    except Exception as exc:
        print(f"[warn] FAISS недоступен ({exc}). Сохраняю JSON-индекс.")
        json_path = out_path.with_suffix(".json")
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps({"dimension": len(vectors[0]) if vectors else 0, "vectors": vectors}, ensure_ascii=False),
            encoding="utf-8",
        )
        return "json"


# ---------------------------------------------------------------------------
# 4. Главный конвейер
# ---------------------------------------------------------------------------

def build_rag(
    out_dir: Path = DEFAULT_OUT_DIR,
    embedder_model: Optional[Path] = None,
    category_filter: Optional[str] = None,
) -> Dict[str, Any]:
    brain = json.loads(BRAIN_PATH.read_text(encoding="utf-8"))
    raw_chunks: List[Dict[str, Any]] = []

    raw_chunks.extend(load_manifest_chunks(brain))
    raw_chunks.extend(load_policy_chunks(brain))
    raw_chunks.extend(load_text_file_chunks(PERSONA_PATH, "persona", "Персона Александра"))
    raw_chunks.extend(load_text_file_chunks(EXTRA_GUIDE_PATH, "guide", "Руководство по открытым API"))
    raw_chunks.extend(load_few_shot_chunks())

    if category_filter:
        raw_chunks = [c for c in raw_chunks if category_filter in c["category"]]

    # Дедупликация по хэшу текста
    seen_hashes: set[str] = set()
    deduped: List[Dict[str, Any]] = []
    for ch in raw_chunks:
        h = sha256_text(ch["text"])
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        ch["_hash"] = h
        deduped.append(ch)

    rag_dir = out_dir / "rag"
    vec_dir = out_dir / "vectors"
    rag_dir.mkdir(parents=True, exist_ok=True)
    vec_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = rag_dir / "open_apis_guide.jsonl.gz"
    index_path = vec_dir / "open_apis_guide.faiss"
    meta_path = vec_dir / "open_apis_guide.meta.json"

    chunks: List[RagChunk] = []
    texts: List[str] = []

    for idx, ch in enumerate(deduped):
        chunk_uid = f"chunk-{idx:06d}-{ch['_hash'][:8]}"
        text = ch["text"]
        texts.append(text)
        chunks.append(
            RagChunk(
                chunk_uid=chunk_uid,
                source_title=ch["source_title"],
                source_url=ch.get("source_url"),
                category=ch["category"],
                language=ch.get("language", "ru"),
                text=text,
                token_count=estimate_tokens(text),
                content_hash=ch["_hash"],
                vector_index_path="open_apis_guide.faiss",
                vector_offset=idx,
            )
        )

    embedder = Embedder(
        model_path=embedder_model or (out_dir / "models" / "multilingual-minilm-q8.onnx"),
        dimension=int(brain.get("models", {}).get("embeddings", {}).get("dimension", 384)),
    )
    vectors = embedder.encode(texts)

    with gzip.open(jsonl_path, "wt", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(asdict(ch), ensure_ascii=False) + "\n")

    index_format = build_faiss_index(vectors, index_path)
    meta = {
        "chunks": len(chunks),
        "dimension": len(vectors[0]) if vectors else 0,
        "index_format": index_format,
        "index_path": str(index_path.relative_to(out_dir)),
        "corpus_path": str(jsonl_path.relative_to(out_dir)),
        "categories": sorted({c.category for c in chunks}),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "chunks": len(chunks),
        "jsonl_path": str(jsonl_path),
        "index_path": str(index_path) if index_format == "faiss" else str(index_path.with_suffix(".json")),
        "meta_path": str(meta_path),
        "index_format": index_format,
    }


async def _cli_async() -> None:
    parser = argparse.ArgumentParser(description="Сборка RAG-корпуса для Александры")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Выходная папка local_brain")
    parser.add_argument("--model", type=Path, default=None, help="Путь к ONNX-эмбеддеру (опционально)")
    parser.add_argument("--category", type=str, default=None, help="Фильтр по категории")
    parser.add_argument("--sync", action="store_true", help="Сразу загрузить результат в Supabase")
    args = parser.parse_args()

    result = build_rag(out_dir=args.out, embedder_model=args.model, category_filter=args.category)
    print(
        f"Собрала RAG-корпус: {result['chunks']} чанков. "
        f"Корпус: {result['jsonl_path']}. Индекс ({result['index_format']}): {result['index_path']}."
    )

    if args.sync:
        try:
            from src.backend.supabase_sync import SupabaseSync

            sync = SupabaseSync()
            count = await sync.sync_rag_metadata_from_jsonl(Path(result["jsonl_path"]))
            status = await sync.check_budget()
            print(
                f"Синхронизировала метаданные в Supabase: {count} чанков. "
                f"Storage: {status.storage_used_mb}/{status.storage_limit_mb} МБ, "
                f"БД: {status.db_used_mb}/{status.db_limit_mb} МБ."
            )
        except Exception as exc:
            print(f"[warn] Не удалось выполнить синхронизацию с Supabase: {exc}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(_cli_async())
