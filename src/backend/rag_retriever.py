"""
Поиск по локальному RAG-индексу Александры.
Читает local_brain/rag/open_apis_guide.jsonl.gz и local_brain/vectors/open_apis_guide.faiss
(или .json-фоллбэк). Если файлов нет, возвращает пустой список без падения.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "local_brain"


def _fallback_vec(text: str, dim: int = 384) -> List[float]:
    vec = [0.0] * dim
    tokens = re.findall(r"[\w\-]+", text.lower())
    for tok in tokens:
        h = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class RAGRetriever:
    def __init__(self, base_dir: Path = DEFAULT_DIR, top_k: int = 4, min_score: float = 0.15):
        self.base_dir = base_dir
        self.top_k = top_k
        self.min_score = min_score
        self.chunks: List[dict] = []
        self.vectors: Optional[list] = None
        self.index = None
        self.dim = 384
        self._load()

    def _load(self) -> None:
        corpus = self.base_dir / "rag" / "open_apis_guide.jsonl.gz"
        if not corpus.exists():
            return
        with gzip.open(corpus, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    self.chunks.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        vec_faiss = self.base_dir / "vectors" / "open_apis_guide.faiss"
        vec_json = self.base_dir / "vectors" / "open_apis_guide.json"
        if vec_json.exists():
            data = json.loads(vec_json.read_text(encoding="utf-8"))
            self.vectors = data.get("vectors")
            self.dim = int(data.get("dimension", self.dim))
        elif vec_faiss.exists():
            try:
                import faiss
                self.index = faiss.read_index(str(vec_faiss))
            except Exception:
                self.index = None

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Tuple[float, str, dict]]:
        k = top_k or self.top_k
        if not self.chunks:
            return []
        qvec = _fallback_vec(query, self.dim)

        scored: List[Tuple[float, int]] = []
        if self.index is not None:
            try:
                import numpy as np
                arr = np.array([qvec], dtype="float32")
                scores, ids = self.index.search(arr, min(k, len(self.chunks)))
                for score, idx in zip(scores[0], ids[0]):
                    if idx >= 0:
                        scored.append((float(score), int(idx)))
            except Exception:
                self.index = None

        if not scored and self.vectors:
            for idx, vec in enumerate(self.vectors):
                scored.append((_cosine(qvec, vec), idx))
            scored.sort(key=lambda x: x[0], reverse=True)
            scored = scored[:k]

        if not scored:
            # Простой лексический фоллбэк
            q_words = set(re.findall(r"[\w\-]+", query.lower()))
            for idx, ch in enumerate(self.chunks):
                words = set(re.findall(r"[\w\-]+", ch.get("text", "").lower()))
                overlap = len(q_words & words) / (len(q_words) or 1)
                if overlap > 0:
                    scored.append((overlap, idx))
            scored.sort(key=lambda x: x[0], reverse=True)
            scored = scored[:k]

        result: List[Tuple[float, str, dict]] = []
        for score, idx in scored:
            if score >= self.min_score or len(result) == 0:
                ch = self.chunks[idx]
                result.append((score, ch.get("text", ""), ch))
        return result
