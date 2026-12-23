"""
Гибридный адаптер «мозга» Александры.

Поддерживает три режима (по приоритету):
1. remote — бесплатный/локальный OpenAI-совместимый эндпоинт (LLM_BASE_URL + LLM_MODEL).
2. local  — Ollama или llama.cpp на устройстве (OLLAMA_URL + OLLAMA_MODEL).
3. rules  — детерминированный fallback без нейросети, если сеть/модель недоступны.

Ключи берутся только из переменных окружения и в GitHub не попадают.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

ROOT = Path(__file__).resolve().parents[2]
BRAIN_PATH = ROOT / "config" / "brain.json"

SYSTEM_STYLE = (
    "Ты — Александра, минималистичный цифровой ассистент. "
    "Говори о себе в женском роде: поняла, проверила, нашла, сгенерировала. "
    "Отвечай кратко и по делу, без эмодзи и смайлов. "
    "Если в контексте есть данные открытых API или справки, опирайся на них и не выдумывай числа. "
    "Не запрашивай лишние персональные данные и не сохраняй пользовательские файлы в облаке."
)


@dataclass
class LLMResult:
    text: str
    backend: str
    ok: bool


class LLMAdapter:
    def __init__(self, brain_path: Path = BRAIN_PATH):
        self.brain = json.loads(brain_path.read_text(encoding="utf-8"))

        # Remote OpenAI-compatible
        self.remote_base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        self.remote_key = os.environ.get("LLM_API_KEY", "")
        self.remote_model = os.environ.get("LLM_MODEL", "qwen2.5-0.5b-instruct")

        # Local Ollama / llama.cpp
        self.ollama_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "alexandra-small-q4")

        # auto | remote | local | rules
        self.mode = os.environ.get("LLM_MODE", "auto").lower()
        self.timeout = float(os.environ.get("LLM_TIMEOUT_SEC", "25"))

    def build_system_prompt(self, context_chunks: Optional[List[str]] = None, memory: Optional[Dict[str, Any]] = None) -> str:
        parts = [SYSTEM_STYLE]
        rules = self.brain.get("assistant", {}).get("grammar_rules", [])
        if rules:
            parts.append("Правила: " + "; ".join(rules) + ".")
        if memory:
            safe_mem = {k: v.get("value") for k, v in memory.items() if isinstance(v, dict)}
            if safe_mem:
                parts.append("Известные предпочтения устройства (обезличенно): " + json.dumps(safe_mem, ensure_ascii=False))
        if context_chunks:
            parts.append("Фрагменты открытых источников и документации:\n" + "\n---\n".join(context_chunks[:4]))
        return "\n\n".join(parts)

    async def generate(
        self,
        user_text: str,
        context_chunks: Optional[List[str]] = None,
        memory: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResult:
        system_prompt = self.build_system_prompt(context_chunks, memory)
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for h in (history or [])[-6:]:
            if h.get("role") in ("user", "assistant") and h.get("content"):
                messages.append({"role": h["role"], "content": h["content"]})
        messages.append({"role": "user", "content": user_text})

        order: List[str]
        if self.mode == "remote":
            order = ["remote"]
        elif self.mode == "local":
            order = ["local"]
        elif self.mode == "rules":
            order = []
        else:
            order = ["remote", "local"]

        for backend in order:
            if backend == "remote" and self.remote_base:
                res = await self._call_openai_compatible(self.remote_base, self.remote_key, self.remote_model, messages)
                if res:
                    return LLMResult(text=res, backend="remote", ok=True)
            if backend == "local":
                res = await self._call_ollama(messages)
                if res:
                    return LLMResult(text=res, backend="local-ollama", ok=True)
                res2 = await self._call_openai_compatible(
                    f"{self.ollama_url}/v1", "", self.ollama_model, messages
                )
                if res2:
                    return LLMResult(text=res2, backend="local-llamacpp", ok=True)

        return LLMResult(text="", backend="rules-fallback", ok=False)

    async def _call_openai_compatible(
        self,
        base_url: str,
        api_key: str,
        model: str,
        messages: List[Dict[str, str]],
    ) -> Optional[str]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.3,
            "max_tokens": 512,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                r = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
                if r.status_code >= 400:
                    return None
                data = r.json()
                choices = data.get("choices") or []
                if not choices:
                    return None
                msg = choices[0].get("message") or {}
                content = (msg.get("content") or "").strip()
                return content or None
        except Exception:
            return None

    async def _call_ollama(self, messages: List[Dict[str, str]]) -> Optional[str]:
        payload = {
            "model": self.ollama_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 512},
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                r = await client.post(f"{self.ollama_url}/api/chat", json=payload)
                if r.status_code >= 400:
                    return None
                data = r.json()
                content = ((data.get("message") or {}).get("content") or "").strip()
                return content or None
        except Exception:
            return None
