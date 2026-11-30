"""Client Ollama local (API OpenAI-compatible sur /v1)."""

import httpx
import time
from typing import AsyncGenerator
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import LLMClientBase, CompletionRequest, CompletionResponse, Message
from ..config import settings


class OllamaClient(LLMClientBase):
    """Client Ollama via API OpenAI-compatible."""

    def __init__(self, base_url: str = None, default_model: str = None, timeout: int = None):
        self.base_url = base_url or settings.ollama_base_url
        self.default_model = default_model or settings.ollama_model_default
        self.timeout = timeout or settings.ollama_timeout
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)

    @property
    def nom_cible(self) -> str:
        return "ollama_local"

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=5))
    async def completer(self, request: CompletionRequest) -> CompletionResponse:
        start = time.perf_counter()

        payload = {
            "model": request.model or self.default_model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": False,
        }

        resp = await self.client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()

        duree = int((time.perf_counter() - start) * 1000)
        choice = data["choices"][0]
        usage = data.get("usage", {})

        return CompletionResponse(
            text=choice["message"]["content"],
            model=data.get("model", request.model),
            usage_prompt_tokens=usage.get("prompt_tokens", 0),
            usage_completion_tokens=usage.get("completion_tokens", 0),
            usage_total_tokens=usage.get("total_tokens", 0),
            finish_reason=choice.get("finish_reason", "stop"),
            raw=data,
        )

    async def completer_stream(self, request: CompletionRequest) -> AsyncGenerator[str, None]:
        payload = {
            "model": request.model or self.default_model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": True,
        }

        async with self.client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        import json
                        data = json.loads(data_str)
                        delta = data["choices"][0].get("delta", {})
                        if "content" in delta:
                            yield delta["content"]
                    except Exception:
                        continue

    async def health_check(self) -> bool:
        try:
            resp = await self.client.get("/models", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self):
        await self.client.aclose()