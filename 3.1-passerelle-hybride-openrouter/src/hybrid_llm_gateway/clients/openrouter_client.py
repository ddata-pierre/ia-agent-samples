"""Client OpenRouter (API OpenAI-compatible)."""

import httpx
import time
from typing import AsyncGenerator
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import LLMClientBase, CompletionRequest, CompletionResponse, Message
from ..config import settings


class OpenRouterClient(LLMClientBase):
    """Client OpenRouter avec gestion modèles gratuits, fallbacks, headers."""

    def __init__(self, api_key: str = None, base_url: str = None, timeout: int = None):
        self.api_key = api_key or settings.openrouter_api_key
        if not self.api_key:
            raise ValueError("Clé API OpenRouter requise (HYBRID_OPENROUTER_API_KEY)")

        self.base_url = base_url or settings.openrouter_base_url
        self.timeout = timeout or settings.openrouter_timeout
        self.default_models = settings.openrouter_models_free
        self.current_model_idx = 0

        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "HTTP-Referer": "https://github.com/ddata-pierre/ia-agent-samples",
                "X-Title": "ddata IA Agent Hybrid",
            },
            timeout=self.timeout,
        )

    @property
    def nom_cible(self) -> str:
        return "openrouter"

    def _get_model(self, requested: str = None) -> str:
        return requested or self.default_models[self.current_model_idx]

    def _rotate_model(self):
        """Passe au modèle gratuit suivant."""
        self.current_model_idx = (self.current_model_idx + 1) % len(self.default_models)
        logger.info(f"Rotation modèle OpenRouter -> {self.default_models[self.current_model_idx]}")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def completer(self, request: CompletionRequest) -> CompletionResponse:
        start = time.perf_counter()

        model = self._get_model(request.model)
        payload = {
            "model": model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": False,
        }

        try:
            resp = await self.client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:  # Rate limit -> rotation modèle
                self._rotate_model()
                raise  # Retry avec nouveau modèle
            raise

        duree = int((time.perf_counter() - start) * 1000)
        choice = data["choices"][0]
        usage = data.get("usage", {})

        return CompletionResponse(
            text=choice["message"]["content"],
            model=data.get("model", model),
            usage_prompt_tokens=usage.get("prompt_tokens", 0),
            usage_completion_tokens=usage.get("completion_tokens", 0),
            usage_total_tokens=usage.get("total_tokens", 0),
            finish_reason=choice.get("finish_reason", "stop"),
            raw=data,
        )

    async def completer_stream(self, request: CompletionRequest) -> AsyncGenerator[str, None]:
        model = self._get_model(request.model)
        payload = {
            "model": model,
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
            resp = await self.client.get("/models", timeout=10.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self):
        await self.client.aclose()