"""Interface commune pour clients LLM."""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any, AsyncGenerator
from pydantic import BaseModel


class Message(BaseModel):
    role: str  # "system", "user", "assistant", "tool"
    content: str


class CompletionRequest(BaseModel):
    messages: List[Message]
    model: str
    temperature: float = 0.7
    max_tokens: int = 1024
    stream: bool = False
    extra: Dict[str, Any] = {}


class CompletionResponse(BaseModel):
    text: str
    model: str
    usage_prompt_tokens: int = 0
    usage_completion_tokens: int = 0
    usage_total_tokens: int = 0
    finish_reason: str = "stop"
    raw: Dict[str, Any] = {}


class LLMClientBase(ABC):
    """Interface commune — tous les clients implémentent ces méthodes."""

    @abstractmethod
    async def completer(self, request: CompletionRequest) -> CompletionResponse:
        """Completion chat (non-streaming)."""
        pass

    @abstractmethod
    async def completer_stream(self, request: CompletionRequest) -> AsyncGenerator[str, None]:
        """Completion streaming — yield tokens."""
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """Vérifie disponibilité du service."""
        pass

    @property
    @abstractmethod
    def nom_cible(self) -> str:
        """Identifiant de la cible (ex: 'ollama_local', 'openrouter')."""
        pass

    async def close(self):
        """Ferme les connexions."""
        pass