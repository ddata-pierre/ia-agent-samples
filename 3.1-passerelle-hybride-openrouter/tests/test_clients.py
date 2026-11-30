"""Tests clients (mock)."""

import pytest
from unittest.mock import AsyncMock, MagicMock
from hybrid_llm_gateway.clients.base import CompletionRequest, CompletionResponse, Message
from hybrid_llm_gateway.clients.ollama_client import OllamaClient
from hybrid_llm_gateway.clients.openrouter_client import OpenRouterClient


@pytest.fixture
def mock_httpx():
    with pytest.MonkeyPatch().context() as mp:
        mock_client = AsyncMock()
        mp.setattr("httpx.AsyncClient", lambda *args, **kwargs: mock_client)
        yield mock_client


def test_ollama_client_init():
    client = OllamaClient(base_url="http://test:11434/v1", default_model="test-model", timeout=10)
    assert client.nom_cible == "ollama_local"
    assert client.default_model == "test-model"


def test_openrouter_client_init_no_key():
    with pytest.MonkeyPatch().context() as mp:
        mp.setattr("hybrid_llm_gateway.config.settings.openrouter_api_key", "")
        with pytest.raises(ValueError, match="Clé API OpenRouter requise"):
            OpenRouterClient()


def test_openrouter_client_init_with_key():
    with pytest.MonkeyPatch().context() as mp:
        mp.setattr("hybrid_llm_gateway.config.settings.openrouter_api_key", "test-key")
        client = OpenRouterClient(api_key="test-key")
        assert client.nom_cible == "openrouter"
        assert "Bearer test-key" in client.client.headers["Authorization"]


@pytest.mark.asyncio
async def test_ollama_completer_success(mock_httpx):
    client = OllamaClient(base_url="http://test:11434/v1")
    
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Réponse test"}, "finish_reason": "stop"}],
        "model": "test-model",
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
    }
    mock_response.raise_for_status = MagicMock()
    mock_httpx.post.return_value = mock_response

    request = CompletionRequest(messages=[Message(role="user", content="Test")], model="test-model")
    response = await client.completer(request)

    assert response.text == "Réponse test"
    assert response.usage_total_tokens == 30


@pytest.mark.asyncio
async def test_openrouter_completer_success(mock_httpx):
    with pytest.MonkeyPatch().context() as mp:
        mp.setattr("hybrid_llm_gateway.config.settings.openrouter_api_key", "test-key")
        client = OpenRouterClient(api_key="test-key")
    
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "Réponse cloud"}, "finish_reason": "stop"}],
        "model": "llama-3.1-8b:free",
        "usage": {"prompt_tokens": 15, "completion_tokens": 25, "total_tokens": 40}
    }
    mock_response.raise_for_status = MagicMock()
    mock_httpx.post.return_value = mock_response

    request = CompletionRequest(messages=[Message(role="user", content="Test")], model="test-model")
    response = await client.completer(request)

    assert response.text == "Réponse cloud"
    assert response.usage_total_tokens == 40