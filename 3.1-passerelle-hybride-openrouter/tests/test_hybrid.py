"""Tests client hybride (mock clients)."""

import pytest
from unittest.mock import AsyncMock, MagicMock
from hybrid_llm_gateway.hybrid_client import HybridLLMClient
from hybrid_llm_gateway.models import RequeteHybride, ReponseHybride, TypeRoute, CibleExecution
from hybrid_llm_gateway.clients.base import CompletionResponse, Message


@pytest.fixture
def hybrid_client_mock():
    client = HybridLLMClient()
    # Mock clients
    client.ollama = AsyncMock()
    client.openrouter = AsyncMock()
    client.router = AsyncMock()

    # Réponses par défaut
    client.ollama.completer.return_value = CompletionResponse(
        text="Réponse locale", model="qwen2.5:3b", usage_prompt_tokens=50, usage_completion_tokens=50, usage_total_tokens=100
    )
    client.ollama.health_check.return_value = True

    client.openrouter.completer.return_value = CompletionResponse(
        text="Réponse cloud", model="llama-3.1-8b:free", usage_prompt_tokens=75, usage_completion_tokens=75, usage_total_tokens=150
    )
    client.openrouter.health_check.return_value = True

    client.router.classifier.return_value = TypeRoute.BAVARDAGE

    return client


@pytest.mark.asyncio
async def test_route_metier_rh_vers_ollama(hybrid_client_mock):
    requete = RequeteHybride(texte="Congés ?", user_id="u1", session_id="s1", type_route=TypeRoute.METIER_RH)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OLLAMA_LOCAL
    hybrid_client_mock.ollama.completer.assert_called_once()


@pytest.mark.asyncio
async def test_route_metier_it_vers_ollama(hybrid_client_mock):
    requete = RequeteHybride(texte="Imprimante HS", user_id="u1", session_id="s1", type_route=TypeRoute.METIER_IT)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OLLAMA_LOCAL
    hybrid_client_mock.ollama.completer.assert_called_once()


@pytest.mark.asyncio
async def test_route_bavardage_vers_openrouter(hybrid_client_mock):
    requete = RequeteHybride(texte="Salut", user_id="u1", session_id="s1", type_route=TypeRoute.BAVARDAGE)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OPENROUTER
    hybrid_client_mock.openrouter.completer.assert_called_once()


@pytest.mark.asyncio
async def test_fallback_ollama_si_openrouter_down(hybrid_client_mock):
    # OpenRouter échoue
    hybrid_client_mock.openrouter.completer.side_effect = Exception("Rate limit")
    # Ollama OK
    hybrid_client_mock.ollama.completer.return_value = CompletionResponse(
        text="Fallback local", model="qwen2.5:3b", usage_prompt_tokens=40, usage_completion_tokens=40, usage_total_tokens=80
    )

    requete = RequeteHybride(texte="Salut", user_id="u1", session_id="s1", type_route=TypeRoute.BAVARDAGE)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OLLAMA_LOCAL
    assert reponse.fallback_utilise is True
    assert "Fallback local" in reponse.texte


@pytest.mark.asyncio
async def test_fallback_openrouter_si_ollama_down_non_sensible(hybrid_client_mock):
    # Test fallback from OPENROUTER to OLLAMA_LOCAL (always allowed)
    # OpenRouter échoue
    hybrid_client_mock.openrouter.completer.side_effect = Exception("Rate limit")
    # Ollama OK
    hybrid_client_mock.ollama.completer.return_value = CompletionResponse(
        text="Fallback local", model="qwen2.5:3b", usage_prompt_tokens=40, usage_completion_tokens=40, usage_total_tokens=80
    )

    # Requête BAVARDAGE (primary = OPENROUTER)
    requete = RequeteHybride(texte="Salut", user_id="u1", session_id="s1", type_route=TypeRoute.BAVARDAGE)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OLLAMA_LOCAL
    assert reponse.fallback_utilise is True
    assert "Fallback local" in reponse.texte


@pytest.mark.asyncio
async def test_pas_fallback_openrouter_si_metier_sensible(hybrid_client_mock):
    # Ollama échoue
    hybrid_client_mock.ollama.completer.side_effect = Exception("Ollama down")
    # OpenRouter OK
    hybrid_client_mock.openrouter.completer.return_value = CompletionResponse(
        text="Fallback cloud", model="llama-3.1-8b:free", usage_prompt_tokens=45, usage_completion_tokens=45, usage_total_tokens=90
    )

    # Requête sensible (METIER_RH) -> PAS de fallback cloud
    requete = RequeteHybride(texte="Congés", user_id="u1", session_id="s1", type_route=TypeRoute.METIER_RH)
    reponse = await hybrid_client_mock.executer(requete)

    # Devrait échouer car pas de fallback autorisé pour données sensibles
    assert reponse.succes is False
    assert "services indisponibles" in reponse.texte


@pytest.mark.asyncio
async def test_budget_depasse_fallback_local(hybrid_client_mock):
    # Budget dépassé
    hybrid_client_mock.budget_jour.tokens_utilises = 50000

    requete = RequeteHybride(texte="Salut", user_id="u1", session_id="s1", type_route=TypeRoute.BAVARDAGE)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OLLAMA_LOCAL
    assert reponse.fallback_utilise is True


@pytest.mark.asyncio
async def test_stats_mise_a_jour(hybrid_client_mock):
    requete = RequeteHybride(texte="Test", user_id="u1", session_id="s1", type_route=TypeRoute.BAVARDAGE)
    await hybrid_client_mock.executer(requete)

    stats = hybrid_client_mock.get_stats()
    assert stats.total_requetes == 1
    assert stats.total_tokens == 150
    assert stats.par_cible["openrouter"] == 1
    assert stats.par_type_route["bavardage"] == 1