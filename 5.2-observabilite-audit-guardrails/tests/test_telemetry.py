"""Tests unitaires d'instrumentation OpenTelemetry (InMemorySpanExporter)."""

import pytest
from unittest.mock import AsyncMock, patch
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from observabilite_otel.instrumented_agent import ObservableOrchestrator


@pytest.fixture
def otel_memory_tracer():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test-orchestrateur")
    return tracer, exporter


@pytest.mark.asyncio
async def test_trace_hierarchie_et_attributs_genai(otel_memory_tracer):
    tracer, exporter = otel_memory_tracer
    orchestrator = ObservableOrchestrator(tracer=tracer)

    # Mock des appels réseau (MCP et Ollama) pour tester purement l'instrumentation
    with patch.object(
        orchestrator,
        "_appeler_outil_mcp_rh",
        new=AsyncMock(return_value=[{"source": "charte.pdf", "contenu": "2 jours/semaine"}]),
    ), patch.object(
        orchestrator,
        "_generer_reponse_ollama",
        new=AsyncMock(return_value="Vous avez droit à 2 jours de télétravail."),
    ):
        res = await orchestrator.traiter_requete(
            user_sub="sub-123",
            username="jean.dupont",
            roles=["EMPLOYEE"],
            question="Combien de jours de télétravail ?",
        )

    spans = exporter.get_finished_spans()
    noms_spans = [s.name for s in spans]

    # Vérifie que les spans attendus ont été émis
    assert "node.router.classify" in noms_spans
    assert "orchestrateur.traiter_requete" in noms_spans

    # Vérifie que tous les spans partagent exactement le même TraceID
    trace_ids = {format(s.context.trace_id, "032x") for s in spans}
    assert len(trace_ids) == 1
    assert res["trace_id"] in trace_ids

    # Vérifie les attributs d'identité sur le span racine
    root_span = next(s for s in spans if s.name == "orchestrateur.traiter_requete")
    assert root_span.attributes["enduser.id"] == "sub-123"
    assert root_span.attributes["orchestrator.route_decision"] == "agent_rh"