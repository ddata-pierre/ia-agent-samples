"""Démonstration bout-en-bout générant des traces distribuées visibles dans Jaeger."""

import asyncio
import sys
from opentelemetry import trace
from loguru import logger

from .telemetry import init_telemetry
from .instrumented_agent import ObservableOrchestrator


async def demo():
    tracer = init_telemetry("orchestrateur-ia-entreprise")
    orchestrator = ObservableOrchestrator(tracer=tracer)

    print("\n=== Observabilité OpenTelemetry (Orchestrateur -> MCP -> Ollama) ===")

    scenarios = [
        ("uuid-jean-01", "jean.dupont", ["EMPLOYEE"], "Quelles sont les règles de télétravail ?"),
        ("uuid-alice-02", "alice.martin", ["EMPLOYEE", "RH_MEMBER"], "Quelle est la grille des salaires 2026 ?"),
    ]

    for sub, username, roles, question in scenarios:
        print(f"\n👤 Requête de {username} ({roles}) : '{question}'")
        res = await orchestrator.traiter_requete(sub, username, roles, question)
        print(f"   🔍 Trace ID : {res['trace_id']}")
        print(f"   📂 Sources  : {res['sources']}")
        print(f"   🤖 Réponse  : {res['reponse']}")

    # Force l'envoi immédiat des spans en mémoire vers le collecteur Jaeger avant de quitter
    provider = trace.get_tracer_provider()
    if hasattr(provider, "force_flush"):
        provider.force_flush()

    print("\n📊 Ouvrez Jaeger UI sur http://localhost:16686")
    print("   Sélectionnez le service 'orchestrateur-ia-entreprise' et cliquez sur 'Find Traces' !\n")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())