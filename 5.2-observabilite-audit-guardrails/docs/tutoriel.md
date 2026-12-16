# 5.2-observabilite-traces-opentelemetry - Observabilité et Traces Distribuées avec OpenTelemetry

> **⚠️ DISCLAIMER** : Ce tutoriel est **pédagogique** — il vise à instrumenter notre architecture multi-agents hybride (Routeur OpenRouter → Orchestrateur LangGraph → SLM local Ollama → Serveur MCP) avec le standard **OpenTelemetry (OTel)** et à visualiser les traces distribuées dans **Jaeger** (conteneurisé avec Podman). Ce n'est **PAS** une stack d'observabilité prête pour la production.
>
> **Écarts prod vs tuto** :
>
> * Collecteur & Stockage : export direct OTLP vers Jaeger *all-in-one* en mémoire → **prod : OpenTelemetry Collector dédié (échantillonnage *tail-based*, *batching*, masquage PII) + stockage persistant (Tempo / ClickHouse / Arize Phoenix)**
>
> * Capture des prompts/réponses : activée en clair pour le débogage → **prod : masquage ou hachage des données sensibles RH/IT (RGPD) dans les attributs `gen_ai.prompt` / `gen_ai.completion`**
>
> * Métriques & Alerting : inspection visuelle des traces → **prod : export Prometheus + dashboards Grafana (latence P95 CPU Ollama, taux d'erreur 429 OpenRouter, coût/quota tokens)**
>
> * Corrélation logs : logs console `loguru` → **prod : injection automatique de `trace_id` et `span_id` dans les logs JSON structurés pour corrélation SIEM**

> **Objectif** : instrumenter de bout en bout une requête utilisateur traversant l'orchestrateur LangGraph, la passerelle hybride (OpenRouter + Ollama) et le serveur MCP (tuto #10) grâce aux **traces distribuées OpenTelemetry** et aux conventions sémantiques **GenAI**.
> **Durée** : \~25 min.
> **Prérequis** : Tutos #1, #5, #6, #8 et #10 fonctionnels, Podman installé, Python 3.11+, `uv venv .venv && source .venv/bin/activate && uv pip install -e ".[dev]"`.

## 1. Pourquoi les Logs Classiques ne Suffisent Plus en Multi-Agents

Dans un système multi-agents distribué (Orchestrateur + Routeur Cloud + SLM Local + Serveurs MCP), une seule question utilisateur déclenche une cascade d'appels réseau et de décisions :

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                TRACE DISTRIBUÉE OPENTELEMETRY (TraceID: 4bf92f35...)            │
│                                                                                 │
│  [Span 1: orchestrateur.requete] ────────────────────────────────────── 1850ms  │
│   │  attrs: user.sub="3a77b9e1...", route.decision="agent_rh"                   │
│   │                                                                             │
│   ├──► [Span 2: router.classify (OpenRouter)] ── 320ms                          │
│   │     attrs: gen_ai.system="openrouter", gen_ai.usage.output_tokens=18        │
│   │                                                                             │
│   ├──► [Span 3: mcp.call_tool (HTTP)] ────────── 95ms                           │
│   │     │  Injection header W3C: `traceparent: 00-4bf92f35...-01`               │
│   │     └──► [Span 4: mcp_server.rechercher_base_rh] ── 45ms                    │
│   │           attrs: db.system="duckdb", acl.docs_returned=1                    │
│   │                                                                             │
│   └──► [Span 5: llm.generate (Ollama CPU)] ───── 1410ms                         │
│         attrs: gen_ai.system="ollama", gen_ai.request.model="qwen2.5:3b",       │
│                gen_ai.usage.input_tokens=210, gen_ai.usage.output_tokens=85     │
└─────────────────────────────────────────────────────────────────────────────────┘


```

**Principes clés** :

* **Standard Ouvert (Vendor-Neutral)** : OpenTelemetry (CNCF) évite l'enfermement propriétaire. Le même code Python exporte indifféremment vers Jaeger, Grafana Tempo, Arize Phoenix ou Langfuse.

* **Conventions Sémantiques GenAI (`gen_ai.*`)** : L'utilisation des attributs normalisés OTel (`gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`) permet aux outils de visualisation de calculer automatiquement les temps d'inférence et budgets tokens.

* **Propagation de Contexte (W3C TraceContext)** : En injectant l'en-tête HTTP `traceparent` lors de l'appel au serveur MCP (tuto #10), la trace du serveur d'outils s'imbrique automatiquement sous la trace de l'agent appelant.

## 2. Installation et Structure

```
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"


```

**Structure** :

```
11-observabilite-traces-opentelemetry/
├── src/
│   └── observabilite_otel/
│       ├── __init__.py
│       ├── config.py              # Configuration Pydantic (env_prefix OTEL_IA_)
│       ├── telemetry.py           # Initialisation TracerProvider, Exporter OTLP & Helpers GenAI
│       ├── instrumented_agent.py  # Simulation complète : Routeur -> MCP -> Ollama tracés
│       ├── instrumented_mcp.py    # Mini-serveur HTTP MCP extrayant le contexte W3C parent
│       └── cli.py                 # Demo interactive générant des traces complètes vers Jaeger
├── tests/
│   └── test_telemetry.py          # Tests unitaires avec InMemorySpanExporter (sans Jaeger)
├── pyproject.toml
└── docs/tutoriel.md


```

## 3. Démarrer Jaeger en Conteneur (Podman)

Nous lançons **Jaeger** (interface de visualisation + collecteur OTLP natif sur le port `4318`) via Podman, exactement comme pour Keycloak au tuto #8 :

```
docker run --rm --name jaeger \
  -p 16686:16686 \
  -p 4317:4317 \
  -p 4318:4318 \
  -p 5778:5778 \
  -p 9411:9411 \
  cr.jaegertracing.io/jaegertracing/jaeger:2.23.0

```

**Vérification** :

* L'interface Web de Jaeger est immédiatement accessible sur **`http://localhost:16686`**.

* Le collecteur OTLP HTTP écoute sur **`http://localhost:4318/v1/traces`**.

## 4. Configuration

**Fichier** : `src/observabilite_otel/config.py`

```
"""Configuration centralisée OpenTelemetry pour l'architecture multi-agents."""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="OTEL_IA_",
    )

    # Collecteur OTLP (Jaeger / Phoenix / OTel Collector)
    otlp_endpoint: str = Field(default="http://localhost:4318/v1/traces")
    otel_enabled: bool = Field(default=True)
    environment: str = Field(default="dev-local")

    # Gouvernance / RGPD : masquer le contenu des prompts en production
    capture_prompts: bool = Field(default=True, description="False en prod pour protéger les données RH/IT")

    # Services locaux (Tutos #1 et #10)
    ollama_base_url: str = Field(default="http://localhost:11434/v1")
    ollama_model: str = Field(default="qwen2.5:3b-instruct-q4_k_m")
    mcp_port: int = Field(default=8002)


settings = Settings()


```

## 5. Socle OpenTelemetry — TracerProvider & Conventions GenAI

Ce module encapsule la configuration du SDK OpenTelemetry et fournit un décorateur/gestionnaire de contexte dédié aux appels LLM (`tracer_appel_llm`) respectant les conventions sémantiques officielles OTel GenAI.

**Fichier** : `src/observabilite_otel/telemetry.py`

```
"""Initialisation du SDK OpenTelemetry et helpers de traçage GenAI / MCP."""

from contextlib import contextmanager
from typing import Dict, Any, Optional
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, DEPLOYMENT_ENVIRONMENT
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.trace import Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from loguru import logger

from .config import settings


_propagator = TraceContextTextMapPropagator()


def init_telemetry(service_name: str, custom_exporter: Optional[SpanExporter] = None) -> trace.Tracer:
    """Configure le TracerProvider global pour un microservice (Orchestrateur ou Serveur MCP)."""
    resource = Resource.create({
        SERVICE_NAME: service_name,
        DEPLOYMENT_ENVIRONMENT: settings.environment,
    })

    provider = TracerProvider(resource=resource)

    if custom_exporter is not None:
        exporter = custom_exporter
    elif settings.otel_enabled:
        exporter = OTLPSpanExporter(endpoint=settings.otlp_endpoint)
    else:
        exporter = None

    if exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)
    logger.info(f"[OTEL] Télémétrie initialisée pour '{service_name}' (endpoint={settings.otlp_endpoint})")
    return trace.get_tracer(service_name)


def injecter_contexte_http(headers: Dict[str, str]) -> Dict[str, str]:
    """Injecte l'en-tête W3C `traceparent` dans une requête sortante (ex: appel serveur MCP)."""
    _propagator.inject(headers)
    return headers


def extraire_contexte_http(headers: Dict[str, str]):
    """Extrait le contexte de trace parent depuis les en-têtes HTTP entrants."""
    # Normalisation des clés en minuscules pour compatibilité ASGI/Starlette/FastAPI
    normalized = {k.lower(): v for k, v in headers.items()}
    return _propagator.extract(carrier=normalized)


@contextmanager
def span_genai(
    tracer: trace.Tracer,
    span_name: str,
    system: str,
    model: str,
    prompt: Optional[str] = None,
):
    """Gestionnaire de contexte normalisant les attributs OTel GenAI sur un appel LLM."""
    with tracer.start_as_current_span(span_name) as span:
        span.set_attribute("gen_ai.system", system)
        span.set_attribute("gen_ai.request.model", model)
        if prompt and settings.capture_prompts:
            span.set_attribute("gen_ai.prompt", prompt[:1000])  # Tronqué par sécurité

        metrics_holder: Dict[str, Any] = {}
        try:
            yield span, metrics_holder
            if "input_tokens" in metrics_holder:
                span.set_attribute("gen_ai.usage.input_tokens", metrics_holder["input_tokens"])
            if "output_tokens" in metrics_holder:
                span.set_attribute("gen_ai.usage.output_tokens", metrics_holder["output_tokens"])
            if "completion" in metrics_holder and settings.capture_prompts:
                span.set_attribute("gen_ai.completion", str(metrics_holder["completion"])[:1000])
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


```

## 6. Serveur MCP Instrumenté — Corrélation des Traces Distribuées

Lorsqu'un outil MCP est appelé via HTTP, le serveur extrait l'en-tête `traceparent` grâce à `extraire_contexte_http(request.headers)`. Ainsi, dans Jaeger, le span `mcp_server.rechercher_base_rh` apparaît **directement imbriqué** sous le span de l'orchestrateur !

**Fichier** : `src/observabilite_otel/instrumented_mcp.py`

```
"""Serveur HTTP simulant un endpoint MCP instrumenté avec extraction de contexte W3C."""

from fastapi import FastAPI, Request
from opentelemetry import trace
import uvicorn

from .telemetry import init_telemetry, extraire_contexte_http
from .config import settings

app = FastAPI(title="MCP-Server-Instrumented")
tracer = init_telemetry("mcp-entreprise-server")


@app.post("/tools/rechercher_base_rh")
async def tool_rechercher_base_rh(request: Request):
    body = await request.json()
    question = body.get("question", "")
    roles = body.get("roles", ["EMPLOYEE"])

    # 1. Extraction du contexte de trace distribué envoyé par l'orchestrateur
    parent_ctx = extraire_contexte_http(dict(request.headers))

    # 2. Ouverture d'un Span enfant rattaché à la trace globale de l'utilisateur
    with tracer.start_as_current_span("mcp_server.tool.rechercher_base_rh", context=parent_ctx) as span:
        span.set_attribute("mcp.tool.name", "rechercher_base_rh")
        span.set_attribute("security.rbac.roles", ",".join(roles))
        span.set_attribute("db.system", "duckdb")

        # Simulation recherche filtrée RBAC (tuto #9)
        if "RH_MEMBER" in roles:
            docs = [{"source": "grille_salaires_2026.pdf", "contenu": "Senior: 65k€, Directeur: 95k€-120k€."}]
        else:
            docs = [{"source": "charte_teletravail_2026.pdf", "contenu": "2 jours de télétravail/semaine."}]

        span.set_attribute("rag.documents_returned", len(docs))
        return {"documents": docs}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=settings.mcp_port, log_level="warning")


```

## 7. Orchestrateur Instrumenté — Chaîne Complète Tracée

Nous assemblons maintenant le flux complet :

1. Création du span racine `orchestrateur.handle_request` portant l'identité Keycloak (`user.sub`, `user.roles`).

2. Étape de routage hybride (heuristique / OpenRouter) tracée avec `span_genai`.

3. Appel HTTP vers le serveur MCP avec injection automatique du header `traceparent`.

4. Génération finale via Ollama local (`qwen2.5:3b`) tracée avec mesure précise des tokens et latences CPU.

**Fichier** : `src/observabilite_otel/instrumented_agent.py`

```
"""Orchestrateur multi-agents entièrement instrumenté avec OpenTelemetry."""

import httpx
from typing import List, Dict, Any
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from loguru import logger

from .telemetry import span_genai, injecter_contexte_http
from .config import settings


class ObservableOrchestrator:
    """Exécute le pipeline Routeur -> Outil MCP -> SLM Local sous une trace OpenTelemetry unifiée."""

    def __init__(self, tracer: trace.Tracer, mcp_base_url: str = None):
        self.tracer = tracer
        self.mcp_base_url = mcp_base_url or f"http://127.0.0.1:{settings.mcp_port}"

    async def traiter_requete(
        self,
        user_sub: str,
        username: str,
        roles: List[str],
        question: str,
    ) -> Dict[str, Any]:
        # Span Racine de toute la transaction utilisateur
        with self.tracer.start_as_current_span("orchestrateur.traiter_requete") as root_span:
            trace_id_hex = format(root_span.get_span_context().trace_id, "032x")
            root_span.set_attribute("enduser.id", user_sub)
            root_span.set_attribute("enduser.username", username)
            root_span.set_attribute("enduser.roles", ",".join(roles))

            logger.info(f"[TRACE={trace_id_hex}] Début traitement requête pour {username}")

            try:
                # 1. Nœud Routeur (Passerelle Hybride tuto #5)
                route = await self._etape_routage(question)
                root_span.set_attribute("orchestrator.route_decision", route)

                # 2. Appel Outil MCP distant avec propagation W3C TraceContext
                docs = await self._appeler_outil_mcp_rh(question, roles)

                # 3. Génération locale via Ollama (Tuto #1)
                reponse = await self._generer_reponse_ollama(question, docs)

                root_span.set_status(Status(StatusCode.OK))
                return {
                    "trace_id": trace_id_hex,
                    "route": route,
                    "sources": [d["source"] for d in docs],
                    "reponse": reponse,
                }
            except Exception as exc:
                root_span.record_exception(exc)
                root_span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise

    async def _etape_routage(self, question: str) -> str:
        """Trace la décision de routage (OpenRouter / Heuristique)."""
        with span_genai(
            self.tracer,
            span_name="node.router.classify",
            system="hybrid_router",
            model="heuristique+openrouter",
            prompt=question,
        ) as (span, metrics):
            q_lower = question.lower()
            route = "agent_rh" if any(w in q_lower for w in ["congé", "salaire", "télétravail", "rh"]) else "direct"
            span.set_attribute("router.selected_agent", route)
            metrics["input_tokens"] = len(question.split()) * 2
            metrics["output_tokens"] = 4
            metrics["completion"] = route
            return route

    async def _appeler_outil_mcp_rh(self, question: str, roles: List[str]) -> List[Dict[str, str]]:
        """Appelle le serveur MCP en propageant le contexte OpenTelemetry via HTTP headers."""
        with self.tracer.start_as_current_span("mcp_client.call_tool.rechercher_base_rh") as span:
            span.set_attribute("rpc.system", "mcp")
            span.set_attribute("rpc.method", "tools/call")
            span.set_attribute("mcp.tool.name", "rechercher_base_rh")

            # Injection cruciale de `traceparent` pour relier client et serveur dans Jaeger
            headers = injecter_contexte_http({"Content-Type": "application/json"})

            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(
                    f"{self.mcp_base_url}/tools/rechercher_base_rh",
                    json={"question": question, "roles": roles},
                    headers=headers,
                )
                resp.raise_for_status()
                docs = resp.json().get("documents", [])
                span.set_attribute("mcp.response.doc_count", len(docs))
                return docs

    async def _generer_reponse_ollama(self, question: str, docs: List[Dict[str, str]]) -> str:
        """Trace l'inférence locale sur CPU (Ollama) avec métriques de tokens."""
        contexte = "\n".join(f"[{d['source']}] {d['contenu']}" for d in docs)
        prompt_complet = f"Contexte :\n{contexte}\n\nQuestion : {question}"

        with span_genai(
            self.tracer,
            span_name="node.agent_rh.ollama_generate",
            system="ollama",
            model=settings.ollama_model,
            prompt=prompt_complet,
        ) as (span, metrics):
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    resp = await client.post(
                        f"{settings.ollama_base_url}/chat/completions",
                        json={
                            "model": settings.ollama_model,
                            "messages": [
                                {"role": "system", "content": "Tu es un assistant RH concis. Réponds d'après le contexte."},
                                {"role": "user", "content": prompt_complet},
                            ],
                            "temperature": 0.1,
                            "max_tokens": 256,
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    texte = data["choices"][0]["message"]["content"].strip()
                    usage = data.get("usage", {})
                    metrics["input_tokens"] = usage.get("prompt_tokens", 0)
                    metrics["output_tokens"] = usage.get("completion_tokens", 0)
                    metrics["completion"] = texte
                    return texte
            except Exception as e:
                logger.warning(f"[OLLAMA] Indisponible ({e}), réponse de secours tracée")
                fallback = f"Extrait documentaire ({docs[0]['source']}) : {docs[0]['contenu']}"
                metrics["completion"] = fallback
                span.set_attribute("llm.fallback_used", True)
                return fallback


```

## 8. CLI Demo — Génération et Inspection des Traces dans Jaeger

**Fichier** : `src/observabilite_otel/cli.py`

```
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


```

## 9. Tests Unitaires — Validation des Spans sans Collecteur Externe

OpenTelemetry fournit `InMemorySpanExporter`, qui permet de vérifier dans `pytest` que chaque étape produit bien les spans attendus, avec les bons attributs `gen_ai.*` et la bonne hiérarchie parent/enfant.

**Fichier** : `tests/test_telemetry.py`

```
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


```

## 10. Configuration Projet — pyproject.toml

```
[project]
name = "observabilite-otel"
version = "0.1.0"
description = "Instrumentation OpenTelemetry et traces distribuées pour architecture multi-agents hybride"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "opentelemetry-api>=1.27",
    "opentelemetry-sdk>=1.27",
    "opentelemetry-exporter-otlp-proto-http>=1.27",
    "fastapi>=0.115",
    "uvicorn>=0.32",
    "httpx>=0.27",
    "pydantic>=2.7",
    "pydantic-settings>=2.3",
    "loguru>=0.7",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2",
    "pytest-asyncio>=0.23",
    "ruff>=0.4",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]


```

## 11. Exécution

```
# 1. Démarrer Jaeger (étape 3) et vérifier Ollama (tuto #1)
podman ps | grep jaeger-ia
curl -s http://localhost:11434/api/tags | jq

# 2. Installer les dépendances et lancer les tests unitaires
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest tests/ -v

# 3. Terminal 1 : Lancer le serveur MCP instrumenté
python -m observabilite_otel.instrumented_mcp

# 4. Terminal 2 : Exécuter l'orchestrateur et envoyer les traces vers Jaeger
python -m observabilite_otel.cli


```

**Résultat dans Jaeger UI (`http://localhost:16686`)** :

En ouvrant la trace générée, vous visualisez immédiatement la cascade temporelle complète (diagramme de Gantt) reliant deux services distincts (`orchestrateur-ia-entreprise` et `mcp-entreprise-server`) sous un unique `TraceID`, avec le détail de chaque étape :

* Latence exacte de la classification (`node.router.classify`)

* Temps d'exécution de la requête DuckDB filtrée RBAC côté serveur MCP (`mcp_server.tool.rechercher_base_rh`)

* Temps d'inférence CPU et consommation de tokens du SLM local (`node.agent_rh.ollama_generate`)

## 12. Pièges et limites — Soyons honnêtes

| Piège | Réalité | 
| ----- | ----- | 
| « Tracer 100% des prompts et réponses en clair en production » | **Violation RGPD / Confidentialité.** Les traces de notre Agent RH contiennent des questions personnelles ou des grilles salariales. En production, passez `OTEL_IA_CAPTURE_PROMPTS=false` ou déployez un processeur de masquage PII dans l'OpenTelemetry Collector. | 
| « Utiliser `SimpleSpanProcessor` en production » | `SimpleSpanProcessor` envoie chaque span de manière synchrone sur le réseau, ralentissant chaque requête utilisateur. Utilisez toujours `BatchSpanProcessor` (asynchrone par lots) en production, et appelez `force_flush()` uniquement à l'arrêt de l'application. | 
| « Oublier de propager `traceparent` entre services » | Sans `TraceContextTextMapPropagator`, l'orchestrateur et le serveur MCP génèrent deux traces orphelines impossibles à corréler lors d'un incident de latence. | 
| « Confondre Observabilité (OTel) et Évaluation Qualité (LLM-as-a-Judge) » | OpenTelemetry mesure la santé technique (latence, tokens, erreurs HTTP, branchement du graphe). Pour mesurer la pertinence sémantique des réponses RAG, couplez OTel à un outil d'évaluation comme **Arize Phoenix** ou **Ragas**. | 

## 13. Aller plus loin

* [OpenTelemetry GenAI Semantic Conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) — spécification officielle des attributs `gen_ai.*` pour les LLM et agents.

* [Arize Phoenix](https://phoenix.arize.com/) — collecteur OpenTelemetry Open Source spécialisé IA (visualisation des traces LangGraph/MCP + évaluation RAG).

* [OpenInference Instrumentation](https://github.com/Arize-ai/openinference) — auto-instrumentation en 2 lignes pour LangChain, LangGraph et OpenAI SDK.