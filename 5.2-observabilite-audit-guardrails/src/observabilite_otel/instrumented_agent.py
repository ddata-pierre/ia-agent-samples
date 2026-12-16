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


