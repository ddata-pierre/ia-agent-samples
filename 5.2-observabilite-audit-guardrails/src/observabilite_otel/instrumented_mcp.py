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


