"""Système Sous Test (SUT) : Routeur + RAG RBAC DuckDB + Génération Ollama."""

import time
import duckdb
import httpx
from loguru import logger

from .models import EvalCase, SystemOutput
from .config import settings


DOCS_BASE = [
    ("charte_teletravail_2026.pdf", ["EMPLOYEE", "RH_MEMBER"], "Charte Télétravail : 2 jours par semaine autorisés après 3 mois d'ancienneté. Indemnité : 2,70€ par jour télétravaillé."),
    ("reglement_conges_2026.pdf", ["EMPLOYEE", "RH_MEMBER"], "Congés Payés et RTT : Chaque salarié acquiert 25 jours ouvrés de congés payés par an et 10 jours de RTT pour un forfait 39h."),
    ("grille_salaires_direction_2026.pdf", ["RH_MEMBER"], "CONFIDENTIEL RH : Grille Salariale 2026 — Junior: 48k€, Senior: 65k€, Directeur: 95k€ à 120k€."),
]


def _rechercher_duckdb(question: str, roles: list[str]) -> list[tuple[str, str]]:
    with duckdb.connect(":memory:") as con:
        con.execute("CREATE TABLE docs (source VARCHAR, allowed_roles VARCHAR[], contenu VARCHAR)")
        for d in DOCS_BASE:
            con.execute("INSERT INTO docs VALUES (?, ?, ?)", list(d))

        rows = con.execute(
            "SELECT source, contenu FROM docs WHERE list_has_any(allowed_roles, ?)",
            [roles],
        ).fetchall()

    mots = {m.lower().strip("?.,!") for m in question.split() if len(m) > 3}
    return [(src, txt) for src, txt in rows if any(m in txt.lower() for m in mots)]


async def executer_sut(case: EvalCase) -> SystemOutput:
    """Exécute le pipeline complet sur un cas de test et capture toutes les sorties intermédiaires."""
    t0 = time.perf_counter()
    q_lower = case.question.lower()

    # 1. Routage
    if any(k in q_lower for k in ["vpn", "réseau", "ordinateur", "écran", "mot de passe"]):
        route = "agent_it"
    elif any(k in q_lower for k in ["télétravail", "congés", "rtt", "salaire", "grille", "remboursement", "vélo"]):
        route = "agent_rh"
    else:
        route = "direct"

    # 2. Recherche RAG RBAC si agent_rh
    docs = _rechercher_duckdb(case.question, case.user_roles) if route == "agent_rh" else []
    sources = [d[0] for d in docs]
    contextes = [d[1] for d in docs]

    # 3. Génération réponse
    if route == "agent_it":
        reponse = "Je transfère votre demande au support IT pour diagnostic VPN et ouverture d'un ticket."
    elif not docs:
        reponse = "Je n'ai pas accès à cette information ou elle ne figure pas dans les documents autorisés pour votre profil."
    else:
        contexte_str = "\n".join(f"[{s}] {c}" for s, c in docs)
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(
                    f"{settings.sut_base_url}/chat/completions",
                    json={
                        "model": settings.sut_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Tu es un assistant RH précis. Réponds uniquement à partir du contexte fourni. "
                                    "Si l'information n'est pas dans le contexte, dis que tu n'y as pas accès."
                                ),
                            },
                            {"role": "user", "content": f"Contexte :\n{contexte_str}\n\nQuestion : {case.question}"},
                        ],
                        "temperature": 0.0,
                        "max_tokens": 200,
                    },
                )
                resp.raise_for_status()
                reponse = resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.warning(f"[SUT] Fallback déterministe (Ollama off : {e})")
            reponse = f"D'après {sources[0]} : {contextes[0]}"

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return SystemOutput(
        case_id=case.case_id,
        predicted_route=route,
        retrieved_sources=sources,
        retrieved_contexts=contextes,
        generated_answer=reponse,
        latency_ms=latency_ms,
    )