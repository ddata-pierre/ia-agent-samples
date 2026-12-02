"""Nœud Agent RH : RAG local (DuckDB/Qdrant) + génération Ollama."""

import asyncio

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from ..state import GraphState, ResultatAgent
from ..config import settings

# Timeout appel LLM Ollama (évite blocage infini si modèle non chargé / Ollama down)
LLM_TIMEOUT_SECONDS = settings.ollama_timeout

# On réutilise le pipeline RAG du tuto #3 (import dynamique pour éviter dépendance circulaire)
# En prod : package partagé 'rag_pipeline'
async def rechercher_rag(question: str, top_k: int = 5) -> list[dict]:
    """Appel au pipeline RAG (à adapter selon votre implémentation tuto #3)."""
    # Placeholder : à remplacer par vrai appel RAG
    # from rag_pipeline import RAGPipeline
    # pipeline = RAGPipeline()
    # return pipeline.rechercher(question, top_k)

    # Mock pour demo
    return [
        {"contenu": "Politique congés 2024 : 25 jours ouvrés/an.", "source": "politique_conges.pdf", "score": 0.92},
        {"contenu": "Télétravail : 2 jours/semaine max, accord manager requis.", "source": "charte_teletravail.pdf", "score": 0.87},
    ]


RH_SYSTEM_PROMPT = """Tu es un assistant RH expert. Réponds UNIQUEMENT en t'appuyant sur les documents fournis.
Si l'info n'est pas dans les docs, dis-le honnêtement : "Cette information n'est pas dans ma base de connaissances."
Style : professionnel, concis, français. Cite tes sources (nom fichier)."""


async def agent_rh_node(state: GraphState) -> GraphState:
    """Nœud Agent RH : recherche RAG + génération."""
    logger.info(f"[AGENT_RH] Traitement requête RH")

    # 1. Recherche RAG
    docs = await rechercher_rag(state["requete_utilisateur"], settings.rag_top_k)

    if not docs:
        state["resultat_rh"] = ResultatAgent(
            agent="agent_rh",
            succes=False,
            contenu="Aucun document pertinent trouvé dans la base RH.",
            metadata={"docs_trouves": 0},
        )
        state["historique_noeuds"].append("agent_rh")
        return state

    # 2. Construis prompt avec contexte RAG
    contexte_docs = "\n\n".join(
        f"[SOURCE: {d['source']} | SCORE: {d['score']:.2f}]\n{d['contenu']}"
        for d in docs
    )

    messages = [
        SystemMessage(content=RH_SYSTEM_PROMPT),
        SystemMessage(content=f"DOCUMENTS PERTINENTS :\n{contexte_docs}"),
        HumanMessage(content=state["requete_utilisateur"]),
    ]

    # 3. Génération Ollama local (avec timeout pour éviter blocage infini)
    llm = ChatOpenAI(
        base_url=settings.ollama_base_url,
        api_key="ollama",  # Dummy pour compatibilité
        model=settings.ollama_model,
        temperature=settings.ollama_temperature,
        max_tokens=1024,
    )

    try:
        logger.info(f"[AGENT_RH] Appel LLM Ollama (timeout={LLM_TIMEOUT_SECONDS}s)")
        async with asyncio.timeout(LLM_TIMEOUT_SECONDS):
            response = await llm.ainvoke(messages)
        reponse = response.content.strip()
        tokens_in = response.usage_metadata.get("input_tokens", 0) if hasattr(response, 'usage_metadata') else 0
        tokens_out = response.usage_metadata.get("output_tokens", 0) if hasattr(response, 'usage_metadata') else 0

        state["resultat_rh"] = ResultatAgent(
            agent="agent_rh",
            succes=True,
            contenu=reponse,
            metadata={
                "docs_utilises": len(docs),
                "sources": [d["source"] for d in docs],
                "scores": [d["score"] for d in docs],
            },
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
    except asyncio.TimeoutError:
        logger.error(f"[AGENT_RH] Timeout LLM après {LLM_TIMEOUT_SECONDS}s")
        state["resultat_rh"] = ResultatAgent(
            agent="agent_rh",
            succes=False,
            contenu="Le service Ollama ne répond pas (timeout). Veuillez réessayer plus tard ou vérifier qu'Ollama est lancé.",
            metadata={"docs_trouves": len(docs), "timeout": True},
        )
    except Exception as e:
        logger.error(f"[AGENT_RH] Erreur génération: {e}")
        state["resultat_rh"] = ResultatAgent(
            agent="agent_rh",
            succes=False,
            contenu=f"Erreur lors de la génération: {e}",
            metadata={"docs_trouves": len(docs)},
        )

    state["historique_noeuds"].append("agent_rh")
    return state
