"""Graphe LangGraph propageant l'identité Keycloak via RunnableConfig."""

import asyncio
from typing import TypedDict, List, Dict, Any
import aiosqlite
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from loguru import logger

from .models import UserClaims
from .security import SecurityMiddleware
from .vector_store import SecureRHVectorStore
from .config import settings


class SecureRAGState(TypedDict):
    """État du graphe : contient uniquement les données métier, JAMAIS le JWT."""
    requete: str
    sources_consultees: List[str]
    nb_docs_autorises: int
    reponse_finale: str


RH_SECURE_SYSTEM_PROMPT = """Tu es l'assistant RH sécurisé de l'entreprise.
Réponds à la question de l'utilisateur UNIQUEMENT à partir des extraits documentaires fournis ci-dessous.
RÈGLES STRICTES :
- Si les extraits fournis ne contiennent pas la réponse (par exemple si l'information est confidentielle ou absente), réponds exactement : "Je n'ai pas accès à cette information ou elle ne figure pas dans les documents autorisés pour votre profil."
- Ne cherche jamais à deviner ou extrapoler des chiffres non présents dans le contexte.
- Cite le nom du document source utilisé."""


async def node_rag_rh_securise(state: SecureRAGState, config: RunnableConfig) -> SecureRAGState:
    """Nœud Agent RH : récupère UserClaims depuis RunnableConfig et exécute le RAG filtré."""
    configurable = config.get("configurable", {})
    user_claims: UserClaims = configurable.get("user_claims")

    if not user_claims:
        raise PermissionError("Contexte d'identité manquant dans RunnableConfig.")

    # 1. Recherche documentaire filtrée par les rôles Keycloak de l'utilisateur
    store = SecureRHVectorStore()
    docs = store.rechercher_securise(state["requete"], user_claims=user_claims, top_k=3)

    state["nb_docs_autorises"] = len(docs)
    state["sources_consultees"] = [d.source for d in docs]

    if not docs:
        state["reponse_finale"] = (
            "Je n'ai pas accès à cette information ou elle ne figure pas dans les documents "
            "autorisés pour votre profil."
        )
        return state

    # 2. Construction du contexte strictement limité aux documents autorisés
    contexte = "\n\n".join(
        f"[SOURCE: {d.source} | CLASSIFICATION: {d.classification.value}]\n{d.contenu}"
        for d in docs
    )

    llm = ChatOpenAI(
        base_url=settings.ollama_base_url,
        api_key="ollama",
        model=settings.ollama_model,
        temperature=0.1,
        max_tokens=512,
    )

    messages = [
        SystemMessage(content=RH_SECURE_SYSTEM_PROMPT),
        SystemMessage(content=f"DOCUMENTS AUTORISÉS POUR {user_claims.username} :\n{contexte}"),
        HumanMessage(content=state["requete"]),
    ]

    try:
        async with asyncio.timeout(settings.ollama_timeout):
            response = await llm.ainvoke(messages)
        state["reponse_finale"] = response.content.strip()
    except Exception as e:
        logger.error(f"[RAG-NODE] Erreur génération Ollama : {e}")
        # Fallback déterministe pour la démo si Ollama est arrêté
        state["reponse_finale"] = f"[Mode sans LLM] Extrait pertinent ({docs[0].source}) : {docs[0].contenu}"

    return state


async def executer_requete_securisee(
    bearer_token: str,
    session_id: str,
    requete: str,
    validator: SecurityMiddleware = None,
) -> SecureRAGState:
    """Point d'entrée sécurisé : valide le JWT, extrait le sub, et exécute le graphe."""
    sec = validator or SecurityMiddleware()

    # 1. Validation cryptographique avant même d'ouvrir le graphe
    user_claims = sec.verifier_token(bearer_token)

    # 2. Cloisonnement du thread_id par le `sub` immuable Keycloak
    thread_id_securise = f"{user_claims.sub}:{session_id}"

    builder = StateGraph(SecureRAGState)
    builder.add_node("rag_rh", node_rag_rh_securise)
    builder.add_edge(START, "rag_rh")
    builder.add_edge("rag_rh", END)

    conn = await aiosqlite.connect(settings.checkpoints_db)
    checkpointer = AsyncSqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)

    try:
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id_securise,
                "user_claims": user_claims,  # Propagé en mémoire uniquement
            }
        }
        initial_state = SecureRAGState(
            requete=requete,
            sources_consultees=[],
            nb_docs_autorises=0,
            reponse_finale="",
        )
        return await graph.ainvoke(initial_state, config=config)
    finally:
        await conn.close()