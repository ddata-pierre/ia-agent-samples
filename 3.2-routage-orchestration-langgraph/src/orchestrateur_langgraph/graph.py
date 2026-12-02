"""Construction du StateGraph LangGraph avec checkpoints SQLite."""

import aiosqlite
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from loguru import logger

from .state import GraphState, create_initial_state
from .nodes.router_node import router_node
from .nodes.agent_rh_node import agent_rh_node
from .nodes.agent_it_node import agent_it_node
from .nodes.synthesis_node import synthesis_node
from .edges import route_after_router, route_after_agents, should_interrupt_hitl
from .config import settings


async def create_graph() -> StateGraph:
    """Construit et compile le graphe d'états (async pour le checkpointer).

    Une nouvelle connexion aiosqlite est créée à chaque appel pour éviter
    les blocages d'event loop liés à une connexion SQLite persistante partagée.
    """

    # Builder
    builder = StateGraph(GraphState)

    # Nœuds
    builder.add_node("router", router_node)
    builder.add_node("agent_rh", agent_rh_node)
    builder.add_node("agent_it", agent_it_node)
    builder.add_node("synthesis", synthesis_node)

    # Edges (flux principal)
    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {
            "agent_rh": "agent_rh",
            "agent_it": "agent_it",
            "synthesis": "synthesis",
        },
    )
    builder.add_edge("agent_rh", "synthesis")
    builder.add_edge("agent_it", "synthesis")

    # Human-in-the-loop : interruption avant création ticket
    # Note: LangGraph 0.2+ utilise `interrupt` dans le nœud, pas edge conditionnel
    # Ici simplification : le nœud agent_it met hitl_pending=True
    # Le vrai pattern : yield interrupt() dans le nœud, reprise via Command(resume=...)

    builder.add_edge("synthesis", END)

    # Checkpointer SQLite async (persistance état + reprise)
    conn = await aiosqlite.connect(settings.checkpoints_db)
    checkpointer = AsyncSqliteSaver(conn)

    # Compile
    graph = builder.compile(checkpointer=checkpointer)

    logger.info("Graphe LangGraph compilé avec checkpoints SQLite")
    return graph


async def executer_orchestrateur(user_id: str, session_id: str, requete: str) -> GraphState:
    """Point d'entrée : exécute le graphe pour une requête.

    Crée un nouveau graphe + checkpointer à chaque appel pour éviter tout
    blocage de boucle d'événements lié à une connexion SQLite persistante.
    """
    initial_state = create_initial_state(user_id, session_id, requete)

    # Config pour checkpointer (thread_id = session_id)
    config = {"configurable": {"thread_id": session_id}}

    # Nouveau graphe à chaque appel (pas de cache global)
    graph = await create_graph()

    try:
        # Exécution
        final_state = await graph.ainvoke(initial_state, config=config)
    finally:
        # Fermer la connexion aiosqlite du checkpointer pour libérer les ressources
        checkpointer = graph.checkpointer
        if checkpointer is not None and hasattr(checkpointer, "conn"):
            try:
                await checkpointer.conn.close()
            except Exception:
                pass

    return final_state


async def reprendre_apres_hitl(session_id: str, reponse_utilisateur: str) -> GraphState:
    """Reprend le graphe après human-in-the-loop (validation ticket).

    Recharge l'état checkpointé, injecte la réponse utilisateur, puis relance
    le graphe. agent_it_node détecte hitl_reponse et ne refait pas la classification.
    """

    config = {"configurable": {"thread_id": session_id}}

    # Nouveau graphe à chaque appel
    graph = await create_graph()

    try:
        # Recharger l'état checkpointé de la session
        checkpoint = await graph.aget_state(config)
        if checkpoint and checkpoint.values:
            state = dict(checkpoint.values)
        else:
            state = create_initial_state("unknown", session_id, "")

        # Injecte la réponse utilisateur et lève l'attente HITL
        state["hitl_reponse"] = reponse_utilisateur
        state["hitl_pending"] = False

        # Relance le graphe : agent_it_node verra hitl_reponse et passera à la synthèse
        final_state = await graph.ainvoke(state, config=config)
    finally:
        checkpointer = graph.checkpointer
        if checkpointer is not None and hasattr(checkpointer, "conn"):
            try:
                await checkpointer.conn.close()
            except Exception:
                pass

    return final_state
