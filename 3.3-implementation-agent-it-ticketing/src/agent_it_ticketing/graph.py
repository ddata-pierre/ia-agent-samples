import aiosqlite
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from loguru import logger

from .nodes import (
    AgentITState,
    init_agent_it_state,
    node_qualifier,
    node_poser_question,
    node_demander_confirmation,
    node_creer_ticket,
    node_annuler,
    router_agent_it,
)
from .config import settings

# Modules msgpack à enregistrer pour la sérialisation des énumérations
# Voir warning : "Deserializing unregistered type ... from checkpoint"
_ALLOWED_MSGPACK_MODULES = [
    ("agent_it_ticketing.models", "CategorieTicket"),
    ("agent_it_ticketing.models", "NiveauUrgence"),
]

async def build_agent_it_graph():
    """Compile le graphe d'états IT avec checkpointer SQLite asynchrone."""
    builder = StateGraph(AgentITState)

    builder.add_node("qualifier", node_qualifier)
    builder.add_node("poser_question", node_poser_question)
    builder.add_node("demander_confirmation", node_demander_confirmation)
    builder.add_node("creer_ticket", node_creer_ticket)
    builder.add_node("annuler", node_annuler)

    builder.add_edge(START, "qualifier")
    builder.add_conditional_edges(
        "qualifier",
        router_agent_it,
        {
            "poser_question": "poser_question",
            "demander_confirmation": "demander_confirmation",
            "creer_ticket": "creer_ticket",
            "annuler": "annuler",
        },
    )

    # Chaque nœud de sortie termine le tour courant et sauvegarde l'état dans le checkpoint
    builder.add_edge("poser_question", END)
    builder.add_edge("demander_confirmation", END)
    builder.add_edge("creer_ticket", END)
    builder.add_edge("annuler", END)

    conn = await aiosqlite.connect(settings.checkpoints_db)
    # Configure le sérialiseur msgpack pour autoriser les énumérations du projet
    serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)
    checkpointer = AsyncSqliteSaver(conn, serde=serde)
    checkpointer.jsonplus_serde = serde
    return builder.compile(checkpointer=checkpointer)

async def traiter_tour_it(user_id: str, session_id: str, message_utilisateur: str) -> AgentITState:
    """Exécute un tour de conversation IT en reprenant l'état sauvegardé de la session."""
    config = {"configurable": {"thread_id": session_id}}
    graph = await build_agent_it_graph()

    try:
        checkpoint = await graph.aget_state(config)

        # Si une conversation est déjà en cours et non terminée (ticket non créé et non annulé)
        if checkpoint and checkpoint.values and checkpoint.values.get("action_requise_utilisateur"):
            state = dict(checkpoint.values)
            state["dernier_message_user"] = message_utilisateur
        else:
            # Nouveau ticket
            state = init_agent_it_state(user_id, session_id, message_utilisateur)

        final_state = await graph.ainvoke(state, config=config)
        return final_state

    finally:
        if graph.checkpointer and hasattr(graph.checkpointer, "conn"):
            try:
                await graph.checkpointer.conn.close()
            except Exception:
                pass
