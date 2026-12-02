"""Fonctions de décision (edges) pour le graphe LangGraph."""

from .state import GraphState


def route_after_router(state: GraphState) -> str:
    """Décide le prochain nœud après le routeur."""
    decision = state.get("route_decision", "direct")

    if decision == "agent_rh":
        return "agent_rh"
    elif decision == "agent_it":
        return "agent_it"
    else:
        return "synthesis"  # Direct -> synthèse (pas d'agent spécialisé)


def route_after_agents(state: GraphState) -> str:
    """Après agent RH ou IT -> toujours synthèse."""
    return "synthesis"


def should_interrupt_hitl(state: GraphState) -> bool:
    """Vérifie si human-in-the-loop requis (validation ticket)."""
    return state.get("hitl_pending", False) and state.get("hitl_reponse") is None