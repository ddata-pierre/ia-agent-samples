"""Nœud Synthèse : combine résultats agents -> réponse finale unifiée."""

from loguru import logger
from ..state import GraphState


async def synthesis_node(state: GraphState) -> GraphState:
    """Nœud final : formate la réponse selon l'agent qui a répondu."""
    logger.info(f"[SYNTHESIS] Construction réponse finale")

    reponse = ""
    metadata = {"agents_utilises": []}

    # Agent RH a répondu
    if state.get("resultat_rh") and state["resultat_rh"].succes:
        reponse = state["resultat_rh"].contenu
        metadata["agents_utilises"].append("agent_rh")
        metadata["sources_rh"] = state["resultat_rh"].metadata.get("sources", [])

    # Agent IT a répondu
    elif state.get("resultat_it") and state["resultat_it"].succes:
        reponse = state["resultat_it"].contenu
        metadata["agents_utilises"].append("agent_it")
        metadata["classification_it"] = state["resultat_it"].metadata.get("classification", {})
        metadata["hitl_pending"] = state["resultat_it"].metadata.get("hitl_pending", False)

    # Route directe (bavardage, etc.) -- pas d'agent spécialisé
    else:
        reponse = "Je ne suis pas sûr de comprendre. Pouvez-vous reformuler ou préciser si c'est une question RH ou IT ?"
        metadata["agents_utilises"].append("direct")

    # Ajoute trace exécution
    metadata["historique_noeuds"] = state["historique_noeuds"]
    metadata["route_decision"] = state.get("route_decision")
    metadata["route_confidence"] = state.get("route_confidence")

    state["reponse_finale"] = reponse
    state["metadata_final"] = metadata
    state["historique_noeuds"].append("synthesis")

    return state