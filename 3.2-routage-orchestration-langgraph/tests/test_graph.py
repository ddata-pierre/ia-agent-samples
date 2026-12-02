"""Tests graphe LangGraph (structure et création)."""

import pytest
from orchestrateur_langgraph.graph import create_graph
from orchestrateur_langgraph.state import create_initial_state


@pytest.mark.asyncio
async def test_create_graph():
    """Le graphe se crée sans erreur."""
    graph = await create_graph()
    assert graph is not None
    # Fermer la connexion aiosqlite pour éviter le thread exception à la teardown
    checkpointer = graph.checkpointer
    if checkpointer is not None and hasattr(checkpointer, "conn"):
        await checkpointer.conn.close()


@pytest.mark.asyncio
async def test_create_initial_state():
    """L'état initial est bien créé."""
    state = create_initial_state("u1", "s1", "Bonjour")
    assert state["user_id"] == "u1"
    assert state["session_id"] == "s1"
    assert state["requete_utilisateur"] == "Bonjour"
    assert state["route_decision"] is None
    assert state["historique_noeuds"] == []
    assert state["erreurs"] == []
