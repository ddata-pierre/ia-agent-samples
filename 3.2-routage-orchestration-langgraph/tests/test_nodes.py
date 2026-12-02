"""Tests unitaires des nœuds individuels."""

import pytest
from unittest.mock import AsyncMock, patch
from orchestrateur_langgraph.state import GraphState, create_initial_state
from orchestrateur_langgraph.nodes.router_node import router_node, _fallback_heuristique
from orchestrateur_langgraph.nodes.agent_rh_node import agent_rh_node, rechercher_rag
from orchestrateur_langgraph.nodes.agent_it_node import agent_it_node, _fallback_classification, _formater_reponse_it
from orchestrateur_langgraph.nodes.synthesis_node import synthesis_node


class TestRouterNode:
    """Tests du nœud routeur."""

    @pytest.mark.asyncio
    async def test_router_rh_question(self):
        state = create_initial_state("u1", "s1", "Combien de congés me reste-t-il ?")
        with patch("orchestrateur_langgraph.nodes.router_node.create_router_llm") as mock_llm_factory:
            mock_llm = AsyncMock()
            mock_llm.ainvoke.return_value = AsyncMock()
            mock_llm.ainvoke.return_value.content = '{"route": "agent_rh", "confidence": 0.9, "raison": "mots RH", "entites_detectees": []}'
            mock_llm_factory.return_value = mock_llm

            result = await router_node(state)

            assert result["route_decision"] == "agent_rh"
            assert result["route_confidence"] == 0.9
            assert "router" in result["historique_noeuds"]

    @pytest.mark.asyncio
    async def test_router_it_question(self):
        state = create_initial_state("u1", "s1", "Mon imprimante ne marche plus")
        with patch("orchestrateur_langgraph.nodes.router_node.create_router_llm") as mock_llm_factory:
            mock_llm = AsyncMock()
            mock_llm.ainvoke.return_value = AsyncMock()
            mock_llm.ainvoke.return_value.content = '{"route": "agent_it", "confidence": 0.85, "raison": "mots IT", "entites_detectees": []}'
            mock_llm_factory.return_value = mock_llm

            result = await router_node(state)

            assert result["route_decision"] == "agent_it"

    @pytest.mark.asyncio
    async def test_router_direct_question(self):
        state = create_initial_state("u1", "s1", "Bonjour, comment ça va ?")
        with patch("orchestrateur_langgraph.nodes.router_node.create_router_llm") as mock_llm_factory:
            mock_llm = AsyncMock()
            mock_llm.ainvoke.return_value = AsyncMock()
            mock_llm.ainvoke.return_value.content = '{"route": "direct", "confidence": 0.6, "raison": "bavardage", "entites_detectees": []}'
            mock_llm_factory.return_value = mock_llm

            result = await router_node(state)

            assert result["route_decision"] == "direct"

    def test_fallback_heuristique_rh(self):
        decision = _fallback_heuristique("Combien de jours de congés ?")
        assert decision["route"] == "agent_rh"
        assert decision["confidence"] == 0.7

    def test_fallback_heuristique_it(self):
        decision = _fallback_heuristique("Mon écran est cassé")
        assert decision["route"] == "agent_it"

    def test_fallback_heuristique_direct(self):
        decision = _fallback_heuristique("Salut")
        assert decision["route"] == "direct"


class TestAgentRHNode:
    """Tests du nœud Agent RH."""

    @pytest.mark.asyncio
    async def test_agent_rh_with_docs(self):
        state = create_initial_state("u1", "s1", "Politique congés")
        state["route_decision"] = "agent_rh"

        with patch("orchestrateur_langgraph.nodes.agent_rh_node.rechercher_rag", new_callable=AsyncMock) as mock_rag:
            mock_rag.return_value = [
                {"contenu": "25 jours/an", "source": "politique.pdf", "score": 0.9}
            ]

            with patch("orchestrateur_langgraph.nodes.agent_rh_node.ChatOpenAI") as mock_llm_class:
                mock_llm = AsyncMock()
                mock_response = AsyncMock()
                mock_response.content = "Selon la politique, 25 jours ouvrés/an."
                mock_response.usage_metadata = {"input_tokens": 10, "output_tokens": 20}
                mock_llm.ainvoke.return_value = mock_response
                mock_llm_class.return_value = mock_llm

                result = await agent_rh_node(state)

                assert result["resultat_rh"] is not None
                assert result["resultat_rh"].succes is True
                assert "25 jours" in result["resultat_rh"].contenu
                assert "agent_rh" in result["historique_noeuds"]

    @pytest.mark.asyncio
    async def test_agent_rh_no_docs(self):
        state = create_initial_state("u1", "s1", "Question bizarre")
        state["route_decision"] = "agent_rh"

        with patch("orchestrateur_langgraph.nodes.agent_rh_node.rechercher_rag", new_callable=AsyncMock) as mock_rag:
            mock_rag.return_value = []

            result = await agent_rh_node(state)

            assert result["resultat_rh"].succes is False
            assert "Aucun document" in result["resultat_rh"].contenu


class TestAgentITNode:
    """Tests du nœud Agent IT."""

    @pytest.mark.asyncio
    async def test_agent_it_classification(self):
        state = create_initial_state("u1", "s1", "Imprimante en panne au 2ème étage")
        state["route_decision"] = "agent_it"

        with patch("orchestrateur_langgraph.nodes.agent_it_node.ChatOpenAI") as mock_llm_class:
            mock_llm = AsyncMock()
            mock_llm.ainvoke.return_value = AsyncMock()
            mock_llm.ainvoke.return_value.content = '{"categorie": "MATERIEL", "urgence": "MOYENNE", "resume": "Imprimante en panne", "infos_manquantes": ["localisation"], "questions_utilisateur": ["Quel étage ?"], "pret_pour_creation": false}'
            mock_llm_class.return_value = mock_llm

            result = await agent_it_node(state)

            assert result["resultat_it"] is not None
            assert result["resultat_it"].succes is True
            assert "MATERIEL" in result["resultat_it"].contenu
            assert "agent_it" in result["historique_noeuds"]

    def test_fallback_classification(self):
        classif = _fallback_classification("VPN ne connecte pas")
        assert classif["categorie"] == "RESEAU"
        assert classif["urgence"] == "ELEVEE"

    def test_formater_reponse_it(self):
        classif = {
            "categorie": "MATERIEL",
            "urgence": "MOYENNE",
            "resume": "Imprimante HS",
            "infos_manquantes": ["localisation"],
            "questions_utilisateur": ["Quel étage ?"],
            "pret_pour_creation": False,
        }
        reponse = _formater_reponse_it(classif)
        assert "MATERIEL" in reponse
        assert "MOYENNE" in reponse
        assert "localisation" in reponse
        assert "Quel étage" in reponse


class TestSynthesisNode:
    """Tests du nœud Synthèse."""

    @pytest.mark.asyncio
    async def test_synthesis_from_rh(self):
        state = create_initial_state("u1", "s1", "Congés ?")
        state["resultat_rh"] = type("obj", (object,), {
            "succes": True,
            "contenu": "25 jours/an",
            "metadata": {"sources": ["politique.pdf"]}
        })()
        state["route_decision"] = "agent_rh"
        state["route_confidence"] = 0.9

        result = await synthesis_node(state)

        assert "25 jours" in result["reponse_finale"]
        assert "agent_rh" in result["metadata_final"]["agents_utilises"]

    @pytest.mark.asyncio
    async def test_synthesis_from_it(self):
        state = create_initial_state("u1", "s1", "Imprimante")
        state["resultat_it"] = type("obj", (object,), {
            "succes": True,
            "contenu": "Ticket MATERIEL",
            "metadata": {"classification": {"categorie": "MATERIEL"}, "hitl_pending": False}
        })()
        state["route_decision"] = "agent_it"

        result = await synthesis_node(state)

        assert "MATERIEL" in result["reponse_finale"]
        assert "agent_it" in result["metadata_final"]["agents_utilises"]

    @pytest.mark.asyncio
    async def test_synthesis_direct(self):
        state = create_initial_state("u1", "s1", "Salut")
        state["route_decision"] = "direct"

        result = await synthesis_node(state)

        assert "pas sûr de comprendre" in result["reponse_finale"]
        assert "direct" in result["metadata_final"]["agents_utilises"]