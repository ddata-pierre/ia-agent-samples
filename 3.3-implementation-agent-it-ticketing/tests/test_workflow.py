"""Tests du workflow complet de l'Agent IT (questions -> HITL -> création SQLite)."""

import pytest
from unittest.mock import AsyncMock, patch

from agent_it_ticketing.models import TicketBrouillon, ExtractionLLM, CategorieTicket, NiveauUrgence
from agent_it_ticketing.graph import traiter_tour_it
from agent_it_ticketing.database import TicketRepository
from agent_it_ticketing.config import settings


@pytest.fixture(autouse=True)
def temp_dbs(tmp_path, monkeypatch):
    """Isole les bases SQLite pour chaque test."""
    monkeypatch.setattr(settings, "tickets_db", str(tmp_path / "tickets.db"))
    monkeypatch.setattr(settings, "checkpoints_db", str(tmp_path / "checkpoints.db"))


@pytest.mark.asyncio
async def test_parcours_complet_creation_ticket():
    """Simule un dialogue en 3 tours : problème initial -> précision -> confirmation HITL."""
    user_id = "test_user"
    session_id = "sess_test_1"

    # Tour 1 : L'utilisateur signale un problème incomplet (manque localisation et urgence)
    b1 = TicketBrouillon(
        categorie=CategorieTicket.MATERIEL,
        equipement="Imprimante Ricoh",
        resume="Imprimante bloquée",
        description_complete="- L'imprimante ne répond plus",
    )
    e1 = ExtractionLLM(
        categorie=CategorieTicket.MATERIEL,
        equipement="Imprimante Ricoh",
        intention_utilisateur="INFORMATION",
    )

    with patch("agent_it_ticketing.nodes.analyser_message_it", new=AsyncMock(return_value=(b1, e1))):
        s1 = await traiter_tour_it(user_id, session_id, "L'imprimante ne répond plus")
        assert s1["action_requise_utilisateur"] is True
        assert s1["en_attente_confirmation"] is False
        assert "Où êtes-vous installé" in s1["reponse_agent"]

    # Tour 2 : L'utilisateur donne le lieu et l'urgence -> dossier complet -> demande confirmation HITL
    b2 = TicketBrouillon(
        categorie=CategorieTicket.MATERIEL,
        urgence=NiveauUrgence.ELEVEE,
        equipement="Imprimante Ricoh",
        localisation="Bâtiment B, 3ème étage",
        resume="Imprimante bloquée",
        description_complete="- L'imprimante ne répond plus\n- Bâtiment B 3e étage, c'est bloquant",
    )
    e2 = ExtractionLLM(
        urgence=NiveauUrgence.ELEVEE,
        localisation="Bâtiment B, 3ème étage",
        intention_utilisateur="INFORMATION",
    )

    with patch("agent_it_ticketing.nodes.analyser_message_it", new=AsyncMock(return_value=(b2, e2))):
        s2 = await traiter_tour_it(user_id, session_id, "Bâtiment B 3e étage, c'est bloquant")
        assert s2["action_requise_utilisateur"] is True
        assert s2["en_attente_confirmation"] is True
        assert "Confirmez-vous la création" in s2["reponse_agent"]

    # Tour 3 : L'utilisateur confirme -> création en base SQLite
    e3 = ExtractionLLM(intention_utilisateur="CONFIRMATION_OUI")

    with patch("agent_it_ticketing.nodes.analyser_message_it", new=AsyncMock(return_value=(b2, e3))):
        s3 = await traiter_tour_it(user_id, session_id, "Oui je confirme")
        assert s3["action_requise_utilisateur"] is False
        assert s3["ticket_cree"] is not None
        assert s3["ticket_cree"]["ticket_id"].startswith("INC-")

    # Vérification en base SQLite
    repo = TicketRepository()
    tickets = await repo.lister_tickets_utilisateur(user_id)
    assert len(tickets) == 1
    assert tickets[0].localisation == "Bâtiment B, 3ème étage"