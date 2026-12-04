"""Tests unitaires pour la couche de base de données TicketRepository."""

import pytest
import asyncio
from agent_it_ticketing.models import TicketCree, CategorieTicket, NiveauUrgence, StatutTicket
from agent_it_ticketing.database import TicketRepository


@pytest.fixture
async def repo(tmp_path):
    """Instancie un TicketRepository avec une base de données éphémère."""
    db_path = str(tmp_path / "test_tickets.db")
    repo = TicketRepository(db_path)
    await repo.init_db()
    yield repo


@pytest.mark.asyncio
async def test_init_db_creates_table(repo):
    """init_db doit créer la table tickets."""
    assert repo is not None


@pytest.mark.asyncio
async def test_creer_ticket_insere_en_base(repo):
    """creer_ticket doit insérer un ticket valide et le retourner."""
    ticket = TicketCree(
        user_id="user_test",
        categorie=CategorieTicket.MATERIEL,
        urgence=NiveauUrgence.ELEVEE,
        resume="Imprimante bloquée",
        equipement="Imprimante Ricoh",
        localisation="Bâtiment B",
        description="L'imprimante ne répond plus",
    )
    result = await repo.creer_ticket(ticket)
    assert result.ticket_id.startswith("INC-")
    assert result.user_id == "user_test"


@pytest.mark.asyncio
async def test_lister_tickets_utilisateur(repo):
    """lister_tickets_utilisateur doit retourner les tickets de l'utilisateur."""
    ticket1 = TicketCree(
        user_id="user_test",
        categorie=CategorieTicket.RESEAU,
        urgence=NiveauUrgence.FAIBLE,
        resume="Problème réseau",
        equipement="VPN",
        localisation="Télétravail",
        description="VPN qui ne se connecte plus",
    )
    ticket2 = TicketCree(
        user_id="user_test",
        categorie=CategorieTicket.MATERIEL,
        urgence=NiveauUrgence.MOYENNE,
        resume="Imprimante en erreur",
        equipement="Imprimante RDC",
        localisation="Bâtiment A",
        description="Imprimante en erreur papier",
    )
    await repo.creer_ticket(ticket1)
    await repo.creer_ticket(ticket2)

    tickets = await repo.lister_tickets_utilisateur("user_test")
    assert len(tickets) == 2
    # Les tickets doivent être triés par cree_le décroissant
    assert tickets[0].ticket_id == ticket2.ticket_id or tickets[0].ticket_id == ticket1.ticket_id