"""Tests unitaires pour les extracteurs et modèles de données."""

from agent_it_ticketing.models import (
    TicketBrouillon,
    ExtractionLLM,
    CategorieTicket,
    NiveauUrgence,
    TicketCree,
)


def test_champs_manquants_avec_tout_rempli():
    """champs_manquants doit retourner une liste vide quand tous les champs sont présents."""
    ticket = TicketBrouillon(
        categorie=CategorieTicket.MATERIEL,
        equipement="Imprimante Ricoh",
        localisation="Bâtiment B",
        urgence=NiveauUrgence.ELEVEE,
        resume="Imprimante bloquée",
    )
    assert ticket.champs_manquants() == []


def test_champs_manquants_categorie_manquante():
    """champs_manquants doit détecter le champ catégorie absent."""
    ticket = TicketBrouillon(
        equipement="Imprimante Ricoh",
        localisation="Bâtiment B",
        urgence=NiveauUrgence.ELEVEE,
        resume="Imprimante bloquée",
    )
    assert "categorie" in ticket.champs_manquants()


def test_champs_manquants_equipement_manquant():
    """champs_manquants doit détecter le champ équipement absent."""
    ticket = TicketBrouillon(
        categorie=CategorieTicket.MATERIEL,
        localisation="Bâtiment B",
        urgence=NiveauUrgence.ELEVEE,
        resume="Imprimante bloquée",
    )
    assert "equipement" in ticket.champs_manquants()


def test_champs_manquants_localisation_manquante():
    """champs_manquants doit détecter le champ localisation absent."""
    ticket = TicketBrouillon(
        categorie=CategorieTicket.MATERIEL,
        equipement="Imprimante Ricoh",
        urgence=NiveauUrgence.ELEVEE,
        resume="Imprimante bloquée",
    )
    assert "localisation" in ticket.champs_manquants()


def test_champs_manquants_urgence_manquante():
    """champs_manquants doit détecter le champ urgence absent."""
    ticket = TicketBrouillon(
        categorie=CategorieTicket.MATERIEL,
        equipement="Imprimante Ricoh",
        localisation="Bâtiment B",
        resume="Imprimante bloquée",
    )
    assert "urgence" in ticket.champs_manquants()


def test_est_complet_avec_tout_rempli():
    """est_complet doit retourner True quand tous les champs obligatoires sont présents."""
    ticket = TicketBrouillon(
        categorie=CategorieTicket.MATERIEL,
        equipement="Imprimante Ricoh",
        localisation="Bâtiment B",
        urgence=NiveauUrgence.ELEVEE,
        resume="Imprimante bloquée",
    )
    assert ticket.est_complet() is True


def test_est_complet_faux_avec_champ_manquant():
    """est_complet doit retourner False quand un champ obligatoire manque."""
    ticket = TicketBrouillon(
        categorie=CategorieTicket.MATERIEL,
        equipement="Imprimante Ricoh",
        # localisation et urgence manquants
    )
    assert ticket.est_complet() is False


def test_extraction_llm_valide():
    """ExtractionLLM doit accepter un JSON valide via model_validate."""
    data = {
        "categorie": "MATERIEL",
        "urgence": "ELEVEE",
        "resume": "Imprimante en panne",
        "equipement": "Imprimante Ricoh",
        "localisation": "Bâtiment B",
        "intention_utilisateur": "INFORMATION",
    }
    extraction = ExtractionLLM.model_validate(data)
    assert extraction.categorie == CategorieTicket.MATERIEL
    assert extraction.urgence == NiveauUrgence.ELEVEE
    assert extraction.resume == "Imprimante en panne"
    assert extraction.equipement == "Imprimante Ricoh"
    assert extraction.localisation == "Bâtiment B"
    assert extraction.intention_utilisateur == "INFORMATION"


def test_extraction_llm_fautif_manquant_categorie():
    """ExtractionLLM doit accepter catégorie None quand absent du JSON."""
    data = {
        "urgence": "FAIBLE",
        "resume": "Problème",
        "equipement": "PC",
        "localisation": "Bureau",
        "intention_utilisateur": "INFORMATION",
    }
    extraction = ExtractionLLM.model_validate(data)
    assert extraction.categorie is None


def test_ticket_cree_par_defaut():
    """TicketCree doit générer un ticket_id par défaut commençant par INC-."""
    ticket = TicketCree(
        user_id="user_test",
        categorie=CategorieTicket.MATERIEL,
        urgence=NiveauUrgence.ELEVEE,
        resume="Test",
        equipement="PC",
        localisation="Bureau",
        description="Description test",
    )
    assert ticket.ticket_id.startswith("INC-")
    assert ticket.statut.value == "OUVERT"