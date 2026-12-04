"""Nœuds du sous-graphe LangGraph pour l'Agent IT."""

from typing import TypedDict, Optional, List, Dict, Any
from loguru import logger

from .models import TicketBrouillon, TicketCree
from .extractor import analyser_message_it
from .database import TicketRepository
from .config import settings


class AgentITState(TypedDict):
    """État local du sous-graphe de ticketing IT."""
    user_id: str
    session_id: str
    dernier_message_user: str

    # Brouillon sérialisé en dict (compatible checkpointer msgpack LangGraph)
    brouillon: Dict[str, Any]

    # Contrôle du flux conversationnel
    nb_tours: int
    en_attente_confirmation: bool
    confirmation_recue: bool
    annule: bool

    # Sorties
    reponse_agent: str
    ticket_cree: Optional[Dict[str, Any]]
    action_requise_utilisateur: bool  # True = pause HITL / attente réponse


def init_agent_it_state(user_id: str, session_id: str, message: str) -> AgentITState:
    return AgentITState(
        user_id=user_id,
        session_id=session_id,
        dernier_message_user=message,
        brouillon=TicketBrouillon().model_dump(),
        nb_tours=0,
        en_attente_confirmation=False,
        confirmation_recue=False,
        annule=False,
        reponse_agent="",
        ticket_cree=None,
        action_requise_utilisateur=False,
    )


async def node_qualifier(state: AgentITState) -> AgentITState:
    """Nœud 1 : Analyse le message utilisateur et met à jour le TicketBrouillon."""
    logger.info(f"[IT:QUALIFIER] Tour {state['nb_tours'] + 1} | User={state['user_id']}")

    brouillon = TicketBrouillon.model_validate(state["brouillon"])
    nouveau_brouillon, extraction = await analyser_message_it(
        message_utilisateur=state["dernier_message_user"],
        brouillon_actuel=brouillon,
        en_attente_confirmation=state["en_attente_confirmation"],
    )

    state["brouillon"] = nouveau_brouillon.model_dump()
    state["nb_tours"] += 1

    # Gestion des intentions de fin/validation
    if extraction.intention_utilisateur == "ANNULATION":
        state["annule"] = True
    elif state["en_attente_confirmation"] and extraction.intention_utilisateur == "CONFIRMATION_OUI":
        state["confirmation_recue"] = True
    elif state["en_attente_confirmation"] and extraction.intention_utilisateur == "CONFIRMATION_NON":
        # L'utilisateur souhaite corriger une information : on réinitialise l'attente de confirmation
        state["en_attente_confirmation"] = False
        state["confirmation_recue"] = False

    return state


async def node_poser_question(state: AgentITState) -> AgentITState:
    """Nœud 2 : Formule la prochaine question pour combler un champ obligatoire manquant."""
    brouillon = TicketBrouillon.model_validate(state["brouillon"])
    manquants = brouillon.champs_manquants()
    champ_cible = manquants[0] if manquants else "details"

    questions_par_defaut = {
        "categorie": "Pour bien orienter votre demande, s'agit-il d'un souci matériel, logiciel, réseau ou d'accès ?",
        "equipement": "Quel est l'équipement ou le logiciel précis concerné par cet incident ?",
        "localisation": "Où êtes-vous installé (bâtiment / étage ou télétravail) ?",
        "urgence": "Quel est l'impact sur votre travail (urgence faible, moyenne, ou élevée si bloquant) ?",
    }

    question = questions_par_defaut.get(champ_cible, "Pouvez-vous me donner plus de détails sur le problème ?")

    # Affiche la progression pour rassurer l'utilisateur
    avancement = []
    if brouillon.categorie:
        avancement.append(f"Catégorie: {brouillon.categorie.value}")
    if brouillon.equipement:
        avancement.append(f"Équipement: {brouillon.equipement}")
    if brouillon.localisation:
        avancement.append(f"Lieu: {brouillon.localisation}")
    if brouillon.urgence:
        avancement.append(f"Urgence: {brouillon.urgence.value}")

    prefixe = f"📝 *Informations notées : {', '.join(avancement)}*\n" if avancement else ""
    state["reponse_agent"] = f"{prefixe}❓ {question}"
    state["action_requise_utilisateur"] = True
    return state


async def node_demander_confirmation(state: AgentITState) -> AgentITState:
    """Nœud 3 : Présente le récapitulatif complet et demande validation HITL."""
    brouillon = TicketBrouillon.model_validate(state["brouillon"])

    recap = (
        "📋 **Récapitulatif de votre ticket IT avant création :**\n"
        f"- **Catégorie** : {brouillon.categorie.value}\n"
        f"- **Urgence** : {brouillon.urgence.value}\n"
        f"- **Équipement** : {brouillon.equipement}\n"
        f"- **Localisation** : {brouillon.localisation}\n"
        f"- **Résumé** : {brouillon.resume}\n\n"
        "👉 Confirmez-vous la création de ce ticket ? (*Répondez par **Oui** pour valider ou indiquez la modification souhaitée*)"
    )

    state["reponse_agent"] = recap
    state["en_attente_confirmation"] = True
    state["action_requise_utilisateur"] = True
    return state


async def node_creer_ticket(state: AgentITState) -> AgentITState:
    """Nœud 4 : Enregistre définitivement le ticket dans SQLite."""
    brouillon = TicketBrouillon.model_validate(state["brouillon"])

    ticket = TicketCree(
        user_id=state["user_id"],
        categorie=brouillon.categorie,
        urgence=brouillon.urgence,
        resume=brouillon.resume or "Incident IT",
        equipement=brouillon.equipement,
        localisation=brouillon.localisation,
        description=brouillon.description_complete,
    )

    repo = TicketRepository()
    ticket_sauve = await repo.creer_ticket(ticket)

    state["ticket_cree"] = ticket_sauve.model_dump()
    state["action_requise_utilisateur"] = False
    state["reponse_agent"] = (
        f"✅ **Ticket créé avec succès !**\n"
        f"- **Numéro de suivi** : `{ticket_sauve.ticket_id}`\n"
        f"- **Priorité** : {ticket_sauve.urgence.value} ({ticket_sauve.categorie.value})\n"
        f"- **Équipement / Lieu** : {ticket_sauve.equipement} ({ticket_sauve.localisation})\n\n"
        "Un technicien support vient d'être notifié."
    )
    return state


async def node_annuler(state: AgentITState) -> AgentITState:
    """Nœud 5 : Clôture proprement sans création."""
    state["action_requise_utilisateur"] = False
    state["reponse_agent"] = "🚫 Création du ticket annulée. N'hésitez pas si vous avez besoin d'aide ultérieurement."
    return state


def router_agent_it(state: AgentITState) -> str:
    """Edge conditionnel pilotant la machine à états."""
    if state.get("annule"):
        return "annuler"

    if state.get("confirmation_recue"):
        return "creer_ticket"

    brouillon = TicketBrouillon.model_validate(state["brouillon"])

    # Sécurité anti-boucle : si trop de tours, on force le passage à la confirmation avec valeurs par défaut
    if state["nb_tours"] >= settings.max_questions_tour and not brouillon.est_complet():
        logger.warning("[IT:ROUTER] Max tours atteint, complétion par défaut")
        if not brouillon.categorie:
            brouillon.categorie = "AUTRE"
        if not brouillon.equipement:
            brouillon.equipement = "Non spécifié"
        if not brouillon.localisation:
            brouillon.localisation = "Non précisée"
        if not brouillon.urgence:
            brouillon.urgence = "MOYENNE"
        state["brouillon"] = brouillon.model_dump()
        return "demander_confirmation"

    if not brouillon.est_complet():
        return "poser_question"

    return "demander_confirmation"