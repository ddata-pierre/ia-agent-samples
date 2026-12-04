"""Analyse du message utilisateur via Ollama local pour enrichir le TicketBrouillon."""

import asyncio
import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from loguru import logger

from .models import TicketBrouillon, ExtractionLLM, CategorieTicket, NiveauUrgence
from .config import settings


EXTRACTOR_SYSTEM_PROMPT = """Tu es un assistant support IT chargé de qualifier un incident.
Analyse le dernier message de l'utilisateur en tenant compte de l'état actuel du dossier.

RÈGLES STRICTES :
1. Conserve les valeurs déjà remplies dans le dossier actuel sauf si l'utilisateur les corrige.
2. Déduis si possible :
   - categorie : RESEAU | MATERIEL | LOGICIEL | ACCES | AUTRE
   - urgence : FAIBLE | MOYENNE | ELEVEE (ELEVEE si utilisateur totalement bloqué)
   - equipement : matériel ou logiciel concerné (ex: "Écran Dell", "VPN", "Outlook")
   - localisation : lieu physique ou télétravail (ex: "Bâtiment A", "Télétravail")
   - resume : synthèse courte (max 80 caractères)
3. Détecte l'intention du message :
   - "CONFIRMATION_OUI" : l'utilisateur valide la création (ex: "oui", "ok", "vas-y", "je confirme")
   - "CONFIRMATION_NON" : l'utilisateur veut modifier quelque chose (ex: "non", "change l'urgence")
   - "ANNULATION" : l'utilisateur abandonne (ex: "annule", "laisse tomber", "c'est résolu")
   - "INFORMATION" : l'utilisateur décrit son problème ou répond à une question
4. Si des champs obligatoires (categorie, equipement, localisation, urgence) sont encore null, formule UNE SEULE question courte et polie en français dans `question_suivante` pour obtenir le premier champ manquant.

RÉPONDS UNIQUEMENT PAR UN OBJET JSON VALIDE :
{
  "categorie": null,
  "urgence": null,
  "resume": null,
  "equipement": null,
  "localisation": null,
  "intention_utilisateur": "INFORMATION",
  "question_suivante": "..."
}"""


async def analyser_message_it(
    message_utilisateur: str,
    brouillon_actuel: TicketBrouillon,
    en_attente_confirmation: bool = False,
) -> tuple[TicketBrouillon, ExtractionLLM]:
    """Appelle le SLM local pour extraire les nouvelles informations et mettre à jour le brouillon."""
    llm = ChatOpenAI(
        base_url=settings.ollama_base_url,
        api_key="ollama",
        model=settings.ollama_model,
        temperature=settings.ollama_temperature,
        max_tokens=400,
    )

    contexte_dossier = (
        f"DOSSIER ACTUEL : {brouillon_actuel.model_dump_json()}\n"
        f"CHAMPS MANQUANTS : {brouillon_actuel.champs_manquants()}\n"
        f"EN ATTENTE DE CONFIRMATION FINALE : {en_attente_confirmation}\n"
        f"DERNIER MESSAGE UTILISATEUR : \"{message_utilisateur}\""
    )

    messages = [
        SystemMessage(content=EXTRACTOR_SYSTEM_PROMPT),
        HumanMessage(content=contexte_dossier),
    ]

    try:
        async with asyncio.timeout(settings.ollama_timeout):
            response = await llm.ainvoke(messages)

        contenu = response.content.strip()
        # Nettoyage éventuel des balises markdown ```json
        if contenu.startswith("```"):
            contenu = contenu.strip("`").replace("json", "", 1).strip()

        data = json.loads(contenu)
        extraction = ExtractionLLM.model_validate(data)

    except Exception as e:
        logger.warning(f"[EXTRACTOR] Échec LLM ({e}), bascule sur fallback heuristique")
        extraction = _fallback_extraction(message_utilisateur, brouillon_actuel, en_attente_confirmation)

    # Fusion incrémentale dans le brouillon
    nouveau_brouillon = brouillon_actuel.model_copy(deep=True)
    if extraction.categorie:
        nouveau_brouillon.categorie = extraction.categorie
    if extraction.urgence:
        nouveau_brouillon.urgence = extraction.urgence
    if extraction.resume:
        nouveau_brouillon.resume = extraction.resume[:100]
    if extraction.equipement:
        nouveau_brouillon.equipement = extraction.equipement
    if extraction.localisation:
        nouveau_brouillon.localisation = extraction.localisation

    # Concatène l'historique descriptif
    if extraction.intention_utilisateur == "INFORMATION":
        sep = "\n" if nouveau_brouillon.description_complete else ""
        nouveau_brouillon.description_complete += f"{sep}- {message_utilisateur}"
        if not nouveau_brouillon.resume:
            nouveau_brouillon.resume = message_utilisateur[:80]

    return nouveau_brouillon, extraction


def _fallback_extraction(
    texte: str,
    brouillon: TicketBrouillon,
    en_attente_confirmation: bool,
) -> ExtractionLLM:
    """Fallback déterministe si le SLM local échoue ou renvoie un JSON malformé."""
    t = texte.lower().strip()

    if en_attente_confirmation:
        if any(w in t for w in ["oui", "ok", "valide", "confirme", "yes", "d'accord"]):
            return ExtractionLLM(intention_utilisateur="CONFIRMATION_OUI")
        if any(w in t for w in ["annule", "stop", "abandon"]):
            return ExtractionLLM(intention_utilisateur="ANNULATION")
        return ExtractionLLM(intention_utilisateur="CONFIRMATION_NON")

    cat = brouillon.categorie
    if not cat:
        if any(w in t for w in ["vpn", "wifi", "réseau", "internet"]):
            cat = CategorieTicket.RESEAU
        elif any(w in t for w in ["écran", "pc", "clavier", "souris", "imprimante"]):
            cat = CategorieTicket.MATERIEL
        elif any(w in t for w in ["mot de passe", "compte", "accès", "bloqué"]):
            cat = CategorieTicket.ACCES
        elif any(w in t for w in ["outlook", "teams", "logiciel", "excel"]):
            cat = CategorieTicket.LOGICIEL

    urg = brouillon.urgence or (NiveauUrgence.ELEVEE if "bloqué" in t or "urgent" in t else None)

    # Génère une question ciblée sur le prochain champ manquant
    questions_map = {
        "categorie": "S'agit-il d'un problème matériel, logiciel, réseau ou d'accès ?",
        "equipement": "Quel est l'équipement ou l'application concernée ?",
        "localisation": "Où vous trouvez-vous actuellement (bâtiment/étage ou télétravail) ?",
        "urgence": "Quel est le niveau d'urgence (faible, moyenne ou élevée si vous êtes bloqué) ?",
    }
    manquants = brouillon.champs_manquants()
    prochaine_q = questions_map.get(manquants[0], "Pouvez-vous préciser votre demande ?") if manquants else None

    return ExtractionLLM(
        categorie=cat,
        urgence=urg,
        intention_utilisateur="INFORMATION",
        question_suivante=prochaine_q,
    )