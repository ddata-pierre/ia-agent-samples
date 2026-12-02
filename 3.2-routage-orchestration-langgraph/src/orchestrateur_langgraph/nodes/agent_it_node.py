"""Nœud Agent IT : classification ticket + collecte infos manquantes + validation."""

import asyncio
import json

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from ..state import GraphState, ResultatAgent
from ..config import settings

IT_SYSTEM_PROMPT = """Tu es un agent support IT. Ton rôle :
1. CLASSIFIER le ticket (catégorie, urgence, résumé)
2. IDENTIFIER les infos manquantes (lieu, équipement, impact, reproductions)
3. POSER les questions nécessaires UNE PAR UNE
4. VALIDER avec l'utilisateur avant création

CATÉGORIES : RESEAU, MATERIEL, LOGICIEL, ACCES, AUTRE
URGENCE : FAIBLE, MOYENNE, ELEVEE

RÈGLES :
- Ne crée JAMAIS de ticket sans validation explicite utilisateur.
- Pose une question à la fois.
- Réponses structurées, professionnelles."""

# Timeout appel LLM Ollama (évite blocage infini si modèle non chargé / Ollama down)
LLM_TIMEOUT_SECONDS = settings.ollama_timeout


async def agent_it_node(state: GraphState) -> GraphState:
    """Nœud Agent IT : machine à états conversationnelle."""
    logger.info(f"[AGENT_IT] Traitement requête IT")

    # Si reprise après HITL (réponse utilisateur déjà fournie),
    # ne pas refaire la classification — on passe directement à la synthèse
    if state.get("hitl_reponse") is not None:
        state["hitl_pending"] = False
        # Met à jour le résultat IT avec la réponse utilisateur intégrée
        if state.get("resultat_it"):
            state["resultat_it"].contenu = (
                f"Merci pour votre réponse : {state['hitl_reponse']}.\n"
                f"Votre ticket a été enregistré avec les informations fournies.\n"
                f"Un technicien interviendra sous les plus brefs délais."
            )
            state["resultat_it"].succes = True
        state["historique_noeuds"].append("agent_it")
        return state

    # Pour cette demo : classification directe (version complète = tuto #7)
    # En prod : machine à états avec interruption human-in-the-loop

    llm = ChatOpenAI(
        base_url=settings.ollama_base_url,
        api_key="ollama",
        model=settings.ollama_model,
        temperature=0.1,  # Déterministe pour classification
        max_tokens=512,
    )

    # Prompt classification JSON strict
    classif_prompt = f"""{IT_SYSTEM_PROMPT}

Ticket utilisateur : "{state['requete_utilisateur']}"

Réponds UNIQUEMENT par JSON valide :
{{
  "categorie": "RESEAU|MATERIEL|LOGICIEL|ACCES|AUTRE",
  "urgence": "FAIBLE|MOYENNE|ELEVEE",
  "resume": "résumé ≤ 100 chars",
  "infos_manquantes": ["info1", "info2"],
  "questions_utilisateur": ["question1", "question2"],
  "pret_pour_creation": true/false
}}"""

    messages = [
        SystemMessage(content=IT_SYSTEM_PROMPT),
        HumanMessage(content=classif_prompt),
    ]

    try:
        logger.info(f"[AGENT_IT] Appel LLM Ollama (timeout={LLM_TIMEOUT_SECONDS}s)")
        async with asyncio.timeout(LLM_TIMEOUT_SECONDS):
            response = await llm.ainvoke(messages)

        try:
            classif = json.loads(response.content.strip())
        except json.JSONDecodeError:
            logger.warning("[AGENT_IT] JSON invalide, fallback heuristique")
            classif = _fallback_classification(state["requete_utilisateur"])

        # Si infos manquantes et human-in-the-loop activé
        if classif.get("infos_manquantes") and settings.hitl_enabled:
            state["hitl_pending"] = True
            state["hitl_question"] = classif["questions_utilisateur"][0]
            # Attendra réponse utilisateur via interrupt LangGraph (voir graph.py)

        reponse_texte = _formater_reponse_it(classif)

        state["resultat_it"] = ResultatAgent(
            agent="agent_it",
            succes=True,
            contenu=reponse_texte,
            metadata={
                "classification": classif,
                "hitl_pending": state["hitl_pending"],
            },
            tokens_in=0,  # TODO: extraire usage
            tokens_out=0,
        )
    except asyncio.TimeoutError:
        logger.error(f"[AGENT_IT] Timeout LLM après {LLM_TIMEOUT_SECONDS}s, fallback heuristique")
        classif = _fallback_classification(state["requete_utilisateur"])
        reponse_texte = _formater_reponse_it(classif)
        state["resultat_it"] = ResultatAgent(
            agent="agent_it",
            succes=True,
            contenu=reponse_texte + "\n\n⚠️ Mode dégradé : classification par mots-clés (LLM indisponible).",
            metadata={
                "classification": classif,
                "hitl_pending": True,
                "fallback": True,
            },
            tokens_in=0,
            tokens_out=0,
        )
        state["hitl_pending"] = True
        state["hitl_question"] = classif["questions_utilisateur"][0]
    except Exception as e:
        logger.error(f"[AGENT_IT] Erreur: {e}")
        classif = _fallback_classification(state["requete_utilisateur"])
        reponse_texte = _formater_reponse_it(classif)
        state["resultat_it"] = ResultatAgent(
            agent="agent_it",
            succes=True,
            contenu=reponse_texte + f"\n\n⚠️ Mode dégradé : {e}",
            metadata={
                "classification": classif,
                "hitl_pending": True,
                "fallback": True,
            },
            tokens_in=0,
            tokens_out=0,
        )
        state["hitl_pending"] = True
        state["hitl_question"] = classif["questions_utilisateur"][0]

    state["historique_noeuds"].append("agent_it")
    return state


def _fallback_classification(texte: str) -> dict:
    texte_lower = texte.lower()
    if any(w in texte_lower for w in ["imprimante", "écran", "souris", "clavier", "matériel"]):
        cat, urg = "MATERIEL", "MOYENNE"
    elif any(w in texte_lower for w in ["vpn", "wifi", "réseau", "internet", "connexion"]):
        cat, urg = "RESEAU", "ELEVEE"
    elif any(w in texte_lower for w in ["mot de passe", "compte", "accès", "verrouillé"]):
        cat, urg = "ACCES", "ELEVEE"
    elif any(w in texte_lower for w in ["logiciel", "application", "outlook", "teams", "office"]):
        cat, urg = "LOGICIEL", "MOYENNE"
    else:
        cat, urg = "AUTRE", "FAIBLE"

    return {
        "categorie": cat,
        "urgence": urg,
        "resume": texte[:100],
        "infos_manquantes": ["localisation", "équipement concerné"],
        "questions_utilisateur": ["Dans quel bâtiment/étage êtes-vous ?", "Quel est l'équipement concerné (modèle si possible) ?"],
        "pret_pour_creation": False,
    }


def _formater_reponse_it(classif: dict) -> str:
    lignes = [
        f"📋 **Classification** : {classif['categorie']} / {classif['urgence']}",
        f"📝 **Résumé** : {classif['resume']}",
    ]
    if classif.get("infos_manquantes"):
        lignes.append(f"❓ **Infos manquantes** : {', '.join(classif['infos_manquantes'])}")
        lignes.append(f"💬 **Question** : {classif['questions_utilisateur'][0]}")
    if classif.get("pret_pour_creation"):
        lignes.append("✅ Prêt pour création ticket — confirmation ?")
    return "\n".join(lignes)
