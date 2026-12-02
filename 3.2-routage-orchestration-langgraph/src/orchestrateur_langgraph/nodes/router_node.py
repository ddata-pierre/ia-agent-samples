"""Nœud Routeur : analyse intention, décide branche."""

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from ..state import GraphState, ResultatAgent
from ..config import settings


# Prompt système routeur
ROUTER_SYSTEM_PROMPT = """Tu es un routeur intelligent pour un système d'agents IA d'entreprise.
Analyse la demande utilisateur et décide vers quel agent spécialisé la diriger.

AGENTS DISPONIBLES :
1. AGENT_RH : Questions Ressources Humaines (congés, paie, télétravail, formation, contrat, politique RH, règlement intérieur)
2. AGENT_IT : Support IT (tickets, incidents, pannes matériel/logiciel, accès, VPN, imprimante, mot de passe, installation)
3. DIRECT : Bavardage général, questions hors périmètre, salutations, créatif simple

RÈGLES :
- Si demande RH -> AGENT_RH
- Si demande IT -> AGENT_IT
- Si ambigu -> AGENT_RH si mots RH présents, sinon AGENT_IT si mots IT présents, sinon DIRECT
- Ne JAMAIS inventer d'agent inexistant.

RÉPONDS UNIQUEMENT PAR JSON VALIDE :
{
  "route": "agent_rh" | "agent_it" | "direct",
  "confidence": 0.0-1.0,
  "raison": "explication courte",
  "entites_detectees": ["entité1", "entité2"]
}"""


def create_router_llm():
    """Crée client OpenRouter pour le routeur."""
    return ChatOpenAI(
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key,
        model=settings.router_model,
        temperature=settings.router_temperature,
        max_tokens=200,
    )


async def router_node(state: GraphState) -> GraphState:
    """Nœud LangGraph : route la requête."""
    logger.info(f"[ROUTER] User {state['user_id']} | Session {state['session_id']}")

    llm = create_router_llm()

    # Construit messages avec contexte mémoire
    messages = [
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
    ]

    # Ajoute contexte mémoire si disponible
    mem = state["memoire"]
    if mem.get("hot_summary") or mem.get("cold_faits"):
        contexte = "CONTEXTE MÉMOIRE :\n"
        if mem.get("hot_summary"):
            contexte += f"Résumé session: {mem['hot_summary']}\n"
        if mem.get("cold_faits"):
            faits_str = ", ".join(f"{f['cle']}={f['valeur']}" for f in mem["cold_faits"][:5])
            contexte += f"Faits utilisateur: {faits_str}\n"
        messages.append(SystemMessage(content=contexte))

    messages.append(HumanMessage(content=state["requete_utilisateur"]))

    # Appel LLM
    try:
        response = await llm.ainvoke(messages)
        contenu = response.content.strip()

        # Parse JSON
        import json
        try:
            decision = json.loads(contenu)
        except json.JSONDecodeError:
            # Fallback heuristique si JSON invalide
            decision = _fallback_heuristique(state["requete_utilisateur"])

    except Exception as e:
        logger.error(f"[ROUTER] Erreur LLM: {e}")
        decision = _fallback_heuristique(state["requete_utilisateur"])

    # Met à jour state
    state["route_decision"] = decision["route"]
    state["route_confidence"] = decision.get("confidence", 0.5)
    state["route_raison"] = decision.get("raison", "heuristique")
    state["historique_noeuds"].append("router")

    logger.info(f"[ROUTER] Décision: {decision['route']} (conf={decision.get('confidence',0):.2f}) - {decision.get('raison','')}")

    return state


def _fallback_heuristique(texte: str) -> dict:
    """Classification heuristique sans LLM (mots-clés)."""
    texte_lower = texte.lower()

    rh_mots = ["congé", "congés", "vacances", "rtt", "paie", "salaire", "télétravail", "formation",
               "contrat", "évaluation", "entretien", "politique rh", "règlement", "mutuelle"]
    it_mots = ["ticket", "incident", "panne", "imprimante", "écran", "vpn", "wifi", "réseau",
               "mot de passe", "compte", "accès", "verrouillé", "outlook", "teams", "logiciel"]

    score_rh = sum(1 for m in rh_mots if m in texte_lower)
    score_it = sum(1 for m in it_mots if m in texte_lower)

    if score_rh > score_it:
        return {"route": "agent_rh", "confidence": 0.7, "raison": "mots-clés RH", "entites_detectees": []}
    elif score_it > score_rh:
        return {"route": "agent_it", "confidence": 0.7, "raison": "mots-clés IT", "entites_detectees": []}
    else:
        return {"route": "direct", "confidence": 0.5, "raison": "aucun mot-clé détecté", "entites_detectees": []}