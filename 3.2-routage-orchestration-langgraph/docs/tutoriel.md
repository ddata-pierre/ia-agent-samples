# 3.2-routage-orchestration-langgraph - Orchestration Multi-Agents avec LangGraph

> **⚠️ DISCLAIMER** : Ce tutoriel est **pédagogique** — il vise à comprendre le fonctionnement d'un graphe d'états LangGraph avec routage vers des agents spécialisés (RH local, IT local). Ce n'est **PAS** un exemple prêt pour la production.
>
> **Écarts prod vs tuto** :
> - Classification intention : LLM OpenRouter + fallback heuristique → **prod : classifier dédié finement entraîné + ensemble de modèles**
> - Modèles gratuits OpenRouter : quota ~1M tokens/jour, rate limit strict → **prod : clés directes fournisseurs + modèles payants garantis**
> - Fallback local : SLM ≠ qualité LLM 8B+ → **prod : message explicite "mode dégradé" + file d'attente prioritaire**
> - Checkpoints SQLite : OK pour dev/small prod → **prod : PostgreSQL checkpointer ou Redis**
> - Pas de chiffrement, pas de RBAC, pas d'audit trail, pas d'observabilité distribuée

> **Objectif** : graphe d'états LangGraph orchestrateur — Routeur (OpenRouter) → Agent RH (RAG local) / Agent IT (Ollama local) → Synthèse. Mémoire partagée, human-in-the-loop, checkpoints.
> **Durée** : ~25 min.
> **Prérequis** : Tutos #1-5 fonctionnels, `uv pip install -e ".[dev]"`.

---

## 1. Architecture du Graphe

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         GRAPHE LANGGRAPH (StateGraph)                           │
│                                                                                 │
│   ┌──────────────┐                                                              │
│   │   ENTRÉE     │  (Requête user + user_id + session_id)                      │
│   └──────┬───────┘                                                              │
│          │                                                                     │
│          ▼                                                                     │
│   ┌──────────────┐     route décision (agent_rh | agent_it | direct)           │
│   │  ROUTEUR     │ ──────────────────────┬──────────────────────               │
│   │ (OpenRouter) │                        │                                     │
│   └──────────────┘                        ▼                                     │
│        │                         ┌──────────────┐   ┌──────────────┐            │
│        │ METIER_RH                │  AGENT RH    │   │  AGENT IT    │            │
│        ▼                           │  (RAG Local) │   │ (Ollama Local)│            │
│   ┌──────────────┐                 └──────┬───────┘   └──────┬───────┘            │
│   │  VÉRIFICATION│                        │                  │                    │
│   │  HUMAN-IN-   │                        ▼                  ▼                    │
│   │  THE-LOOP    │                 ┌──────────────┐   ┌──────────────┐            │
│   │  (si action  │                 │  SYNTHÈSE    │◀──│  SYNTHÈSE    │            │
│   │  irréversible)                │  (Formatage) │   │  (Formatage) │            │
│   └──────┬───────┘                 └──────┬───────┘   └──────┬───────┘            │
│          │                                │                  │                    │
│          └────────────────────────────────┼──────────────────┘                    │
│                                           ▼                                       │
│                                  ┌──────────────┐                                 │
│                                  │   SORTIE     │  (Réponse finale + metadata)    │
│                                  └──────────────┘                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

**État partagé (State)** : contexte court terme, mémoire long terme (user_id), historique graphe, résultats intermédiaires.

---

## 2. Installation et Structure

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

**Structure** :

```
06-routage-orchestration-langgraph/
├── src/
│   └── orchestrateur_langgraph/
│       ├── __init__.py
│       ├── config.py                 # Configuration Pydantic (env_prefix ORCHESTRATOR_)
│       ├── state.py                  # State TypedDict du graphe (GraphState, ContexteMemoire, ResultatAgent)
│       ├── edges.py                  # Fonctions de décision (edges)
│       ├── graph.py                  # Construction StateGraph + checkpoints SQLite
│       ├── checkpoint.py             # Utilitaires checkpoints (lister/get/supprimer)
│       ├── cli.py                    # Demo interactive
│       ├── py.typed
│       └── nodes/
│          ├── router_node.py            # Nœud routeur (LLM OpenRouter + fallback heuristique)
│          ├── agent_rh_node.py          # Nœud Agent RH (RAG local + Ollama)
│          ├── agent_it_node.py          # Nœud Agent IT (classification + HITL)
│          └── synthesis_node.py         # Nœud synthèse (formatage réponse finale)
├── tests/
│   ├── test_graph.py                 # Tests création graphe + état initial
│   └── test_nodes.py                 # Tests nœuds individuels (router, RH, IT, synthèse)
├── pyproject.toml
└── docs/tutoriel.md
```

---

## 3. Configuration

**Fichier** : `src/orchestrateur_langgraph/config.py`

```python
"""Configuration orchestration LangGraph."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="ORCHESTRATOR_",
    )

    # OpenRouter (Routeur)
    openrouter_api_key: str = Field(default="", description="Clé API OpenRouter")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")
    router_model: str = Field(default="nvidia/nemotron-3-ultra-550b-a55b:free")
    router_temperature: float = Field(default=0.1)

    # Ollama Local (Agents RH/IT)
    ollama_base_url: str = Field(default="http://localhost:11434/v1")
    ollama_model: str = Field(default="qwen2.5:3b-instruct-q4_k_m")
    ollama_temperature: float = Field(default=0.3)
    ollama_timeout: int = Field(default=300, description="Timeout appel LLM Ollama (s)")

    # RAG RH (Tuto #3)
    rag_vector_db_backend: str = Field(default="duckdb")
    rag_top_k: int = Field(default=5)

    # Mémoire (Tuto #4)
    memory_sessions_db: str = Field(default="data/memory/sessions.db")
    memory_users_db: str = Field(default="data/memory/memory.db")

    # Checkpoints LangGraph
    checkpoints_db: str = Field(default="data/checkpoints/langgraph.db")

    # Human-in-the-loop
    hitl_enabled: bool = Field(default=True, description="Activer interruption validation")


settings = Settings()

Path(settings.checkpoints_db).parent.mkdir(parents=True, exist_ok=True)
```

---

## 4. State — État Partagé Typé

**Fichier** : `src/orchestrateur_langgraph/state.py`

```python
"""État partagé du graphe LangGraph — TypedDict pour validation."""

from typing import TypedDict, Literal, Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel


class Message(BaseModel):
    """Message conversation."""

    role: Literal["user", "assistant", "system", "tool"]
    content: str
    timestamp: datetime = datetime.now()
    metadata: Dict[str, Any] = {}


class ContexteMemoire(BaseModel):
    """Contexte mémoire injecté (court + long terme)."""

    hot_summary: str = ""
    hot_recent: List[Message] = []
    cold_profile: Dict[str, Any] = {}
    cold_faits: List[Dict[str, Any]] = []


class ResultatAgent(BaseModel):
    """Résultat standardisé d'un nœud agent."""

    agent: str  # "router", "agent_rh", "agent_it", "synthesis"
    succes: bool
    contenu: str
    metadata: Dict[str, Any] = {}
    tokens_in: int = 0
    tokens_out: int = 0
    duree_ms: int = 0


# --- State TypedDict pour LangGraph ---
class GraphState(TypedDict):
    """État complet du graphe — mutable, passé entre nœuds."""

    # Entrée
    user_id: str
    session_id: str
    requete_utilisateur: str

    # Contexte mémoire (stocké en dict pour sérialisation msgpack compatible)
    memoire: Dict[str, Any]

    # Routage
    route_decision: Optional[Literal["agent_rh", "agent_it", "direct"]]  # Décision routeur
    route_confidence: float
    route_raison: str

    # Résultats agents (objets ResultatAgent)
    resultat_rh: Optional[ResultatAgent]
    resultat_it: Optional[ResultatAgent]

    # Historique exécution (liste plain strings, pas add_messages qui enveloppe en HumanMessage)
    historique_noeuds: List[str]  # Noms nœuds visités

    # Human-in-the-loop
    hitl_pending: bool
    hitl_question: Optional[str]
    hitl_reponse: Optional[str]

    # Sortie finale
    reponse_finale: str
    metadata_final: Dict[str, Any]

    # Erreurs
    erreurs: List[str]


# État initial par défaut
def create_initial_state(user_id: str, session_id: str, requete: str) -> GraphState:
    return GraphState(
        user_id=user_id,
        session_id=session_id,
        requete_utilisateur=requete,
        memoire=ContexteMemoire().model_dump(),
        route_decision=None,
        route_confidence=0.0,
        route_raison="",
        resultat_rh=None,
        resultat_it=None,
        historique_noeuds=[],
        hitl_pending=False,
        hitl_question=None,
        hitl_reponse=None,
        reponse_finale="",
        metadata_final={},
        erreurs=[],
    )
```

---

## 5. Nœud Routeur — Classification + Décision

**Fichier** : `src/orchestrateur_langgraph/nodes/router_node.py`

```python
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
```

---

## 6. Nœud Agent RH — RAG Local

**Fichier** : `src/orchestrateur_langgraph/nodes/agent_rh_node.py`

```python
"""Nœud Agent RH : RAG local (DuckDB/Qdrant) + génération Ollama."""

import asyncio

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from ..state import GraphState, ResultatAgent
from ..config import settings

# Timeout appel LLM Ollama (évite blocage infini si modèle non chargé / Ollama down)
LLM_TIMEOUT_SECONDS = settings.ollama_timeout

# On réutilise le pipeline RAG du tuto #3 (import dynamique pour éviter dépendance circulaire)
# En prod : package partagé 'rag_pipeline'
async def rechercher_rag(question: str, top_k: int = 5) -> list[dict]:
    """Appel au pipeline RAG (à adapter selon votre implémentation tuto #3)."""
    # Placeholder : à remplacer par vrai appel RAG
    # from rag_pipeline import RAGPipeline
    # pipeline = RAGPipeline()
    # return pipeline.rechercher(question, top_k)

    # Mock pour demo
    return [
        {"contenu": "Politique congés 2024 : 25 jours ouvrés/an.", "source": "politique_conges.pdf", "score": 0.92},
        {"contenu": "Télétravail : 2 jours/semaine max, accord manager requis.", "source": "charte_teletravail.pdf", "score": 0.87},
    ]


RH_SYSTEM_PROMPT = """Tu es un assistant RH expert. Réponds UNIQUEMENT en t'appuyant sur les documents fournis.
Si l'info n'est pas dans les docs, dis-le honnêtement : "Cette information n'est pas dans ma base de connaissances."
Style : professionnel, concis, français. Cite tes sources (nom fichier)."""


async def agent_rh_node(state: GraphState) -> GraphState:
    """Nœud Agent RH : recherche RAG + génération."""
    logger.info(f"[AGENT_RH] Traitement requête RH")

    # 1. Recherche RAG
    docs = await rechercher_rag(state["requete_utilisateur"], settings.rag_top_k)

    if not docs:
        state["resultat_rh"] = ResultatAgent(
            agent="agent_rh",
            succes=False,
            contenu="Aucun document pertinent trouvé dans la base RH.",
            metadata={"docs_trouves": 0},
        )
        state["historique_noeuds"].append("agent_rh")
        return state

    # 2. Construis prompt avec contexte RAG
    contexte_docs = "\n\n".join(
        f"[SOURCE: {d['source']} | SCORE: {d['score']:.2f}]\n{d['contenu']}"
        for d in docs
    )

    messages = [
        SystemMessage(content=RH_SYSTEM_PROMPT),
        SystemMessage(content=f"DOCUMENTS PERTINENTS :\n{contexte_docs}"),
        HumanMessage(content=state["requete_utilisateur"]),
    ]

    # 3. Génération Ollama local (avec timeout pour éviter blocage infini)
    llm = ChatOpenAI(
        base_url=settings.ollama_base_url,
        api_key="ollama",  # Dummy pour compatibilité
        model=settings.ollama_model,
        temperature=settings.ollama_temperature,
        max_tokens=1024,
    )

    try:
        logger.info(f"[AGENT_RH] Appel LLM Ollama (timeout={LLM_TIMEOUT_SECONDS}s)")
        async with asyncio.timeout(LLM_TIMEOUT_SECONDS):
            response = await llm.ainvoke(messages)
        reponse = response.content.strip()
        tokens_in = response.usage_metadata.get("input_tokens", 0) if hasattr(response, 'usage_metadata') else 0
        tokens_out = response.usage_metadata.get("output_tokens", 0) if hasattr(response, 'usage_metadata') else 0

        state["resultat_rh"] = ResultatAgent(
            agent="agent_rh",
            succes=True,
            contenu=reponse,
            metadata={
                "docs_utilises": len(docs),
                "sources": [d["source"] for d in docs],
                "scores": [d["score"] for d in docs],
            },
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
    except asyncio.TimeoutError:
        logger.error(f"[AGENT_RH] Timeout LLM après {LLM_TIMEOUT_SECONDS}s")
        state["resultat_rh"] = ResultatAgent(
            agent="agent_rh",
            succes=False,
            contenu="Le service Ollama ne répond pas (timeout). Veuillez réessayer plus tard ou vérifier qu'Ollama est lancé.",
            metadata={"docs_trouves": len(docs), "timeout": True},
        )
    except Exception as e:
        logger.error(f"[AGENT_RH] Erreur génération: {e}")
        state["resultat_rh"] = ResultatAgent(
            agent="agent_rh",
            succes=False,
            contenu=f"Erreur lors de la génération: {e}",
            metadata={"docs_trouves": len(docs)},
        )

    state["historique_noeuds"].append("agent_rh")
    return state
```

---

## 7. Nœud Agent IT — Classification + Ticketing

**Fichier** : `src/orchestrateur_langgraph/nodes/agent_it_node.py`

```python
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
```

---

## 8. Nœud Synthèse — Formatage Réponse Finale

**Fichier** : `src/orchestrateur_langgraph/nodes/synthesis_node.py`

```python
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

    # Route directe (bavardage, etc.) — pas d'agent spécialisé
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
```

---

## 9. Edges — Conditions de Branchement

**Fichier** : `src/orchestrateur_langgraph/edges.py`

```python
"""Fonctions de décision (edges) pour le graphe LangGraph."""

from .state import GraphState


def route_after_router(state: GraphState) -> str:
    """Décide le prochain nœud après le routeur."""
    decision = state.get("route_decision", "direct")

    if decision == "agent_rh":
        return "agent_rh"
    elif decision == "agent_it":
        return "agent_it"
    else:
        return "synthesis"  # Direct → synthèse (pas d'agent spécialisé)


def route_after_agents(state: GraphState) -> str:
    """Après agent RH ou IT → toujours synthèse."""
    return "synthesis"


def should_interrupt_hitl(state: GraphState) -> bool:
    """Vérifie si human-in-the-loop requis (validation ticket IT)."""
    return state.get("hitl_pending", False) and state.get("hitl_reponse") is None
```

---

## 10. Construction du Graphe — StateGraph + Checkpoints SQLite

**Fichier** : `src/orchestrateur_langgraph/graph.py`

```python
"""Construction du StateGraph LangGraph avec checkpoints SQLite."""

import aiosqlite
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from loguru import logger

from .state import GraphState, create_initial_state
from .nodes.router_node import router_node
from .nodes.agent_rh_node import agent_rh_node
from .nodes.agent_it_node import agent_it_node
from .nodes.synthesis_node import synthesis_node
from .edges import route_after_router, route_after_agents, should_interrupt_hitl
from .config import settings


async def create_graph() -> StateGraph:
    """Construit et compile le graphe d'états (async pour le checkpointer).

    Une nouvelle connexion aiosqlite est créée à chaque appel pour éviter
    les blocages d'event loop liés à une connexion SQLite persistante partagée.
    """

    # Builder
    builder = StateGraph(GraphState)

    # Nœuds
    builder.add_node("router", router_node)
    builder.add_node("agent_rh", agent_rh_node)
    builder.add_node("agent_it", agent_it_node)
    builder.add_node("synthesis", synthesis_node)

    # Edges (flux principal)
    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {
            "agent_rh": "agent_rh",
            "agent_it": "agent_it",
            "synthesis": "synthesis",
        },
    )
    builder.add_edge("agent_rh", "synthesis")
    builder.add_edge("agent_it", "synthesis")

    # Human-in-the-loop : interruption avant création ticket
    # Note: LangGraph 0.2+ utilise `interrupt` dans le nœud, pas edge conditionnel
    # Ici simplification : le nœud agent_it met hitl_pending=True
    # Le vrai pattern : yield interrupt() dans le nœud, reprise via Command(resume=...)

    builder.add_edge("synthesis", END)

    # Checkpointer SQLite async (persistance état + reprise)
    conn = await aiosqlite.connect(settings.checkpoints_db)
    checkpointer = AsyncSqliteSaver(conn)

    # Compile
    graph = builder.compile(checkpointer=checkpointer)

    logger.info("Graphe LangGraph compilé avec checkpoints SQLite")
    return graph


async def executer_orchestrateur(user_id: str, session_id: str, requete: str) -> GraphState:
    """Point d'entrée : exécute le graphe pour une requête.

    Crée un nouveau graphe + checkpointer à chaque appel pour éviter tout
    blocage de boucle d'événements lié à une connexion SQLite persistante.
    """
    initial_state = create_initial_state(user_id, session_id, requete)

    # Config pour checkpointer (thread_id = session_id)
    config = {"configurable": {"thread_id": session_id}}

    # Nouveau graphe à chaque appel (pas de cache global)
    graph = await create_graph()

    try:
        # Exécution
        final_state = await graph.ainvoke(initial_state, config=config)
    finally:
        # Fermer la connexion aiosqlite du checkpointer pour libérer les ressources
        checkpointer = graph.checkpointer
        if checkpointer is not None and hasattr(checkpointer, "conn"):
            try:
                await checkpointer.conn.close()
            except Exception:
                pass

    return final_state


async def reprendre_apres_hitl(session_id: str, reponse_utilisateur: str) -> GraphState:
    """Reprend le graphe après human-in-the-loop (validation ticket).

    Recharge l'état checkpointé, injecte la réponse utilisateur, puis relance
    le graphe. agent_it_node détecte hitl_reponse et ne refait pas la classification.
    """

    config = {"configurable": {"thread_id": session_id}}

    # Nouveau graphe à chaque appel
    graph = await create_graph()

    try:
        # Recharger l'état checkpointé de la session
        checkpoint = await graph.aget_state(config)
        if checkpoint and checkpoint.values:
            state = dict(checkpoint.values)
        else:
            state = create_initial_state("unknown", session_id, "")

        # Injecte la réponse utilisateur et lève l'attente HITL
        state["hitl_reponse"] = reponse_utilisateur
        state["hitl_pending"] = False

        # Relance le graphe : agent_it_node verra hitl_reponse et passera à la synthèse
        final_state = await graph.ainvoke(state, config=config)
    finally:
        checkpointer = graph.checkpointer
        if checkpointer is not None and hasattr(checkpointer, "conn"):
            try:
                await checkpointer.conn.close()
            except Exception:
                pass

    return final_state
```

---

## 11. Checkpoints & Persistance

**Fichier** : `src/orchestrateur_langgraph/checkpoint.py`

```python
"""Utilitaires checkpoints : inspection, nettoyage, reprise."""

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from .config import settings


def lister_sessions() -> list[dict]:
    """Liste toutes sessions avec checkpoints."""
    saver = AsyncSqliteSaver(settings.checkpoints_db)
    sessions = []
    for checkpoint in saver.list(None):
        sessions.append({
            "thread_id": checkpoint.config.get("configurable", {}).get("thread_id"),
            "checkpoint_id": checkpoint.checkpoint.get("id"),
            "timestamp": checkpoint.checkpoint.get("ts"),
            "metadata": checkpoint.metadata,
        })
    return sessions


def get_etat_session(session_id: str) -> dict:
    """Récupère dernier état d'une session."""
    saver = AsyncSqliteSaver(settings.checkpoints_db)
    config = {"configurable": {"thread_id": session_id}}
    checkpoint = saver.get(config)
    if checkpoint:
        return checkpoint.checkpoint.get("channel_values", {})
    return {}


def supprimer_session(session_id: str):
    """Supprime checkpoints d'une session."""
    saver = AsyncSqliteSaver(settings.checkpoints_db)
    config = {"configurable": {"thread_id": session_id}}
    saver.delete_thread(config)
```

---

## 12. CLI Demo

**Fichier** : `src/orchestrateur_langgraph/cli.py`

```python
"""Demo interactive orchestrateur multi-agents."""

import asyncio
import sys
from loguru import logger

from .graph import executer_orchestrateur, reprendre_apres_hitl
from .checkpoint import lister_sessions


async def demo():
    user_id = "demo_user"
    session_id = "demo_session_001"

    print("\n=== Orchestrateur Multi-Agents LangGraph ===")
    print("Commandes : 'quit', 'sessions', 'hitl <réponse>'\n")

    while True:
        try:
            user_input = input("👤 Vous : ").strip()
            if user_input.lower() in ("quit", "q", "exit"):
                break
            if user_input.lower() == "sessions":
                sessions = lister_sessions()
                for s in sessions:
                    print(f"  {s['thread_id']} | {s['timestamp']} | {s['metadata']}")
                continue
            if user_input.lower().startswith("hitl "):
                reponse = user_input[5:].strip()
                print(f"🔄 Reprise HITL avec: {reponse}")
                state = await reprendre_apres_hitl(session_id, reponse)
                print(f"🤖 {state['reponse_finale']}\n")
                continue
            if not user_input:
                continue

            print("🤔 Orchestration...")
            state = await executer_orchestrateur(user_id, session_id, user_input)

            print(f"\n🤖 Réponse :")
            print(f"   {state['reponse_finale']}")
            print(f"\n📊 Metadata : route={state.get('route_decision')} | "
                  f"conf={state.get('route_confidence',0):.2f} | "
                  f"noeuds={state['historique_noeuds']}")
            if state.get("hitl_pending"):
                print(f"⏸️  HUMAN-IN-THE-LOOP REQUIS : {state.get('hitl_question')}")
                print(f"   -> Répondez avec : hitl <votre réponse>")
            print()

        except KeyboardInterrupt:
            break
        except EOFError:
            break

    print("\nAu revoir !")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())
```

---

## 13. Tests Unitaires

**Fichier** : `tests/test_graph.py`

```python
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
```

**Fichier** : `tests/test_nodes.py`

```python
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
```

---

## 14. Configuration Projet — pyproject.toml

```toml
[project]
name = "orchestrateur-langgraph"
version = "0.1.0"
description = "Orchestration multi-agents avec LangGraph : Routeur -> Agent RH (RAG) / Agent IT (Ticket)"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "langgraph>=0.2",
    "langchain-openai>=0.1",
    "langchain-community>=0.2",
    "pydantic>=2.7",
    "pydantic-settings>=2.3",
    "loguru>=0.7",
    "aiosqlite>=0.19",
    "langgraph-checkpoint-sqlite>=3.1",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2",
    "pytest-asyncio>=0.23",
    "ruff>=0.4",
    "mypy>=1.10",
]

[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]
include = ["orchestrateur_langgraph*"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
asyncio_default_fixture_loop_scope = "function"
filterwarnings = [
    "ignore::DeprecationWarning:langsmith",
    "ignore::pytest.PytestUnhandledThreadExceptionWarning:aiosqlite",
]

[tool.ruff]
line-length = 100
target-version = "py311"
```

---

## 15. Exécution

```bash
# 1. Vérifiez services : Ollama (tuto #1), OpenRouter clé API (.env)
# 2. Installez
uv pip install -e ".[dev]"

# 3. Tests
pytest tests/ -v

# 4. Demo interactive
python -m orchestrateur_langgraph.cli
```

**Session exemple** :

```
=== Orchestrateur Multi-Agents LangGraph ===

👤 Vous : Combien de jours de congés me reste-t-il ?
🤔 Orchestration...

🤖 Réponse :
   Selon la politique RH 2024, vous bénéficiez de 25 jours ouvrés de congés payés par an.
   (Source: politique_conges.pdf)

📊 Metadata : route=agent_rh | conf=0.92 | noeuds=['router', 'agent_rh', 'synthesis']

👤 Vous : Mon écran ne s'allume plus
🤔 Orchestration...

🤖 Réponse :
   📋 Classification : MATERIEL / MOYENNE
   📝 Résumé : Écran ne s'allume plus
   ❓ Infos manquantes : localisation, équipement concerné
   💬 Question : Dans quel bâtiment/étage êtes-vous ?

📊 Metadata : route=agent_it | conf=0.88 | noeuds=['router', 'agent_it', 'synthesis']
⏸️  HUMAN-IN-THE-LOOP REQUIS : Dans quel bâtiment/étage êtes-vous ?
   -> Répondez avec : hitl <votre réponse>

👤 Vous : hitl Bâtiment A, 2ème étage
🔄 Reprise HITL avec: Bâtiment A, 2ème étage
🤖 Merci pour votre réponse : Bâtiment A, 2ème étage.
   Votre ticket a été enregistré avec les informations fournies.
   Un technicien interviendra sous les plus brefs délais.
```

---

## 16. Pièges et limites — Soyons honnêtes

| Piège | Réalité |
|-------|---------|
| « LangGraph = magie » | C'est un **graphe d'états**, pas un agent. Vous écrivez toute la logique nœuds/edges. La complexité se déplace du code spaghetti vers la définition du graphe. |
| « Human-in-the-loop = simple `interrupt()` » | `interrupt()` stoppe l'exécution, mais la reprise nécessite de recharger l'état checkpointé et de relancer le graphe avec `hitl_reponse` injecté. Bien tester la sérialisation d'état. |
| « Checkpoints SQLite = production ready » | OK pour dev/small prod. Pour charge forte : PostgreSQL checkpointer (langgraph-checkpoint-postgres) ou Redis. |
| « Routeur LLM = 100% fiable » | Modèles gratuits 8B font des erreurs de routing. **Toujours** fallback heuristique + logging décisions pour audit. |
| « État partagé = tout accessible » | L'état grandit vite. **Ne mettez pas** gros objets (embeddings, docs complets) dans le state. Référencez par ID, chargez à la demande. |
| `memoire` doit être un `dict` | `ContexteMemoire` est un Pydantic `BaseModel`. Il doit être converti en dict via `model_dump()` pour être sérialisable par le checkpointer msgpack de LangGraph. |
| `historique_noeuds` en `List[str]` (pas `add_messages`) | `Annotated[List[str], add_messages]` enveloppe chaque string dans un `HumanMessage` avec UUID. Utiliser un `List[str]` simple. |
| `AsyncSqliteSaver` bloque l'event loop | Le checkpointer SQLite asynchrone avec `aiosqlite` peut bloquer si la connexion est partagée globalement. **Créez le graphe + checkpointer à chaque appel** et fermez la connexion aiosqlite après `ainvoke` (bloc `finally`). |
| Timeout LLM Ollama | Sans timeout, l'appel `llm.ainvoke()` peut bloquer indéfiniment si le modèle n'est pas chargé ou Ollama est down. Utiliser `asyncio.timeout(settings.ollama_timeout)` + fallback heuristique. |
| Warning msgpack `ResultatAgent` | `ResultatAgent` est un Pydantic `BaseModel`. LangGraph émet un warning de dépréciation à la désérialisation. Ne bloque pas l'exécution. Pour l'éliminer : enregistrer dans `allowed_msgpack_modules` ou stocker en dict. |

---

## 17. Aller plus loin

- [LangGraph Docs](https://langchain-ai.github.io/langgraph/) — concepts, patterns, deployment
- [LangGraph Checkpointers](https://langchain-ai.github.io/langgraph/concepts/checkpoints/) — PostgreSQL, Redis, MongoDB
- [Human-in-the-loop](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/) — patterns `interrupt` / `Command`
- [LangGraph Studio](https://langchain-ai.github.io/langgraph/studio/) — visualisation/débogage graphe
- Prochaine étape : **07-implementation-agent-it-ticketing** — Agent IT complet : machine à états pour interroger l'utilisateur, valider champs obligatoires, créer ticket (MCP/SQLite/ServiceNow simulé).
