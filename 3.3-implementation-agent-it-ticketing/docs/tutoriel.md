# 3.3-implementation-agent-it-ticketing - Agent IT complet : Collecte conversationnelle, HITL & Ticketing SQLite

> **⚠️ DISCLAIMER** : Ce tutoriel est **pédagogique** — il vise à implémenter un agent métier conversationnel complet avec machine à états, collecte de champs obligatoires, validation *Human-in-the-Loop* (HITL) et persistance SQLite. Ce n'est **PAS** un système ITSM prêt pour la production.
>
> **Écarts prod vs tuto** :
> - Base tickets : SQLite local → **prod : connecteur API ServiceNow / Jira Service Management / GLPI (via MCP au tuto #10)**
> - Extraction de slots (infos manquantes) : SLM 3B local → **prod : modèle plus large ou extraction hybride regex + LLM avec vérification stricte**
> - Gestion de session : passage de `thread_id` en CLI → **prod : corrélation stricte avec le jeton SSO Keycloak de l'utilisateur**
> - Notification : affichage console → **prod : webhook Teams/Slack + envoi d'email transactionnel**

> **Objectif** : transformer le nœud `agent_it` du tuto #6 en un sous-graphe autonome (machine à états) qui qualifie l'incident, interroge l'utilisateur tour par tour pour combler les champs obligatoires, demande confirmation et crée le ticket en base SQLite.
> **Durée** : ~25 min.
> **Prérequis** : Tutos #1, #2, #4 et #6 fonctionnels, Ollama actif (`qwen2.5:3b-instruct-q4_k_m`), Python 3.11+, `uv pip install -e ".[dev]"`.

---

## 1. Architecture de la Machine à États (Subgraph LangGraph)

Dans le tuto #6, l'Agent IT ne posait qu'une seule question statique. En réalité, un agent de support doit mener un **dialogue multi-tours** jusqu'à obtenir un dossier complet avant toute action irréversible (création du ticket).

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                      SOUS-GRAPHE AGENT IT (StateGraph)                        │
│                                                                               │
│   ┌──────────────┐                                                            │
│   │   ENTRÉE     │  (Message utilisateur + historique conversation IT)        │
│   └──────┬───────┘                                                            │
│          │                                                                    │
│          ▼                                                                    │
│   ┌──────────────┐     Extraction structurée (Pydantic)                       │
│   │ QUALIFIER    │ ──► Catégorie, Urgence, Lieu, Équipement, Description      │
│   └──────┬───────┘                                                            │
│          │                                                                    │
│          ▼                                                                    │
│   ┌──────────────┐     Non (champs manquants)    ┌──────────────────────────┐ │
│   │ DOSSIER      │ ────────────────────────────► │ POSER_QUESTION           │ │
│   │ COMPLET ?    │                               │ (1 question ciblée)      │ │
│   └──────┬───────┘                               └────────────┬─────────────┘ │
│          │ Oui                                                │               │
│          ▼                                                    ▼               │
│   ┌──────────────┐     Non (pas encore validé)   ┌──────────────────────────┐ │
│   │ VALIDÉ PAR   │ ────────────────────────────► │ DEMANDER_CONFIRMATION    │ │
│   │ L'USER ?     │                               │ (Récapitulatif + HITL)   │ │
│   └──────┬───────┘                               └────────────┬─────────────┘ │
│          │ Oui                                                │               │
│          ▼                                                    ▼               │
│   ┌──────────────┐                                     ┌──────────────┐       │
│   │ CRÉER_TICKET │  (Tool SQLite + ID généré)          │   ATTENTE    │       │
│   │ (Persistance)│                                     │   RÉPONSE    │       │
│   └──────┬───────┘                                     │  (CheckPoint)│       │
│          │                                             └──────────────┘       │
│          ▼                                                                    │
│   ┌──────────────┐                                                            │
│   │   SORTIE     │  (Numéro de ticket + résumé SLA)                           │
│   └──────────────┘                                                            │
└───────────────────────────────────────────────────────────────────────────────┘
```

**Principes clés** :
- **Slot Filling (Remplissage de formulaire)** : L'agent maintient un objet `TicketBrouillon` dans l'état du graphe et le complète à chaque message utilisateur.
- **Une question à la fois** : Sur un SLM 3B local, demander 4 informations d'un coup génère de la confusion. L'agent priorise le champ manquant le plus critique.
- **Garde-fou HITL (Human-in-the-Loop)** : Aucune écriture en base de données n'est effectuée sans que `confirmation_utilisateur` soit explicitement à `True`.

---

## 2. Installation et Structure

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

**Structure** :

```
07-implementation-agent-it-ticketing/
├── src/
│   └── agent_it_ticketing/
│       ├── __init__.py
│       ├── config.py          # Configuration Pydantic (env_prefix AGENT_IT_)
│       ├── models.py          # Modèles Pydantic (TicketBrouillon, TicketCree, ExtractionIT)
│       ├── database.py        # Persistance SQLite asynchrone des tickets (aiosqlite)
│       ├── extractor.py       # Extraction & mise à jour du brouillon via Ollama (JSON strict)
│       ├── nodes.py           # Nœuds du sous-graphe (qualifier, question, confirm, create)
│       ├── graph.py           # Assemblage du StateGraph IT + Checkpointer SQLite
│       └── cli.py             # Demo interactive multi-tours
├── tests/
│   ├── test_database.py       # Tests CRUD SQLite
│   ├── test_extractor.py      # Tests extraction de slots (mock LLM)
│   └── test_workflow.py       # Tests parcours complet (questions -> HITL -> création)
├── pyproject.toml
└── docs/tutoriel.md
```

---

## 3. Configuration

**Fichier** : `src/agent_it_ticketing/config.py`

```python
"""Configuration centralisée de l'Agent IT."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="AGENT_IT_",
    )

    # Ollama Local (réutilise le socle du tuto #1)
    ollama_base_url: str = Field(default="http://localhost:11434/v1")
    ollama_model: str = Field(default="qwen2.5:3b-instruct-q4_k_m")
    ollama_temperature: float = Field(default=0.1, description="Basse pour extraction fiable")
    ollama_timeout: int = Field(default=120, description="Timeout appel LLM (s)")

    # Bases de données locales
    tickets_db: str = Field(default="data/ticketing/tickets.db", description="Base métier ITSM")
    checkpoints_db: str = Field(default="data/ticketing/checkpoints.db", description="État dialogue")

    # Règles métier ticketing
    max_questions_tour: int = Field(default=5, description="Sécurité anti-boucle infinie")


settings = Settings()

Path(settings.tickets_db).parent.mkdir(parents=True, exist_ok=True)
Path(settings.checkpoints_db).parent.mkdir(parents=True, exist_ok=True)
```

---

## 4. Modèles Pydantic — Brouillon, Extraction et Ticket Final

Nous reprenons et enrichissons les énumérations du **Tuto #2** (`CategorieTicket`, `NiveauUrgence`) en ajoutant la notion de champs obligatoires (`champs_manquants()`).

**Fichier** : `src/agent_it_ticketing/models.py`

```python
"""Modèles de données pour la qualification et la création de tickets IT."""

from enum import Enum
from datetime import datetime
from typing import Optional, List, Literal
from pydantic import BaseModel, Field
from uuid import uuid4


class CategorieTicket(str, Enum):
    RESEAU = "RESEAU"
    MATERIEL = "MATERIEL"
    LOGICIEL = "LOGICIEL"
    ACCES = "ACCES"
    AUTRE = "AUTRE"


class NiveauUrgence(str, Enum):
    FAIBLE = "FAIBLE"
    MOYENNE = "MOYENNE"
    ELEVEE = "ELEVEE"


class StatutTicket(str, Enum):
    OUVERT = "OUVERT"
    EN_COURS = "EN_COURS"
    RESOLU = "RESOLU"


class TicketBrouillon(BaseModel):
    """État progressif du ticket en cours de qualification."""
    categorie: Optional[CategorieTicket] = None
    urgence: Optional[NiveauUrgence] = None
    resume: Optional[str] = None
    equipement: Optional[str] = Field(None, description="Ex: PC portable, Imprimante RDC, VPN")
    localisation: Optional[str] = Field(None, description="Ex: Télétravail, Bâtiment B 2e étage")
    description_complete: str = ""

    def champs_manquants(self) -> List[str]:
        """Retourne la liste ordonnée des informations obligatoires encore absentes."""
        manquants = []
        if not self.categorie:
            manquants.append("categorie")
        if not self.equipement:
            manquants.append("equipement")
        if not self.localisation:
            manquants.append("localisation")
        if not self.urgence:
            manquants.append("urgence")
        return manquants

    def est_complet(self) -> bool:
        return len(self.champs_manquants()) == 0


class ExtractionLLM(BaseModel):
    """Schéma JSON strict attendu en sortie du SLM lors de l'analyse d'un tour."""
    categorie: Optional[CategorieTicket] = None
    urgence: Optional[NiveauUrgence] = None
    resume: Optional[str] = None
    equipement: Optional[str] = None
    localisation: Optional[str] = None
    intention_utilisateur: Literal["INFORMATION", "CONFIRMATION_OUI", "CONFIRMATION_NON", "ANNULATION"] = "INFORMATION"
    question_suivante: Optional[str] = Field(
        None,
        description="Question courte en français pour obtenir la prochaine info manquante"
    )


class TicketCree(BaseModel):
    """Ticket validé et enregistré en base de données."""
    ticket_id: str = Field(default_factory=lambda: f"INC-{uuid4().hex[:6].upper()}")
    user_id: str
    categorie: CategorieTicket
    urgence: NiveauUrgence
    resume: str
    equipement: str
    localisation: str
    description: str
    statut: StatutTicket = StatutTicket.OUVERT
    cree_le: datetime = Field(default_factory=datetime.now)
```

---

## 5. Persistance SQLite — Base ITSM Simulée

**Fichier** : `src/agent_it_ticketing/database.py`

```python
"""Couche d'accès SQLite asynchrone pour le stockage des tickets IT."""

import aiosqlite
from typing import List, Optional
from loguru import logger

from .models import TicketCree, CategorieTicket, NiveauUrgence, StatutTicket
from .config import settings


class TicketRepository:
    """Gestionnaire de persistance des tickets (simule ServiceNow / GLPI)."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or settings.tickets_db

    async def init_db(self):
        """Initialise la table tickets avec mode WAL."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.execute("""
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    categorie TEXT NOT NULL,
                    urgence TEXT NOT NULL,
                    resume TEXT NOT NULL,
                    equipement TEXT NOT NULL,
                    localisation TEXT NOT NULL,
                    description TEXT NOT NULL,
                    statut TEXT NOT NULL,
                    cree_le TEXT NOT NULL
                )
            """)
            await db.execute("CREATE INDEX IF NOT EXISTS idx_tickets_user ON tickets(user_id)")
            await db.commit()

    async def creer_ticket(self, ticket: TicketCree) -> TicketCree:
        """Insère un nouveau ticket validé en base."""
        await self.init_db()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                INSERT INTO tickets (
                    ticket_id, user_id, categorie, urgence, resume,
                    equipement, localisation, description, statut, cree_le
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ticket.ticket_id,
                ticket.user_id,
                ticket.categorie.value,
                ticket.urgence.value,
                ticket.resume,
                ticket.equipement,
                ticket.localisation,
                ticket.description,
                ticket.statut.value,
                ticket.cree_le.isoformat(),
            ))
            await db.commit()

        logger.info(f"[DB] Ticket créé : {ticket.ticket_id} ({ticket.categorie.value} / {ticket.urgence.value})")
        return ticket

    async def lister_tickets_utilisateur(self, user_id: str) -> List[TicketCree]:
        """Récupère l'historique des tickets d'un utilisateur."""
        await self.init_db()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT * FROM tickets WHERE user_id = ? ORDER BY cree_le DESC",
                (user_id,)
            ) as cursor:
                rows = await cursor.fetchall()
                return [self._row_to_ticket(r) for r in rows]

    def _row_to_ticket(self, row) -> TicketCree:
        return TicketCree(
            ticket_id=row[0],
            user_id=row[1],
            categorie=CategorieTicket(row[2]),
            urgence=NiveauUrgence(row[3]),
            resume=row[4],
            equipement=row[5],
            localisation=row[6],
            description=row[7],
            statut=StatutTicket(row[8]),
            cree_le=row[9],
        )
```

---

## 6. Extracteur SLM — Mise à jour incrémentale du brouillon

Sur un petit modèle (`qwen2.5:3b`), il est crucial de lui fournir l'état actuel du brouillon et de lui demander uniquement de **fusionner** les nouvelles informations détectées dans le dernier message utilisateur.

**Fichier** : `src/agent_it_ticketing/extractor.py`

```python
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
```

---

## 7. Nœuds & Edges du Sous-Graphe LangGraph

**Fichier** : `src/agent_it_ticketing/nodes.py`

```python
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
```

---

## 8. Assemblage du Graphe & Exécution Multi-Tours

**Fichier** : `src/agent_it_ticketing/graph.py`

```python
import aiosqlite
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from loguru import logger

from .nodes import (
    AgentITState,
    init_agent_it_state,
    node_qualifier,
    node_poser_question,
    node_demander_confirmation,
    node_creer_ticket,
    node_annuler,
    router_agent_it,
)
from .config import settings

# Modules msgpack à enregistrer pour la sérialisation des énumérations
# Voir warning : "Deserializing unregistered type ... from checkpoint"
_ALLOWED_MSGPACK_MODULES = [
    ("agent_it_ticketing.models", "CategorieTicket"),
    ("agent_it_ticketing.models", "NiveauUrgence"),
]

async def build_agent_it_graph():
    """Compile le graphe d'états IT avec checkpointer SQLite asynchrone."""
    builder = StateGraph(AgentITState)

    builder.add_node("qualifier", node_qualifier)
    builder.add_node("poser_question", node_poser_question)
    builder.add_node("demander_confirmation", node_demander_confirmation)
    builder.add_node("creer_ticket", node_creer_ticket)
    builder.add_node("annuler", node_annuler)

    builder.add_edge(START, "qualifier")
    builder.add_conditional_edges(
        "qualifier",
        router_agent_it,
        {
            "poser_question": "poser_question",
            "demander_confirmation": "demander_confirmation",
            "creer_ticket": "creer_ticket",
            "annuler": "annuler",
        },
    )

    # Chaque nœud de sortie termine le tour courant et sauvegarde l'état dans le checkpoint
    builder.add_edge("poser_question", END)
    builder.add_edge("demander_confirmation", END)
    builder.add_edge("creer_ticket", END)
    builder.add_edge("annuler", END)

    conn = await aiosqlite.connect(settings.checkpoints_db)
    # Configure le sérialiseur msgpack pour autoriser les énumérations du projet
    serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)
    checkpointer = AsyncSqliteSaver(conn, serde=serde)
    checkpointer.jsonplus_serde = serde
    return builder.compile(checkpointer=checkpointer)

async def traiter_tour_it(user_id: str, session_id: str, message_utilisateur: str) -> AgentITState:
    """Exécute un tour de conversation IT en reprenant l'état sauvegardé de la session."""
    config = {"configurable": {"thread_id": session_id}}
    graph = await build_agent_it_graph()

    try:
        checkpoint = await graph.aget_state(config)

        # Si une conversation est déjà en cours et non terminée (ticket non créé et non annulé)
        if checkpoint and checkpoint.values and checkpoint.values.get("action_requise_utilisateur"):
            state = dict(checkpoint.values)
            state["dernier_message_user"] = message_utilisateur
        else:
            # Nouveau ticket
            state = init_agent_it_state(user_id, session_id, message_utilisateur)

        final_state = await graph.ainvoke(state, config=config)
        return final_state

    finally:
        if graph.checkpointer and hasattr(graph.checkpointer, "conn"):
            try:
                await graph.checkpointer.conn.close()
            except Exception:
                pass
```

---

## 9. CLI Demo — Simulation d'un Ticket de Support Complet

**Fichier** : `src/agent_it_ticketing/cli.py`

```python
"""CLI interactive pour tester l'Agent IT multi-tours."""

import asyncio
import sys
from uuid import uuid4
from loguru import logger

from .graph import traiter_tour_it
from .database import TicketRepository


async def demo():
    user_id = "jean.dupont"
    session_id = f"it_sess_{uuid4().hex[:6]}"
    repo = TicketRepository()

    print("\n=== Agent Support IT (Qualification & Ticketing SQLite) ===")
    print("Commandes : 'quit', 'tickets' (voir la base SQLite), 'new' (nouveau ticket)\n")

    while True:
        try:
            user_input = input("👤 Vous : ").strip()
            if user_input.lower() in ("quit", "q", "exit"):
                break
            if user_input.lower() == "new":
                session_id = f"it_sess_{uuid4().hex[:6]}"
                print(f"🔄 Nouvelle session démarrée ({session_id})\n")
                continue
            if user_input.lower() == "tickets":
                tickets = await repo.lister_tickets_utilisateur(user_id)
                print(f"\n🗄️  Tickets enregistrés pour {user_id} ({len(tickets)}) :")
                for t in tickets:
                    print(f"  - [{t.ticket_id}] {t.categorie.value} | {t.urgence.value} | {t.resume} ({t.localisation})")
                print()
                continue
            if not user_input:
                continue

            print("🤔 Analyse en cours...")
            state = await traiter_tour_it(user_id, session_id, user_input)

            print(f"\n🤖 Agent IT :\n{state['reponse_agent']}\n")

            if not state["action_requise_utilisateur"]:
                print("ℹ️  Dossier clôturé. Saisissez un nouveau problème pour ouvrir un autre ticket.\n")

        except KeyboardInterrupt:
            break
        except EOFError:
            break

    print("\nAu revoir !")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    asyncio.run(demo())
```

---

## 10. Tests Unitaires

**Fichier** : `tests/test_workflow.py`

```python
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
```

---

## 11. Configuration Projet — pyproject.toml

```toml
[project]
name = "agent-it-ticketing"
version = "0.1.0"
description = "Agent IT conversationnel avec machine à états LangGraph, HITL et persistance SQLite"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "langgraph>=0.2",
    "langchain-openai>=0.1",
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
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
asyncio_default_fixture_loop_scope = "function"
testpaths = ["tests"]
```

---

## 12. Exécution

```bash
# 1. Vérifier qu'Ollama tourne avec qwen2.5:3b (tuto #1)
curl -s http://localhost:11434/api/tags | jq

# 2. Installer et lancer les tests
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest tests/ -v

# 3. Lancer la démonstration interactive
python -m agent_it_ticketing.cli
```

**Session exemple** :

```
=== Agent Support IT (Qualification & Ticketing SQLite) ===

👤 Vous : Bonjour, mon VPN ne veut plus se connecter depuis ce matin
🤔 Analyse en cours...

🤖 Agent IT :
📝 *Informations notées : Catégorie: RESEAU, Équipement: VPN*
❓ Où êtes-vous installé (bâtiment / étage ou télétravail) ?

👤 Vous : Je suis en télétravail et ça me bloque complètement pour accéder aux serveurs
🤔 Analyse en cours...

🤖 Agent IT :
📋 **Récapitulatif de votre ticket IT avant création :**
- **Catégorie** : RESEAU
- **Urgence** : ELEVEE
- **Équipement** : VPN
- **Localisation** : Télétravail
- **Résumé** : VPN ne se connecte plus depuis ce matin

👉 Confirmez-vous la création de ce ticket ? (*Répondez par **Oui** pour valider ou indiquez la modification souhaitée*)

👤 Vous : Oui, merci
🤔 Analyse en cours...

🤖 Agent IT :
✅ **Ticket créé avec succès !**
- **Numéro de suivi** : `INC-8A4F12`
- **Priorité** : ELEVEE (RESEAU)
- **Équipement / Lieu** : VPN (Télétravail)

Un technicien support vient d'être notifié.
```

---

## 13. Pièges et limites — Soyons honnêtes

| Piège | Réalité |
|-------|---------|
| « Un SLM 3B extrait toujours tout du premier coup » | Faux. Si l'utilisateur donne 3 infos dans une phrase complexe, `qwen2.5:3b` peut en rater une. La fusion incrémentale (`nouveau_brouillon`) permet de rattraper l'info au tour suivant sans perdre ce qui était déjà acquis. |
| « Sans limite de tours, l'agent boucle » | Si le modèle ne comprend pas la réponse de l'utilisateur, il reposera la même question indéfiniment. Le garde-fou `max_questions_tour = 5` force le passage à la validation humaine. |
| « Écrire directement dans SQLite depuis le nœud » | Acceptable ici pour le démonstrateur, mais en architecture d'entreprise, l'agent ne doit pas connaître le schéma SQL : il doit appeler un outil standardisé (que nous migrerons vers un serveur **MCP** au tuto #10). |
| « Perte d'état entre le graphe principal et le sous-graphe » | Lors de l'intégration dans l'orchestrateur global (tuto #6), veillez à passer le même `thread_id` (`session_id`) pour que le checkpointer retrouve le brouillon en cours. |

---

## 14. Aller plus loin

- [LangGraph Subgraphs](https://langchain-ai.github.io/langgraph/how-tos/subgraph/) — intégrer ce graphe IT directement comme nœud dans l'orchestrateur du tuto #6.
- [Pydantic JSON Schema](https://docs.pydantic.dev/latest/concepts/json_schema/) — passer le schéma JSON généré directement à l'API Ollama (`format`).
- Prochaine étape : **08-deploiement-configuration-keycloak** — mise en place du SSO d'entreprise avec Keycloak (Realm, utilisateurs, rôles `RH_MEMBER`, `IT_SUPPORT`, `EMPLOYEE`).