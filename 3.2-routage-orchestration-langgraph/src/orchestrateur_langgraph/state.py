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

    # Résultats agents (objets ResultatAgent, sérialisation msgpack OK car types simples)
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
