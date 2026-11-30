"""Modèles de données pour la passerelle hybride."""

from enum import Enum
from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from uuid import uuid4


class TypeRoute(str, Enum):
    """Types de routage possibles."""
    METIER_RH = "metier_rh"          # RAG RH local (données sensibles)
    METIER_IT = "metier_it"          # Agent IT local (classification, ticketing)
    ROUTING = "routing"              # Aiguillage vers bon agent
    BAVARDAGE = "bavardage"          # Conversation générale
    CREATIF = "creatif"              # Écriture, résumé, reformulation
    INCONNU = "inconnu"              # Fallback


class CibleExecution(str, Enum):
    """Où la requête sera exécutée."""
    OLLAMA_LOCAL = "ollama_local"
    OPENROUTER = "openrouter"
    FALLBACK_LOCAL = "fallback_local"      # OpenRouter down -> local
    FALLBACK_CLOUD = "fallback_cloud"      # Local down -> OpenRouter (non sensible)


class RequeteHybride(BaseModel):
    """Requête entrante avec métadonnées pour routage."""
    texte: str
    user_id: str
    session_id: str
    type_route: Optional[TypeRoute] = None  # Si None -> auto-classification
    contexte: Dict[str, Any] = Field(default_factory=dict)  # Mémoire, RAG, etc.
    metadata: Dict[str, Any] = Field(default_factory=dict)
    id: str = Field(default_factory=lambda: str(uuid4())[:8])
    timestamp: datetime = Field(default_factory=datetime.now)


class ReponseHybride(BaseModel):
    """Réponse unifiée quelle que soit la cible."""
    texte: str
    cible: CibleExecution
    modele_utilise: str
    type_route: TypeRoute
    tokens_entree: int = 0
    tokens_sortie: int = 0
    duree_ms: int = 0
    succes: bool = True
    erreur: Optional[str] = None
    fallback_utilise: bool = False
    id: str = Field(default_factory=lambda: str(uuid4())[:8])
    timestamp: datetime = Field(default_factory=datetime.now)


class BudgetTokens(BaseModel):
    """Suivi budget tokens OpenRouter."""
    date: str  # YYYY-MM-DD
    tokens_utilises: int = 0
    requetes: int = 0
    erreurs: int = 0

    def pct_utilise(self, budget_max: int) -> float:
        return (self.tokens_utilises / budget_max * 100) if budget_max > 0 else 0.0


class StatsUsage(BaseModel):
    """Stats globales d'usage."""
    total_requetes: int = 0
    total_tokens: int = 0
    par_cible: Dict[str, int] = Field(default_factory=dict)
    par_type_route: Dict[str, int] = Field(default_factory=dict)
    budget_jour: BudgetTokens
    budget_mois: BudgetTokens