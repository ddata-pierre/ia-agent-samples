"""Modèles de données pour le contrôle d'accès documentaire (RBAC)."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class RoleEntreprise(str, Enum):
    EMPLOYEE = "EMPLOYEE"
    RH_MEMBER = "RH_MEMBER"
    IT_SUPPORT = "IT_SUPPORT"


class ClassificationDoc(str, Enum):
    PUBLIC_INTERNE = "PUBLIC_INTERNE"      # Accessible à tous les employés
    CONFIDENTIEL_RH = "CONFIDENTIEL_RH"    # Restreint à RH_MEMBER


class UserClaims(BaseModel):
    """Contexte d'identité extrait et validé depuis le JWT Keycloak."""
    sub: str
    username: str
    roles: List[RoleEntreprise] = Field(default_factory=list)

    def roles_str(self) -> List[str]:
        return [r.value for r in self.roles]


class DocumentChunkACL(BaseModel):
    """Un morceau de document indexé avec ses métadonnées de sécurité."""
    chunk_id: str
    source: str
    classification: ClassificationDoc
    allowed_roles: List[RoleEntreprise]
    contenu: str
    score: float = 1.0