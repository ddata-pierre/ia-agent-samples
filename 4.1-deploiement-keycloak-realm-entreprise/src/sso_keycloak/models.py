"""Modèles Pydantic représentant l'identité et les habilitations extraites du JWT."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class RoleEntreprise(str, Enum):
    """Rôles RBAC reconnus par le système d'agents."""
    EMPLOYEE = "EMPLOYEE"        # Accès standard (FAQ générale, création ticket IT)
    RH_MEMBER = "RH_MEMBER"      # Accès aux documents RH sensibles (grilles salaires, procédures internes)
    IT_SUPPORT = "IT_SUPPORT"    # Accès aux runbooks IT et gestion globale des tickets


class TokenResponse(BaseModel):
    """Réponse brute du endpoint OIDC /token."""
    access_token: str
    expires_in: int
    refresh_token: Optional[str] = None
    token_type: str = "Bearer"


class UserClaims(BaseModel):
    """Identité vérifiée de l'utilisateur extraite d'un jeton JWT valide."""
    sub: str = Field(..., description="Identifiant unique immuable Keycloak (clé de partition mémoire)")
    username: str = Field(..., description="preferred_username (ex: alice.rh)")
    email: Optional[str] = None
    nom_complet: Optional[str] = None
    service: Optional[str] = Field(None, description="Attribut personnalisé département")
    roles: List[RoleEntreprise] = Field(default_factory=list)

    def has_role(self, role: RoleEntreprise) -> bool:
        return role in self.roles

    def can_access_sensitive_rh(self) -> bool:
        return RoleEntreprise.RH_MEMBER in self.roles
