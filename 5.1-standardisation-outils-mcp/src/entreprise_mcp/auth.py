"""Validation JWT Keycloak pour les requêtes entrantes du serveur MCP."""

from typing import List
import jwt
from jwt import PyJWKClient
from pydantic import BaseModel, Field
from loguru import logger

from .config import settings


class UserClaims(BaseModel):
    """Identité cryptographiquement vérifiée côté serveur MCP."""
    sub: str
    username: str
    roles: List[str] = Field(default_factory=list)


class MCPTokenVerifier:
    """Vérifie le Bearer Token transmis dans les en-têtes MCP."""

    def __init__(self, jwks_uri: str = None, issuer: str = None):
        self.jwks_uri = jwks_uri or settings.jwks_uri
        self.issuer = issuer or settings.realm_url
        self.jwks_client = PyJWKClient(self.jwks_uri, cache_keys=True)

    def verifier_header_auth(self, auth_header: str | None) -> UserClaims:
        """Extrait et valide le JWT depuis l'en-tête Authorization."""
        if not auth_header or not auth_header.startswith("Bearer "):
            raise PermissionError("En-tête 'Authorization: Bearer <JWT>' requis pour appeler cet outil MCP.")

        token = auth_header.removeprefix("Bearer ").strip()
        try:
            signing_key = self.jwks_client.get_signing_key_from_jwt(token)
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                issuer=self.issuer,
                options={"verify_aud": False},
            )
        except jwt.PyJWTError as e:
            raise PermissionError(f"Jeton JWT rejeté par le serveur MCP : {e}")

        roles = payload.get("realm_access", {}).get("roles", [])
        claims = UserClaims(
            sub=payload["sub"],
            username=payload.get("preferred_username", "inconnu"),
            roles=roles,
        )
        logger.debug(f"[MCP-AUTH] Appel autorisé pour {claims.username} (roles={claims.roles})")
        return claims