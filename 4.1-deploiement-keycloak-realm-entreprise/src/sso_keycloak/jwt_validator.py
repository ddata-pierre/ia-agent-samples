"""Validation cryptographique locale des jetons JWT émis par Keycloak."""

import jwt
from jwt import PyJWKClient
from loguru import logger

from .models import UserClaims, RoleEntreprise
from .config import settings


class JWTValidator:
    """Vérifie la signature RSA, l'expiration et extrait les rôles métier d'un JWT."""

    def __init__(self, jwks_uri: str = None, expected_issuer: str = None):
        self.jwks_uri = jwks_uri or settings.jwks_uri
        self.expected_issuer = expected_issuer or settings.realm_url
        # PyJWKClient gère automatiquement le téléchargement et la mise en cache des clés publiques
        self.jwks_client = PyJWKClient(self.jwks_uri, cache_keys=True)

    def valider_et_extraire(self, token: str) -> UserClaims:
        """Valide le JWT et retourne un objet UserClaims typé (lève jwt.PyJWTError si invalide)."""
        signing_key = self.jwks_client.get_signing_key_from_jwt(token)

        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            issuer=self.expected_issuer,
            options={"verify_aud": False},  # En prod : activer verify_aud avec audience dédiée
        )

        # Extraction des rôles depuis realm_access.roles
        raw_roles = payload.get("realm_access", {}).get("roles", [])
        roles_valides = []
        for r in raw_roles:
            try:
                roles_valides.append(RoleEntreprise(r))
            except ValueError:
                # Ignore les rôles internes par défaut de Keycloak (offline_access, uma_authorization...)
                continue

        claims = UserClaims(
            sub=payload["sub"],
            username=payload.get("preferred_username", "unknown"),
            email=payload.get("email"),
            nom_complet=payload.get("name"),
            roles=roles_valides,
        )

        logger.debug(f"[SSO] Jeton validé pour {claims.username} | Rôles: {[r.value for r in claims.roles]}")
        return claims
