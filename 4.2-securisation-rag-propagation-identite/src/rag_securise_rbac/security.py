"""Validation cryptographique des jetons JWT Keycloak."""

import jwt
from jwt import PyJWKClient
from loguru import logger

from .models import UserClaims, RoleEntreprise
from .config import settings


class SecurityMiddleware:
    """Valide le Bearer Token et produit un objet UserClaims de confiance."""

    def __init__(self, jwks_uri: str = None, issuer: str = None):
        self.jwks_uri = jwks_uri or settings.jwks_uri
        self.issuer = issuer or settings.realm_url
        self.jwks_client = PyJWKClient(self.jwks_uri, cache_keys=True)

    def verifier_token(self, bearer_token: str) -> UserClaims:
        """Décode et vérifie la signature RS256 du jeton Keycloak."""
        token = bearer_token.replace("Bearer ", "").strip()
        if not token:
            raise PermissionError("Jeton d'authentification manquant.")

        try:
            signing_key = self.jwks_client.get_signing_key_from_jwt(token)
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                issuer=self.issuer,
                options={"verify_aud": False},
            )
        except jwt.ExpiredSignatureError:
            raise PermissionError("Session expirée : veuillez vous reconnecter.")
        except jwt.PyJWTError as e:
            raise PermissionError(f"Jeton JWT invalide : {e}")

        raw_roles = payload.get("realm_access", {}).get("roles", [])
        roles_metier = []
        for r in raw_roles:
            try:
                roles_metier.append(RoleEntreprise(r))
            except ValueError:
                continue

        claims = UserClaims(
            sub=payload["sub"],
            username=payload.get("preferred_username", "inconnu"),
            roles=roles_metier,
        )
        logger.info(f"[AUTH] Identité vérifiée : {claims.username} (roles={claims.roles_str()})")
        return claims