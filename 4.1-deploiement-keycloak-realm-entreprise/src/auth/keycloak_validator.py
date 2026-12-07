"""Validation JWT Keycloak — signature, exp, iss, aud, rôles, groupes."""

import json
from functools import lru_cache

import jwt
import requests
from loguru import logger

KEYCLOAK_URL = "http://localhost:8080"
REALM = "entreprise"
JWKS_URL = f"{KEYCLOAK_URL}/realms/{REALM}/protocol/openid-connect/certs"


@lru_cache(maxsize=1)
def get_jwks():
    return requests.get(JWKS_URL, timeout=5).json()["keys"]


def validate_token(token: str) -> dict:
    """Valide signature + exp + iss + aud, retourne claims."""
    header = jwt.get_unverified_header(token)
    kid = header.get("kid")
    key = next((k for k in get_jwks()["keys"] if k["kid"] == kid), None)
    if not key:
        raise ValueError("Clé publique non trouvée")

    public_key = jwt.algorithms.RSAAlgorithm.from_jwk(json.dumps(key))

    claims = jwt.decode(
        token,
        public_key,
        algorithms=["RS256"],
        audience="agent-orchestrateur",
        issuer=f"{KEYCLOAK_URL}/realms/{REALM}",
        options={"verify_exp": True},
    )
    return claims


def has_role(claims: dict, role: str) -> bool:
    return role in claims.get("roles", [])


def has_group(claims: dict, group_path: str) -> bool:
    return group_path in claims.get("groups", [])
