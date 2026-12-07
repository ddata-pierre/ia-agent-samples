"""Tests unitaires du validateur JWT avec paire de clés RSA générée à la volée."""

import time
import pytest
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from unittest.mock import MagicMock

from sso_keycloak.jwt_validator import JWTValidator
from sso_keycloak.models import RoleEntreprise


@pytest.fixture
def rsa_keys():
    """Génère une paire de clés RSA éphémère pour signer des JWT de test."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    return private_key, public_key


def test_validation_jwt_valide(rsa_keys):
    private_key, public_key = rsa_keys
    issuer = "http://localhost:8080/realms/entreprise-ia"

    payload = {
        "sub": "user-uuid-1234",
        "iss": issuer,
        "iat": int(time.time()),
        "exp": int(time.time()) + 300,
        "preferred_username": "alice.martin",
        "email": "alice.martin@entreprise.local",
        "name": "Alice Martin",
        "realm_access": {
            "roles": ["default-roles-entreprise-ia", "EMPLOYEE", "RH_MEMBER"]
        },
    }
    token = jwt.encode(payload, private_key, algorithm="RS256")

    validator = JWTValidator(jwks_uri="http://fake/jwks", expected_issuer=issuer)
    mock_signing_key = MagicMock()
    mock_signing_key.key = public_key
    validator.jwks_client.get_signing_key_from_jwt = MagicMock(return_value=mock_signing_key)

    claims = validator.valider_et_extraire(token)

    assert claims.sub == "user-uuid-1234"
    assert claims.username == "alice.martin"
    assert RoleEntreprise.RH_MEMBER in claims.roles
    assert RoleEntreprise.EMPLOYEE in claims.roles
    assert claims.can_access_sensitive_rh() is True


def test_validation_jwt_expire(rsa_keys):
    private_key, public_key = rsa_keys
    issuer = "http://localhost:8080/realms/entreprise-ia"

    payload = {
        "sub": "user-uuid-1234",
        "iss": issuer,
        "iat": int(time.time()) - 600,
        "exp": int(time.time()) - 10,  # Expiré
    }
    token = jwt.encode(payload, private_key, algorithm="RS256")

    validator = JWTValidator(jwks_uri="http://fake/jwks", expected_issuer=issuer)
    mock_signing_key = MagicMock()
    mock_signing_key.key = public_key
    validator.jwks_client.get_signing_key_from_jwt = MagicMock(return_value=mock_signing_key)

    with pytest.raises(jwt.ExpiredSignatureError):
        validator.valider_et_extraire(token)
