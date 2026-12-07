"""Tests du validateur JWT Keycloak (sans Keycloak en cours d'exécution)."""

from unittest.mock import MagicMock, patch

import jwt
import pytest

from auth.keycloak_validator import validate_token, has_role, has_group


def _make_fake_jwks():
    """Génère une paire de clés RSA et retourne un JWKS factice + une clé privée."""
    private_key = jwt.algorithms.RSAAlgorithm.from_jwk(
        json.dumps(
            {
                "kty": "RSA",
                "kid": "test-kid-123",
                "use": "sig",
                "alg": "RS256",
            }
        )
    )
    # On génère une vraie clé RSA pour le test
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization

    rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_pem = rsa_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(rsa_key.public_key())
    jwk_dict = json.loads(jwk)
    jwk_dict["kid"] = "test-kid-123"
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"

    return {"keys": [jwk_dict]}, rsa_key


import json


def test_has_role():
    claims = {"roles": ["EMPLOYEE", "RH_MEMBER"]}
    assert has_role(claims, "RH_MEMBER") is True
    assert has_role(claims, "IT_SUPPORT") is False
    assert has_role({}, "EMPLOYEE") is False


def test_has_group():
    claims = {"groups": ["/RH", "/IT"]}
    assert has_group(claims, "/RH") is True
    assert has_group(claims, "/Direction") is False
    assert has_group({}, "/RH") is False


@patch("auth.keycloak_validator.get_jwks")
def test_validate_token_success(mock_get_jwks):
    """Un token signé avec la bonne clé est validé."""
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization

    rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(rsa_key.public_key())
    jwk_dict = json.loads(jwk)
    jwk_dict["kid"] = "test-kid-1"
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"
    mock_get_jwks.return_value = {"keys": [jwk_dict]}

    token = jwt.encode(
        {
            "iss": "http://localhost:8080/realms/entreprise",
            "aud": "agent-orchestrateur",
            "preferred_username": "alice",
            "roles": ["EMPLOYEE", "RH_MEMBER"],
            "groups": ["/RH"],
        },
        rsa_key,
        algorithm="RS256",
        headers={"kid": "test-kid-1"},
    )

    claims = validate_token(token)
    assert claims["preferred_username"] == "alice"
    assert "RH_MEMBER" in claims["roles"]
    assert claims["iss"] == "http://localhost:8080/realms/entreprise"


@patch("auth.keycloak_validator.get_jwks")
def test_validate_token_wrong_aud(mock_get_jwks):
    """Un token avec mauvais audience est rejeté."""
    from cryptography.hazmat.primitives.asymmetric import rsa

    rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(rsa_key.public_key())
    jwk_dict = json.loads(jwk)
    jwk_dict["kid"] = "test-kid-2"
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"
    mock_get_jwks.return_value = {"keys": [jwk_dict]}

    token = jwt.encode(
        {
            "iss": "http://localhost:8080/realms/entreprise",
            "aud": "mauvais-client",
            "preferred_username": "alice",
        },
        rsa_key,
        algorithm="RS256",
        headers={"kid": "test-kid-2"},
    )

    with pytest.raises(jwt.InvalidAudienceError):
        validate_token(token)
