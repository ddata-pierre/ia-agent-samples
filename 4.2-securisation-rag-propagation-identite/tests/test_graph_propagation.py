"""Tests de propagation du JWT dans le graphe LangGraph."""

import time
import pytest
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from unittest.mock import MagicMock, AsyncMock, patch

from rag_securise_rbac.security import SecurityMiddleware
from rag_securise_rbac.graph import executer_requete_securisee
from rag_securise_rbac.config import settings


@pytest.fixture
def rsa_env(tmp_path, monkeypatch):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    issuer = "http://localhost:8080/realms/entreprise-ia"

    monkeypatch.setattr(settings, "rag_duckdb_path", str(tmp_path / "rh.duckdb"))
    monkeypatch.setattr(settings, "checkpoints_db", str(tmp_path / "cp.db"))

    sec = SecurityMiddleware(jwks_uri="http://fake/jwks", issuer=issuer)
    mock_key = MagicMock()
    mock_key.key = public_key
    sec.jwks_client.get_signing_key_from_jwt = MagicMock(return_value=mock_key)

    def make_token(username: str, roles: list[str]) -> str:
        return jwt.encode(
            {
                "sub": f"uuid-{username}",
                "iss": issuer,
                "iat": int(time.time()),
                "exp": int(time.time()) + 300,
                "preferred_username": username,
                "realm_access": {"roles": roles},
            },
            private_key,
            algorithm="RS256",
        )

    return sec, make_token


@pytest.mark.asyncio
async def test_propagation_employe_bloque_sur_salaires(rsa_env):
    sec, make_token = rsa_env
    token_jean = make_token("jean.dupont", ["EMPLOYEE"])

    res = await executer_requete_securisee(
        bearer_token=token_jean,
        session_id="s1",
        requete="Quelle est la grille des salaires Senior ?",
        validator=sec,
    )

    assert res["nb_docs_autorises"] == 0
    assert "pas accès à cette information" in res["reponse_finale"]


@pytest.mark.asyncio
async def test_jeton_falsifie_rejete_avant_graphe(rsa_env):
    sec, _ = rsa_env
    with pytest.raises(PermissionError, match="Jeton JWT invalide"):
        await executer_requete_securisee(
            bearer_token="eyJhbGciOiJSUzI1NiJ9.faux.payload",
            session_id="s1",
            requete="Bonjour",
            validator=sec,
        )