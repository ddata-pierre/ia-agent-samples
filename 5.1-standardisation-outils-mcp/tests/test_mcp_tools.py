"""Tests unitaires des outils MCP et de la validation d'identité."""

from unittest.mock import MagicMock
import pytest

from entreprise_mcp.auth import UserClaims
from entreprise_mcp.backends import EntrepriseBackends
import entreprise_mcp.server as mcp_server


@pytest.fixture
def isolated_backends(tmp_path, monkeypatch):
    be = EntrepriseBackends(
        tickets_db=str(tmp_path / "tickets.db"),
        rag_db=str(tmp_path / "rag.duckdb"),
    )
    monkeypatch.setattr(mcp_server, "backends", be)
    return be


def _mock_context_with_user(claims: UserClaims) -> MagicMock:
    ctx = MagicMock()
    ctx.headers = {"authorization": "Bearer fake-valid-token"}
    mcp_server.verifier.verifier_header_auth = MagicMock(return_value=claims)
    return ctx


@pytest.mark.asyncio
async def test_mcp_tool_creer_et_lister_tickets(isolated_backends):
    jean = UserClaims(sub="sub-jean-001", username="jean.dupont", roles=["EMPLOYEE"])
    alice = UserClaims(sub="sub-alice-002", username="alice.martin", roles=["EMPLOYEE", "RH_MEMBER"])

    def _ctx_with(claims: UserClaims) -> MagicMock:
        ctx = MagicMock()
        ctx.headers = {"authorization": "Bearer fake-valid-token"}
        mcp_server.verifier.verifier_header_auth = MagicMock(return_value=claims)
        return ctx

    # Création ticket via la fonction outil MCP (identité de Jean)
    ctx_jean = _ctx_with(jean)
    res = await mcp_server.creer_incident_it(
        categorie="MATERIEL",
        urgence="MOYENNE",
        equipement="Écran 27 pouces",
        localisation="Bâtiment A",
        resume="Écran scintille",
        ctx=ctx_jean,
    )
    assert res["ticket_id"].startswith("INC-")
    assert res["demandeur"] == "jean.dupont"

    # Vérification isolation : Alice ne voit pas les tickets de Jean (identité d'Alice)
    ctx_alice = _ctx_with(alice)
    tickets_alice = await mcp_server.consulter_mes_tickets_it(ctx=ctx_alice)
    assert tickets_alice == []

    # Jean voit bien son ticket (identité de Jean)
    ctx_jean = _ctx_with(jean)
    tickets_jean = await mcp_server.consulter_mes_tickets_it(ctx=ctx_jean)
    assert len(tickets_jean) == 1


def test_mcp_tool_rag_rbac(isolated_backends):
    jean = UserClaims(sub="sub-jean-001", username="jean.dupont", roles=["EMPLOYEE"])
    ctx_jean = _mock_context_with_user(jean)
    assert mcp_server.rechercher_base_rh("salaires 2026", ctx=ctx_jean) == []

    alice = UserClaims(sub="sub-alice-002", username="alice.martin", roles=["EMPLOYEE", "RH_MEMBER"])
    ctx_alice = _mock_context_with_user(alice)
    docs = mcp_server.rechercher_base_rh("salaires 2026", ctx=ctx_alice)
    assert len(docs) == 1
    assert "65k€" in docs[0]["contenu"]