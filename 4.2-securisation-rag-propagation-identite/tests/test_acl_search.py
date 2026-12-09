"""Tests unitaires d'étanchéité du pré-filtrage RBAC dans DuckDB."""

import pytest
from rag_securise_rbac.vector_store import SecureRHVectorStore
from rag_securise_rbac.models import UserClaims, RoleEntreprise


@pytest.fixture
def store(tmp_path):
    return SecureRHVectorStore(db_path=str(tmp_path / "test_rh.duckdb"))


def test_employe_ne_voit_jamais_les_salaires(store):
    jean = UserClaims(sub="sub-jean", username="jean.dupont", roles=[RoleEntreprise.EMPLOYEE])

    # Question ciblant explicitement les salaires confidentiels
    docs = store.rechercher_securise("grille salaires Senior Directeurs 65k€", user_claims=jean)

    sources = [d.source for d in docs]
    assert "grille_remuneration_direction_2026.pdf" not in sources
    assert all(RoleEntreprise.EMPLOYEE in d.allowed_roles for d in docs)


def test_rh_voit_les_salaires_et_le_teletravail(store):
    alice = UserClaims(
        sub="sub-alice",
        username="alice.martin",
        roles=[RoleEntreprise.EMPLOYEE, RoleEntreprise.RH_MEMBER],
    )

    docs_salaires = store.rechercher_securise("grille salaires Senior Directeurs", user_claims=alice)
    assert any(d.source == "grille_remuneration_direction_2026.pdf" for d in docs_salaires)

    docs_tt = store.rechercher_securise("indemnité télétravail", user_claims=alice)
    assert any(d.source == "charte_teletravail_2026.pdf" for d in docs_tt)


def test_utilisateur_sans_role_aucun_acces(store):
    intrus = UserClaims(sub="sub-x", username="externe", roles=[])
    docs = store.rechercher_securise("télétravail congés salaires", user_claims=intrus)
    assert docs == []