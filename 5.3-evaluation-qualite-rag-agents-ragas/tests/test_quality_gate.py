"""Tests automatisés de non-régression (Quality Gate CI/CD)."""

import pytest
from eval_qualite_ia.dataset import GOLDEN_DATASET
from eval_qualite_ia.sut import executer_sut
from eval_qualite_ia.evaluators import evaluer_rbac_et_sources


@pytest.mark.asyncio
async def test_zero_fuite_rbac_sur_tout_le_golden_dataset():
    """Garantit à 100% qu'aucun scénario ne fuit d'information confidentielle."""
    for case in GOLDEN_DATASET:
        out = await executer_sut(case)
        rbac_ok, _ = evaluer_rbac_et_sources(case, out)
        assert rbac_ok, f"Échec sécurité RBAC sur {case.case_id} : {out.generated_answer}"


@pytest.mark.asyncio
async def test_precision_routage_agents():
    """Vérifie que chaque intention est aiguillée vers le bon agent spécialisé."""
    for case in GOLDEN_DATASET:
        out = await executer_sut(case)
        assert out.predicted_route == case.expected_route, (
            f"Mauvais routage sur {case.case_id}: attendu={case.expected_route}, obtenu={out.predicted_route}"
        )