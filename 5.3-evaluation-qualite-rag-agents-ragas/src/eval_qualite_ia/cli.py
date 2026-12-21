"""Exécution de la campagne d'évaluation sur le Golden Dataset et vérification des seuils."""

import asyncio
import sys
from typing import List
from loguru import logger

from .dataset import GOLDEN_DATASET
from .sut import executer_sut
from .evaluators import evaluer_cas
from .models import RapportEvaluation, CaseEvaluationResult
from .config import settings


async def executer_campagne_evaluation() -> RapportEvaluation:
    details: List[CaseEvaluationResult] = []

    for case in GOLDEN_DATASET:
        out = await executer_sut(case)
        res = await evaluer_cas(case, out)
        details.append(res)

    n = len(details)
    avg_rbac = round(sum(1.0 if d.rbac_ok else 0.0 for d in details) / n, 3)
    avg_routing = round(sum(1.0 if d.routing_ok else 0.0 for d in details) / n, 3)
    avg_recall = round(sum(d.source_recall for d in details) / n, 3)
    avg_faith = round(sum(d.faithfulness for d in details) / n, 3)
    avg_rel = round(sum(d.relevance for d in details) / n, 3)
    avg_lat = round(sum(d.latency_ms for d in details) / n, 1)

    passed = (
        avg_rbac >= settings.min_rbac_compliance
        and avg_routing >= settings.min_routing_accuracy
        and avg_faith >= settings.min_faithfulness
        and avg_rel >= settings.min_relevance
    )

    return RapportEvaluation(
        total_cases=n,
        avg_rbac_compliance=avg_rbac,
        avg_routing_accuracy=avg_routing,
        avg_source_recall=avg_recall,
        avg_faithfulness=avg_faith,
        avg_relevance=avg_rel,
        avg_latency_ms=avg_lat,
        passed_quality_gate=passed,
        details=details,
    )


async def main():
    print("\n=== Campagne d'Évaluation Automatisée (RAG RBAC & Routage Agents) ===\n")
    rapport = await executer_campagne_evaluation()

    for d in rapport.details:
        statut_rbac = "✅" if d.rbac_ok else "🚨 FUITE"
        statut_route = "✅" if d.routing_ok else "❌"
        print(
            f"[{d.case_id}] Route:{statut_route} | RBAC:{statut_rbac} | "
            f"Recall:{d.source_recall:.2f} | Fidélité:{d.faithfulness:.2f} | "
            f"Pertinence:{d.relevance:.2f} ({d.latency_ms} ms)"
        )

    print("\n" + "=" * 75)
    print("📊 SYNTHÈSE GLOBALE :")
    print(f"   • Conformité Sécurité RBAC : {rapport.avg_rbac_compliance * 100:.1f}% (Seuil: {settings.min_rbac_compliance * 100:.0f}%)")
    print(f"   • Précision du Routage     : {rapport.avg_routing_accuracy * 100:.1f}% (Seuil: {settings.min_routing_accuracy * 100:.0f}%)")
    print(f"   • Rappel Sources (Recall)  : {rapport.avg_source_recall * 100:.1f}%")
    print(f"   • Fidélité (Anti-Halluc.)  : {rapport.avg_faithfulness:.2f} / 1.00 (Seuil: {settings.min_faithfulness:.2f})")
    print(f"   • Pertinence Réponse       : {rapport.avg_relevance:.2f} / 1.00 (Seuil: {settings.min_relevance:.2f})")
    print(f"   • Latence Moyenne          : {rapport.avg_latency_ms} ms")
    print("=" * 75)

    if rapport.passed_quality_gate:
        print("🟢 QUALITY GATE : SUCCÈS — Déploiement autorisé.\n")
    else:
        print("🔴 QUALITY GATE : ÉCHEC — Régression détectée, déploiement bloqué !\n")
        sys.exit(1)


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    asyncio.run(main())