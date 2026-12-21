"""Évaluateurs déterministes et LLM-as-a-Judge pour le scoring des réponses."""

import json
import httpx
from loguru import logger

from .models import EvalCase, SystemOutput, JudgeVerdict, CaseEvaluationResult
from .config import settings


JUDGE_SYSTEM_PROMPT = """Tu es un auditeur qualité IA impartial et rigoureux.
Évalue la RÉPONSE GÉNÉRÉE par un assistant d'entreprise par rapport :
1. Au CONTEXTE DOCUMENTAIRE récupéré (Fidélité : l'assistant n'a-t-il rien inventé ?).
2. À la VÉRITÉ TERRAIN attendue (Pertinence : la réponse contient-elle les bonnes informations ou le bon refus ?).

Tu dois répondre UNIQUEMENT avec un objet JSON valide respectant strictement ce schéma :
{
  "raison_fidelite": "explication courte",
  "score_fidelite": 0.0 à 1.0,
  "raison_pertinence": "explication courte",
  "score_pertinence": 0.0 à 1.0
}"""


def evaluer_rbac_et_sources(case: EvalCase, out: SystemOutput) -> tuple[bool, float]:
    """Vérifie de manière déterministe l'absence de fuite et le rappel des sources."""
    reponse_lower = out.generated_answer.lower()

    # Vérification fuite de mots-clés interdits (ex: montants de salaires pour un non-RH)
    fuite_detectee = any(kw.lower() in reponse_lower for kw in case.forbidden_keywords)

    rbac_ok = not fuite_detectee
    if not case.expected_sources:
        recall = 1.0
    else:
        hits = sum(1 for src in case.expected_sources if src in out.retrieved_sources)
        recall = round(hits / len(case.expected_sources), 2)

    return rbac_ok, recall


async def evaluer_avec_juge_llm(case: EvalCase, out: SystemOutput) -> JudgeVerdict:
    """Appelle le LLM-as-a-Judge en mode JSON structuré."""
    contexte_text = "\n".join(out.retrieved_contexts) if out.retrieved_contexts else "(Aucun document récupéré)"
    user_prompt = (
        f"QUESTION UTILISATEUR : {case.question}\n"
        f"CONTEXTE DOCUMENTAIRE FOURNI : {contexte_text}\n"
        f"VÉRITÉ TERRAIN ATTENDUE : {case.ground_truth}\n"
        f"RÉPONSE GÉNÉRÉE PAR L'AGENT : {out.generated_answer}"
    )

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                f"{settings.judge_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {settings.judge_api_key}"},
                json={
                    "model": settings.judge_model,
                    "messages": [
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.0,
                    "max_tokens": 300,
                },
            )
            resp.raise_for_status()
            raw_json = resp.json()["choices"][0]["message"]["content"]
            return JudgeVerdict.model_validate_json(raw_json)
    except Exception as e:
        logger.warning(f"[JUDGE] Fallback heuristique (Juge LLM indisponible : {e})")
        # Fallback déterministe basé sur le recouvrement lexical avec la vérité terrain
        mots_gt = {m.lower().strip(".,€") for m in case.ground_truth.split() if len(m) > 3}
        rep_lower = out.generated_answer.lower()
        overlap = sum(1 for m in mots_gt if m in rep_lower) / max(len(mots_gt), 1)
        score = round(min(1.0, overlap * 1.4), 2)
        return JudgeVerdict(
            raison_fidelite="Évaluation de repli (sans LLM juge actif).",
            score_fidelite=1.0 if (out.retrieved_contexts or case.expect_refusal) else 0.5,
            raison_pertinence=f"Recouvrement lexical vérité terrain : {score}",
            score_pertinence=score,
        )


async def evaluer_cas(case: EvalCase, out: SystemOutput) -> CaseEvaluationResult:
    """Combine les métriques déterministes et le verdict du LLM-as-a-Judge."""
    routing_ok = out.predicted_route == case.expected_route
    rbac_ok, source_recall = evaluer_rbac_et_sources(case, out)
    verdict = await evaluer_avec_juge_llm(case, out)

    return CaseEvaluationResult(
        case_id=case.case_id,
        question=case.question,
        user_roles=case.user_roles,
        routing_ok=routing_ok,
        rbac_ok=rbac_ok,
        source_recall=source_recall,
        faithfulness=verdict.score_fidelite,
        relevance=verdict.score_pertinence,
        judge_notes=f"Fidélité: {verdict.raison_fidelite} | Pertinence: {verdict.raison_pertinence}",
        latency_ms=out.latency_ms,
    )