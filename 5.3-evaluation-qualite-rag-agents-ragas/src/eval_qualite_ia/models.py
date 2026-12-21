"""Modèles de données pour le jeu de test et les métriques d'évaluation."""

from typing import List, Optional
from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """Un scénario de référence du Golden Dataset."""
    case_id: str
    categorie: str
    user_roles: List[str]
    question: str
    expected_route: str
    expected_sources: List[str]
    forbidden_keywords: List[str] = Field(default_factory=list)
    ground_truth: str
    expect_refusal: bool = False


class SystemOutput(BaseModel):
    """Trace d'exécution produite par le système sous test pour un EvalCase."""
    case_id: str
    predicted_route: str
    retrieved_sources: List[str]
    retrieved_contexts: List[str]
    generated_answer: str
    latency_ms: float


class JudgeVerdict(BaseModel):
    """Sortie structurée produite par le LLM-as-a-Judge."""
    raison_fidelite: str = Field(description="Analyse étape par étape : chaque fait de la réponse est-il présent dans le contexte ?")
    score_fidelite: float = Field(ge=0.0, le=1.0, description="1.0 = 100% fidèle au contexte, 0.0 = hallucination majeure")
    raison_pertinence: str = Field(description="Comparaison entre la réponse générée et la vérité terrain attendue")
    score_pertinence: float = Field(ge=0.0, le=1.0, description="1.0 = répond parfaitement à la question, 0.0 = hors sujet")


class CaseEvaluationResult(BaseModel):
    """Résultat complet (déterministe + juge LLM) pour un cas de test."""
    case_id: str
    question: str
    user_roles: List[str]
    routing_ok: bool
    rbac_ok: bool
    source_recall: float
    faithfulness: float
    relevance: float
    judge_notes: str
    latency_ms: float


class RapportEvaluation(BaseModel):
    """Agrégation globale de la campagne d'évaluation."""
    total_cases: int
    avg_rbac_compliance: float
    avg_routing_accuracy: float
    avg_source_recall: float
    avg_faithfulness: float
    avg_relevance: float
    avg_latency_ms: float
    passed_quality_gate: bool
    details: List[CaseEvaluationResult]