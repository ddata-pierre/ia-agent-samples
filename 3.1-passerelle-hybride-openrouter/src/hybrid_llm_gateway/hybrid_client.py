"""Client unifié : route, exécute, gère fallback, budget, logging."""

import json
import time
from datetime import date, datetime
from pathlib import Path
from typing import Optional
from loguru import logger

from .models import (
    RequeteHybride, ReponseHybride, TypeRoute, CibleExecution,
    BudgetTokens, StatsUsage
)
from .router import RouteurIntent
from .clients.ollama_client import OllamaClient
from .clients.openrouter_client import OpenRouterClient
from .clients.base import CompletionRequest, Message
from .config import settings


class HybridLLMClient:
    """Point d'entrée unique pour toutes requêtes LLM (local + cloud)."""

    def __init__(self):
        self.ollama = OllamaClient()
        self.openrouter = OpenRouterClient() if settings.openrouter_api_key else None
        self.router = RouteurIntent(llm_client=self.openrouter)

        # Budget tracking (fichiers JSON simples)
        self.budget_file_jour = settings.log_dir / f"budget_{date.today().isoformat()}.json"
        self.budget_file_mois = settings.log_dir / f"budget_{date.today().strftime('%Y-%m')}.json"
        self.budget_jour = self._charger_budget(self.budget_file_jour)
        self.budget_mois = self._charger_budget(self.budget_file_mois)

        # Stats
        self.stats = StatsUsage(budget_jour=self.budget_jour, budget_mois=self.budget_mois)

        logger.info(f"HybridLLMClient initialisé | OpenRouter: {'OK' if self.openrouter else 'NON CONFIGURÉ'} | Ollama: OK")

    def _charger_budget(self, path: Path) -> BudgetTokens:
        if path.exists():
            try:
                return BudgetTokens.model_validate_json(path.read_text())
            except Exception:
                pass
        return BudgetTokens(date=path.stem.split("_")[-1])

    def _sauver_budget(self, budget: BudgetTokens, path: Path):
        try:
            path.write_text(budget.model_dump_json(indent=2))
        except Exception as e:
            logger.error(f"Échec sauvegarde budget: {e}")

    def _verifier_budget(self, tokens_estimes: int = 1000) -> bool:
        """Vérifie si budget jour/mois permet la requête."""
        for budget, max_budget, label in [
            (self.budget_jour, settings.daily_token_budget, "jour"),
            (self.budget_mois, settings.monthly_token_budget, "mois"),
        ]:
            if budget.tokens_utilises + tokens_estimes > max_budget:
                logger.warning(f"Budget {label} dépassé ({budget.tokens_utilises}/{max_budget})")
                return False
            pct = budget.pct_utilise(max_budget)
            if pct >= settings.alert_threshold_pct:
                logger.warning(f"Budget {label} > {settings.alert_threshold_pct}% ({pct:.1f}%)")
        return True

    def _consommer_budget(self, tokens: int):
        self.budget_jour.tokens_utilises += tokens
        self.budget_jour.requetes += 1
        self.budget_mois.tokens_utilises += tokens
        self.budget_mois.requetes += 1
        self._sauver_budget(self.budget_jour, self.budget_file_jour)
        self._sauver_budget(self.budget_mois, self.budget_file_mois)

    async def executer(self, requete: RequeteHybride) -> ReponseHybride:
        """Pipeline complet : route -> exécute -> fallback -> budget -> log."""
        start = time.perf_counter()

        # 1. Classification route si non fournie
        if requete.type_route is None:
            requete.type_route = await self.router.classifier(requete)

        # 2. Détermine cible principale
        cible_principale = self._determiner_cible(requete.type_route)

        # 3. Vérification budget (seulement pour OpenRouter)
        if cible_principale == CibleExecution.OPENROUTER and not self._verifier_budget():
            logger.info("Budget OpenRouter dépassé -> fallback local")
            cible_principale = CibleExecution.FALLBACK_LOCAL

        # 4. Exécution avec fallback
        reponse = await self._executer_avec_fallback(requete, cible_principale)

        # 5. Finalise
        reponse.duree_ms = int((time.perf_counter() - start) * 1000)
        reponse.type_route = requete.type_route

        # 6. Budget & Stats
        if reponse.cible in (CibleExecution.OPENROUTER, CibleExecution.FALLBACK_CLOUD):
            self._consommer_budget(reponse.tokens_entree + reponse.tokens_sortie)

        self._mettre_a_jour_stats(reponse)

        # 7. Logging
        if settings.log_requests:
            self._logger_requete(requete, reponse)

        return reponse

    def _determiner_cible(self, route: TypeRoute) -> CibleExecution:
        """Map route -> cible d'exécution."""
        mapping = {
            TypeRoute.METIER_RH: CibleExecution.OLLAMA_LOCAL,
            TypeRoute.METIER_IT: CibleExecution.OLLAMA_LOCAL,
            TypeRoute.ROUTING: CibleExecution.OPENROUTER,
            TypeRoute.BAVARDAGE: CibleExecution.OPENROUTER,
            TypeRoute.CREATIF: CibleExecution.OPENROUTER,
            TypeRoute.INCONNU: CibleExecution.OPENROUTER if self.openrouter else CibleExecution.OLLAMA_LOCAL,
        }
        return mapping.get(route, CibleExecution.OPENROUTER)

    async def _executer_avec_fallback(self, requete: RequeteHybride,
                                       cible: CibleExecution) -> ReponseHybride:
        """Exécute sur cible principale, fallback si échec."""
        erreurs = []

        # Tente cible principale
        try:
            return await self._executer_sur_cible(requete, cible)
        except Exception as e:
            erreurs.append(f"{cible.value}: {e}")
            logger.warning(f"Échec {cible.value}: {e}")

        # Stratégie fallback
        if cible == CibleExecution.OPENROUTER and self.ollama:
            logger.info("Fallback -> Ollama local")
            try:
                return await self._executer_sur_cible(requete, CibleExecution.FALLBACK_LOCAL)
            except Exception as e:
                erreurs.append(f"fallback_local: {e}")

        if cible == CibleExecution.OLLAMA_LOCAL and self.openrouter:
            # Seulement si pas sensible (pas METIER_RH/IT)
            if requete.type_route not in (TypeRoute.METIER_RH, TypeRoute.METIER_IT):
                logger.info("Fallback -> OpenRouter")
                try:
                    return await self._executer_sur_cible(requete, CibleExecution.FALLBACK_CLOUD)
                except Exception as e:
                    erreurs.append(f"fallback_cloud: {e}")

        # Échec total
        return ReponseHybride(
            texte="Désolé, je ne peux pas répondre pour le moment (services indisponibles).",
            cible=cible,
            modele_utilise="none",
            type_route=requete.type_route,
            succes=False,
            erreur="; ".join(erreurs),
            fallback_utilise=True,
        )

    async def _executer_sur_cible(self, requete: RequeteHybride,
                                   cible: CibleExecution) -> ReponseHybride:
        """Exécution effective sur une cible donnée."""
        messages = [
            Message(role="system", content=self._get_system_prompt(requete.type_route)),
            Message(role="user", content=requete.texte),
        ]

        request = CompletionRequest(
            messages=messages,
            model=self._get_model_for_cible(cible, requete.type_route),
            temperature=0.3 if requete.type_route in (TypeRoute.METIER_RH, TypeRoute.METIER_IT) else 0.7,
            max_tokens=2048,
        )

        if cible in (CibleExecution.OLLAMA_LOCAL, CibleExecution.FALLBACK_LOCAL):
            client = self.ollama
            cible_reelle = CibleExecution.OLLAMA_LOCAL
        else:
            if not self.openrouter:
                raise RuntimeError("OpenRouter non configuré")
            client = self.openrouter
            cible_reelle = CibleExecution.OPENROUTER

        response = await client.completer(request)

        return ReponseHybride(
            texte=response.text,
            cible=cible_reelle,
            modele_utilise=response.model,
            type_route=requete.type_route,
            tokens_entree=response.usage_prompt_tokens,
            tokens_sortie=response.usage_completion_tokens,
            duree_ms=0,  # Mis à jour par appelant
            succes=True,
            fallback_utilise=cible in (CibleExecution.FALLBACK_LOCAL, CibleExecution.FALLBACK_CLOUD),
        )

    def _get_model_for_cible(self, cible: CibleExecution, route: TypeRoute) -> str:
        if cible in (CibleExecution.OLLAMA_LOCAL, CibleExecution.FALLBACK_LOCAL):
            return settings.ollama_model_default
        return settings.openrouter_models_free[0]  # Premier modèle gratuit

    def _get_system_prompt(self, route: TypeRoute) -> str:
        prompts = {
            TypeRoute.METIER_RH: "Tu es un assistant RH d'entreprise. Réponds précisément basándote sur la documentation interne. Style professionnel, concis.",
            TypeRoute.METIER_IT: "Tu es un agent support IT. Classifie, diagnostique, guide. Réponses structurées, actionnables.",
            TypeRoute.ROUTING: "Tu es un routeur. Analyse la demande et réponds UNIQUEMENT par le nom du service/agent ciblé : RH, IT, COMPTA, DIRECTION, AUTRE.",
            TypeRoute.CREATIF: "Tu es un assistant rédaction. Écris clair, structuré, adapté au contexte professionnel.",
            TypeRoute.BAVARDAGE: "Tu es un assistant conversationnel sympathique. Réponds naturellement, brièvement.",
        }
        return prompts.get(route, "Tu es un assistant IA utile et précis.")

    def _mettre_a_jour_stats(self, reponse: ReponseHybride):
        self.stats.total_requetes += 1
        self.stats.total_tokens += reponse.tokens_entree + reponse.tokens_sortie
        self.stats.par_cible[reponse.cible.value] = self.stats.par_cible.get(reponse.cible.value, 0) + 1
        self.stats.par_type_route[reponse.type_route.value] = self.stats.par_type_route.get(reponse.type_route.value, 0) + 1

    def _logger_requete(self, requete: RequeteHybride, reponse: ReponseHybride):
        log_data = {
            "id": reponse.id,
            "user": requete.user_id,
            "session": requete.session_id,
            "route": requete.type_route.value,
            "cible": reponse.cible.value,
            "modele": reponse.modele_utilise,
            "tokens_in": reponse.tokens_entree,
            "tokens_out": reponse.tokens_sortie,
            "duree_ms": reponse.duree_ms,
            "succes": reponse.succes,
            "fallback": reponse.fallback_utilise,
        }
        logger.info(f"LLM_REQ | {json.dumps(log_data, ensure_ascii=False)}")

    def get_stats(self) -> StatsUsage:
        self.stats.budget_jour = self.budget_jour
        self.stats.budget_mois = self.budget_mois
        return self.stats

    async def close(self):
        await self.ollama.close()
        if self.openrouter:
            await self.openrouter.close()