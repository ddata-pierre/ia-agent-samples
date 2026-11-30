"""Routeur : classe l'intention de la requête pour décider la cible."""

from typing import Optional
from loguru import logger

from .models import RequeteHybride, TypeRoute
from .config import settings


# Mots-clés pour classification heuristique (rapide, sans LLM)
MOTS_CLES_ROUTES = {
    TypeRoute.METIER_RH: [
        "congé", "congés", "vacances", "rtt", "absence", "maladie",
        "télétravail", "telework", "horaire", "salaire", "paie", "bulletin",
        "formation", "évaluation", "entretien", "contrat", "avenant",
        "politique RH", "règlement intérieur", "charte", "droit", "prévoyance",
        "mutuelle", "retraite", "départ", "licenciement", "démission"
    ],
    TypeRoute.METIER_IT: [
        "ticket", "incident", "problème", "panne", "ne marche pas", "ne fonctionne pas",
        "imprimante", "écran", "souris", "clavier", "dock", "téléphone", "VPN",
        "wifi", "réseau", "internet", "lent", "bloqué", "erreur", "message d'erreur",
        "logiciel", "application", "Outlook", "Teams", "Office", "Windows",
        "mot de passe", "compte", "accès", "verrouillé", "reset", "débloquer",
        "installer", "mise à jour", "driver", "pilote", "écran bleu", "BSOD"
    ],
    TypeRoute.ROUTING: [
        "quel agent", "qui peut", "où envoyer", "rediriger", "aiguiller",
        "bon service", "bon département", "qui gère", "responsable"
    ],
    TypeRoute.CREATIF: [
        "écris", "rédige", "reformule", "résume", "résumé", "synthétise",
        "email", "courriel", "mail", "lettre", "rapport", "compte-rendu",
        "traduit", "traduction", "anglais", "français"
    ],
    TypeRoute.BAVARDAGE: [
        "bonjour", "salut", "ça va", "comment vas-tu", "qui es-tu",
        "merci", "au revoir", "bye", "à plus", "super", "génial"
    ],
}


class RouteurIntent:
    """Classification d'intention hybride : heuristique + LLM (optionnel)."""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client  # Client OpenRouter pour classification fine
        self.seuil_confiance_heuristique = 0.5

    def classifier_heuristique(self, texte: str) -> tuple[TypeRoute, float]:
        """Classification rapide par mots-clés (sans LLM)."""
        texte_lower = texte.lower()
        scores = {}

        for route, mots in MOTS_CLES_ROUTES.items():
            score = sum(1 for m in mots if m in texte_lower)
            if score > 0:
                scores[route] = score  # Score brut = nb mots-clés matchés

        if not scores:
            return TypeRoute.INCONNU, 0.0

        # Meilleure route
        meilleure = max(scores, key=scores.get)
        confiance = min(scores[meilleure] / 3.0, 1.0)  # Normalise sur 3 matches max

        return meilleure, confiance

    async def classifier_llm(self, texte: str) -> tuple[TypeRoute, float]:
        """Classification fine via LLM (OpenRouter) — plus précise mais plus lente."""
        if not self.llm_client:
            return TypeRoute.INCONNU, 0.0

        prompt = f"""Classifie cette requête utilisateur en UNE seule catégorie :
- METIER_RH : questions RH (congés, paie, télétravail, formation, contrat)
- METIER_IT : support IT (tickets, pannes, accès, matériel, logiciel)
- ROUTING : demande d'aiguillage vers bon service/agent
- CREATIF : écriture, résumé, traduction, reformulation
- BAVARDAGE : conversation générale, salutations, questions générales

Requête : "{texte}"

Réponds UNIQUEMENT par : CATÉGORIE|CONFIANCE (0.0-1.0)
Exemple : METIER_RH|0.95"""

        try:
            response = await self.llm_client.completer(
                prompt=prompt,
                modele=settings.routing_model,
                temperature=0.1,
                max_tokens=20,
            )
            texte_resp = response.texte.strip()
            if "|" in texte_resp:
                cat_str, conf_str = texte_resp.split("|", 1)
                cat = TypeRoute(cat_str.strip().lower())
                conf = float(conf_str.strip())
                return cat, conf
        except Exception as e:
            logger.warning(f"Classification LLM échouée: {e}")

        return TypeRoute.INCONNU, 0.0

    async def classifier(self, requete: RequeteHybride) -> TypeRoute:
        """Pipeline classification : heuristique d'abord, LLM si ambigu."""
        # 1. Heuristique rapide
        route, confiance = self.classifier_heuristique(requete.texte)

        if confiance >= self.seuil_confiance_heuristique:
            logger.debug(f"Route heuristique: {route} (conf={confiance:.2f})")
            return route

        # 2. LLM pour affiner si heuristique incertaine
        if self.llm_client:
            route_llm, conf_llm = await self.classifier_llm(requete.texte)
            if route_llm != TypeRoute.INCONNU and conf_llm > confiance:
                logger.debug(f"Route LLM: {route_llm} (conf={conf_llm:.2f})")
                return route_llm

        # 3. Fallback par défaut
        logger.debug(f"Route défaut: {settings.default_route}")
        return TypeRoute(settings.default_route)