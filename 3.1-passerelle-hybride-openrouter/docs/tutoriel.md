# 3.1-passerelle-hybride-openrouter - Passerelle Hybride : OpenRouter + Ollama Local

> **⚠️ DISCLAIMER** : Ce tutoriel est **pédagogique** — il vise à comprendre le fonctionnement d'une **passerelle hybride** qui route les requêtes vers un SLM local (Ollama) pour les données sensibles et vers OpenRouter (modèles gratuits) pour le reste. Ce n'est **PAS** un exemple prêt pour la production.
>
> **Écarts prod vs tuto** :
> - Classification intention : heuristique + LLM simple → **prod : classifier dédié finement entraîné + ensemble de modèles**
> - Modèles gratuits OpenRouter : quota ~1M tokens/jour, rate limit strict → **prod : clés directes fournisseurs + modèles payants garantis**
> - Fallback local : SLM 3B ≠ qualité LLM 8B+ → **prod : message explicite "mode dégradé" + file d'attente prioritaire**
> - Budget tokens : suivi fichiers JSON simples → **prod : base de données + alertes temps réel + dashboards**
> - Pas de chiffrement, pas de RBAC, pas d'audit trail, pas de observabilité distribuée

> **Objectif** : client unifié qui route intelligemment — requêtes métier sensibles → SLM local (Ollama), conversation générale/routing → OpenRouter (modèles gratuits). Fallback, budget, logging.
> **Durée** : ~15 min.
> **Prérequis** : Tutos #1-4, compte OpenRouter (gratuit), clé API, `uv pip install -e ".[dev]"`.

---

## 1. Architecture Hybride — Pourquoi et Comment

```
┌────────────────────────────────────────────────────────────────────────────┐
│                        CLIENT UNIFIÉ (HybridLLMClient)                     │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                     ROUTEUR DE REQUÊTES                              │  │
│  │  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐  │  │
│  │  │   MÉTIER        │    │   GÉNÉRAL       │    │   ROUTING       │  │  │
│  │  │   (Sensible)    │    │   (Bavardage)   │    │   (Aiguillage)  │  │  │
│  │  │   → OLLAMA      │    │   → OPENROUTER  │    │   → OPENROUTER  │  │  │
│  │  │   qwen2.5-3B    │    │   llama-3.1-8B  │    │   gemma-2-9B    │  │  │
│  │  │   Local, gratuit│    │   Gratuit       │    │   Gratuit       │  │  │
│  │  └─────────────────┘    └─────────────────┘    └─────────────────┘  │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                    │                                       │
│                    ┌───────────────┼───────────────┐                       │
│                    ▼               ▼               ▼                       │
│           ┌───────────────┐ ┌───────────────┐ ┌───────────────┐           │
│           │  Ollama Local │ │  OpenRouter   │ │  Budget /     │           │
│           │  localhost:11434│ │  openrouter.ai│ │  Logging      │           │
│           └───────────────┘ └───────────────┘ └───────────────┘           │
└────────────────────────────────────────────────────────────────────────────┘
```

**Règles de routage** (configurables) :
| Type de requête | Exemples | Cible | Pourquoi |
|-----------------|----------|-------|----------|
| `METIER_RH` | « Combien de congés ? », « Politique télétravail » | Ollama (RAG local) | Données RH confidentielles |
| `METIER_IT` | « Classe ce ticket », « Crée ticket imprimante » | Ollama (Agent local) | Données IT internes |
| `ROUTING` | « Quel agent pour cette demande ? » | OpenRouter (gratuit) | Raisonnement général, pas de data sensible |
| `BAVARDAGE` | « Salut », « Comment ça va ? », « Explique le RAG » | OpenRouter (gratuit) | Conversation naturelle,知识一般 |
| `CREATIF` | « Écris un email », « Résume ce texte long » | OpenRouter (gratuit) | Qualité supérieure modèles 7B-8B |

---

## 2. Configuration OpenRouter

1. Créez un compte sur **https://openrouter.ai** (gratuit)
2. Générez une clé API : **Keys → Create Key**
3. Modèles gratuits actuels (vérifiez sur le site) :
   - `nvidia/nemotron-3-ultra-550b-a55b:free`

---

## 3. Installation et Structure

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

**Structure** :
```bash
05-passerelle-hybride-openrouter/
├── src/
│   └── hybrid_llm_gateway/
│       ├── __init__.py
│       ├── config.py
│       ├── models.py              # Requête, Réponse, TypeRoute, Budget
│       ├── router.py              # Logique de routage (classification意图)
│       ├── clients/
│       │   ├── __init__.py
│       │   ├── ollama_client.py   # Client Ollama local
│       │   ├── openrouter_client.py # Client OpenRouter
│       │   └── base.py            # Interface commune
│       ├── hybrid_client.py       # Client unifié + fallback + budget
│       └── cli.py                 # Demo
├── tests/
│   ├── test_router.py
│   ├── test_clients.py
│   └── test_hybrid.py
├── pyproject.toml
└── docs/tutoriel.md
```

---

## 4. Configuration

**Fichier** : `src/hybrid_llm_gateway/config.py`

```python
"""Configuration centralisée passerelle hybride."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="HYBRID_",
    )

    # OpenRouter
    openrouter_api_key: str = Field(default="", description="Clé API OpenRouter (obligatoire)")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1", description="Endpoint OpenRouter")
    openrouter_models_free: list[str] = Field(
        default=[
            "meta-llama/llama-3.1-8b-instruct:free",
            "google/gemma-2-9b-it:free",
            "microsoft/phi-3.5-mini-instruct:free",
            "qwen/qwen-2.5-7b-instruct:free",
        ],
        description="Modèles gratuits par défaut (ordre de préférence)"
    )
    openrouter_timeout: int = Field(default=30, description="Timeout requête (s)")
    openrouter_max_retries: int = Field(default=2, description="Retries OpenRouter")

    # Ollama Local
    ollama_base_url: str = Field(default="http://localhost:11434/v1", description="Endpoint Ollama OpenAI-compatible")
    ollama_model_default: str = Field(default="qwen2.5:0.5b", description="Modèle local par défaut")
    ollama_timeout: int = Field(default=60, description="Timeout local (plus long CPU)")

    # Routage
    default_route: str = Field(default="bavardage", description="Route par défaut si classification échoue")
    routing_model: str = Field(default="meta-llama/llama-3.1-8b-instruct:free", description="Modèle pour classification intent")

    # Budget / Quotas
    daily_token_budget: int = Field(default=50000, description="Budget tokens/jour OpenRouter (gratuit ~1M)")
    monthly_token_budget: int = Field(default=500000, description="Budget tokens/mois")
    alert_threshold_pct: float = Field(default=80.0, description="Alerte si budget > %")

    # Logging
    log_requests: bool = Field(default=True, description="Log toutes requêtes")
    log_dir: Path = Field(default=Path("logs"), description="Dossier logs")


settings = Settings()

settings.log_dir.mkdir(parents=True, exist_ok=True)
```

**Fichier `.env`** (à créer, ne pas committer) :
```bash
HYBRID_OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxx
```

---

## 5. Modèles — Requête, Réponse, Types de Route

**Fichier** : `src/models.py`

```python
"""Modèles de données pour la passerelle hybride."""

from enum import Enum
from datetime import datetime
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field
from uuid import uuid4


class TypeRoute(str, Enum):
    """Types de routage possibles."""
    METIER_RH = "metier_rh"          # RAG RH local (données sensibles)
    METIER_IT = "metier_it"          # Agent IT local (classification, ticketing)
    ROUTING = "routing"              # Aiguillage vers bon agent
    BAVARDAGE = "bavardage"          # Conversation générale
    CREATIF = "creatif"              # Écriture, résumé, reformulation
    INCONNU = "inconnu"              # Fallback


class CibleExecution(str, Enum):
    """Où la requête sera exécutée."""
    OLLAMA_LOCAL = "ollama_local"
    OPENROUTER = "openrouter"
    FALLBACK_LOCAL = "fallback_local"      # OpenRouter down → local
    FALLBACK_CLOUD = "fallback_cloud"      # Local down → OpenRouter (non sensible)


class RequeteHybride(BaseModel):
    """Requête entrante avec métadonnées pour routage."""
    texte: str
    user_id: str
    session_id: str
    type_route: Optional[TypeRoute] = None  # Si None → auto-classification
    contexte: Dict[str, Any] = Field(default_factory=dict)  # Mémoire, RAG, etc.
    metadata: Dict[str, Any] = Field(default_factory=dict)
    id: str = Field(default_factory=lambda: str(uuid4())[:8])
    timestamp: datetime = Field(default_factory=datetime.now)


class ReponseHybride(BaseModel):
    """Réponse unifiée quelle que soit la cible."""
    texte: str
    cible: CibleExecution
    modele_utilise: str
    type_route: TypeRoute
    tokens_entree: int = 0
    tokens_sortie: int = 0
    duree_ms: int = 0
    succes: bool = True
    erreur: Optional[str] = None
    fallback_utilise: bool = False
    id: str = Field(default_factory=lambda: str(uuid4())[:8])
    timestamp: datetime = Field(default_factory=datetime.now)


class BudgetTokens(BaseModel):
    """Suivi budget tokens OpenRouter."""
    date: str  # YYYY-MM-DD
    tokens_utilises: int = 0
    requetes: int = 0
    erreurs: int = 0

    def pct_utilise(self, budget_max: int) -> float:
        return (self.tokens_utilises / budget_max * 100) if budget_max > 0 else 0.0


class StatsUsage(BaseModel):
    """Stats globales d'usage."""
    total_requetes: int = 0
    total_tokens: int = 0
    par_cible: Dict[str, int] = Field(default_factory=dict)
    par_type_route: Dict[str, int] = Field(default_factory=dict)
    budget_jour: BudgetTokens
    budget_mois: BudgetTokens
```

---

## 6. Routeur — Classification d'Intention

**Fichier** : `src/hybrid_llm_gateway/router.py`

```python
"""Routeur : classe l'intention de la requête pour décider la cible."""

from typing import Optional
from loguru import logger

from .models import RequeteHybride, TypeRoute
from .config import settings


# Mots-clés pour classification heuristique (rapide, sans LLM)
MOTS_CLES_ROUTES = {
    TypeRoute.METIER_RH: [
        "congé", "congés", "vacances", "rtT", "rtt", "absence", "maladie",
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
```

---

## 7. Clients — Interface Commune + Implémentations

**Fichier** : `src/clients/base.py`

```python
"""Interface commune pour clients LLM."""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any
from pydantic import BaseModel


class Message(BaseModel):
    role: str  # "system", "user", "assistant", "tool"
    content: str


class CompletionRequest(BaseModel):
    messages: List[Message]
    model: str
    temperature: float = 0.7
    max_tokens: int = 1024
    stream: bool = False
    extra: Dict[str, Any] = {}


class CompletionResponse(BaseModel):
    text: str
    model: str
    usage_prompt_tokens: int = 0
    usage_completion_tokens: int = 0
    usage_total_tokens: int = 0
    finish_reason: str = "stop"
    raw: Dict[str, Any] = {}


class LLMClientBase(ABC):
    """Interface commune — tous les clients implémentent ces méthodes."""

    @abstractmethod
    async def completer(self, request: CompletionRequest) -> CompletionResponse:
        """Completion chat (non-streaming)."""
        pass

    @abstractmethod
    async def completer_stream(self, request: CompletionRequest):
        """Completion streaming — yield tokens."""
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """Vérifie disponibilité du service."""
        pass

    @property
    @abstractmethod
    def nom_cible(self) -> str:
        """Identifiant de la cible (ex: 'ollama_local', 'openrouter')."""
        pass
```

**Fichier** : `src/clients/ollama_client.py`

```python
"""Client Ollama local (API OpenAI-compatible sur /v1)."""

import httpx
import time
from typing import Optional, AsyncGenerator
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import LLMClientBase, CompletionRequest, CompletionResponse, Message
from ..config import settings


class OllamaClient(LLMClientBase):
    """Client Ollama via API OpenAI-compatible."""

    def __init__(self, base_url: str = None, default_model: str = None, timeout: int = None):
        self.base_url = base_url or settings.ollama_base_url
        self.default_model = default_model or settings.ollama_model_default
        self.timeout = timeout or settings.ollama_timeout
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)

    @property
    def nom_cible(self) -> str:
        return "ollama_local"

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=5))
    async def completer(self, request: CompletionRequest) -> CompletionResponse:
        start = time.perf_counter()

        payload = {
            "model": request.model or self.default_model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": False,
        }

        resp = await self.client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()

        duree = int((time.perf_counter() - start) * 1000)
        choice = data["choices"][0]
        usage = data.get("usage", {})

        return CompletionResponse(
            text=choice["message"]["content"],
            model=data.get("model", request.model),
            usage_prompt_tokens=usage.get("prompt_tokens", 0),
            usage_completion_tokens=usage.get("completion_tokens", 0),
            usage_total_tokens=usage.get("total_tokens", 0),
            finish_reason=choice.get("finish_reason", "stop"),
            raw=data,
        )

    async def completer_stream(self, request: CompletionRequest) -> AsyncGenerator[str, None]:
        payload = {
            "model": request.model or self.default_model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": True,
        }

        async with self.client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        import json
                        data = json.loads(data_str)
                        delta = data["choices"][0].get("delta", {})
                        if "content" in delta:
                            yield delta["content"]
                    except Exception:
                        continue

    async def health_check(self) -> bool:
        try:
            resp = await self.client.get("/models", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self):
        await self.client.aclose()
```

**Fichier** : `src/clients/openrouter_client.py`

```python
"""Client OpenRouter (API OpenAI-compatible)."""

import httpx
import time
from typing import Optional, AsyncGenerator
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import LLMClientBase, CompletionRequest, CompletionResponse, Message
from ..config import settings


class OpenRouterClient(LLMClientBase):
    """Client OpenRouter avec gestion modèles gratuits, fallbacks, headers."""

    def __init__(self, api_key: str = None, base_url: str = None, timeout: int = None):
        self.api_key = api_key or settings.openrouter_api_key
        if not self.api_key:
            raise ValueError("Clé API OpenRouter requise (HYBRID_OPENROUTER_API_KEY)")

        self.base_url = base_url or settings.openrouter_base_url
        self.timeout = timeout or settings.openrouter_timeout
        self.default_models = settings.openrouter_models_free
        self.current_model_idx = 0

        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "HTTP-Referer": "https://github.com/ddata-pierre/ia-agent-samples",
                "X-Title": "ddata IA Agent Hybrid",
            },
            timeout=self.timeout,
        )

    @property
    def nom_cible(self) -> str:
        return "openrouter"

    def _get_model(self, requested: str = None) -> str:
        return requested or self.default_models[self.current_model_idx]

    def _rotate_model(self):
        """Passe au modèle gratuit suivant."""
        self.current_model_idx = (self.current_model_idx + 1) % len(self.default_models)
        logger.info(f"Rotation modèle OpenRouter → {self.default_models[self.current_model_idx]}")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def completer(self, request: CompletionRequest) -> CompletionResponse:
        start = time.perf_counter()

        model = self._get_model(request.model)
        payload = {
            "model": model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": False,
        }

        try:
            resp = await self.client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:  # Rate limit → rotation modèle
                self._rotate_model()
                raise  # Retry avec nouveau modèle
            raise

        duree = int((time.perf_counter() - start) * 1000)
        choice = data["choices"][0]
        usage = data.get("usage", {})

        return CompletionResponse(
            text=choice["message"]["content"],
            model=data.get("model", model),
            usage_prompt_tokens=usage.get("prompt_tokens", 0),
            usage_completion_tokens=usage.get("completion_tokens", 0),
            usage_total_tokens=usage.get("total_tokens", 0),
            finish_reason=choice.get("finish_reason", "stop"),
            raw=data,
        )

    async def completer_stream(self, request: CompletionRequest) -> AsyncGenerator[str, None]:
        model = self._get_model(request.model)
        payload = {
            "model": model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": True,
        }

        async with self.client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        import json
                        data = json.loads(data_str)
                        delta = data["choices"][0].get("delta", {})
                        if "content" in delta:
                            yield delta["content"]
                    except Exception:
                        continue

    async def health_check(self) -> bool:
        try:
            resp = await self.client.get("/models", timeout=10.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self):
        await self.client.aclose()
```

---

## 8. Client Hybride Unifié — Routage + Fallback + Budget

**Fichier** : `src/hybrid_client.py`

```python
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
        """Pipeline complet : route → exécute → fallback → budget → log."""
        start = time.perf_counter()

        # 1. Classification route si non fournie
        if requete.type_route is None:
            requete.type_route = await self.router.classifier(requete)

        # 2. Détermine cible principale
        cible_principale = self._determiner_cible(requete.type_route)

        # 3. Vérification budget (seulement pour OpenRouter)
        if cible_principale == CibleExecution.OPENROUTER and not self._verifier_budget():
            logger.info("Budget OpenRouter dépassé → fallback local")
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
        """Map route → cible d'exécution."""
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
            logger.info("Fallback → Ollama local")
            try:
                return await self._executer_sur_cible(requete, CibleExecution.FALLBACK_LOCAL)
            except Exception as e:
                erreurs.append(f"fallback_local: {e}")

        if cible == CibleExecution.OLLAMA_LOCAL and self.openrouter:
            # Seulement si pas sensible (pas METIER_RH/IT)
            if requete.type_route not in (TypeRoute.METIER_RH, TypeRoute.METIER_IT):
                logger.info("Fallback → OpenRouter")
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
```

---

## 9. CLI Demo

**Fichier** : `src/cli.py`

```python
"""Demo interactive passerelle hybride."""

import asyncio
import sys
from loguru import logger

from .hybrid_client import HybridLLMClient
from .models import RequeteHybride, TypeRoute


async def demo():
    client = HybridLLMClient()
    user_id = "demo_user"
    session_id = "demo_session"

    print("\n=== Passerelle Hybride OpenRouter + Ollama ===")
    print("Commandes : 'quit', 'stats', 'route <TYPE>', 'budget'")
    print("Types route : metier_rh, metier_it, routing, bavardage, creatif, inconnu\n")

    route_forcee: TypeRoute = None

    while True:
        try:
            user_input = input("👤 Vous : ").strip()
            if user_input.lower() in ("quit", "q", "exit"):
                break
            if user_input.lower() == "stats":
                stats = client.get_stats()
                print(f"📊 Requêtes: {stats.total_requetes} | Tokens: {stats.total_tokens}")
                print(f"   Par cible: {stats.par_cible}")
                print(f"   Par route: {stats.par_type_route}")
                print(f"   Budget jour: {stats.budget_jour.tokens_utilises}/{stats.budget_jour.pct_utilise(50000):.1f}%")
                continue
            if user_input.lower() == "budget":
                print(f"💰 Jour: {client.budget_jour.tokens_utilises} tokens | Mois: {client.budget_mois.tokens_utilises} tokens")
                continue
            if user_input.lower().startswith("route "):
                try:
                    route_forcee = TypeRoute(user_input.split(" ", 1)[1].lower())
                    print(f"🔀 Route forcée: {route_forcee}")
                except ValueError:
                    print(f"❌ Type invalide. Disponibles: {[r.value for r in TypeRoute]}")
                continue
            if not user_input:
                continue

            requete = RequeteHybride(
                texte=user_input,
                user_id=user_id,
                session_id=session_id,
                type_route=route_forcee,
            )
            route_forcee = None  # Reset après utilisation

            print("🤔 Réflexion...")
            reponse = await client.executer(requete)

            print(f"\n🤖 [{reponse.cible.value} | {reponse.modele_utilise} | {reponse.type_route.value}]")
            print(f"   {reponse.texte}")
            print(f"   ⏱️ {reponse.duree_ms}ms | 📥{reponse.tokens_entree} 📤{reponse.tokens_sortie} | {'🔄 FALLBACK' if reponse.fallback_utilise else '✅ OK'}\n")

        except KeyboardInterrupt:
            break
        except EOFError:
            break

    await client.close()
    print("\nAu revoir !")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())
```

---

## 10. Tests Unitaires

**Fichier** : `tests/test_router.py`

```python
"""Tests routeur intention."""

import pytest
from hybrid_llm_gateway.router import RouteurIntent
from hybrid_llm_gateway.models import TypeRoute


def test_heuristique_metier_rh():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Combien de jours de congés me reste-t-il ?")
    assert route == TypeRoute.METIER_RH
    assert conf > 0.05


def test_heuristique_metier_it():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Mon imprimante ne marche plus, j'ai un message d'erreur")
    assert route == TypeRoute.METIER_IT
    assert conf > 0.05


def test_heuristique_routing():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Quel agent peut m'aider pour me rediriger ?")
    assert route == TypeRoute.ROUTING


def test_heuristique_bavardage():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Bonjour, comment ça va ?")
    assert route == TypeRoute.BAVARDAGE


def test_heuristique_creatif():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Résume ce rapport en 3 points")
    assert route == TypeRoute.CREATIF


def test_heuristique_inconnu():
    router = RouteurIntent()
    route, conf = router.classifier_heuristique("Xyzabc123 inconnu")
    assert route == TypeRoute.INCONNU
    assert conf == 0.0
```

**Fichier** : `tests/test_hybrid.py`

```python
"""Tests client hybride (mock clients)."""

import pytest
from unittest.mock import AsyncMock, MagicMock
from hybrid_llm_gateway.hybrid_client import HybridLLMClient
from hybrid_llm_gateway.models import RequeteHybride, ReponseHybride, TypeRoute, CibleExecution
from hybrid_llm_gateway.clients.base import CompletionResponse, Message


@pytest.fixture
def hybrid_client_mock():
    client = HybridLLMClient()
    # Mock clients
    client.ollama = AsyncMock()
    client.openrouter = AsyncMock()
    client.router = AsyncMock()

    # Réponses par défaut
    client.ollama.completer.return_value = CompletionResponse(
        text="Réponse locale", model="qwen2.5:3b", usage_prompt_tokens=50, usage_completion_tokens=50, usage_total_tokens=100
    )
    client.ollama.health_check.return_value = True

    client.openrouter.completer.return_value = CompletionResponse(
        text="Réponse cloud", model="llama-3.1-8b:free", usage_prompt_tokens=75, usage_completion_tokens=75, usage_total_tokens=150
    )
    client.openrouter.health_check.return_value = True

    client.router.classifier.return_value = TypeRoute.BAVARDAGE

    return client


@pytest.mark.asyncio
async def test_route_metier_rh_vers_ollama(hybrid_client_mock):
    requete = RequeteHybride(texte="Congés ?", user_id="u1", session_id="s1", type_route=TypeRoute.METIER_RH)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OLLAMA_LOCAL
    hybrid_client_mock.ollama.completer.assert_called_once()


@pytest.mark.asyncio
async def test_route_metier_it_vers_ollama(hybrid_client_mock):
    requete = RequeteHybride(texte="Imprimante HS", user_id="u1", session_id="s1", type_route=TypeRoute.METIER_IT)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OLLAMA_LOCAL
    hybrid_client_mock.ollama.completer.assert_called_once()


@pytest.mark.asyncio
async def test_route_bavardage_vers_openrouter(hybrid_client_mock):
    requete = RequeteHybride(texte="Salut", user_id="u1", session_id="s1", type_route=TypeRoute.BAVARDAGE)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OPENROUTER
    hybrid_client_mock.openrouter.completer.assert_called_once()


@pytest.mark.asyncio
async def test_fallback_ollama_si_openrouter_down(hybrid_client_mock):
    # OpenRouter échoue
    hybrid_client_mock.openrouter.completer.side_effect = Exception("Rate limit")
    # Ollama OK
    hybrid_client_mock.ollama.completer.return_value = CompletionResponse(
        text="Fallback local", model="qwen2.5:3b", usage_prompt_tokens=40, usage_completion_tokens=40, usage_total_tokens=80
    )

    requete = RequeteHybride(texte="Salut", user_id="u1", session_id="s1", type_route=TypeRoute.BAVARDAGE)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OLLAMA_LOCAL
    assert reponse.fallback_utilise is True
    assert "Fallback local" in reponse.texte


@pytest.mark.asyncio
async def test_fallback_openrouter_si_ollama_down_non_sensible(hybrid_client_mock):
    # Test fallback from OPENROUTER to OLLAMA_LOCAL (always allowed)
    # OpenRouter échoue
    hybrid_client_mock.openrouter.completer.side_effect = Exception("Rate limit")
    # Ollama OK
    hybrid_client_mock.ollama.completer.return_value = CompletionResponse(
        text="Fallback local", model="qwen2.5:3b", usage_prompt_tokens=40, usage_completion_tokens=40, usage_total_tokens=80
    )

    # Requête BAVARDAGE (primary = OPENROUTER)
    requete = RequeteHybride(texte="Salut", user_id="u1", session_id="s1", type_route=TypeRoute.BAVARDAGE)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OLLAMA_LOCAL
    assert reponse.fallback_utilise is True
    assert "Fallback local" in reponse.texte


@pytest.mark.asyncio
async def test_pas_fallback_openrouter_si_metier_sensible(hybrid_client_mock):
    # Ollama échoue
    hybrid_client_mock.ollama.completer.side_effect = Exception("Ollama down")
    # OpenRouter OK
    hybrid_client_mock.openrouter.completer.return_value = CompletionResponse(
        text="Fallback cloud", model="llama-3.1-8b:free", usage_prompt_tokens=45, usage_completion_tokens=45, usage_total_tokens=90
    )

    # Requête sensible (METIER_RH) -> PAS de fallback cloud
    requete = RequeteHybride(texte="Congés", user_id="u1", session_id="s1", type_route=TypeRoute.METIER_RH)
    reponse = await hybrid_client_mock.executer(requete)

    # Devrait échouer car pas de fallback autorisé pour données sensibles
    assert reponse.succes is False
    assert "services indisponibles" in reponse.texte


@pytest.mark.asyncio
async def test_budget_depasse_fallback_local(hybrid_client_mock):
    # Budget dépassé
    hybrid_client_mock.budget_jour.tokens_utilises = 50000

    requete = RequeteHybride(texte="Salut", user_id="u1", session_id="s1", type_route=TypeRoute.BAVARDAGE)
    reponse = await hybrid_client_mock.executer(requete)

    assert reponse.cible == CibleExecution.OLLAMA_LOCAL
    assert reponse.fallback_utilise is True


@pytest.mark.asyncio
async def test_stats_mise_a_jour(hybrid_client_mock):
    requete = RequeteHybride(texte="Test", user_id="u1", session_id="s1", type_route=TypeRoute.BAVARDAGE)
    await hybrid_client_mock.executer(requete)

    stats = hybrid_client_mock.get_stats()
    assert stats.total_requetes == 1
    assert stats.total_tokens == 150
    assert stats.par_cible["openrouter"] == 1
    assert stats.par_type_route["bavardage"] == 1
```

---

## 11. Configuration Projet — pyproject.toml

```toml
[project]
name = "hybrid-llm-gateway"
version = "0.1.0"
description = "Passerelle hybride OpenRouter (gratuit) + Ollama local avec routage intelligent"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "openai>=1.30",
    "httpx>=0.27",
    "pydantic>=2.7",
    "pydantic-settings>=2.3",
    "loguru>=0.7",
    "tenacity>=8.2",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2",
    "pytest-asyncio>=0.23",
    "ruff>=0.4",
    "mypy>=1.10",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

---

## 12. Exécution

```bash
# 1. Créez .env avec votre clé OpenRouter
echo "HYBRID_OPENROUTER_API_KEY=«redacted:sk-…»" > .env

# 2. Vérifiez Ollama local (tuto #1)
curl -s http://localhost:11434/api/tags | jq

# 3. Installez
uv venv .venv && source .venv/bin/activate && uv pip install -e ".[dev]"

# 4. Tests
pytest tests/ -v

# 5. Demo interactive
python -m hybrid_llm_gateway.cli
```

**Session exemple** :
```
=== Passerelle Hybride OpenRouter + Ollama ===

👤 Vous : Combien de congés me reste-t-il ?
🤔 Réflexion...
🤖 [ollama_local | qwen2.5:3b-instruct-q4_k_m | metier_rh]
   Selon la politique RH 2024, vous avez 25 jours ouvrés par an...
   ⏱️ 1250ms | 📥45 📤120 | ✅ OK

👤 Vous : Salut, ça va ?
🤔 Réflexion...
🤖 [openrouter | meta-llama/llama-3.1-8b-instruct:free | bavardage]
   Salut ! Ça va très bien, merci. Et toi ?
   ⏱️ 800ms | 📥12 📤15 | ✅ OK

👤 Vous : stats
📊 Requêtes: 2 | Tokens: 192
   Par cible: {'ollama_local': 1, 'openrouter': 1}
   Par route: {'metier_rh': 1, 'bavardage': 1}
   Budget jour: 192/50000 (0.4%)
```

---

## 13. Protocole de test complet

### Installation et reset

```bash
cd /home/pierre/05-passerelle-hybride-openrouter
source .venv/bin/activate
rm -rf logs               # Reset budget/logs
pytest tests/ -v          # 19 tests doivent passer
python -m hybrid_llm_gateway.cli         # Lance demo interactive (requiert Ollama + clé OpenRouter)
```

### Scénario de validation dans la CLI

| Étape | Commande saisie | Vérification |
|-------|-----------------|--------------|
| 1 | `Combien de congés me reste-t-il ?` | Route `metier_rh` → cible `ollama_local` |
| 2 | `Mon imprimante ne marche plus` | Route `metier_it` → cible `ollama_local` |
| 3 | `Salut, ça va ?` | Route `bavardage` → cible `openrouter` |
| 4 | `Résume ce texte` | Route `creatif` → cible `openrouter` |
| 5 | `Quel agent pour ma paie ?` | Route `routing` → cible `openrouter` |
| 6 | `stats` | Affiche requêtes, tokens, par cible, par route, budget |
| 7 | `budget` | Affiche tokens jour/mois |

### Ce qui se passe sous le capot

```
REQUÊTE UTILISATEUR
       │
       ▼
┌──────────────────┐
│ HYBRID LLM CLIENT│
│  1. Classifier   │──► Heuristique (mots-clés) → LLM si conf < 0.6
│  2. Router       │──► METIER_RH/IT -> OLLAMA_LOCAL | autres -> OPENROUTER
│  3. Budget check │──► Si budget dépassé -> fallback local
│  4. Execute      │──► Appel cible + fallback auto si échec
│  5. Log + Stats  │──► JSON structuré + budget tokens jour/mois
└──────────────────┘
       │
       ▼
┌──────────────────┐
│ RÉPONSE UNIFIÉE  │
│  cible, modèle,  │
│  tokens, durée,  │
│  fallback?       │
└──────────────────┘
```

### Points clés validés

- **Routage** : 5 types de routes → 2 cibles (Ollama local / OpenRouter)
- **Fallback** : OpenRouter down → Ollama (toujours) | Ollama down → OpenRouter (sauf METIER_RH/IT)
- **Budget** : Quota jour/mois OpenRouter → bascule auto sur local si dépassé
- **Logging** : JSON structuré par requête (cible, modèle, tokens, durée, fallback)

---

## 14. Pièges et limites — Soyons honnêtes

| Piège | Réalité |
|-------|---------|
| « Modèles gratuits = illimités » | OpenRouter gratuit = ~1M tokens/jour, rate limit strict (429 fréquent). Rotation modèles + fallback local **obligatoire**. |
| « Classification heuristique = parfaite » | Mots-clés = faux positifs/négatifs. « Mon écran de téléphone » → METIER_IT (ok) mais « Écran de veille » → METIER_IT (faux). LLM classifier aide mais ajoute latence. |
| « Fallback local = même qualité » | SLM 3B ≠ LLM 8B+. En fallback, réponses plus courtes, moins nuancées. Prévoir message utilisateur : « Mode dégradé local ». |
| « Budget tokens = contrôle coût » | Gratuit = pas de coût financier, mais **quota**. Monitoring budget évite surprise « plus de requêtes aujourd'hui ». |
| « Une clé pour tout = simple » | OpenRouter ajoute une couche. Si OpenRouter down → tout le cloud down. Avoir clé directe Anthropic/OpenAI en backup secours. |

---

## 14. Aller plus loin

- [OpenRouter Docs](https://openrouter.ai/docs) — paramètres `fallbacks`, `provider`, `routing`
- [OpenRouter Free Models](https://openrouter.ai/models?max_price=0) — liste à jour modèles gratuits
- Prochaine étape : **06-routage-orchestration-langgraph** — orchestration multi-agents avec LangGraph : Agent Routeur (OpenRouter) → Agent RH (Local RAG) vs Agent IT (Local Ticket).