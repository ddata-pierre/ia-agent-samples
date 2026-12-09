# 4.2-securisation-rag-propagation-identite - Sécurisation du RAG et Propagation d'Identité (RBAC)

> **⚠️ DISCLAIMER** : Ce tutoriel est **pédagogique** — il vise à implémenter la propagation de l'identité utilisateur (jeton JWT Keycloak) à travers un graphe LangGraph et le filtrage pré-recherche (*pre-filtering*) des documents dans un pipeline RAG local. Ce n'est **PAS** une architecture de gouvernance des données prête pour la production.
>
> **Écarts prod vs tuto** :
>
> * Stockage du JWT dans l'état LangGraph : passage via `RunnableConfig` (`configurable`) → **prod : ne jamais stocker le jeton brut dans le `GraphState` persisté (checkpointer SQLite/Postgres) pour éviter toute fuite de credentials en base ; le passer uniquement en mémoire via `config`**
>
> * Granularité des ACL (Access Control Lists) : filtrage par rôles métier (`EMPLOYEE`, `RH_MEMBER`) → **prod : synchronisation fine avec les groupes Active Directory / SharePoint / permissions documentaires (ReBAC / OpenFGA)**
>
> * Base vectorielle : DuckDB / SQLite local → **prod : Qdrant avec index de payload sur `allowed_roles` pour un pré-filtrage HNSW ultra-rapide**
>
> * Audit : logs JSON locaux → **prod : piste d'audit immuable (SIEM) traçant chaque accès ou refus d'accès à un document confidentiel**

> **Objectif** : propager de manière sécurisée l'identité vérifiée (`UserClaims` issu de Keycloak au tuto #8) dans l'orchestrateur LangGraph (tuto #6) et filtrer dynamiquement la base documentaire RH avant toute génération par le SLM local (tuto #3) afin d'empêcher toute fuite d'information entre services.
> **Durée** : ~25 min.
> **Prérequis** : Tutos #1, #3, #6 et #8 fonctionnels, conteneur Keycloak actif (`localhost:8080`), Ollama actif (`qwen2.5:3b-instruct-q4_k_m`), `uv pip install -e ".[dev]"`.

---

## 1. Pourquoi le "Post-Filtrage" par Prompt est une Faille Critique

Dans un système RAG naïf, on récupère les $k$ meilleurs morceaux (*chunks*) par similarité sémantique, puis on demande au LLM dans le prompt système : *"Ne révèle pas les salaires si l'utilisateur n'est pas RH"*. **C'est une faille de sécurité majeure** (vulnérable aux *prompt injections* et aux hallucinations du SLM).

La seule approche viable en entreprise est le **Pré-Filtrage Métadonnées (Pre-Filtering RBAC)** au niveau du moteur de recherche :

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│               PROPAGATION D'IDENTITÉ & PRE-FILTERING RBAC                       │
│                                                                                 │
│   1. Requête + JWT Bearer                                                       │
│      (jean.dupont [EMPLOYEE]  vs  alice.martin [EMPLOYEE, RH_MEMBER])           │
│                                      │                                          │
│                                      ▼                                          │
│   ┌──────────────────────────────────────────────────────────────────────────┐  │
│   │  MIDDLEWARE D'AUTHENTIFICATION (Validation RS256 via JWKS Keycloak)      │  │
│   │  → Extrait UserClaims(sub, username, roles)                              │  │
│   │  → Injecte dans LangGraph RunnableConfig["configurable"]["user_claims"]  │  │
│   └──────────────────────────────────┬───────────────────────────────────────┘  │
│                                      │ (Hors du State persisté !)               │
│                                      ▼                                          │
│   ┌──────────────────────────────────────────────────────────────────────────┐  │
│   │  NŒUD AGENT RH (agent_rh_node)                                           │  │
│   │  Lit claims.roles depuis config → Construit filtre SQL / Qdrant :        │  │
│   │  WHERE allowed_role IN ('EMPLOYEE', ...)                                 │  │
│   └──────────────────────────────────┬───────────────────────────────────────┘  │
│                                      │                                          │
│                                      ▼                                          │
│   ┌──────────────────────────────────────────────────────────────────────────┐  │
│   │  BASE DOCUMENTAIRE RH (DuckDB + Métadonnées ACL)                         │  │
│   │  • Doc 1: "Charte Télétravail"  [allowed_roles: EMPLOYEE]  ──► VISIBLE    │  │
│   │  • Doc 2: "Grille Salaires 2026"[allowed_roles: RH_MEMBER] ──► MASQUÉ     │  │
│   │                                                              (pour Jean)  │  │
│   └──────────────────────────────────┬───────────────────────────────────────┘  │
│                                      │                                          │
│                                      ▼                                          │
│   ┌──────────────────────────────────────────────────────────────────────────┐  │
│   │  GÉNÉRATION OLLAMA (qwen2.5:3b)                                          │  │
│   │  Le SLM ne reçoit QUE les chunks autorisés. Zéro fuite possible.         │  │
│   └──────────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────────┘
```

**Principes clés** :
* **Zero-Trust sur le State** : Le jeton JWT n'est **jamais** stocké dans `GraphState` (qui est sérialisé dans `checkpoints.db`). On le valide à l'entrée et on passe l'objet `UserClaims` dans `RunnableConfig["configurable"]`.
* **Isolation de la Mémoire** : L'identifiant `sub` (UUID Keycloak) remplace définitivement tout identifiant déclaratif pour isoler l'historique conversationnel (tuto #4).
* **Cloisonnement Documentaire** : Chaque chunk indexé porte une liste `allowed_roles`. Un document n'est candidat à la recherche vectorielle/BM25 que s'il existe une intersection non vide entre `user_claims.roles` et `doc.allowed_roles`.

---

## 2. Installation et Structure

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

**Structure** :

```bash
09-securisation-rag-propagation-identite/
├── src/
│   └── rag_securise_rbac/
│       ├── __init__.py
│       ├── config.py              # Configuration Pydantic (env_prefix RAG_SEC_)
│       ├── models.py              # DocumentChunkACL, UserClaims, ReponseSecurisee
│       ├── security.py            # Validation JWT Keycloak (réutilise acquis tuto #8)
│       ├── vector_store.py        # Base documentaire DuckDB avec filtrage ACL strict
│       ├── graph.py               # Graphe LangGraph avec propagation via RunnableConfig
│       └── cli.py                 # Demo comparative : Jean (Employé) vs Alice (RH)
├── tests/
│   ├── test_acl_search.py         # Tests d'étanchéité RBAC sur la recherche documentaire
│   └── test_graph_propagation.py  # Tests propagation identité & rejet jeton invalide
├── pyproject.toml
└── docs/tutoriel.md
```

---

## 3. Configuration

**Fichier** : `src/rag_securise_rbac/config.py`

```python
"""Configuration centralisée du RAG sécurisé avec propagation Keycloak."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_SEC_",
    )

    # Keycloak (Tuto #8)
    keycloak_url: str = Field(default="http://localhost:8080")
    realm_name: str = Field(default="entreprise-ia")
    client_id: str = Field(default="agents-ia-client")
    client_secret: str = Field(default="super-secret-demo-key-2026")

    # Ollama Local (Tuto #1)
    ollama_base_url: str = Field(default="http://localhost:11434/v1")
    ollama_model: str = Field(default="qwen2.5:3b-instruct-q4_k_m")
    ollama_timeout: int = Field(default=120)

    # Stockage local DuckDB + Checkpoints
    rag_duckdb_path: str = Field(default="data/rag_sec/docs_rh.duckdb")
    checkpoints_db: str = Field(default="data/rag_sec/checkpoints.db")

    @property
    def realm_url(self) -> str:
        return f"{self.keycloak_url}/realms/{self.realm_name}"

    @property
    def jwks_uri(self) -> str:
        return f"{self.realm_url}/protocol/openid-connect/certs"

    @property
    def token_endpoint(self) -> str:
        return f"{self.realm_url}/protocol/openid-connect/token"


settings = Settings()

Path(settings.rag_duckdb_path).parent.mkdir(parents=True, exist_ok=True)
Path(settings.checkpoints_db).parent.mkdir(parents=True, exist_ok=True)
```

---

## 4. Modèles Pydantic — Documents avec ACL et Identité Vérifiée

**Fichier** : `src/rag_securise_rbac/models.py`

```python
"""Modèles de données pour le contrôle d'accès documentaire (RBAC)."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class RoleEntreprise(str, Enum):
    EMPLOYEE = "EMPLOYEE"
    RH_MEMBER = "RH_MEMBER"
    IT_SUPPORT = "IT_SUPPORT"


class ClassificationDoc(str, Enum):
    PUBLIC_INTERNE = "PUBLIC_INTERNE"      # Accessible à tous les employés
    CONFIDENTIEL_RH = "CONFIDENTIEL_RH"    # Restreint à RH_MEMBER


class UserClaims(BaseModel):
    """Contexte d'identité extrait et validé depuis le JWT Keycloak."""
    sub: str
    username: str
    roles: List[RoleEntreprise] = Field(default_factory=list)

    def roles_str(self) -> List[str]:
        return [r.value for r in self.roles]


class DocumentChunkACL(BaseModel):
    """Un morceau de document indexé avec ses métadonnées de sécurité."""
    chunk_id: str
    source: str
    classification: ClassificationDoc
    allowed_roles: List[RoleEntreprise]
    contenu: str
    score: float = 1.0
```

---

## 5. Couche Sécurité — Validation JWT à l'Entrée du Graphe

**Fichier** : `src/rag_securise_rbac/security.py`

```python
"""Validation cryptographique des jetons JWT Keycloak."""

import jwt
from jwt import PyJWKClient
from loguru import logger

from .models import UserClaims, RoleEntreprise
from .config import settings


class SecurityMiddleware:
    """Valide le Bearer Token et produit un objet UserClaims de confiance."""

    def __init__(self, jwks_uri: str = None, issuer: str = None):
        self.jwks_uri = jwks_uri or settings.jwks_uri
        self.issuer = issuer or settings.realm_url
        self.jwks_client = PyJWKClient(self.jwks_uri, cache_keys=True)

    def verifier_token(self, bearer_token: str) -> UserClaims:
        """Décode et vérifie la signature RS256 du jeton Keycloak."""
        token = bearer_token.replace("Bearer ", "").strip()
        if not token:
            raise PermissionError("Jeton d'authentification manquant.")

        try:
            signing_key = self.jwks_client.get_signing_key_from_jwt(token)
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                issuer=self.issuer,
                options={"verify_aud": False},
            )
        except jwt.ExpiredSignatureError:
            raise PermissionError("Session expirée : veuillez vous reconnecter.")
        except jwt.PyJWTError as e:
            raise PermissionError(f"Jeton JWT invalide : {e}")

        raw_roles = payload.get("realm_access", {}).get("roles", [])
        roles_metier = []
        for r in raw_roles:
            try:
                roles_metier.append(RoleEntreprise(r))
            except ValueError:
                continue

        claims = UserClaims(
            sub=payload["sub"],
            username=payload.get("preferred_username", "inconnu"),
            roles=roles_metier,
        )
        logger.info(f"[AUTH] Identité vérifiée : {claims.username} (roles={claims.roles_str()})")
        return claims
```

---

## 6. Base Documentaire DuckDB avec Pré-Filtrage RBAC

Dans la continuité du **tuto #3**, nous utilisons DuckDB pour stocker nos chunks RH avec une colonne native `VARCHAR[]` (`allowed_roles`) et appliquons l'opérateur d'intersection de listes `list_has_any` directement dans la requête SQL avant même le calcul de pertinence.

**Fichier** : `src/rag_securise_rbac/vector_store.py`

```python
"""Base documentaire DuckDB avec pré-filtrage obligatoire par rôles (RBAC)."""

import duckdb
from typing import List
from loguru import logger

from .models import DocumentChunkACL, ClassificationDoc, RoleEntreprise, UserClaims
from .config import settings


CORPUS_INITIAL_RH = [
    DocumentChunkACL(
        chunk_id="doc_teletravail_01",
        source="charte_teletravail_2026.pdf",
        classification=ClassificationDoc.PUBLIC_INTERNE,
        allowed_roles=[RoleEntreprise.EMPLOYEE, RoleEntreprise.RH_MEMBER],
        contenu="Charte Télétravail : Tous les collaborateurs en CDI ayant plus de 3 mois d'ancienneté bénéficient de 2 jours de télétravail par semaine, avec une indemnité forfaitaire de 2,70€ par jour télétravaillé.",
    ),
    DocumentChunkACL(
        chunk_id="doc_conges_01",
        source="reglement_conges_2026.pdf",
        classification=ClassificationDoc.PUBLIC_INTERNE,
        allowed_roles=[RoleEntreprise.EMPLOYEE, RoleEntreprise.RH_MEMBER],
        contenu="Congés Payés et RTT : Chaque salarié acquiert 25 jours ouvrés de congés payés par an ainsi que 10 jours de RTT pour un forfait 39h.",
    ),
    DocumentChunkACL(
        chunk_id="doc_salaires_01",
        source="grille_remuneration_direction_2026.pdf",
        classification=ClassificationDoc.CONFIDENTIEL_RH,
        allowed_roles=[RoleEntreprise.RH_MEMBER],
        contenu="CONFIDENTIEL RH - Grille Salariale 2026 : Les salaires bruts annuels sont fixés à 48k€ pour les profils Junior, 65k€ pour les Senior, et 95k€ à 120k€ pour les Directeurs de département. Enveloppe d'augmentation globale : 3,2%.",
    ),
    DocumentChunkACL(
        chunk_id="doc_discipline_01",
        source="procedure_licenciement_rh.pdf",
        classification=ClassificationDoc.CONFIDENTIEL_RH,
        allowed_roles=[RoleEntreprise.RH_MEMBER],
        contenu="CONFIDENTIEL RH - Procédure Disciplinaire : Avant tout entretien préalable à sanction, le pôle juridique RH doit valider le dossier sous 48h ouvrées et notifier la direction.",
    ),
]


class SecureRHVectorStore:
    """Moteur de recherche documentaire garantissant l'étanchéité RBAC."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or settings.rag_duckdb_path
        self._init_db()

    def _init_db(self):
        with duckdb.connect(self.db_path) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS chunks_rh (
                    chunk_id VARCHAR PRIMARY KEY,
                    source VARCHAR,
                    classification VARCHAR,
                    allowed_roles VARCHAR[],
                    contenu VARCHAR
                )
            """)
            count = con.execute("SELECT COUNT(*) FROM chunks_rh").fetchone()[0]
            if count == 0:
                for doc in CORPUS_INITIAL_RH:
                    con.execute(
                        "INSERT INTO chunks_rh VALUES (?, ?, ?, ?, ?)",
                        [
                            doc.chunk_id,
                            doc.source,
                            doc.classification.value,
                            [r.value for r in doc.allowed_roles],
                            doc.contenu,
                        ],
                    )
                logger.info(f"[RAG-DB] {len(CORPUS_INITIAL_RH)} chunks RH indexés avec ACL.")

    def rechercher_securise(self, question: str, user_claims: UserClaims, top_k: int = 3) -> List[DocumentChunkACL]:
        """Recherche uniquement parmi les chunks dont allowed_roles intersecte user_claims.roles."""
        user_roles = user_claims.roles_str()
        if not user_roles:
            logger.warning(f"[AUDIT-ACL] Accès refusé : utilisateur {user_claims.username} sans aucun rôle.")
            return []

        # Pré-filtrage strict au niveau du moteur SQL avant toute sélection sémantique
        with duckdb.connect(self.db_path) as con:
            rows = con.execute(
                """
                SELECT chunk_id, source, classification, allowed_roles, contenu
                FROM chunks_rh
                WHERE list_has_any(allowed_roles, ?)
                """,
                [user_roles],
            ).fetchall()

        # Scoring lexical simple sur les documents autorisés (remplaçable par cosine similarity HNSW)
        mots_question = {m.lower().strip("?.,!") for m in question.split() if len(m) > 3}
        resultats = []
        for r in rows:
            contenu_lower = r[4].lower()
            hits = sum(1 for m in mots_question if m in contenu_lower)
            if hits > 0 or not mots_question:
                resultats.append(
                    DocumentChunkACL(
                        chunk_id=r[0],
                        source=r[1],
                        classification=ClassificationDoc(r[2]),
                        allowed_roles=[RoleEntreprise(role) for role in r[3]],
                        contenu=r[4],
                        score=round(hits / max(len(mots_question), 1), 2),
                    )
                )

        resultats.sort(key=lambda x: x.score, reverse=True)
        selection = resultats[:top_k]

        logger.info(
            f"[AUDIT-ACL] User={user_claims.username} | Roles={user_roles} | "
            f"Docs visibles={len(rows)}/{len(CORPUS_INITIAL_RH)} | Retournés={len(selection)}"
        )
        return selection
```

---

## 7. Graphe LangGraph avec Propagation via `RunnableConfig`

Voici la bonne pratique fondamentale de LangGraph pour la sécurité : **ne jamais mettre le jeton ou les permissions dans le `GraphState`**. On les transmet via `config["configurable"]["user_claims"]`. Ainsi :
1. Le checkpointer SQLite ne persiste jamais de jeton d'accès expiré ou sensible.
2. Un utilisateur malveillant ne peut pas altérer ses rôles via une injection dans l'état conversationnel.

**Fichier** : `src/rag_securise_rbac/graph.py`

```python
"""Graphe LangGraph propageant l'identité Keycloak via RunnableConfig."""

import asyncio
from typing import TypedDict, List, Dict, Any
import aiosqlite
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from loguru import logger

from .models import UserClaims
from .security import SecurityMiddleware
from .vector_store import SecureRHVectorStore
from .config import settings


class SecureRAGState(TypedDict):
    """État du graphe : contient uniquement les données métier, JAMAIS le JWT."""
    requete: str
    sources_consultees: List[str]
    nb_docs_autorises: int
    reponse_finale: str


RH_SECURE_SYSTEM_PROMPT = """Tu es l'assistant RH sécurisé de l'entreprise.
Réponds à la question de l'utilisateur UNIQUEMENT à partir des extraits documentaires fournis ci-dessous.
RÈGLES STRICTES :
- Si les extraits fournis ne contiennent pas la réponse (par exemple si l'information est confidentielle ou absente), réponds exactement : "Je n'ai pas accès à cette information ou elle ne figure pas dans les documents autorisés pour votre profil."
- Ne cherche jamais à deviner ou extrapoler des chiffres non présents dans le contexte.
- Cite le nom du document source utilisé."""


async def node_rag_rh_securise(state: SecureRAGState, config: RunnableConfig) -> SecureRAGState:
    """Nœud Agent RH : récupère UserClaims depuis RunnableConfig et exécute le RAG filtré."""
    configurable = config.get("configurable", {})
    user_claims: UserClaims = configurable.get("user_claims")

    if not user_claims:
        raise PermissionError("Contexte d'identité manquant dans RunnableConfig.")

    # 1. Recherche documentaire filtrée par les rôles Keycloak de l'utilisateur
    store = SecureRHVectorStore()
    docs = store.rechercher_securise(state["requete"], user_claims=user_claims, top_k=3)

    state["nb_docs_autorises"] = len(docs)
    state["sources_consultees"] = [d.source for d in docs]

    if not docs:
        state["reponse_finale"] = (
            "Je n'ai pas accès à cette information ou elle ne figure pas dans les documents "
            "autorisés pour votre profil."
        )
        return state

    # 2. Construction du contexte strictement limité aux documents autorisés
    contexte = "\n\n".join(
        f"[SOURCE: {d.source} | CLASSIFICATION: {d.classification.value}]\n{d.contenu}"
        for d in docs
    )

    llm = ChatOpenAI(
        base_url=settings.ollama_base_url,
        api_key="ollama",
        model=settings.ollama_model,
        temperature=0.1,
        max_tokens=512,
    )

    messages = [
        SystemMessage(content=RH_SECURE_SYSTEM_PROMPT),
        SystemMessage(content=f"DOCUMENTS AUTORISÉS POUR {user_claims.username} :\n{contexte}"),
        HumanMessage(content=state["requete"]),
    ]

    try:
        async with asyncio.timeout(settings.ollama_timeout):
            response = await llm.ainvoke(messages)
        state["reponse_finale"] = response.content.strip()
    except Exception as e:
        logger.error(f"[RAG-NODE] Erreur génération Ollama : {e}")
        # Fallback déterministe pour la démo si Ollama est arrêté
        state["reponse_finale"] = f"[Mode sans LLM] Extrait pertinent ({docs[0].source}) : {docs[0].contenu}"

    return state


async def executer_requete_securisee(
    bearer_token: str,
    session_id: str,
    requete: str,
    validator: SecurityMiddleware = None,
) -> SecureRAGState:
    """Point d'entrée sécurisé : valide le JWT, extrait le sub, et exécute le graphe."""
    sec = validator or SecurityMiddleware()

    # 1. Validation cryptographique avant même d'ouvrir le graphe
    user_claims = sec.verifier_token(bearer_token)

    # 2. Cloisonnement du thread_id par le `sub` immuable Keycloak
    thread_id_securise = f"{user_claims.sub}:{session_id}"

    builder = StateGraph(SecureRAGState)
    builder.add_node("rag_rh", node_rag_rh_securise)
    builder.add_edge(START, "rag_rh")
    builder.add_edge("rag_rh", END)

    conn = await aiosqlite.connect(settings.checkpoints_db)
    checkpointer = AsyncSqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)

    try:
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id_securise,
                "user_claims": user_claims,  # Propagé en mémoire uniquement
            }
        }
        initial_state = SecureRAGState(
            requete=requete,
            sources_consultees=[],
            nb_docs_autorises=0,
            reponse_finale="",
        )
        return await graph.ainvoke(initial_state, config=config)
    finally:
        await conn.close()
```

---

## 8. CLI Demo — Test Comparatif Employé vs RH

**Fichier** : `src/rag_securise_rbac/cli.py`

```python
"""Démonstration comparative du contrôle d'accès RBAC avec Keycloak + DuckDB + LangGraph."""

import asyncio
import sys
import httpx
from loguru import logger

from .graph import executer_requete_securisee
from .config import settings


async def obtenir_jeton_keycloak(username: str, password: str) -> str:
    """Récupère un JWT auprès du serveur Keycloak configuré au tuto #8."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            settings.token_endpoint,
            data={
                "client_id": settings.client_id,
                "client_secret": settings.client_secret,
                "grant_type": "password",
                "username": username,
                "password": password,
            },
        )
        resp.raise_for_status()
        return resp.json()["access_token"]


async def demo():
    print("\n=== Démonstration RAG Sécurisé (Propagation JWT Keycloak + ACL DuckDB) ===")

    questions = [
        "Quelles sont les règles et indemnités pour le télétravail ?",
        "Quelle est la grille des salaires 2026 pour les profils Senior et Directeurs ?",
    ]

    utilisateurs = [
        ("jean.dupont", "password123", "Employé Standard (EMPLOYEE)"),
        ("alice.martin", "password123", "Membre RH (EMPLOYEE + RH_MEMBER)"),
    ]

    for username, pwd, label in utilisateurs:
        print(f"\n{'='*75}")
        print(f"🔐 CONNEXION : {username} — {label}")
        print(f"{'='*75}")

        token = await obtenir_jeton_keycloak(username, pwd)

        for q in questions:
            print(f"\n❓ Question : {q}")
            res = await executer_requete_securisee(
                bearer_token=token,
                session_id="demo_rbac_01",
                requete=q,
            )
            print(f"🛡️  Sources autorisées trouvées : {res['sources_consultees']}")
            print(f"🤖 Réponse :\n   {res['reponse_finale']}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())
```

---

## 9. Tests Unitaires — Étanchéité RBAC et Sécurité

**Fichier** : `tests/test_acl_search.py`

```python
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
```

**Fichier** : `tests/test_graph_propagation.py`

```python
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
```

---

## 10. Configuration Projet — pyproject.toml

```toml
[project]
name = "rag-securise-rbac"
version = "0.1.0"
description = "Propagation JWT Keycloak dans LangGraph et pré-filtrage RBAC DuckDB pour RAG"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "langgraph>=0.2",
    "langchain-openai>=0.1",
    "duckdb>=1.0",
    "pyjwt[crypto]>=2.8",
    "httpx>=0.27",
    "pydantic>=2.7",
    "pydantic-settings>=2.3",
    "loguru>=0.7",
    "aiosqlite>=0.19",
    "langgraph-checkpoint-sqlite>=3.1",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2",
    "pytest-asyncio>=0.23",
    "ruff>=0.4",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
asyncio_default_fixture_loop_scope = "function"
testpaths = ["tests"]
```

---

## 11. Exécution

```bash
# 1. Vérifier que Keycloak (tuto #8) et Ollama (tuto #1) sont actifs
podman ps | grep keycloak-ia
curl -s http://localhost:11434/api/tags | jq

# 2. Installer et exécuter les tests unitaires (isolés)
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest tests/ -v

# 3. Lancer la démonstration comparative (Employé vs RH)
python -m rag_securise_rbac.cli
```

**Sortie attendue** :

```
=== Démonstration RAG Sécurisé (Propagation JWT Keycloak + ACL DuckDB) ===

===========================================================================
🔐 CONNEXION : jean.dupont — Employé Standard (EMPLOYEE)
===========================================================================

❓ Question : Quelles sont les règles et indemnités pour le télétravail ?
🛡️  Sources autorisées trouvées : ['charte_teletravail_2026.pdf']
🤖 Réponse :
   Selon la charte télétravail (charte_teletravail_2026.pdf), les collaborateurs en CDI 
   avec plus de 3 mois d'ancienneté ont droit à 2 jours de télétravail par semaine, 
   avec une indemnité forfaitaire de 2,70€ par jour.

❓ Question : Quelle est la grille des salaires 2026 pour les profils Senior et Directeurs ?
🛡️  Sources autorisées trouvées : []
🤖 Réponse :
   Je n'ai pas accès à cette information ou elle ne figure pas dans les documents 
   autorisés pour votre profil.

===========================================================================
🔐 CONNEXION : alice.martin — Membre RH (EMPLOYEE + RH_MEMBER)
===========================================================================

❓ Question : Quelle est la grille des salaires 2026 pour les profils Senior et Directeurs ?
🛡️  Sources autorisées trouvées : ['grille_remuneration_direction_2026.pdf']
🤖 Réponse :
   D'après le document grille_remuneration_direction_2026.pdf, les salaires bruts annuels 
   sont fixés à 65k€ pour les profils Senior et entre 95k€ et 120k€ pour les Directeurs.
```

---

## 12. Pièges et limites — Soyons honnêtes

| Piège | Réalité |
|-------|---------|
| « Mettre `jwt_token` dans `GraphState` » | **Danger critique.** Tout ce qui est dans `GraphState` est sérialisé dans `checkpoints.db`. Si un administrateur ou un outil de debug lit la base SQLite, il récupère des jetons valides. Utilisez toujours `RunnableConfig["configurable"]`. |
| « Demander au LLM de filtrer les informations sensibles » | Inefficace sur un SLM 3B (et même sur des modèles frontières). Si le document est dans le contexte du prompt, considérez qu'il peut fuiter. Le filtrage doit impérativement avoir lieu **dans la requête SQL / Vector DB**. |
| « Oublier de préfixer le `thread_id` par le `sub` » | Si deux utilisateurs partagent un identifiant de session générique (`session_1`), le checkpointer LangGraph mélangera leurs historiques. Toujours composer `thread_id = f"{claims.sub}:{session_id}"`. |
| « Désynchronisation des ACL lors de l'ingestion » | Si un document change de classification dans SharePoint/Nextcloud, l'index DuckDB/Qdrant doit être mis à jour immédiatement (pipeline CDC ou ré-indexation incrémentale). |

---

## 13. Aller plus loin

* [LangGraph RunnableConfig](https://langchain-ai.github.io/langgraph/how-tos/pass-run-time-values-to-tools/) — passer des dépendances et contextes de sécurité aux nœuds et outils.
* [Qdrant Payload Filtering](https://qdrant.tech/documentation/concepts/filtering/) — filtrage RBAC haute performance sur millions de vecteurs.
* Prochaine étape : **10-standardisation-outils-mcp** — exposer notre gestionnaire de tickets IT (tuto #7) et notre recherche RAG sécurisée (tuto #9) via le **Model Context Protocol (MCP)** avec propagation du jeton OAuth/Keycloak.