# 5.1-standardisation-outils-mcp - Standardisation des Outils avec le Model Context Protocol (MCP)

> **⚠️ DISCLAIMER** : Ce tutoriel est **pédagogique** — il vise à implémenter un serveur **MCP (Model Context Protocol)** en Python (`FastMCP`) exposant nos outils métier (création de tickets IT et recherche RAG sécurisée) et un client MCP capable de propager le jeton d'identité Keycloak. Ce n'est **PAS** une passerelle MCP prête pour la production.
>
> **Écarts prod vs tuto** :
>
> * Transport MCP : `stdio` (processus enfant local) et `Streamable HTTP` local sans TLS → **prod : `Streamable HTTP` derrière un Reverse Proxy HTTPS (Traefik/Nginx) avec mTLS entre l'orchestrateur et les serveurs MCP**
>
> * Propagation OAuth/JWT : passage du jeton dans les métadonnées/headers HTTP → **prod : implémentation complète de la spécification MCP Authorization (OAuth 2.1 + PKCE + Resource Indicators RFC 8707)**
>
> * Découverte d'outils : connexion statique à 1 serveur local → **prod : registre centralisé d'outils MCP avec gouvernance et validation des schémas**
>
> * Audit : logs console `loguru` → **prod : traces OpenTelemetry corrélées (tuto #11) entre l'agent appelant et le serveur MCP exécutant l'outil**

> **Objectif** : découpler nos agents IA de la logique d'accès aux bases de données (SQLite IT du tuto #7 et DuckDB RH du tuto #9) en exposant ces capacités sous forme d'outils standardisés via le **Model Context Protocol (MCP)**, tout en maintenant la vérification cryptographique du jeton Keycloak.
> **Durée** : ~25 min.
> **Prérequis** : Tutos #7, #8 et #9 fonctionnels, Python 3.11+, `uv venv .venv && source .venv/bin/activate && uv pip install -e ".[dev]"`.

## 1. Architecture MCP — Découpler les Agents des Outils Métier

Dans les tutos #7 et #9, nos nœuds LangGraph importaient directement `TicketRepository` (SQLite) et `SecureRHVectorStore` (DuckDB). Si demain nous voulons brancher un client desktop (Claude Desktop, Cursor, LibreChat) ou remplacer SQLite par ServiceNow, il faut tout réécrire.

Le **Model Context Protocol (MCP)** agit comme un « port USB-C pour l'IA » :

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                     ARCHITECTURE DÉCOUPLÉE VIA MCP                              │
│                                                                                 │
│   ┌───────────────────────────────┐                                             │
│   │  ORCHESTRATEUR / AGENT        │                                             │
│   │  (LangGraph / Pydantic AI)    │                                             │
│   │  • Détient le JWT Keycloak    │                                             │
│   └───────────────┬───────────────┘                                             │
│                   │                                                             │
│                   │ Protocole MCP (JSON-RPC 2.0 sur Streamable HTTP / stdio)    │
│                   │ + Header Authorization: Bearer <JWT_KEYCLOAK>               │
│                   ▼                                                             │
│   ┌───────────────────────────────────────────────────────────────────────────┐ │
│   │                    SERVEUR MCP ENTREPRISE (FastMCP)                       │ │
│   │                    http://localhost:8001/mcp                              │ │
│   │                                                                           │ │
│   │  ┌─────────────────────────────────────────────────────────────────────┐  │ │
│   │  │  MIDDLEWARE AUTHENTIFICATION MCP (Validation RS256 JWKS Keycloak)   │  │ │
│   │  │  → Vérifie le JWT à chaque appel d'outil (tools/call)               │  │ │
│   │  └──────────────────┬──────────────────────────────┬───────────────────┘  │ │
│   │                     │                              │                      │ │
│   │                     ▼                              ▼                      │ │
│   │  ┌─────────────────────────────────┐  ┌────────────────────────────────┐  │ │
│   │  │  TOOL: `rechercher_docs_rh`     │  │  TOOL: `creer_ticket_it`       │  │ │
│   │  │  • Lit claims.roles             │  │  • Lit claims.sub / username   │  │ │
│   │  │  • Filtre DuckDB (RBAC)         │  │  • Insère dans SQLite ITSM     │  │ │
│   │  └─────────────────────────────────┘  └────────────────────────────────┘  │ │
│   └───────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘
```

**Principes clés** :

* **Zéro couplage SQL dans l'Agent** : L'agent découvre dynamiquement les outils disponibles (`tools/list`) et leurs schémas JSON dérivés des docstrings et types Pydantic.
* **Sécurité Zero-Trust côté Serveur MCP** : Le serveur MCP ne fait **jamais** confiance à un `user_id` passé en argument par le LLM (un LLM peut halluciner ou être manipulé pour demander les tickets d'un collègue). Il extrait l'identité uniquement depuis le jeton JWT vérifié dans le contexte de requête.
* **Réutilisabilité totale** : Le même serveur MCP peut être consommé par notre graphe LangGraph (tuto #6), par un agent Pydantic AI (tuto #2) ou par un IDE.

## 2. Installation et Structure

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

**Structure** :

```
10-standardisation-outils-mcp/
├── src/
│   └── entreprise_mcp/
│       ├── __init__.py
│       ├── config.py          # Configuration Pydantic (env_prefix MCP_)
│       ├── auth.py            # Validation JWT Keycloak & contexte de sécurité MCP
│       ├── backends.py        # Accès DuckDB (RH RBAC) et SQLite (Tickets IT)
│       ├── server.py          # Serveur FastMCP exposant les Tools et Resources
│       ├── client.py          # Client MCP asynchrone avec injection du Bearer Token
│       └── cli.py             # Demo bout-en-bout (Serveur HTTP + Client Jean vs Alice)
├── tests/
│   └── test_mcp_tools.py      # Tests unitaires des outils MCP et de la sécurité JWT
├── pyproject.toml
└── docs/tutoriel.md
```

## 3. Configuration

**Fichier** : `src/entreprise_mcp/config.py`

```python
"""Configuration centralisée du serveur et client MCP d'entreprise."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="MCP_",
    )

    # Serveur MCP HTTP
    mcp_host: str = Field(default="127.0.0.1")
    mcp_port: int = Field(default=8001)

    # Keycloak (Tuto #8)
    keycloak_url: str = Field(default="http://localhost:8080")
    realm_name: str = Field(default="entreprise-ia")
    client_id: str = Field(default="agents-ia-client")
    client_secret: str = Field(default="super-secret-demo-key-2026")

    # Bases locales (Tutos #7 et #9)
    tickets_db: str = Field(default="data/mcp/tickets.db")
    rag_duckdb_path: str = Field(default="data/mcp/docs_rh.duckdb")

    @property
    def mcp_server_url(self) -> str:
        return f"http://{self.mcp_host}:{self.mcp_port}/mcp"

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

Path(settings.tickets_db).parent.mkdir(parents=True, exist_ok=True)
Path(settings.rag_duckdb_path).parent.mkdir(parents=True, exist_ok=True)
```

## 4. Couche Sécurité MCP — Validation JWT à Chaque Appel d'Outil

Lorsqu'un agent appelle un outil via HTTP (`Streamable HTTP`), il transmet le jeton Keycloak dans l'en-tête HTTP `Authorization: Bearer <token>`. Nous créons un validateur qui transforme cet en-tête en objet `UserClaims` de confiance.

**Fichier** : `src/entreprise_mcp/auth.py`

```python
"""Validation JWT Keycloak pour les requêtes entrantes du serveur MCP."""

from typing import List
import jwt
from jwt import PyJWKClient
from pydantic import BaseModel, Field
from loguru import logger

from .config import settings


class UserClaims(BaseModel):
    """Identité cryptographiquement vérifiée côté serveur MCP."""
    sub: str
    username: str
    roles: List[str] = Field(default_factory=list)


class MCPTokenVerifier:
    """Vérifie le Bearer Token transmis dans les en-têtes MCP."""

    def __init__(self, jwks_uri: str = None, issuer: str = None):
        self.jwks_uri = jwks_uri or settings.jwks_uri
        self.issuer = issuer or settings.realm_url
        self.jwks_client = PyJWKClient(self.jwks_uri, cache_keys=True)

    def verifier_header_auth(self, auth_header: str | None) -> UserClaims:
        """Extrait et valide le JWT depuis l'en-tête Authorization."""
        if not auth_header or not auth_header.startswith("Bearer "):
            raise PermissionError("En-tête 'Authorization: Bearer <JWT>' requis pour appeler cet outil MCP.")

        token = auth_header.removeprefix("Bearer ").strip()
        try:
            signing_key = self.jwks_client.get_signing_key_from_jwt(token)
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                issuer=self.issuer,
                options={"verify_aud": False},
            )
        except jwt.PyJWTError as e:
            raise PermissionError(f"Jeton JWT rejeté par le serveur MCP : {e}")

        roles = payload.get("realm_access", {}).get("roles", [])
        claims = UserClaims(
            sub=payload["sub"],
            username=payload.get("preferred_username", "inconnu"),
            roles=roles,
        )
        logger.debug(f"[MCP-AUTH] Appel autorisé pour {claims.username} (roles={claims.roles})")
        return claims
```

## 5. Backends Métier — Encapsulation DuckDB & SQLite

Nous isolons la logique métier pure dans `backends.py`. Remarquez que toutes les méthodes exigent un objet `UserClaims` vérifié : aucun paramètre `user_id` libre n'est exposé.

**Fichier** : `src/entreprise_mcp/backends.py`

```python
"""Backends métier encapsulés derrière le serveur MCP (RAG RH + Ticketing IT)."""

from datetime import datetime
from typing import List, Dict, Any
from uuid import uuid4
import aiosqlite
import duckdb
from loguru import logger

from .auth import UserClaims
from .config import settings


CORPUS_RH_DEMO = [
    (
        "doc_tt_01",
        "charte_teletravail_2026.pdf",
        ["EMPLOYEE", "RH_MEMBER"],
        "Télétravail : 2 jours par semaine autorisés après 3 mois d'ancienneté. Indemnité : 2,70€/jour.",
    ),
    (
        "doc_sal_01",
        "grille_salaires_direction_2026.pdf",
        ["RH_MEMBER"],
        "CONFIDENTIEL RH : Grilles 2026 — Junior: 48k€, Senior: 65k€, Directeur: 95k€-120k€.",
    ),
]


class EntrepriseBackends:
    """Façade d'accès aux données d'entreprise pilotée par les UserClaims."""

    def __init__(self, tickets_db: str = None, rag_db: str = None):
        self.tickets_db = tickets_db or settings.tickets_db
        self.rag_db = rag_db or settings.rag_duckdb_path
        self._init_duckdb()

    def _init_duckdb(self):
        with duckdb.connect(self.rag_db) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS chunks_rh (
                    chunk_id VARCHAR PRIMARY KEY,
                    source VARCHAR,
                    allowed_roles VARCHAR[],
                    contenu VARCHAR
                )
            """)
            if con.execute("SELECT COUNT(*) FROM chunks_rh").fetchone()[0] == 0:
                for row in CORPUS_RH_DEMO:
                    con.execute("INSERT INTO chunks_rh VALUES (?, ?, ?, ?)", list(row))

    def rechercher_documents_rh(self, question: str, claims: UserClaims) -> List[Dict[str, str]]:
        """Recherche documentaire RH avec pré-filtrage strict sur claims.roles."""
        if not claims.roles:
            return []

        with duckdb.connect(self.rag_db) as con:
            rows = con.execute(
                """
                SELECT source, contenu
                FROM chunks_rh
                WHERE list_has_any(allowed_roles, ?)
                """,
                [claims.roles],
            ).fetchall()

        mots = {m.lower().strip("?.,!") for m in question.split() if len(m) > 3}
        resultats = []
        for source, contenu in rows:
            if not mots or any(m in contenu.lower() for m in mots):
                resultats.append({"source": source, "contenu": contenu})

        logger.info(f"[MCP-BACKEND:RAG] User={claims.username} | Docs retournés={len(resultats)}")
        return resultats

    async def creer_ticket_it(
        self,
        categorie: str,
        urgence: str,
        equipement: str,
        localisation: str,
        resume: str,
        claims: UserClaims,
    ) -> Dict[str, Any]:
        """Crée un ticket IT attribué de manière immuable à claims.sub."""
        ticket_id = f"INC-{uuid4().hex[:6].upper()}"
        cree_le = datetime.now().isoformat()

        async with aiosqlite.connect(self.tickets_db) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    user_sub TEXT NOT NULL,
                    username TEXT NOT NULL,
                    categorie TEXT NOT NULL,
                    urgence TEXT NOT NULL,
                    equipement TEXT NOT NULL,
                    localisation TEXT NOT NULL,
                    resume TEXT NOT NULL,
                    cree_le TEXT NOT NULL
                )
            """)
            await db.execute(
                "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ticket_id, claims.sub, claims.username, categorie, urgence, equipement, localisation, resume, cree_le),
            )
            await db.commit()

        logger.info(f"[MCP-BACKEND:IT] Ticket {ticket_id} créé par {claims.username} (sub={claims.sub[:8]}...)")
        return {
            "ticket_id": ticket_id,
            "demandeur": claims.username,
            "categorie": categorie,
            "urgence": urgence,
            "equipement": equipement,
            "localisation": localisation,
            "statut": "OUVERT",
        }

    async def lister_mes_tickets(self, claims: UserClaims) -> List[Dict[str, Any]]:
        """Liste uniquement les tickets appartenant à l'utilisateur authentifié (claims.sub)."""
        async with aiosqlite.connect(self.tickets_db) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    user_sub TEXT NOT NULL,
                    username TEXT NOT NULL,
                    categorie TEXT NOT NULL,
                    urgence TEXT NOT NULL,
                    equipement TEXT NOT NULL,
                    localisation TEXT NOT NULL,
                    resume TEXT NOT NULL,
                    cree_le TEXT NOT NULL
                )
            """)
            async with db.execute(
                "SELECT ticket_id, categorie, urgence, resume, cree_le FROM tickets WHERE user_sub = ?",
                (claims.sub,),
            ) as cursor:
                rows = await cursor.fetchall()
                return [
                    {"ticket_id": r[0], "categorie": r[1], "urgence": r[2], "resume": r[3], "cree_le": r[4]}
                    for r in rows
                ]
```

## 6. Serveur FastMCP — Exposition des Outils et Ressources

Le SDK officiel `mcp` (`FastMCP`) génère automatiquement le contrat d'interface MCP à partir des annotations de type Python et des docstrings. L'objet `ctx: Context` permet d'accéder aux en-têtes HTTP de la requête entrante (`ctx.request_context.request.headers`) pour valider le jeton JWT.

**Fichier** : `src/entreprise_mcp/server.py`

```python
"""Serveur MCP d'entreprise exposant les outils RH et IT sécurisés par Keycloak."""

from typing import Literal, List, Dict, Any
from mcp.server.fastmcp import FastMCP, Context
from loguru import logger

from .auth import MCPTokenVerifier, UserClaims
from .backends import EntrepriseBackends
from .config import settings


# Initialisation du serveur MCP
mcp = FastMCP(
    name="Entreprise-IA-Tools",
    instructions="Serveur d'outils métier d'entreprise (Support IT et Base de connaissances RH).",
    host=settings.mcp_host,
    port=settings.mcp_port,
)

verifier = MCPTokenVerifier()
backends = EntrepriseBackends()


def _authentifier_requete(ctx: Context) -> UserClaims:
    """Extrait l'en-tête Authorization de la requête MCP HTTP et valide le JWT."""
    request = getattr(ctx.request_context, "request", None)
    auth_header = request.headers.get("authorization") if request else None
    return verifier.verifier_header_auth(auth_header)


@mcp.tool()
def rechercher_base_rh(question: str, ctx: Context) -> List[Dict[str, str]]:
    """Recherche des informations dans la documentation officielle des Ressources Humaines.
    Les résultats sont automatiquement filtrés selon les habilitations Keycloak de l'utilisateur.
    """
    claims = _authentifier_requete(ctx)
    return backends.rechercher_documents_rh(question=question, claims=claims)


@mcp.tool()
async def creer_incident_it(
    categorie: Literal["RESEAU", "MATERIEL", "LOGICIEL", "ACCES", "AUTRE"],
    urgence: Literal["FAIBLE", "MOYENNE", "ELEVEE"],
    equipement: str,
    localisation: str,
    resume: str,
    ctx: Context,
) -> Dict[str, Any]:
    """Crée un ticket d'incident auprès du support informatique (ITSM).
    À appeler uniquement après confirmation explicite de l'utilisateur.
    """
    claims = _authentifier_requete(ctx)
    return await backends.creer_ticket_it(
        categorie=categorie,
        urgence=urgence,
        equipement=equipement,
        localisation=localisation,
        resume=resume,
        claims=claims,
    )


@mcp.tool()
async def consulter_mes_tickets_it(ctx: Context) -> List[Dict[str, Any]]:
    """Retourne la liste des tickets IT ouverts par l'utilisateur actuellement connecté."""
    claims = _authentifier_requete(ctx)
    return await backends.lister_mes_tickets(claims=claims)


@mcp.resource("entreprise://catalogue/sla-it")
def ressource_sla_it() -> str:
    """Documentation statique des délais de prise en charge (SLA) du support IT."""
    return (
        "SLA Support IT Entreprise :\n"
        "- Urgence ELEVEE (bloquant) : Prise en charge sous 1h ouvrée.\n"
        "- Urgence MOYENNE : Prise en charge sous 4h ouvrées.\n"
        "- Urgence FAIBLE : Prise en charge sous 24h ouvrées."
    )


if __name__ == "__main__":
    logger.info(f"Démarrage du serveur MCP sur {settings.mcp_server_url} (Streamable HTTP)...")
    mcp.run(transport="streamable-http")
```

## 7. Client MCP Asynchrone — Découverte et Appel avec Jeton OAuth

Côté orchestrateur (LangGraph ou Pydantic AI), le client se connecte au serveur MCP via `streamablehttp_client` en injectant le jeton `Bearer` dans les `headers`.

**Fichier** : `src/entreprise_mcp/client.py`

```python
"""Client MCP asynchrone propageant le jeton d'authentification Keycloak."""

import json
from typing import Dict, Any, List
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from loguru import logger

from .config import settings


class EntrepriseMCPClient:
    """Encapsule la communication JSON-RPC MCP avec propagation du JWT utilisateur."""

    def __init__(self, server_url: str = None):
        self.server_url = server_url or settings.mcp_server_url

    async def lister_outils(self, bearer_token: str) -> List[Dict[str, Any]]:
        """Découvre dynamiquement les outils exposés par le serveur MCP."""
        headers = {"Authorization": f"Bearer {bearer_token}"}
        async with streamablehttp_client(self.server_url, headers=headers) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                return [
                    {"name": t.name, "description": t.description, "schema": t.inputSchema}
                    for t in tools_resp.tools
                ]

    async def appeler_outil(self, nom_outil: str, arguments: Dict[str, Any], bearer_token: str) -> Any:
        """Exécute un outil distant sur le serveur MCP en transmettant l'identité Keycloak."""
        headers = {"Authorization": f"Bearer {bearer_token}"}
        async with streamablehttp_client(self.server_url, headers=headers) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                logger.info(f"[MCP-CLIENT] Appel outil '{nom_outil}' avec args={arguments}")
                result = await session.call_tool(nom_outil, arguments=arguments)

                if result.isError:
                    raise RuntimeError(f"Erreur outil MCP ({nom_outil}) : {result.content}")

                # Extraction du contenu texte/JSON retourné par FastMCP
                if result.content and hasattr(result.content[0], "text"):
                    texte = result.content[0].text
                    try:
                        return json.loads(texte)
                    except json.JSONDecodeError:
                        return texte
                return None
```

## 8. CLI Demo — Découverte d'Outils et Exécution Sécurisée

**Fichier** : `src/entreprise_mcp/cli.py`

```python
"""Démonstration complète : Client MCP interrogeant le serveur FastMCP avec jetons Keycloak."""

import asyncio
import sys
import httpx
from loguru import logger

from .client import EntrepriseMCPClient
from .config import settings


async def login_keycloak(username: str, password: str) -> str:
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
    client = EntrepriseMCPClient()

    print("\n=== Démonstration Model Context Protocol (MCP) + Keycloak ===")

    # 1. Connexion en tant qu'employé standard (Jean Dupont)
    token_jean = await login_keycloak("jean.dupont", "password123")

    print("\n1️⃣  Découverte dynamique des outils MCP (tools/list) :")
    outils = await client.lister_outils(token_jean)
    for o in outils:
        print(f"   🔧 {o['name']} : {o['description'].splitlines()[0]}")

    print("\n2️⃣  Jean Dupont (EMPLOYEE) crée un ticket IT via MCP :")
    ticket = await client.appeler_outil(
        "creer_incident_it",
        {
            "categorie": "RESEAU",
            "urgence": "ELEVEE",
            "equipement": "Client VPN",
            "localisation": "Télétravail",
            "resume": "Impossible de joindre le serveur interne via VPN",
        },
        bearer_token=token_jean,
    )
    print(f"   ✅ Résultat MCP : {ticket}")

    print("\n3️⃣  Jean Dupont tente d'interroger la grille des salaires via MCP :")
    docs_jean = await client.appeler_outil(
        "rechercher_base_rh",
        {"question": "grille salaires Senior Directeur"},
        bearer_token=token_jean,
    )
    print(f"   🛡️  Documents retournés à Jean : {docs_jean} (Accès bloqué par RBAC)")

    # 4. Connexion en tant que membre RH (Alice Martin)
    token_alice = await login_keycloak("alice.martin", "password123")
    print("\n4️⃣  Alice Martin (RH_MEMBER) interroge la même grille via le même outil MCP :")
    docs_alice = await client.appeler_outil(
        "rechercher_base_rh",
        {"question": "grille salaires Senior Directeur"},
        bearer_token=token_alice,
    )
    print(f"   🔓 Documents retournés à Alice : {docs_alice}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())
```

## 9. Tests Unitaires — Outils MCP et Sécurité JWT

**Fichier** : `tests/test_mcp_tools.py`

```python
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
    ctx.request_context.request.headers = {"authorization": "Bearer fake-valid-token"}
    mcp_server.verifier.verifier_header_auth = MagicMock(return_value=claims)
    return ctx


@pytest.mark.asyncio
async def test_mcp_tool_creer_et_lister_tickets(isolated_backends):
    jean = UserClaims(sub="sub-jean-001", username="jean.dupont", roles=["EMPLOYEE"])
    ctx_jean = _mock_context_with_user(jean)

    # Création ticket via la fonction outil MCP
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

    # Vérification isolation : Alice ne voit pas les tickets de Jean
    alice = UserClaims(sub="sub-alice-002", username="alice.martin", roles=["EMPLOYEE", "RH_MEMBER"])
    ctx_alice = _mock_context_with_user(alice)
    tickets_alice = await mcp_server.consulter_mes_tickets_it(ctx=ctx_alice)
    assert tickets_alice == []

    # Jean voit bien son ticket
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
```

## 10. Configuration Projet — pyproject.toml

```toml
[project]
name = "entreprise-mcp"
version = "0.1.0"
description = "Serveur et client Model Context Protocol (MCP) avec propagation JWT Keycloak"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "mcp[cli]>=1.6",
    "pyjwt[crypto]>=2.8",
    "httpx>=0.27",
    "pydantic>=2.7",
    "pydantic-settings>=2.3",
    "loguru>=0.7",
    "aiosqlite>=0.19",
    "duckdb>=1.0",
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

## 11. Exécution

```bash
# 1. Vérifier que Keycloak est démarré et provisionné (tuto #8)
podman ps | grep keycloak-ia

# 2. Installer les dépendances
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# 3. Lancer les tests unitaires (isolés)
pytest tests/ -v

# 4. Terminal 1 : Démarrer le serveur MCP en mode Streamable HTTP
python -m entreprise_mcp.server

# 5. Terminal 2 : Exécuter le client MCP de démonstration
python -m entreprise_mcp.cli
```

**Sortie attendue (Terminal 2)** :

```
=== Démonstration Model Context Protocol (MCP) + Keycloak ===

1️⃣  Découverte dynamique des outils MCP (tools/list) :
   🔧 rechercher_base_rh : Recherche des informations dans la documentation officielle des Ressources Humaines.
   🔧 creer_incident_it : Crée un ticket d'incident auprès du support informatique (ITSM).
   🔧 consulter_mes_tickets_it : Retourne la liste des tickets IT ouverts par l'utilisateur actuellement connecté.

2️⃣  Jean Dupont (EMPLOYEE) crée un ticket IT via MCP :
   ✅ Résultat MCP : {'ticket_id': 'INC-3F9B10', 'demandeur': 'jean.dupont', 'categorie': 'RESEAU', 'urgence': 'ELEVEE', 'equipement': 'Client VPN', 'localisation': 'Télétravail', 'statut': 'OUVERT'}

3️⃣  Jean Dupont tente d'interroger la grille des salaires via MCP :
   🛡️  Documents retournés à Jean : [] (Accès bloqué par RBAC)

4️⃣  Alice Martin (RH_MEMBER) interroge la même grille via le même outil MCP :
   🔓 Documents retournés à Alice : [{'source': 'grille_salaires_direction_2026.pdf', 'contenu': 'CONFIDENTIEL RH : Grilles 2026 — Junior: 48k€, Senior: 65k€, Directeur: 95k€-120k€.'}]
```

## 12. Pièges et limites — Soyons honnêtes

| Piège | Réalité |
| ----- | ----- |
| « Passer `user_id` en argument de la fonction `@mcp.tool()` » | **Faille critique (Confused Deputy).** Tout paramètre d'une fonction `@mcp.tool()` est rempli par le LLM. Un utilisateur pourrait dire *"Crée un ticket au nom du PDG"*. L'identité doit toujours provenir de l'en-tête HTTP `Authorization` validé cryptographiquement. |
| « Utiliser le transport `stdio` en architecture multi-utilisateurs » | `stdio` est parfait pour un outil local mono-utilisateur (ex: Claude Desktop sur un poste). Dès qu'un orchestrateur central sert plusieurs employés, utilisez impérativement `streamable-http` pour propager les jetons OAuth par requête. |
| « Multiplier les outils MCP à l'infini (> 30 outils) » | Sur un SLM local (`qwen2.5:3b`), injecter 40 schémas JSON d'outils sature la fenêtre de contexte et dégrade le choix d'outil (*tool calling*). Limitez-vous à 5–10 outils ciblés par agent spécialisé. |
| « Oublier de gérer les erreurs métier dans les outils MCP » | Si un outil lève une exception Python brute non maîtrisée, le LLM reçoit un message technique obscur. Retournez des messages explicites et actionnables pour guider l'agent. |

## 13. Aller plus loin

* [Model Context Protocol Specification](https://modelcontextprotocol.io/specification/) — Tools, Resources, Prompts et Authorization.
* [LangChain MCP Adapters](https://github.com/langchain-ai/langchain-mcp-adapters) — convertir automatiquement les outils d'un serveur `FastMCP` en outils natifs pour un graphe LangGraph.
* Prochaine étape : **11-observabilite-traces-opentelemetry** — instrumenter l'ensemble de la chaîne (Routeur OpenRouter → LangGraph → Ollama local → Serveur MCP) avec OpenTelemetry et Jaeger/Phoenix pour mesurer les latences, tokens et taux d'erreur en production.