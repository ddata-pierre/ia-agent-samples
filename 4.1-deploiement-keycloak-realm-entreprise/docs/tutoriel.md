# 4.1-deploiement-configuration-keycloak - Déploiement et Configuration de Keycloak (SSO Entreprise)

> **⚠️ DISCLAIMER** : Ce tutoriel est **pédagogique** — il vise à déployer un fournisseur d'identité (IdP) Open Source **Keycloak** en local avec Podman, configurer un *Realm* d'entreprise via API Admin et valider des jetons JWT (OIDC) côté Python. Ce n'est **PAS** une configuration prête pour la production.
>
> **Écarts prod vs tuto** :
> - Mode démarrage : `start-dev` avec base H2 embarquée → **prod : mode `start` avec base PostgreSQL dédiée, TLS/HTTPS obligatoire (reverse proxy Traefik/Nginx) et clustering**
> - Secrets : mots de passe et `client_secret` en clair dans `.env` → **prod : gestionnaire de secrets (HashiCorp Vault / OpenBao)**
> - Provisioning : script Python d'initialisation → **prod : Infrastructure-as-Code (Terraform provider Keycloak ou Keycloak Config CLI)**
> - Validation JWT : récupération JWKS basique → **prod : mise en cache JWKS avec rotation de clés et vérification stricte de l'audience (`aud`)**

> **Objectif** : déployer Keycloak localement dans un conteneur Podman, automatiser la création d'un Realm `entreprise-ia`, des rôles métier (`EMPLOYEE`, `RH_MEMBER`, `IT_SUPPORT`) et des utilisateurs de test, puis valider l'authentification OIDC/JWT en Python.
> **Durée** : ~20 min.
> **Prérequis** : Podman installé (comme au tuto #1), Python 3.11+, `uv venv .venv && source .venv/bin/activate && uv pip install -e ".[dev]"`.

---

## 1. Architecture SSO d'Entreprise pour nos Agents IA

Jusqu'ici (tutos #2 à #7), nos agents utilisaient un `user_id` passé en dur (`"jean.dupont"` ou `"demo_user"`). En entreprise, l'identité et les habilitations proviennent d'un **annuaire centralisé via OpenID Connect (OIDC)** :

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                      ARCHITECTURE AUTHENTIFICATION (OIDC)                     │
│                                                                               │
│   ┌──────────────┐   1. Login (user/pass)    ┌──────────────────────────────┐ │
│   │ UTILISATEUR  │ ────────────────────────► │      KEYCLOAK (Podman)       │ │
│   │ (CLI / UI)   │ ◄──────────────────────── │      localhost:8080          │ │
│   └──────┬───────┘   2. Access Token (JWT)   │      Realm: entreprise-ia    │ │
│          │                                   └──────────────┬───────────────┘ │
│          │ 3. Requête + Header: Bearer <JWT>                │                 │
│          ▼                                                  │ 4. Clés         │
│   ┌──────────────┐                                          │    publiques    │
│   │ ORCHESTRATEUR│ ─────────────────────────────────────────┘    (JWKS)       │
│   │  LANGGRAPH   │   Vérification signature RSA + extraction rôles :          │
│   │ (Tuto #6/7)  │   • sub: "alice.rh"                                        │
│   └──────┬───────┘   • roles: ["EMPLOYEE", "RH_MEMBER"]                       │
│          │                                                                    │
│          ├─────────────────────────────┬──────────────────────────────┐       │
│          ▼                             ▼                              ▼       │
│   ┌──────────────┐              ┌──────────────┐               ┌────────────┐ │
│   │  AGENT RH    │              │  AGENT IT    │               │  MÉMOIRE   │ │
│   │ (Filtre RAG  │              │ (Création    │               │ (Isolation │ │
│   │  par rôle)   │              │  ticket user)│               │  par sub)  │ │
│   └──────────────┘              └──────────────┘               └────────────┘ │
└───────────────────────────────────────────────────────────────────────────────┘
```

**Principes clés** :
- **Souveraineté & Standard** : Keycloak est 100% Open Source (Apache 2.0), auto-hébergeable et supporte OIDC/OAuth2.
- **Découplage** : Nos agents ne gèrent jamais de mots de passe ; ils vérifient uniquement la signature cryptographique du **JWT (JSON Web Token)** émis par Keycloak.
- **RBAC (Role-Based Access Control)** : Les rôles Keycloak (`RH_MEMBER`, `IT_SUPPORT`, `EMPLOYEE`) serviront au **tuto #9** à filtrer les documents confidentiels dans DuckDB/Qdrant.

---

## 2. Installation et Structure

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

**Structure** :
```
08-deploiement-configuration-keycloak/
├── src/
│   └── sso_keycloak/
│       ├── __init__.py
│       ├── config.py          # Configuration Pydantic (env_prefix SSO_)
│       ├── models.py          # Modèles Pydantic (UserClaims, RoleEntreprise, TokenResponse)
│       ├── provisioner.py     # Script d'auto-configuration Keycloak via API Admin REST
│       ├── auth_client.py     # Client OIDC (login, refresh, introspection)
│       ├── jwt_validator.py   # Validation cryptographique JWT via JWKS (sans appel réseau par req)
│       └── cli.py             # Demo interactive de connexion & décodage de droits
├── tests/
│   └── test_jwt_validator.py  # Tests validation JWT et extraction des rôles (mock JWKS)
├── pyproject.toml
└── docs/tutoriel.md
```

---

## 3. Démarrer Keycloak en Conteneur (Podman)

Dans la continuité du **tuto #1**, nous lançons Keycloak dans un conteneur isolé avec un volume persistant pour conserver notre configuration entre deux redémarrages.

```bash
# 1. Créer un volume nommé pour persister la base H2 de Keycloak
podman volume create keycloak-ia-data

# 2. Lancer Keycloak en mode développement sur le port 8080
podman run -d \
  --name keycloak-ia \
  -p 8080:8080 \
  -v keycloak-ia-data:/opt/keycloak/data \
  -e KC_BOOTSTRAP_ADMIN_USERNAME=admin \
  -e KC_BOOTSTRAP_ADMIN_PASSWORD=admin \
  quay.io/keycloak/keycloak:26.0 \
  start-dev
```

**Vérifier que le serveur est prêt** (le démarrage prend ~10-15 secondes sur CPU) :
```bash
podman logs -f keycloak-ia
# Attendre la ligne : "Listening on: http://0.0.0.0:8080"

# Vérifier le endpoint de découverte OIDC :
curl -s http://localhost:8080/realms/master/.well-known/openid-configuration | jq '.issuer'
# → "http://localhost:8080/realms/master"
```

> **Interface Web** : La console d'administration est accessible sur `http://localhost:8080/admin` (identifiants : `admin` / `admin`), mais nous allons tout automatiser en Python à l'étape 6 pour rendre le démonstrateur reproductible !

---

## 4. Configuration

**Fichier** : `src/sso_keycloak/config.py`

```python
"""Configuration centralisée Keycloak OIDC."""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="SSO_",
    )

    # Serveur Keycloak
    keycloak_url: str = Field(default="http://localhost:8080", description="URL racine Keycloak")
    realm_name: str = Field(default="entreprise-ia", description="Nom du Realm d'entreprise")

    # Admin (uniquement pour le script de provisioning)
    admin_username: str = Field(default="admin")
    admin_password: str = Field(default="admin")

    # Client applicatif (nos agents IA)
    client_id: str = Field(default="agents-ia-client")
    client_secret: str = Field(default="super-secret-demo-key-2026")

    @property
    def realm_url(self) -> str:
        return f"{self.keycloak_url}/realms/{self.realm_name}"

    @property
    def token_endpoint(self) -> str:
        return f"{self.realm_url}/protocol/openid-connect/token"

    @property
    def jwks_uri(self) -> str:
        return f"{self.realm_url}/protocol/openid-connect/certs"


settings = Settings()
```

---

## 5. Modèles Pydantic — Identité & Rôles d'Entreprise

Ces modèles remplaceront le simple `user_id: str` dans l'état partagé de notre graphe LangGraph (tuto #6) et de nos mémoires (tuto #4).

**Fichier** : `src/sso_keycloak/models.py`

```python
"""Modèles Pydantic représentant l'identité et les habilitations extraites du JWT."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class RoleEntreprise(str, Enum):
    """Rôles RBAC reconnus par le système d'agents."""
    EMPLOYEE = "EMPLOYEE"        # Accès standard (FAQ générale, création ticket IT)
    RH_MEMBER = "RH_MEMBER"      # Accès aux documents RH sensibles (grilles salaires, procédures internes)
    IT_SUPPORT = "IT_SUPPORT"    # Accès aux runbooks IT et gestion globale des tickets


class TokenResponse(BaseModel):
    """Réponse brute du endpoint OIDC /token."""
    access_token: str
    expires_in: int
    refresh_token: Optional[str] = None
    token_type: str = "Bearer"


class UserClaims(BaseModel):
    """Identité vérifiée de l'utilisateur extraite d'un jeton JWT valide."""
    sub: str = Field(..., description="Identifiant unique immuable Keycloak (clé de partition mémoire)")
    username: str = Field(..., description="preferred_username (ex: alice.rh)")
    email: Optional[str] = None
    nom_complet: Optional[str] = None
    service: Optional[str] = Field(None, description="Attribut personnalisé département")
    roles: List[RoleEntreprise] = Field(default_factory=list)

    def has_role(self, role: RoleEntreprise) -> bool:
        return role in self.roles

    def can_access_sensitive_rh(self) -> bool:
        return RoleEntreprise.RH_MEMBER in self.roles
```

---

## 6. Provisioning Automatisé — Realm, Rôles et Utilisateurs

Plutôt que de cliquer dans 15 menus de l'interface Keycloak, ce script utilise l'API Admin REST pour créer :
1. Le Realm `entreprise-ia`.
2. Le client OIDC `agents-ia-client` (avec *Direct Access Grants* activé pour permettre les tests en CLI).
3. Les 3 rôles : `EMPLOYEE`, `RH_MEMBER`, `IT_SUPPORT`.
4. Trois profils de test réalistes :
   - **`jean.dupont`** (mot de passe: `password123`) → Rôle `EMPLOYEE` (Service Marketing)
   - **`alice.martin`** (mot de passe: `password123`) → Rôles `EMPLOYEE`, `RH_MEMBER` (Service RH)
   - **`bob.tech`** (mot de passe: `password123`) → Rôles `EMPLOYEE`, `IT_SUPPORT` (Service IT)

**Fichier** : `src/sso_keycloak/provisioner.py`

```python
"""Script d'initialisation idempotent de Keycloak via son API Admin REST."""

import httpx
from loguru import logger
from .config import settings


UTILISATEURS_DEMO = [
    {
        "username": "jean.dupont",
        "email": "jean.dupont@entreprise.local",
        "firstName": "Jean",
        "lastName": "Dupont",
        "password": "password123",
        "roles": ["EMPLOYEE"],
    },
    {
        "username": "alice.martin",
        "email": "alice.martin@entreprise.local",
        "firstName": "Alice",
        "lastName": "Martin",
        "password": "password123",
        "roles": ["EMPLOYEE", "RH_MEMBER"],
    },
    {
        "username": "bob.tech",
        "email": "bob.tech@entreprise.local",
        "firstName": "Bob",
        "lastName": "Tech",
        "password": "password123",
        "roles": ["EMPLOYEE", "IT_SUPPORT"],
    },
]


class KeycloakProvisioner:
    """Configure automatiquement le Realm, le Client, les Rôles et les Utilisateurs."""

    def __init__(self):
        self.base_url = settings.keycloak_url
        self.realm = settings.realm_name

    async def _get_admin_token(self, client: httpx.AsyncClient) -> str:
        resp = await client.post(
            f"{self.base_url}/realms/master/protocol/openid-connect/token",
            data={
                "client_id": "admin-cli",
                "username": settings.admin_username,
                "password": settings.admin_password,
                "grant_type": "password",
            },
        )
        resp.raise_for_status()
        return resp.json()["access_token"]

    async def provisionner_tout(self):
        async with httpx.AsyncClient(timeout=15.0) as client:
            token = await self._get_admin_token(client)
            headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

            # 1. Créer le Realm s'il n'existe pas
            resp = await client.get(f"{self.base_url}/admin/realms/{self.realm}", headers=headers)
            if resp.status_code == 404:
                logger.info(f"Création du Realm '{self.realm}'...")
                r = await client.post(
                    f"{self.base_url}/admin/realms",
                    headers=headers,
                    json={"realm": self.realm, "enabled": True},
                )
                r.raise_for_status()
            else:
                logger.info(f"Realm '{self.realm}' déjà existant.")

            # 2. Créer les rôles du Realm
            for role_name in ["EMPLOYEE", "RH_MEMBER", "IT_SUPPORT"]:
                r = await client.post(
                    f"{self.base_url}/admin/realms/{self.realm}/roles",
                    headers=headers,
                    json={"name": role_name, "description": f"Rôle métier {role_name}"},
                )
                if r.status_code == 201:
                    logger.info(f"Rôle '{role_name}' créé.")

            # 3. Créer le Client OIDC pour nos agents
            r_clients = await client.get(
                f"{self.base_url}/admin/realms/{self.realm}/clients?clientId={settings.client_id}",
                headers=headers,
            )
            if not r_clients.json():
                logger.info(f"Création du Client OIDC '{settings.client_id}'...")
                r_create = await client.post(
                    f"{self.base_url}/admin/realms/{self.realm}/clients",
                    headers=headers,
                    json={
                        "clientId": settings.client_id,
                        "secret": settings.client_secret,
                        "enabled": True,
                        "publicClient": False,
                        "directAccessGrantsEnabled": True,  # Permet login CLI (Resource Owner Password)
                        "standardFlowEnabled": True,        # Permet login Web UI (Authorization Code)
                        "redirectUris": ["http://localhost:8501/*", "http://localhost:8000/*"],
                    },
                )
                r_create.raise_for_status()

            # 4. Créer les utilisateurs et assigner leurs rôles
            for user_def in UTILISATEURS_DEMO:
                await self._creer_utilisateur(client, headers, user_def)

        logger.success("Provisioning Keycloak terminé avec succès !")

    async def _creer_utilisateur(self, client: httpx.AsyncClient, headers: dict, user_def: dict):
        username = user_def["username"]
        r_search = await client.get(
            f"{self.base_url}/admin/realms/{self.realm}/users?username={username}",
            headers=headers,
        )
        users = r_search.json()

        if not users:
            r_user = await client.post(
                f"{self.base_url}/admin/realms/{self.realm}/users",
                headers=headers,
                json={
                    "username": username,
                    "email": user_def["email"],
                    "firstName": user_def["firstName"],
                    "lastName": user_def["lastName"],
                    "enabled": True,
                    "emailVerified": True,
                    "credentials": [{"type": "password", "value": user_def["password"], "temporary": False}],
                },
            )
            r_user.raise_for_status()
            # Récupérer l'ID généré
            r_search = await client.get(
                f"{self.base_url}/admin/realms/{self.realm}/users?username={username}",
                headers=headers,
            )
            user_id = r_search.json()[0]["id"]
            logger.info(f"Utilisateur '{username}' créé (id={user_id[:8]}...).")
        else:
            user_id = users[0]["id"]

        # Assigner les rôles Realm
        roles_payload = []
        for r_name in user_def["roles"]:
            r_role = await client.get(
                f"{self.base_url}/admin/realms/{self.realm}/roles/{r_name}",
                headers=headers,
            )
            if r_role.status_code == 200:
                roles_payload.append(r_role.json())

        if roles_payload:
            await client.post(
                f"{self.base_url}/admin/realms/{self.realm}/users/{user_id}/role-mappings/realm",
                headers=headers,
                json=roles_payload,
            )
```

---

## 7. Client OIDC & Validateur Cryptographique JWT

Dans une architecture d'agents sécurisée, **chaque brique** (Orchestrateur LangGraph, Agent RH, Serveur MCP) reçoit le `Bearer <JWT>` et le valide localement grâce aux clés publiques JWKS de Keycloak, **sans interroger Keycloak à chaque requête**.

**Fichier** : `src/sso_keycloak/auth_client.py`

```python
"""Client d'authentification OIDC pour obtenir un jeton auprès de Keycloak."""

import httpx
from .models import TokenResponse
from .config import settings


class KeycloakAuthClient:
    """Échange des identifiants contre un jeton JWT signé par Keycloak."""

    async def login_password(self, username: str, password: str) -> TokenResponse:
        """Flux Direct Access Grant (idéal pour tests CLI et scripts automatisés)."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                settings.token_endpoint,
                data={
                    "client_id": settings.client_id,
                    "client_secret": settings.client_secret,
                    "grant_type": "password",
                    "username": username,
                    "password": password,
                    "scope": "openid profile email",
                },
            )
            resp.raise_for_status()
            return TokenResponse.model_validate(resp.json())
```

**Fichier** : `src/sso_keycloak/jwt_validator.py`

```python
"""Validation cryptographique locale des jetons JWT émis par Keycloak."""

import jwt
from jwt import PyJWKClient
from loguru import logger

from .models import UserClaims, RoleEntreprise
from .config import settings


class JWTValidator:
    """Vérifie la signature RSA, l'expiration et extrait les rôles métier d'un JWT."""

    def __init__(self, jwks_uri: str = None, expected_issuer: str = None):
        self.jwks_uri = jwks_uri or settings.jwks_uri
        self.expected_issuer = expected_issuer or settings.realm_url
        # PyJWKClient gère automatiquement le téléchargement et la mise en cache des clés publiques
        self.jwks_client = PyJWKClient(self.jwks_uri, cache_keys=True)

    def valider_et_extraire(self, token: str) -> UserClaims:
        """Valide le JWT et retourne un objet UserClaims typé (lève jwt.PyJWTError si invalide)."""
        signing_key = self.jwks_client.get_signing_key_from_jwt(token)

        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            issuer=self.expected_issuer,
            options={"verify_aud": False},  # En prod : activer verify_aud avec audience dédiée
        )

        # Extraction des rôles depuis realm_access.roles
        raw_roles = payload.get("realm_access", {}).get("roles", [])
        roles_valides = []
        for r in raw_roles:
            try:
                roles_valides.append(RoleEntreprise(r))
            except ValueError:
                # Ignore les rôles internes par défaut de Keycloak (offline_access, uma_authorization...)
                continue

        claims = UserClaims(
            sub=payload["sub"],
            username=payload.get("preferred_username", "unknown"),
            email=payload.get("email"),
            nom_complet=payload.get("name"),
            roles=roles_valides,
        )

        logger.debug(f"[SSO] Jeton validé pour {claims.username} | Rôles: {[r.value for r in claims.roles]}")
        return claims
```

---

## 8. CLI Demo — Provisioning et Test d'Identités

**Fichier** : `src/sso_keycloak/cli.py`

```python
"""CLI de démonstration : provisioning Keycloak + test de connexion multi-profils."""

import asyncio
import sys
from loguru import logger

from .provisioner import KeycloakProvisioner
from .auth_client import KeycloakAuthClient
from .jwt_validator import JWTValidator


async def demo():
    print("\n=== SSO Entreprise Keycloak (Realm: entreprise-ia) ===")

    # 1. Provisioning automatique
    provisioner = KeycloakProvisioner()
    await provisioner.provisionner_tout()

    auth = KeycloakAuthClient()
    validator = JWTValidator()

    # 2. Test des 3 profils métier
    profils_test = [
        ("jean.dupont", "password123"),
        ("alice.martin", "password123"),
        ("bob.tech", "password123"),
    ]

    for username, pwd in profils_test:
        print(f"\n--- Connexion en tant que '{username}' ---")
        token_resp = await auth.login_password(username, pwd)
        claims = validator.valider_et_extraire(token_resp.access_token)

        print(f"  ✅ JWT Signature : VALIDE (RS256)")
        print(f"  🆔 Sub (Memory ID): {claims.sub}")
        print(f"  👤 Nom complet   : {claims.nom_complet} ({claims.email})")
        print(f"  🛡️  Rôles         : {[r.value for r in claims.roles]}")
        print(f"  🔒 Accès RAG RH  : {'AUTORISÉ' if claims.can_access_sensitive_rh() else 'RESTREINT (Employé)'}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())
```

---

## 9. Tests Unitaires — Validation JWT sans Serveur Keycloak

**Fichier** : `tests/test_jwt_validator.py`

```python
"""Tests unitaires du validateur JWT avec paire de clés RSA générée à la volée."""

import time
import pytest
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from unittest.mock import MagicMock

from sso_keycloak.jwt_validator import JWTValidator
from sso_keycloak.models import RoleEntreprise


@pytest.fixture
def rsa_keys():
    """Génère une paire de clés RSA éphémère pour signer des JWT de test."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    return private_key, public_key


def test_validation_jwt_valide(rsa_keys):
    private_key, public_key = rsa_keys
    issuer = "http://localhost:8080/realms/entreprise-ia"

    payload = {
        "sub": "user-uuid-1234",
        "iss": issuer,
        "iat": int(time.time()),
        "exp": int(time.time()) + 300,
        "preferred_username": "alice.martin",
        "email": "alice.martin@entreprise.local",
        "name": "Alice Martin",
        "realm_access": {
            "roles": ["default-roles-entreprise-ia", "EMPLOYEE", "RH_MEMBER"]
        },
    }
    token = jwt.encode(payload, private_key, algorithm="RS256")

    validator = JWTValidator(jwks_uri="http://fake/jwks", expected_issuer=issuer)
    mock_signing_key = MagicMock()
    mock_signing_key.key = public_key
    validator.jwks_client.get_signing_key_from_jwt = MagicMock(return_value=mock_signing_key)

    claims = validator.valider_et_extraire(token)

    assert claims.sub == "user-uuid-1234"
    assert claims.username == "alice.martin"
    assert RoleEntreprise.RH_MEMBER in claims.roles
    assert RoleEntreprise.EMPLOYEE in claims.roles
    assert claims.can_access_sensitive_rh() is True


def test_validation_jwt_expire(rsa_keys):
    private_key, public_key = rsa_keys
    issuer = "http://localhost:8080/realms/entreprise-ia"

    payload = {
        "sub": "user-uuid-1234",
        "iss": issuer,
        "iat": int(time.time()) - 600,
        "exp": int(time.time()) - 10,  # Expiré
    }
    token = jwt.encode(payload, private_key, algorithm="RS256")

    validator = JWTValidator(jwks_uri="http://fake/jwks", expected_issuer=issuer)
    mock_signing_key = MagicMock()
    mock_signing_key.key = public_key
    validator.jwks_client.get_signing_key_from_jwt = MagicMock(return_value=mock_signing_key)

    with pytest.raises(jwt.ExpiredSignatureError):
        validator.valider_et_extraire(token)
```

---

## 10. Configuration Projet — pyproject.toml

```toml
[project]
name = "sso-keycloak"
version = "0.1.0"
description = "Déploiement local Keycloak (Podman), provisioning OIDC et validation JWT pour agents IA"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "httpx>=0.27",
    "pyjwt[crypto]>=2.8",
    "pydantic>=2.7",
    "pydantic-settings>=2.3",
    "loguru>=0.7",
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
# 1. Démarrer le conteneur Keycloak (étape 3) et attendre ~15s
podman ps | grep keycloak-ia

# 2. Installer les dépendances
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# 3. Lancer les tests unitaires (sans serveur requis)
pytest tests/ -v

# 4. Provisionner le Realm et tester l'authentification des 3 utilisateurs
python -m sso_keycloak.cli
```

**Sortie attendue** :
```
=== SSO Entreprise Keycloak (Realm: entreprise-ia) ===
2026-11-15 12:15:01 | INFO     | Création du Realm 'entreprise-ia'...
2026-11-15 12:15:02 | INFO     | Rôle 'EMPLOYEE' créé.
2026-11-15 12:15:02 | INFO     | Rôle 'RH_MEMBER' créé.
2026-11-15 12:15:02 | INFO     | Rôle 'IT_SUPPORT' créé.
2026-11-15 12:15:03 | SUCCESS  | Provisioning Keycloak terminé avec succès !

--- Connexion en tant que 'jean.dupont' ---
  ✅ JWT Signature : VALIDE (RS256)
  🆔 Sub (Memory ID): 8f91c2a4-41d2-4b88-9c10-112233445566
  👤 Nom complet   : Jean Dupont (jean.dupont@entreprise.local)
  🛡️  Rôles         : ['EMPLOYEE']
  🔒 Accès RAG RH  : RESTREINT (Employé)

--- Connexion en tant que 'alice.martin' ---
  ✅ JWT Signature : VALIDE (RS256)
  🆔 Sub (Memory ID): 3a77b9e1-90c4-4e12-8b45-998877665544
  👤 Nom complet   : Alice Martin (alice.martin@entreprise.local)
  🛡️  Rôles         : ['EMPLOYEE', 'RH_MEMBER']
  🔒 Accès RAG RH  : AUTORISÉ
```

---

## 12. Pièges et limites — Soyons honnêtes

| Piège | Réalité |
|-------|---------|
| « `start-dev` = prêt pour la production » | Non. `start-dev` désactive le HTTPS strict et utilise une base H2 en mémoire/fichier local non adaptée à la haute disponibilité. En production, basculer sur `kc.sh start` + PostgreSQL. |
| « Passer le nom d'utilisateur (`jean.dupont`) comme `user_id` » | Mauvaise pratique. Un utilisateur peut changer de nom ou d'email. Utilisez toujours le claim **`sub`** (UUID immuable Keycloak) comme clé de partitionnement dans vos bases SQLite/Vector DB. |
| « Appeler l'endpoint `/userinfo` de Keycloak à chaque message » | Goulet d'étranglement inutile. Le JWT est auto-porteur : validez sa signature localement via `PyJWKClient` (mise en cache des clés publiques). |
| « `verify_aud: False` dans PyJWT » | Acceptable en démonstration locale. En production, configurez un *Protocol Mapper* d'audience dans Keycloak et activez `verify_aud=True` pour empêcher qu'un jeton émis pour une autre application soit accepté par vos agents. |

---

## 13. Aller plus loin

- [Keycloak Server Administration Guide](https://www.keycloak.org/docs/latest/server_admin/) — Realms, Clients, Mappers.
- [PyJWT Documentation](https://pyjwt.readthedocs.io/en/stable/) — Validation RS256 et gestion JWKS.
- Prochaine étape : **09-securisation-rag-propagation-identite** — propager le jeton JWT Keycloak dans le graphe LangGraph (tuto #6) et filtrer dynamiquement les chunks RH dans DuckDB/Qdrant (tuto #3) selon les rôles de l'utilisateur connecté.