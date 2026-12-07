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
