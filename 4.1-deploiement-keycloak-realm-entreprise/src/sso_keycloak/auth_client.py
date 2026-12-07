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
