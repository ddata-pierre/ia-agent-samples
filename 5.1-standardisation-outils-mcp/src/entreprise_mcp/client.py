"""Client MCP asynchrone propageant le jeton d'authentification Keycloak."""

import json
from typing import Dict, Any, List
from mcp import ClientSession
from mcp.client.streamable_http import httpx2, streamable_http_client
from loguru import logger

from .config import settings


class EntrepriseMCPClient:
    """Encapsule la communication JSON-RPC MCP avec propagation du JWT utilisateur."""

    def __init__(self, server_url: str = None):
        self.server_url = server_url or settings.mcp_server_url

    def _client(self, bearer_token: str):
        """Ouvre un flux de transport Streamable HTTP propageant le Bearer Token."""
        headers = {"Authorization": f"Bearer {bearer_token}"}
        return streamable_http_client(
            self.server_url,
            http_client=httpx2.AsyncClient(headers=headers),
        )

    async def lister_outils(self, bearer_token: str) -> List[Dict[str, Any]]:
        """Découvre dynamiquement les outils exposés par le serveur MCP."""
        async with self._client(bearer_token) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                return [
                    {"name": t.name, "description": t.description, "schema": t.input_schema}
                    for t in tools_resp.tools
                ]

    async def appeler_outil(self, nom_outil: str, arguments: Dict[str, Any], bearer_token: str) -> Any:
        """Exécute un outil distant sur le serveur MCP en transmettant l'identité Keycloak."""
        async with self._client(bearer_token) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                logger.info(f"[MCP-CLIENT] Appel outil '{nom_outil}' avec args={arguments}")
                result = await session.call_tool(nom_outil, arguments=arguments)

                if result.is_error:
                    raise RuntimeError(f"Erreur outil MCP ({nom_outil}) : {result.content}")

                # Extraction du contenu texte/JSON retourné par le serveur MCP
                if result.content and hasattr(result.content[0], "text"):
                    texte = result.content[0].text
                    try:
                        return json.loads(texte)
                    except json.JSONDecodeError:
                        return texte
                return None