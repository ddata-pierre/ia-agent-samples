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