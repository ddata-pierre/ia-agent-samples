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