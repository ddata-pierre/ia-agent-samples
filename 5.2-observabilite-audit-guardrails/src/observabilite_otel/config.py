"""Configuration centralisée OpenTelemetry pour l'architecture multi-agents."""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="OTEL_IA_",
    )

    # Collecteur OTLP (Jaeger / Phoenix / OTel Collector)
    otlp_endpoint: str = Field(default="http://localhost:4318/v1/traces")
    otel_enabled: bool = Field(default=True)
    environment: str = Field(default="dev-local")

    # Gouvernance / RGPD : masquer le contenu des prompts en production
    capture_prompts: bool = Field(default=True, description="False en prod pour protéger les données RH/IT")

    # Services locaux (Tutos #1 et #10)
    ollama_base_url: str = Field(default="http://localhost:11434/v1")
    ollama_model: str = Field(default="qwen2.5:3b-instruct-q4_k_m")
    mcp_port: int = Field(default=8002)


settings = Settings()


