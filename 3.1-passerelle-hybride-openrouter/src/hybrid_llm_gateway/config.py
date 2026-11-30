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
            "nvidia/nemotron-3-ultra-550b-a55b:free",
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
