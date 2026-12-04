"""Configuration centralisée de l'Agent IT."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="AGENT_IT_",
    )

    # Ollama Local (réutilise le socle du tuto #1)
    ollama_base_url: str = Field(default="http://localhost:11434/v1")
    ollama_model: str = Field(default="qwen2.5:3b-instruct-q4_k_m")
    ollama_temperature: float = Field(default=0.1, description="Basse pour extraction fiable")
    ollama_timeout: int = Field(default=120, description="Timeout appel LLM (s)")

    # Bases de données locales
    tickets_db: str = Field(default="data/ticketing/tickets.db", description="Base métier ITSM")
    checkpoints_db: str = Field(default="data/ticketing/checkpoints.db", description="État dialogue")

    # Règles métier ticketing
    max_questions_tour: int = Field(default=5, description="Sécurité anti-boucle infinie")


settings = Settings()

Path(settings.tickets_db).parent.mkdir(parents=True, exist_ok=True)
Path(settings.checkpoints_db).parent.mkdir(parents=True, exist_ok=True)