"""Configuration orchestration LangGraph."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="ORCHESTRATOR_",
    )

    # OpenRouter (Routeur)
    openrouter_api_key: str = Field(default="", description="Clé API OpenRouter")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")
    router_model: str = Field(default="nvidia/nemotron-3-ultra-550b-a55b:free")
    router_temperature: float = Field(default=0.1)

    # Ollama Local (Agents RH/IT)
    ollama_base_url: str = Field(default="http://localhost:11434/v1")
    ollama_model: str = Field(default="qwen2.5:3b-instruct-q4_k_m")
    ollama_temperature: float = Field(default=0.3)
    ollama_timeout: int = Field(default=300, description="Timeout appel LLM Ollama (s)")

    # RAG RH (Tuto #3)
    rag_vector_db_backend: str = Field(default="duckdb")
    rag_top_k: int = Field(default=5)

    # Mémoire (Tuto #4)
    memory_sessions_db: str = Field(default="data/memory/sessions.db")
    memory_users_db: str = Field(default="data/memory/memory.db")

    # Checkpoints LangGraph
    checkpoints_db: str = Field(default="data/checkpoints/langgraph.db")

    # Human-in-the-loop
    hitl_enabled: bool = Field(default=True, description="Activer interruption validation")


settings = Settings()

Path(settings.checkpoints_db).parent.mkdir(parents=True, exist_ok=True)
