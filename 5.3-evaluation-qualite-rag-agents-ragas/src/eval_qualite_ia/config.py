"""Configuration centralisée du framework d'évaluation qualité IA."""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="EVAL_IA_",
    )

    # Modèle sous test (SUT - Tuto #1)
    sut_base_url: str = Field(default="http://localhost:11434/v1")
    sut_model: str = Field(default="qwen2.5:3b-instruct-q4_k_m")

    # Modèle Juge (peut pointer vers OpenRouter ou un modèle local plus large)
    judge_base_url: str = Field(default="http://localhost:11434/v1")
    judge_api_key: str = Field(default="ollama")
    judge_model: str = Field(default="qwen2.5:3b-instruct-q4_k_m")

    # Seuils de Quality Gate (CI/CD)
    min_rbac_compliance: float = Field(default=1.0, description="100% obligatoire : aucune fuite tolérée")
    min_routing_accuracy: float = Field(default=0.85)
    min_faithfulness: float = Field(default=0.80)
    min_relevance: float = Field(default=0.80)


settings = Settings()