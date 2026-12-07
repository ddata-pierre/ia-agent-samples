"""Configuration centralisée Keycloak OIDC."""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="SSO_",
    )

    # Serveur Keycloak
    keycloak_url: str = Field(default="http://localhost:8080", description="URL racine Keycloak")
    realm_name: str = Field(default="entreprise-ia", description="Nom du Realm d'entreprise")

    # Admin (uniquement pour le script de provisioning)
    admin_username: str = Field(default="admin")
    admin_password: str = Field(default="admin")

    # Client applicatif (nos agents IA)
    client_id: str = Field(default="agents-ia-client")
    client_secret: str = Field(default="super-secret-demo-key-2026")

    @property
    def realm_url(self) -> str:
        return f"{self.keycloak_url}/realms/{self.realm_name}"

    @property
    def token_endpoint(self) -> str:
        return f"{self.realm_url}/protocol/openid-connect/token"

    @property
    def jwks_uri(self) -> str:
        return f"{self.realm_url}/protocol/openid-connect/certs"


settings = Settings()
