"""CLI de démonstration : provisioning Keycloak + test de connexion multi-profils."""

import asyncio
import sys
from loguru import logger

from .provisioner import KeycloakProvisioner
from .auth_client import KeycloakAuthClient
from .jwt_validator import JWTValidator


async def demo():
    print("\n=== SSO Entreprise Keycloak (Realm: entreprise-ia) ===")

    # 1. Provisioning automatique
    provisioner = KeycloakProvisioner()
    await provisioner.provisionner_tout()

    auth = KeycloakAuthClient()
    validator = JWTValidator()

    # 2. Test des 3 profils métier
    profils_test = [
        ("jean.dupont", "password123"),
        ("alice.martin", "password123"),
        ("bob.tech", "password123"),
    ]

    for username, pwd in profils_test:
        print(f"\n--- Connexion en tant que '{username}' ---")
        token_resp = await auth.login_password(username, pwd)
        claims = validator.valider_et_extraire(token_resp.access_token)

        print(f"  ✅ JWT Signature : VALIDE (RS256)")
        print(f"  🆔 Sub (Memory ID): {claims.sub}")
        print(f"  👤 Nom complet   : {claims.nom_complet} ({claims.email})")
        print(f"  🛡️  Rôles         : {[r.value for r in claims.roles]}")
        print(f"  🔒 Accès RAG RH  : {'AUTORISÉ' if claims.can_access_sensitive_rh() else 'RESTREINT (Employé)'}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())
