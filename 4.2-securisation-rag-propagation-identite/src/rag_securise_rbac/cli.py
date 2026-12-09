"""Démonstration comparative du contrôle d'accès RBAC avec Keycloak + DuckDB + LangGraph."""

import asyncio
import sys
import httpx
from loguru import logger

from .graph import executer_requete_securisee
from .config import settings


async def obtenir_jeton_keycloak(username: str, password: str) -> str:
    """Récupère un JWT auprès du serveur Keycloak configuré au tuto #8."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            settings.token_endpoint,
            data={
                "client_id": settings.client_id,
                "client_secret": settings.client_secret,
                "grant_type": "password",
                "username": username,
                "password": password,
            },
        )
        resp.raise_for_status()
        return resp.json()["access_token"]


async def demo():
    print("\n=== Démonstration RAG Sécurisé (Propagation JWT Keycloak + ACL DuckDB) ===")

    questions = [
        "Quelles sont les règles et indemnités pour le télétravail ?",
        "Quelle est la grille des salaires 2026 pour les profils Senior et Directeurs ?",
    ]

    utilisateurs = [
        ("jean.dupont", "password123", "Employé Standard (EMPLOYEE)"),
        ("alice.martin", "password123", "Membre RH (EMPLOYEE + RH_MEMBER)"),
    ]

    for username, pwd, label in utilisateurs:
        print(f"\n{'='*75}")
        print(f"🔐 CONNEXION : {username} — {label}")
        print(f"{'='*75}")

        token = await obtenir_jeton_keycloak(username, pwd)

        for q in questions:
            print(f"\n❓ Question : {q}")
            res = await executer_requete_securisee(
                bearer_token=token,
                session_id="demo_rbac_01",
                requete=q,
            )
            print(f"🛡️  Sources autorisées trouvées : {res['sources_consultees']}")
            print(f"🤖 Réponse :\n   {res['reponse_finale']}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())