"""Démonstration complète : Client MCP interrogeant le serveur FastMCP avec jetons Keycloak."""

import asyncio
import sys
import httpx
from loguru import logger

from .client import EntrepriseMCPClient
from .config import settings


async def login_keycloak(username: str, password: str) -> str:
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
    client = EntrepriseMCPClient()

    print("\n=== Démonstration Model Context Protocol (MCP) + Keycloak ===")

    # 1. Connexion en tant qu'employé standard (Jean Dupont)
    token_jean = await login_keycloak("jean.dupont", "password123")

    print("\n1️⃣  Découverte dynamique des outils MCP (tools/list) :")
    outils = await client.lister_outils(token_jean)
    for o in outils:
        print(f"   🔧 {o['name']} : {o['description'].splitlines()[0]}")

    print("\n2️⃣  Jean Dupont (EMPLOYEE) crée un ticket IT via MCP :")
    ticket = await client.appeler_outil(
        "creer_incident_it",
        {
            "categorie": "RESEAU",
            "urgence": "ELEVEE",
            "equipement": "Client VPN",
            "localisation": "Télétravail",
            "resume": "Impossible de joindre le serveur interne via VPN",
        },
        bearer_token=token_jean,
    )
    print(f"   ✅ Résultat MCP : {ticket}")

    print("\n3️⃣  Jean Dupont tente d'interroger la grille des salaires via MCP :")
    docs_jean = await client.appeler_outil(
        "rechercher_base_rh",
        {"question": "grille salaires Senior Directeur"},
        bearer_token=token_jean,
    )
    print(f"   🛡️  Documents retournés à Jean : {docs_jean} (Accès bloqué par RBAC)")

    # 4. Connexion en tant que membre RH (Alice Martin)
    token_alice = await login_keycloak("alice.martin", "password123")
    print("\n4️⃣  Alice Martin (RH_MEMBER) interroge la même grille via le même outil MCP :")
    docs_alice = await client.appeler_outil(
        "rechercher_base_rh",
        {"question": "grille salaires Senior Directeur"},
        bearer_token=token_alice,
    )
    print(f"   🔓 Documents retournés à Alice : {docs_alice}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    asyncio.run(demo())