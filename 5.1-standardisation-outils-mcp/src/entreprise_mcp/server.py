"""Serveur MCP d'entreprise exposant les outils RH et IT sécurisés par Keycloak."""

from typing import Literal, List, Dict, Any
from mcp.server.mcpserver import MCPServer, Context
from loguru import logger

from .auth import MCPTokenVerifier, UserClaims
from .backends import EntrepriseBackends
from .config import settings


# Initialisation du serveur MCP (MCP v2 : host/port ne sont plus des arguments du constructeur)
mcp = MCPServer(
    name="Entreprise-IA-Tools",
    instructions="Serveur d'outils métier d'entreprise (Support IT et Base de connaissances RH).",
)

verifier = MCPTokenVerifier()
backends = EntrepriseBackends()


def _extractor_header_autorisation(headers) -> str | None:
    """Extrait l'en-tête Authorization depuis les en-têtes de la requête (clés insensibles à la casse)."""
    if not headers:
        return None
    for cle, valeur in headers.items():
        if str(cle).lower() == "authorization":
            return valeur
    return None


def _authentifier_requete(ctx: Context) -> UserClaims:
    """Extrait l'en-tête Authorization de la requête MCP HTTP et valide le JWT (MCP v2 : ctx.headers)."""
    auth_header = _extractor_header_autorisation(ctx.headers)
    return verifier.verifier_header_auth(auth_header)


@mcp.tool()
def rechercher_base_rh(question: str, ctx: Context) -> List[Dict[str, str]]:
    """Recherche des informations dans la documentation officielle des Ressources Humaines.
    Les résultats sont automatiquement filtrés selon les habilitations Keycloak de l'utilisateur.
    """
    claims = _authentifier_requete(ctx)
    return backends.rechercher_documents_rh(question=question, claims=claims)


@mcp.tool()
async def creer_incident_it(
    categorie: Literal["RESEAU", "MATERIEL", "LOGICIEL", "ACCES", "AUTRE"],
    urgence: Literal["FAIBLE", "MOYENNE", "ELEVEE"],
    equipement: str,
    localisation: str,
    resume: str,
    ctx: Context,
) -> Dict[str, Any]:
    """Crée un ticket d'incident auprès du support informatique (ITSM).
    À appeler uniquement après confirmation explicite de l'utilisateur.
    """
    claims = _authentifier_requete(ctx)
    return await backends.creer_ticket_it(
        categorie=categorie,
        urgence=urgence,
        equipement=equipement,
        localisation=localisation,
        resume=resume,
        claims=claims,
    )


@mcp.tool()
async def consulter_mes_tickets_it(ctx: Context) -> List[Dict[str, Any]]:
    """Retourne la liste des tickets IT ouverts par l'utilisateur actuellement connecté."""
    claims = _authentifier_requete(ctx)
    return await backends.lister_mes_tickets(claims=claims)


@mcp.resource("entreprise://catalogue/sla-it")
def ressource_sla_it() -> str:
    """Documentation statique des délais de prise en charge (SLA) du support IT."""
    return (
        "SLA Support IT Entreprise :\n"
        "- Urgence ELEVEE (bloquant) : Prise en charge sous 1h ouvrée.\n"
        "- Urgence MOYENNE : Prise en charge sous 4h ouvrées.\n"
        "- Urgence FAIBLE : Prise en charge sous 24h ouvrées."
    )


if __name__ == "__main__":
    logger.info(f"Démarrage du serveur MCP sur {settings.mcp_server_url} (Streamable HTTP)...")
    mcp.run(transport="streamable-http", host=settings.mcp_host, port=settings.mcp_port)