"""Backends métier encapsulés derrière le serveur MCP (RAG RH + Ticketing IT)."""

from datetime import datetime
from typing import List, Dict, Any
from uuid import uuid4
import aiosqlite
import duckdb
from loguru import logger

from .auth import UserClaims
from .config import settings


CORPUS_RH_DEMO = [
    (
        "doc_tt_01",
        "charte_teletravail_2026.pdf",
        ["EMPLOYEE", "RH_MEMBER"],
        "Télétravail : 2 jours par semaine autorisés après 3 mois d'ancienneté. Indemnité : 2,70€/jour.",
    ),
    (
        "doc_sal_01",
        "grille_salaires_direction_2026.pdf",
        ["RH_MEMBER"],
        "CONFIDENTIEL RH : Grilles 2026 — Junior: 48k€, Senior: 65k€, Directeur: 95k€-120k€.",
    ),
]


class EntrepriseBackends:
    """Façade d'accès aux données d'entreprise pilotée par les UserClaims."""

    def __init__(self, tickets_db: str = None, rag_db: str = None):
        self.tickets_db = tickets_db or settings.tickets_db
        self.rag_db = rag_db or settings.rag_duckdb_path
        self._init_duckdb()

    def _init_duckdb(self):
        with duckdb.connect(self.rag_db) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS chunks_rh (
                    chunk_id VARCHAR PRIMARY KEY,
                    source VARCHAR,
                    allowed_roles VARCHAR[],
                    contenu VARCHAR
                )
            """)
            if con.execute("SELECT COUNT(*) FROM chunks_rh").fetchone()[0] == 0:
                for row in CORPUS_RH_DEMO:
                    con.execute("INSERT INTO chunks_rh VALUES (?, ?, ?, ?)", list(row))

    def rechercher_documents_rh(self, question: str, claims: UserClaims) -> List[Dict[str, str]]:
        """Recherche documentaire RH avec pré-filtrage strict sur claims.roles."""
        if not claims.roles:
            return []

        with duckdb.connect(self.rag_db) as con:
            rows = con.execute(
                """
                SELECT source, contenu
                FROM chunks_rh
                WHERE list_has_any(allowed_roles, ?)
                """,
                [claims.roles],
            ).fetchall()

        mots = {m.lower().strip("?.,!") for m in question.split() if len(m) > 3}
        resultats = []
        for source, contenu in rows:
            if not mots or any(m in contenu.lower() for m in mots):
                resultats.append({"source": source, "contenu": contenu})

        logger.info(f"[MCP-BACKEND:RAG] User={claims.username} | Docs retournés={len(resultats)}")
        return resultats

    async def creer_ticket_it(
        self,
        categorie: str,
        urgence: str,
        equipement: str,
        localisation: str,
        resume: str,
        claims: UserClaims,
    ) -> Dict[str, Any]:
        """Crée un ticket IT attribué de manière immuable à claims.sub."""
        ticket_id = f"INC-{uuid4().hex[:6].upper()}"
        cree_le = datetime.now().isoformat()

        async with aiosqlite.connect(self.tickets_db) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    user_sub TEXT NOT NULL,
                    username TEXT NOT NULL,
                    categorie TEXT NOT NULL,
                    urgence TEXT NOT NULL,
                    equipement TEXT NOT NULL,
                    localisation TEXT NOT NULL,
                    resume TEXT NOT NULL,
                    cree_le TEXT NOT NULL
                )
            """)
            await db.execute(
                "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ticket_id, claims.sub, claims.username, categorie, urgence, equipement, localisation, resume, cree_le),
            )
            await db.commit()

        logger.info(f"[MCP-BACKEND:IT] Ticket {ticket_id} créé par {claims.username} (sub={claims.sub[:8]}...)")
        return {
            "ticket_id": ticket_id,
            "demandeur": claims.username,
            "categorie": categorie,
            "urgence": urgence,
            "equipement": equipement,
            "localisation": localisation,
            "statut": "OUVERT",
        }

    async def lister_mes_tickets(self, claims: UserClaims) -> List[Dict[str, Any]]:
        """Liste uniquement les tickets appartenant à l'utilisateur authentifié (claims.sub)."""
        async with aiosqlite.connect(self.tickets_db) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    user_sub TEXT NOT NULL,
                    username TEXT NOT NULL,
                    categorie TEXT NOT NULL,
                    urgence TEXT NOT NULL,
                    equipement TEXT NOT NULL,
                    localisation TEXT NOT NULL,
                    resume TEXT NOT NULL,
                    cree_le TEXT NOT NULL
                )
            """)
            async with db.execute(
                "SELECT ticket_id, categorie, urgence, resume, cree_le FROM tickets WHERE user_sub = ?",
                (claims.sub,),
            ) as cursor:
                rows = await cursor.fetchall()
                return [
                    {"ticket_id": r[0], "categorie": r[1], "urgence": r[2], "resume": r[3], "cree_le": r[4]}
                    for r in rows
                ]