"""Couche d'accès SQLite asynchrone pour le stockage des tickets IT."""

import aiosqlite
from typing import List, Optional
from loguru import logger

from .models import TicketCree, CategorieTicket, NiveauUrgence, StatutTicket
from .config import settings


class TicketRepository:
    """Gestionnaire de persistance des tickets (simule ServiceNow / GLPI)."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or settings.tickets_db

    async def init_db(self):
        """Initialise la table tickets avec mode WAL."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.execute("""
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    categorie TEXT NOT NULL,
                    urgence TEXT NOT NULL,
                    resume TEXT NOT NULL,
                    equipement TEXT NOT NULL,
                    localisation TEXT NOT NULL,
                    description TEXT NOT NULL,
                    statut TEXT NOT NULL,
                    cree_le TEXT NOT NULL
                )
            """)
            await db.execute("CREATE INDEX IF NOT EXISTS idx_tickets_user ON tickets(user_id)")
            await db.commit()

    async def creer_ticket(self, ticket: TicketCree) -> TicketCree:
        """Insère un nouveau ticket validé en base."""
        await self.init_db()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                INSERT INTO tickets (
                    ticket_id, user_id, categorie, urgence, resume,
                    equipement, localisation, description, statut, cree_le
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ticket.ticket_id,
                ticket.user_id,
                ticket.categorie.value,
                ticket.urgence.value,
                ticket.resume,
                ticket.equipement,
                ticket.localisation,
                ticket.description,
                ticket.statut.value,
                ticket.cree_le.isoformat(),
            ))
            await db.commit()

        logger.info(f"[DB] Ticket créé : {ticket.ticket_id} ({ticket.categorie.value} / {ticket.urgence.value})")
        return ticket

    async def lister_tickets_utilisateur(self, user_id: str) -> List[TicketCree]:
        """Récupère l'historique des tickets d'un utilisateur."""
        await self.init_db()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT * FROM tickets WHERE user_id = ? ORDER BY cree_le DESC",
                (user_id,)
            ) as cursor:
                rows = await cursor.fetchall()
                return [self._row_to_ticket(r) for r in rows]

    def _row_to_ticket(self, row) -> TicketCree:
        return TicketCree(
            ticket_id=row[0],
            user_id=row[1],
            categorie=CategorieTicket(row[2]),
            urgence=NiveauUrgence(row[3]),
            resume=row[4],
            equipement=row[5],
            localisation=row[6],
            description=row[7],
            statut=StatutTicket(row[8]),
            cree_le=row[9],
        )