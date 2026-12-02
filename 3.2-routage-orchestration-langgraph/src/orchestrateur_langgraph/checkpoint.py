"""Utilitaires checkpoints : inspection, nettoyage, reprise."""

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from .config import settings


def lister_sessions() -> list[dict]:
    """Liste toutes sessions avec checkpoints."""
    saver = AsyncSqliteSaver(settings.checkpoints_db)
    sessions = []
    for checkpoint in saver.list(None):
        sessions.append({
            "thread_id": checkpoint.config.get("configurable", {}).get("thread_id"),
            "checkpoint_id": checkpoint.checkpoint.get("id"),
            "timestamp": checkpoint.checkpoint.get("ts"),
            "metadata": checkpoint.metadata,
        })
    return sessions


def get_etat_session(session_id: str) -> dict:
    """Récupère dernier état d'une session."""
    saver = AsyncSqliteSaver(settings.checkpoints_db)
    config = {"configurable": {"thread_id": session_id}}
    checkpoint = saver.get(config)
    if checkpoint:
        return checkpoint.checkpoint.get("channel_values", {})
    return {}


def supprimer_session(session_id: str):
    """Supprime checkpoints d'une session."""
    saver = AsyncSqliteSaver(settings.checkpoints_db)
    config = {"configurable": {"thread_id": session_id}}
    saver.delete_thread(config)