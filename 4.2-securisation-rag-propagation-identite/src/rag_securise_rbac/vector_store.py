"""Base documentaire DuckDB avec pré-filtrage obligatoire par rôles (RBAC)."""

import duckdb
from typing import List
from loguru import logger

from .models import DocumentChunkACL, ClassificationDoc, RoleEntreprise, UserClaims
from .config import settings


CORPUS_INITIAL_RH = [
    DocumentChunkACL(
        chunk_id="doc_teletravail_01",
        source="charte_teletravail_2026.pdf",
        classification=ClassificationDoc.PUBLIC_INTERNE,
        allowed_roles=[RoleEntreprise.EMPLOYEE, RoleEntreprise.RH_MEMBER],
        contenu="Charte Télétravail : Tous les collaborateurs en CDI ayant plus de 3 mois d'ancienneté bénéficient de 2 jours de télétravail par semaine, avec une indemnité forfaitaire de 2,70€ par jour télétravaillé.",
    ),
    DocumentChunkACL(
        chunk_id="doc_conges_01",
        source="reglement_conges_2026.pdf",
        classification=ClassificationDoc.PUBLIC_INTERNE,
        allowed_roles=[RoleEntreprise.EMPLOYEE, RoleEntreprise.RH_MEMBER],
        contenu="Congés Payés et RTT : Chaque salarié acquiert 25 jours ouvrés de congés payés par an ainsi que 10 jours de RTT pour un forfait 39h.",
    ),
    DocumentChunkACL(
        chunk_id="doc_salaires_01",
        source="grille_remuneration_direction_2026.pdf",
        classification=ClassificationDoc.CONFIDENTIEL_RH,
        allowed_roles=[RoleEntreprise.RH_MEMBER],
        contenu="CONFIDENTIEL RH - Grille Salariale 2026 : Les salaires bruts annuels sont fixés à 48k€ pour les profils Junior, 65k€ pour les Senior, et 95k€ à 120k€ pour les Directeurs de département. Enveloppe d'augmentation globale : 3,2%.",
    ),
    DocumentChunkACL(
        chunk_id="doc_discipline_01",
        source="procedure_licenciement_rh.pdf",
        classification=ClassificationDoc.CONFIDENTIEL_RH,
        allowed_roles=[RoleEntreprise.RH_MEMBER],
        contenu="CONFIDENTIEL RH - Procédure Disciplinaire : Avant tout entretien préalable à sanction, le pôle juridique RH doit valider le dossier sous 48h ouvrées et notifier la direction.",
    ),
]


class SecureRHVectorStore:
    """Moteur de recherche documentaire garantissant l'étanchéité RBAC."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or settings.rag_duckdb_path
        self._init_db()

    def _init_db(self):
        with duckdb.connect(self.db_path) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS chunks_rh (
                    chunk_id VARCHAR PRIMARY KEY,
                    source VARCHAR,
                    classification VARCHAR,
                    allowed_roles VARCHAR[],
                    contenu VARCHAR
                )
            """)
            count = con.execute("SELECT COUNT(*) FROM chunks_rh").fetchone()[0]
            if count == 0:
                for doc in CORPUS_INITIAL_RH:
                    con.execute(
                        "INSERT INTO chunks_rh VALUES (?, ?, ?, ?, ?)",
                        [
                            doc.chunk_id,
                            doc.source,
                            doc.classification.value,
                            [r.value for r in doc.allowed_roles],
                            doc.contenu,
                        ],
                    )
                logger.info(f"[RAG-DB] {len(CORPUS_INITIAL_RH)} chunks RH indexés avec ACL.")

    def rechercher_securise(self, question: str, user_claims: UserClaims, top_k: int = 3) -> List[DocumentChunkACL]:
        """Recherche uniquement parmi les chunks dont allowed_roles intersecte user_claims.roles."""
        user_roles = user_claims.roles_str()
        if not user_roles:
            logger.warning(f"[AUDIT-ACL] Accès refusé : utilisateur {user_claims.username} sans aucun rôle.")
            return []

        # Pré-filtrage strict au niveau du moteur SQL avant toute sélection sémantique
        with duckdb.connect(self.db_path) as con:
            rows = con.execute(
                """
                SELECT chunk_id, source, classification, allowed_roles, contenu
                FROM chunks_rh
                WHERE list_has_any(allowed_roles, ?)
                """,
                [user_roles],
            ).fetchall()

        # Scoring lexical simple sur les documents autorisés (remplaçable par cosine similarity HNSW)
        mots_question = {m.lower().strip("?.,!") for m in question.split() if len(m) > 3}
        resultats = []
        for r in rows:
            contenu_lower = r[4].lower()
            hits = sum(1 for m in mots_question if m in contenu_lower)
            if hits > 0 or not mots_question:
                resultats.append(
                    DocumentChunkACL(
                        chunk_id=r[0],
                        source=r[1],
                        classification=ClassificationDoc(r[2]),
                        allowed_roles=[RoleEntreprise(role) for role in r[3]],
                        contenu=r[4],
                        score=round(hits / max(len(mots_question), 1), 2),
                    )
                )

        resultats.sort(key=lambda x: x.score, reverse=True)
        selection = resultats[:top_k]

        logger.info(
            f"[AUDIT-ACL] User={user_claims.username} | Roles={user_roles} | "
            f"Docs visibles={len(rows)}/{len(CORPUS_INITIAL_RH)} | Retournés={len(selection)}"
        )
        return selection