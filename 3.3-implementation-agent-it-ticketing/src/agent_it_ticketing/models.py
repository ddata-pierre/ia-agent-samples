"""Modèles de données pour la qualification et la création de tickets IT."""

from enum import Enum
from datetime import datetime
from typing import Optional, List, Literal
from pydantic import BaseModel, Field
from uuid import uuid4


class CategorieTicket(str, Enum):
    RESEAU = "RESEAU"
    MATERIEL = "MATERIEL"
    LOGICIEL = "LOGICIEL"
    ACCES = "ACCES"
    AUTRE = "AUTRE"


class NiveauUrgence(str, Enum):
    FAIBLE = "FAIBLE"
    MOYENNE = "MOYENNE"
    ELEVEE = "ELEVEE"


class StatutTicket(str, Enum):
    OUVERT = "OUVERT"
    EN_COURS = "EN_COURS"
    RESOLU = "RESOLU"


class TicketBrouillon(BaseModel):
    """État progressif du ticket en cours de qualification."""
    categorie: Optional[CategorieTicket] = None
    urgence: Optional[NiveauUrgence] = None
    resume: Optional[str] = None
    equipement: Optional[str] = Field(None, description="Ex: PC portable, Imprimante RDC, VPN")
    localisation: Optional[str] = Field(None, description="Ex: Télétravail, Bâtiment B 2e étage")
    description_complete: str = ""

    def champs_manquants(self) -> List[str]:
        """Retourne la liste ordonnée des informations obligatoires encore absentes."""
        manquants = []
        if not self.categorie:
            manquants.append("categorie")
        if not self.equipement:
            manquants.append("equipement")
        if not self.localisation:
            manquants.append("localisation")
        if not self.urgence:
            manquants.append("urgence")
        return manquants

    def est_complet(self) -> bool:
        return len(self.champs_manquants()) == 0


class ExtractionLLM(BaseModel):
    """Schéma JSON strict attendu en sortie du SLM lors de l'analyse d'un tour."""
    categorie: Optional[CategorieTicket] = None
    urgence: Optional[NiveauUrgence] = None
    resume: Optional[str] = None
    equipement: Optional[str] = None
    localisation: Optional[str] = None
    intention_utilisateur: Literal["INFORMATION", "CONFIRMATION_OUI", "CONFIRMATION_NON", "ANNULATION"] = "INFORMATION"
    question_suivante: Optional[str] = Field(
        None,
        description="Question courte en français pour obtenir la prochaine info manquante"
    )


class TicketCree(BaseModel):
    """Ticket validé et enregistré en base de données."""
    ticket_id: str = Field(default_factory=lambda: f"INC-{uuid4().hex[:6].upper()}")
    user_id: str
    categorie: CategorieTicket
    urgence: NiveauUrgence
    resume: str
    equipement: str
    localisation: str
    description: str
    statut: StatutTicket = StatutTicket.OUVERT
    cree_le: datetime = Field(default_factory=datetime.now)