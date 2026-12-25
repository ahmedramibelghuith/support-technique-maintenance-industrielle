"""Contrats de données. Les modèles `LLM…` contraignent la sortie du modèle via JSON Schema."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Level(StrEnum):
    N1 = "N1"  # macro
    N2 = "N2"  # recherche documentaire, un seul appel LLM
    N3 = "N3"  # agent
    HUMAN = "HUMAN"  # sécurité des personnes : aucune réponse générée


class Ticket(BaseModel):
    id: str
    subject: str = ""
    body: str
    history: str = ""  # échanges publics antérieurs, pour les messages de suivi
    requester_name: str = ""
    requester_email: str = ""
    comment_id: str = "0"  # dernier message du client : identifie la version traitée
    updated_at: str = ""
    tags: list[str] = []

    @property
    def text(self) -> str:
        return f"{self.subject}\n{self.body}".strip()

    @property
    def thread_id(self) -> str:
        return f"ticket-{self.id}-{self.comment_id}"


class Passage(BaseModel):
    chunk_id: int
    document_id: int
    document_name: str
    web_url: str | None = None
    heading: str = ""
    content: str
    page_start: int | None = None
    page_end: int | None = None
    classification: str = "internal"
    score: float = 0.0
    similarity: float | None = None
    matched_by: list[str] = []

    @property
    def location(self) -> str:
        pages = ""
        if self.page_start:
            same = self.page_end in (None, self.page_start)
            pages = f", p. {self.page_start}" if same else f", p. {self.page_start}-{self.page_end}"
        return f"{self.document_name}{pages}"


class RouteDecision(BaseModel):
    level: Level
    rule: str
    reasons: list[str] = []
    macro_id: str | None = None


class LLMAnswer(BaseModel):
    """Réponse que le LLM doit produire. Les descriptions font partie du schéma envoyé au modèle."""

    model_config = ConfigDict(extra="forbid")

    sufficient: bool = Field(description="false si les passages ne permettent pas de répondre au problème")
    answer: str = Field(max_length=4000, description="Réponse au client, sans les références de passages")
    citations: list[str] = Field(max_length=8, description='Références des passages utilisés, ex. ["P1", "P3"]')
    missing_information: list[str] = Field(
        max_length=5, description="Informations à demander au client, liste vide si aucune"
    )
    confidence: Literal["low", "medium", "high"]


class Draft(BaseModel):
    answer: str
    level: Level
    generated_by: str
    citations: list[str] = []
    missing_information: list[str] = []
    confidence: Literal["low", "medium", "high"] | None = None
    sufficient: bool = True
    macro_id: str | None = None
    tags: list[str] = []


class Finding(BaseModel):
    kind: str
    action: Literal["redact", "block"]
    excerpt: str  # masqué : jamais la valeur complète


class FilterReport(BaseModel):
    text: str
    findings: list[Finding] = []

    @property
    def blocked(self) -> bool:
        return any(f.action == "block" for f in self.findings)


class ReviewDecision(BaseModel):
    action: Literal["approve", "edit", "reject"]
    reviewer: str
    final_text: str | None = None
    comment: str = ""
