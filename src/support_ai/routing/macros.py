"""Niveau N1 : réponses types déclenchées par des règles écrites dans data/macros.yaml."""

from __future__ import annotations

import re
from pathlib import Path
from string import Template

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from ..schemas import Ticket
from ..textutils import fold


class Macro(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    any: list[str]  # au moins un motif doit correspondre
    none: list[str] = []  # aucun de ces motifs ne doit correspondre
    max_words: int = 80  # un long message contient souvent autre chose que la demande type
    tags: list[str] = []
    template: str

    @field_validator("any", "none")
    @classmethod
    def _compiles(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            if fold(pattern) != pattern:
                raise ValueError(f"Motif à écrire en minuscules sans accents : {pattern!r}")
            re.compile(pattern)
        return patterns

    def matches(self, folded: str) -> bool:
        return (
            len(folded.split()) <= self.max_words
            and any(re.search(p, folded) for p in self.any)
            and not any(re.search(p, folded) for p in self.none)
        )


class MacroBook:
    def __init__(self, macros: list[Macro]):
        self.macros = {m.id: m for m in macros}
        if len(self.macros) != len(macros):
            raise ValueError("Identifiants de macro en double")

    @classmethod
    def load(cls, path: Path) -> MacroBook:
        return cls([Macro(**raw) for raw in yaml.safe_load(path.read_text(encoding="utf-8"))])

    def match(self, ticket: Ticket) -> list[Macro]:
        folded = fold(ticket.text)
        return [m for m in self.macros.values() if m.matches(folded)]

    def render(self, macro_id: str, ticket: Ticket) -> str:
        greeting = f"Bonjour {ticket.requester_name}".strip()
        return Template(self.macros[macro_id].template).substitute(greeting=greeting, ticket_id=ticket.id).strip()
