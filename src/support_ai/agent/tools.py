"""Outils de l'agent N3 : arguments typés par Pydantic, tous en lecture seule."""

from __future__ import annotations

from typing import Any

from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..embeddings import Embedder
from ..retrieval.hybrid import HybridSearch
from ..schemas import Passage
from ..textutils import extract_codes
from .prompts import fence, format_passage


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchDocumentation(_Args):
    """Cherche dans les notices et manuels techniques. Renvoie des passages référencés P1, P2…"""

    query: str = Field(min_length=3, max_length=500, description="Recherche : équipement, symptôme, code défaut")


class ReadSection(_Args):
    """Lit la suite et le début d'un passage déjà trouvé, quand une procédure ou un tableau est coupé."""

    ref: str = Field(pattern=r"^P\d{1,3}$", description="Référence du passage, ex. P2")


class SearchResolvedTickets(_Args):
    """Cherche des tickets similaires déjà résolus. Donne des pistes ; ne remplace pas la documentation."""

    query: str = Field(min_length=3, max_length=500, description="Symptôme ou code défaut")


TOOLS: dict[str, type[_Args]] = {
    "search_documentation": SearchDocumentation,
    "read_section": ReadSection,
    "search_resolved_tickets": SearchResolvedTickets,
}


def tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": name, "description": args.__doc__, "parameters": args.model_json_schema()},
        }
        for name, args in TOOLS.items()
    ]


class ToolBox:
    """Exécute les appels d'outils. Une erreur est renvoyée au modèle pour qu'il se corrige."""

    def __init__(self, pool: ConnectionPool, search: HybridSearch, embedder: Embedder):
        self.pool = pool
        self.search = search
        self.embedder = embedder

    def run(self, name: str, arguments: str, passages: list[Passage], notes: list[str]) -> str:
        """Complète `passages` et `notes` sur place ; renvoie le texte destiné au modèle."""
        schema = TOOLS.get(name)
        if schema is None:
            return f"ERREUR : outil inconnu. Outils disponibles : {', '.join(TOOLS)}"
        try:
            args = schema.model_validate_json(arguments or "{}")
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return f"ERREUR : arguments invalides ({problems})"
        if isinstance(args, SearchDocumentation):
            return self._add(self.search.search(args.query, top_k=4).passages, passages)
        if isinstance(args, ReadSection):
            return self._read_section(args.ref, passages)
        return self._resolved(args.query, notes)

    @staticmethod
    def _add(found: list[Passage], passages: list[Passage]) -> str:
        known = {p.chunk_id: i for i, p in enumerate(passages, start=1)}
        lines = []
        for passage in found:
            if passage.chunk_id in known:
                lines.append(f"(P{known[passage.chunk_id]} : déjà fourni)")
            else:
                passages.append(passage)
                known[passage.chunk_id] = len(passages)
                lines.append(format_passage(f"P{len(passages)}", passage))
        return "\n\n".join(lines) or "Aucun résultat."

    def _read_section(self, ref: str, passages: list[Passage]) -> str:
        index = int(ref[1:]) - 1
        if not 0 <= index < len(passages):
            return f"ERREUR : {ref} n'existe pas"
        origin = passages[index]
        with self.pool.connection() as conn:
            rows = conn.execute(
                """SELECT c.id AS chunk_id, c.document_id, d.name AS document_name, d.web_url, c.heading, c.content,
                          c.page_start, c.page_end, c.classification
                   FROM chunks c JOIN documents d ON d.id = c.document_id
                   JOIN chunks o ON o.id = %s AND o.document_id = c.document_id
                   WHERE c.ordinal IN (o.ordinal - 1, o.ordinal + 1) AND c.classification <> 'confidential'
                   ORDER BY c.ordinal""",
                (origin.chunk_id,),
            ).fetchall()
        return self._add([Passage(**row, matched_by=["section"]) for row in rows], passages)

    def _resolved(self, query: str, notes: list[str]) -> str:
        with self.pool.connection() as conn:
            rows = conn.execute(
                """SELECT ticket_id, subject, problem, resolution,
                          1 - (embedding <=> %(vector)s) AS similarity, codes && %(codes)s::text[] AS same_code
                   FROM resolved_tickets WHERE embedding_model = %(model)s
                   ORDER BY codes && %(codes)s::text[] DESC, embedding <=> %(vector)s LIMIT 3""",
                {"vector": self.embedder.embed([query])[0], "codes": extract_codes(query), "model": self.embedder.name},
            ).fetchall()
        found = [
            f"<resolved_ticket>\n{fence(r['subject'])}\nProblème : {fence(r['problem'][:800])}\n"
            f"Résolution : {fence(r['resolution'][:1200])}\n</resolved_ticket>"
            for r in rows
            if r["same_code"] or r["similarity"] >= self.embedder.min_similarity
        ]
        notes.extend(n for n in found if n not in notes)
        return "\n\n".join(found) or "Aucun ticket similaire."
