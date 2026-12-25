"""Recherche hybride : vectorielle (pgvector) + plein texte (FTS) + codes exacts, fusionnées par RRF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from psycopg_pool import ConnectionPool

from ..embeddings import Embedder
from ..schemas import Passage
from ..textutils import extract_codes

Arm = Literal["vector", "fts", "code"]
ALL_ARMS: tuple[Arm, ...] = ("vector", "fts", "code")

_SQL = """
WITH terms AS MATERIALIZED (
    SELECT term, idf FROM query_terms(%(query)s, %(collection)s, 10)
),
q AS MATERIALIZED (
    SELECT coalesce(string_agg(term::text, ' | '), '')::tsquery AS tsq FROM terms
),
vec AS (
    SELECT id, sim, row_number() OVER (ORDER BY sim DESC, id) AS rank FROM (
        SELECT id, 1 - (embedding <=> %(embedding)s) AS sim FROM chunks
        WHERE %(use_vector)s AND embedding_model = %(model)s
          AND collection = %(collection)s AND classification = ANY(%(classes)s)
        ORDER BY embedding <=> %(embedding)s LIMIT %(candidates)s) v
),
fts AS (
    SELECT id, row_number() OVER (ORDER BY score DESC, id) AS rank FROM (
        SELECT c.id, (SELECT sum(idf * ts_rank(c.tsv, term, 1)) FROM terms) AS score FROM chunks c, q
        WHERE %(use_fts)s AND c.tsv @@ q.tsq
          AND collection = %(collection)s AND classification = ANY(%(classes)s)
        ORDER BY score DESC, c.id LIMIT %(candidates)s) f
),
code AS (
    SELECT id, row_number() OVER (ORDER BY hits DESC, score DESC NULLS LAST, id) AS rank FROM (
        SELECT c.id, (SELECT sum(idf * ts_rank(c.tsv, term, 1)) FROM terms) AS score,
               cardinality(ARRAY(SELECT unnest(c.codes) INTERSECT SELECT unnest(%(codes)s::text[]))) AS hits
        FROM chunks c, q
        WHERE %(use_code)s AND c.codes && %(codes)s::text[]
          AND collection = %(collection)s AND classification = ANY(%(classes)s)
        ORDER BY hits DESC, score DESC NULLS LAST, c.id LIMIT %(candidates)s) k
),
fused AS (
    SELECT id, sum(1.0 / (%(rrf_k)s + rank)) AS score, array_agg(arm ORDER BY arm) AS arms, max(sim) AS sim
    FROM (SELECT id, rank, 'vector' AS arm, sim FROM vec
          UNION ALL SELECT id, rank, 'fts', NULL FROM fts
          UNION ALL SELECT id, rank, 'code', NULL FROM code) u
    GROUP BY id ORDER BY score DESC, id LIMIT %(top_k)s
)
SELECT c.id AS chunk_id, c.document_id, d.name AS document_name, d.web_url, c.heading, c.content,
       c.page_start, c.page_end, c.classification, f.score::float AS score, f.sim AS similarity, f.arms AS matched_by
FROM fused f JOIN chunks c ON c.id = f.id JOIN documents d ON d.id = c.document_id
ORDER BY f.score DESC, c.id
"""


@dataclass
class SearchResult:
    passages: list[Passage]
    strong: bool  # preuve suffisante pour une réponse documentaire directe (N2)
    reason: str


class HybridSearch:
    def __init__(self, pool: ConnectionPool, embedder: Embedder, top_k: int = 6, candidates: int = 40, rrf_k: int = 60):
        self.pool = pool
        self.embedder = embedder
        self.top_k = top_k
        self.candidates = candidates
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        collection: str = "manuals",
        classifications: tuple[str, ...] = ("public", "internal"),
        arms: tuple[Arm, ...] = ALL_ARMS,
    ) -> SearchResult:
        """Les documents confidentiels sont exclus en amont : le LLM ne les voit jamais."""
        query = query.replace("\x00", " ").strip()[:4000]
        if not query:
            return SearchResult([], False, "requête vide")
        codes = extract_codes(query)
        params = {
            "query": query,
            "embedding": self.embedder.embed([query])[0],
            "model": self.embedder.name,
            "collection": collection,
            "classes": list(classifications),
            "codes": codes,
            "use_vector": "vector" in arms,
            "use_fts": "fts" in arms,
            "use_code": "code" in arms and bool(codes),
            "candidates": self.candidates,
            "rrf_k": self.rrf_k,
            "top_k": top_k or self.top_k,
        }
        with self.pool.connection() as conn:
            # Sans parcours itératif, un filtre sélectif appliqué après HNSW peut vider les résultats.
            conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            conn.execute(f"SET LOCAL hnsw.ef_search = {max(int(self.candidates), 40)}")
            rows = conn.execute(_SQL, params).fetchall()
        passages = [Passage(**row) for row in rows]
        strong, reason = self._evidence(passages)
        return SearchResult(passages, strong, reason)

    def _evidence(self, passages: list[Passage]) -> tuple[bool, str]:
        """Le score RRF ne mesure qu'un rang ; on juge donc la preuve sur la similarité et les codes exacts."""
        if not passages:
            return False, "aucun passage trouvé"
        if "code" in passages[0].matched_by:
            return True, "code ou référence retrouvé tel quel dans la documentation"
        ranked = sorted((p for p in passages if p.similarity is not None), key=lambda p: -p.similarity)
        confirmed = next((p for p in ranked if "fts" in p.matched_by), None)
        if confirmed and confirmed.similarity >= self.embedder.min_similarity:
            return True, f"similarité {confirmed.similarity:.2f} confirmée par la recherche textuelle"
        best = ranked[0] if ranked else None
        return False, f"preuve faible (meilleure similarité : {best.similarity:.2f})" if best else "preuve faible"
