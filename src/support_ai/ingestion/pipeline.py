"""Pipeline d'ingestion en deux temps, pour pouvoir s'arrêter et reprendre à tout moment.

1. `sync`    : liste les changements et les inscrit en base (`pending`) avec le curseur delta,
               dans la même transaction. Aucun changement ne peut être perdu.
2. `process` : traite les documents en attente un par un. Plusieurs processus peuvent tourner
               en parallèle (FOR UPDATE SKIP LOCKED).
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from collections import Counter
from pathlib import Path

from psycopg import Connection
from psycopg_pool import ConnectionPool

from ..embeddings import Embedder
from ..textutils import FTS_CONFIGS, detect_language, extract_codes, fold
from .chunker import Chunk, chunk_blocks
from .parser import PdfParser
from .sources import DocumentSource, iter_batches

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 3
# Version du découpage : à incrémenter quand le chunker change, pour forcer la réindexation.
CHUNKER_VERSION = "1"


class IngestionPipeline:
    def __init__(
        self,
        pool: ConnectionPool,
        source: DocumentSource,
        parser: PdfParser,
        embedder: Embedder,
        confidential_folders: list[str] | None = None,
        max_document_mb: int = 150,
    ):
        self.pool = pool
        self.source = source
        self.parser = parser
        self.embedder = embedder
        self.confidential = [fold(f) for f in confidential_folders or []]
        self.max_bytes = max_document_mb * 1024 * 1024
        self.signature = f"{parser.name}|{embedder.name}|chunker-{CHUNKER_VERSION}"

    # ------------------------------------------------------------------ 1. synchronisation
    def sync(self) -> dict[str, int]:
        with self.pool.connection() as conn:
            row = conn.execute("SELECT cursor FROM sync_state WHERE source = %s", (self.source.name,)).fetchone()
        batch = self.source.changes(row["cursor"] if row else None)
        counts: Counter[str] = Counter()
        with self.pool.connection() as conn:
            for item in batch.items:
                if item.deleted:
                    counts["deleted"] += self._mark_deleted(conn, [item.external_id])
                    continue
                result = conn.execute(
                    """INSERT INTO documents (source, external_id, name, path, web_url, classification, version_tag)
                       VALUES (%(source)s, %(id)s, %(name)s, %(path)s, %(url)s, %(class)s, %(version)s)
                       ON CONFLICT (source, external_id) DO UPDATE SET
                           name = EXCLUDED.name, path = EXCLUDED.path, web_url = EXCLUDED.web_url,
                           version_tag = EXCLUDED.version_tag, classification = EXCLUDED.classification,
                           status = 'pending', attempts = 0, error = NULL, locked_at = NULL, updated_at = now()
                       WHERE documents.version_tag IS DISTINCT FROM EXCLUDED.version_tag
                          OR documents.path <> EXCLUDED.path
                          OR documents.classification <> EXCLUDED.classification
                          OR documents.status = 'deleted'
                       RETURNING (xmax = 0) AS created""",
                    {
                        "source": self.source.name,
                        "id": item.external_id,
                        "name": item.name,
                        "path": item.path,
                        "url": item.web_url,
                        "class": self._classify(item.path),
                        "version": item.version_tag,
                    },
                ).fetchone()
                counts["unchanged" if result is None else "created" if result["created"] else "updated"] += 1
            if batch.full:
                present = [i.external_id for i in batch.items if not i.deleted]
                gone = conn.execute(
                    "SELECT external_id FROM documents WHERE source = %s AND status <> 'deleted'"
                    " AND NOT external_id = ANY(%s)",
                    (self.source.name, present),
                ).fetchall()
                counts["deleted"] += self._mark_deleted(conn, [g["external_id"] for g in gone])
            conn.execute(
                """INSERT INTO sync_state (source, cursor) VALUES (%s, %s)
                   ON CONFLICT (source) DO UPDATE SET cursor = EXCLUDED.cursor, updated_at = now()""",
                (self.source.name, batch.cursor),
            )
            if counts["deleted"]:
                conn.execute("SELECT refresh_lexeme_stats('manuals')")
        return dict(counts)

    def _mark_deleted(self, conn: Connection, external_ids: list[str]) -> int:
        rows = conn.execute(
            """UPDATE documents SET status = 'deleted', content_hash = NULL, updated_at = now()
               WHERE source = %s AND external_id = ANY(%s) AND status <> 'deleted' RETURNING id""",
            (self.source.name, external_ids),
        ).fetchall()
        conn.execute("DELETE FROM chunks WHERE document_id = ANY(%s)", ([r["id"] for r in rows],))
        return len(rows)

    def _classify(self, path: str) -> str:
        folders = [fold(part) for part in Path(path).parts[:-1]]
        return "confidential" if any(c in folder for folder in folders for c in self.confidential) else "internal"

    def requeue_outdated(self) -> int:
        """Remet en file les documents indexés avec un autre parseur, découpage ou modèle d'embedding."""
        with self.pool.connection() as conn:
            return conn.execute(
                """UPDATE documents SET status = 'pending', attempts = 0
                   WHERE source = %s AND status IN ('indexed', 'needs_ocr') AND pipeline IS DISTINCT FROM %s""",
                (self.source.name, self.signature),
            ).rowcount

    # ------------------------------------------------------------------ 2. traitement
    def process(self, limit: int | None = None) -> dict[str, int]:
        counts: Counter[str] = Counter()
        while limit is None or sum(counts.values()) < limit:
            document = self._claim()
            if document is None:
                break
            try:
                status = self._process_one(document)
            except Exception as exc:
                log.exception("Échec sur %s", document["name"])
                status = self._fail(document, exc)
            counts[status] += 1
            log.info("%s : %s", document["name"], status)
        if counts["indexed"]:
            with self.pool.connection() as conn:
                conn.execute("SELECT refresh_lexeme_stats('manuals')")
        return dict(counts)

    def _claim(self) -> dict | None:
        """Prend un document en attente, ou un document abandonné par un processus mort depuis 1 h."""
        with self.pool.connection() as conn:
            return conn.execute(
                """UPDATE documents SET status = 'processing', attempts = attempts + 1, locked_at = now()
                   WHERE id = (
                       SELECT id FROM documents
                       WHERE source = %s AND attempts < %s
                         AND (status = 'pending'
                              OR (status = 'processing' AND locked_at < now() - interval '1 hour'))
                       ORDER BY attempts, id LIMIT 1 FOR UPDATE SKIP LOCKED)
                   RETURNING *""",
                (self.source.name, MAX_ATTEMPTS),
            ).fetchone()

    def _process_one(self, document: dict) -> str:
        with tempfile.TemporaryDirectory(prefix="supportai-") as folder:
            path = Path(folder) / "document.pdf"
            self.source.download(document["external_id"], path, self.max_bytes)
            data_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if document["content_hash"] == data_hash and document["pipeline"] == self.signature:
                return self._refresh_metadata(document)
            parsed = self.parser.parse(path)

        if parsed.needs_ocr:
            return self._store(document, [], "needs_ocr", data_hash, None, parsed.page_count)
        chunks = chunk_blocks(parsed.blocks)
        if not chunks:
            return self._store(document, [], "needs_ocr", data_hash, None, parsed.page_count)
        return self._store(
            document, chunks, "indexed", data_hash, detect_language(parsed.language_sample), parsed.page_count
        )

    def _refresh_metadata(self, document: dict) -> str:
        """Fichier renommé ou déplacé, contenu identique : inutile de recalculer les embeddings."""
        with self.pool.connection() as conn:
            row = conn.execute(
                """UPDATE documents d SET locked_at = NULL, updated_at = now(),
                       status = CASE WHEN EXISTS (SELECT 1 FROM chunks WHERE document_id = d.id)
                                     THEN 'indexed' ELSE 'needs_ocr' END
                   WHERE id = %s AND status = 'processing' AND version_tag IS NOT DISTINCT FROM %s
                   RETURNING classification""",
                (document["id"], document["version_tag"]),
            ).fetchone()
            if row is None:
                return "superseded"
            conn.execute(
                "UPDATE chunks SET classification = %s WHERE document_id = %s", (row["classification"], document["id"])
            )
        return "metadata_only"

    def _store(
        self, document: dict, chunks: list[Chunk], status: str, data_hash: str, lang: str | None, pages: int
    ) -> str:
        vectors = []
        for batch in iter_batches(chunks, 64):
            vectors.extend(self.embedder.embed([c.embedding_text(document["name"]) for c in batch]))
        # Langue indéterminée (document très court) : même racinisation que les requêtes, sinon rien ne correspond.
        config = FTS_CONFIGS.get(lang or "", "fr_unaccent")

        # Remplacement atomique : l'ancienne version reste interrogeable jusqu'au commit.
        with self.pool.connection() as conn:
            current = conn.execute(
                """UPDATE documents SET status = %s, content_hash = %s, pipeline = %s, lang = %s, page_count = %s,
                       error = NULL, locked_at = NULL, updated_at = now()
                   WHERE id = %s AND status = 'processing' AND version_tag IS NOT DISTINCT FROM %s
                   RETURNING classification, collection""",
                (status, data_hash, self.signature, lang, pages, document["id"], document["version_tag"]),
            ).fetchone()
            if current is None:  # modifié ou supprimé pendant le traitement : la nouvelle version est déjà en file
                return "superseded"
            conn.execute("DELETE FROM chunks WHERE document_id = %s", (document["id"],))
            insert_chunks(
                conn,
                document["id"],
                current["collection"],
                current["classification"],
                chunks,
                vectors,
                config,
                self.embedder.name,
            )
        return status

    def _fail(self, document: dict, exc: Exception) -> str:
        final = document["attempts"] >= MAX_ATTEMPTS
        with self.pool.connection() as conn:
            conn.execute(
                """UPDATE documents SET status = %s, error = %s, locked_at = NULL, updated_at = now()
                   WHERE id = %s AND status = 'processing'""",
                ("failed" if final else "pending", f"{type(exc).__name__}: {exc}"[:500], document["id"]),
            )
        return "failed" if final else "retry"


def insert_chunks(
    conn: Connection,
    document_id: int,
    collection: str,
    classification: str,
    chunks: list[Chunk],
    vectors: list,
    fts_config: str,
    model: str,
) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO chunks (document_id, ordinal, collection, classification, heading, content, kind,
                                   page_start, page_end, codes, fts_config, embedding, embedding_model)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::regconfig, %s, %s)""",
            [
                (
                    document_id,
                    i,
                    collection,
                    classification,
                    c.heading,
                    c.content,
                    c.kind,
                    c.page_start,
                    c.page_end,
                    extract_codes(f"{c.heading}\n{c.content}")[:200],
                    fts_config,
                    vector,
                    model,
                )
                for i, (c, vector) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )
