"""Évaluation de la recherche sur le jeu public Industrial-Instruction (documentation Panasonic).

Pour chaque question, on vérifie qu'un des documents sources annotés figure dans les k premiers.
Limites à garder en tête en lisant les chiffres :
- questions et sources viennent d'un LLM, et le jeu contient volontairement des sources hors sujet ;
- le corpus se limite aux sources du jeu de test, il est donc plus facile qu'un corpus complet.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..ingestion.chunker import chunk_blocks
from ..ingestion.parser import Block
from ..ingestion.pipeline import CHUNKER_VERSION, insert_chunks
from ..ingestion.sources import iter_batches
from ..retrieval.hybrid import HybridSearch
from ..textutils import FTS_CONFIGS, clean_text, detect_language

COLLECTION = "benchmark"
ARMS = {"fts": ("fts",), "vector": ("vector",), "hybrid": ("vector", "fts", "code")}


def clean_question(raw: str) -> str:
    """Retire les options du QCM : elles contiennent la réponse et fausseraient la recherche."""
    question = re.split(r"\bOptions\s*:|\n\s*A[.)]\s", raw, maxsplit=1)[0]
    question = re.sub(r"^.{0,140}?given the question:\s*", "", question, flags=re.IGNORECASE | re.DOTALL)
    return question.strip()


def load_benchmark(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=["question", "documents"]).to_pylist()
    items = [
        {
            "question": clean_question(r["question"]),
            "gold": {_key(d) for d in r["documents"]},
            "documents": r["documents"],
        }
        for r in rows
    ]
    return [i for i in items if i["question"] and i["gold"]]


def _key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:32]


def index_benchmark(search: HybridSearch, items: list[dict]) -> int:
    """Indexe les sources dans une collection à part, jamais visible par l'assistant."""
    documents = {_key(d): d for item in items for d in item["documents"]}
    signature = f"benchmark|{search.embedder.name}|chunker-{CHUNKER_VERSION}"
    with search.pool.connection() as conn:
        done = conn.execute(
            "SELECT external_id FROM documents WHERE source = 'benchmark' AND pipeline = %s", (signature,)
        ).fetchall()
        if {r["external_id"] for r in done} == set(documents):
            return len(documents)
        conn.execute("DELETE FROM documents WHERE source = 'benchmark'")
        prepared = []
        for key, raw in documents.items():
            text = clean_text(raw)
            lang = detect_language(text) or "en"
            prepared.append((key, lang, chunk_blocks([Block(text, None)])))
        flat = [c.embedding_text("") for _, _, chunks in prepared for c in chunks]
        vectors = [v for batch in iter_batches(flat, 64) for v in search.embedder.embed(batch)]
        offset = 0
        for key, lang, chunks in prepared:
            row = conn.execute(
                """INSERT INTO documents (source, external_id, collection, name, pipeline, status, lang)
                   VALUES ('benchmark', %s, %s, %s, %s, 'indexed', %s) RETURNING id""",
                (key, COLLECTION, key, signature, lang),
            ).fetchone()
            insert_chunks(
                conn,
                row["id"],
                COLLECTION,
                "public",
                chunks,
                vectors[offset : offset + len(chunks)],
                FTS_CONFIGS[lang],
                search.embedder.name,
            )
            offset += len(chunks)
    with search.pool.connection() as conn:
        conn.execute("SELECT refresh_lexeme_stats(%s)", (COLLECTION,))
        conn.execute("ANALYZE chunks")
    return len(documents)


def evaluate(search: HybridSearch, items: list[dict], ks: tuple[int, ...] = (1, 5, 10), workers: int = 4) -> dict:
    report: dict = {"embedder": search.embedder.name, "questions": len(items), "arms": {}}
    for name, arms in ARMS.items():

        def rank(item: dict, arms=arms) -> tuple[int | None, float]:
            start = time.perf_counter()
            result = search.search(item["question"], top_k=30, collection=COLLECTION, arms=arms)
            elapsed = time.perf_counter() - start
            documents = list(dict.fromkeys(p.document_name for p in result.passages))
            return next((i for i, d in enumerate(documents, 1) if d in item["gold"]), None), elapsed

        with ThreadPoolExecutor(workers) as executor:
            outcomes = list(executor.map(rank, items))
        ranks, times = [r for r, _ in outcomes], sorted(t for _, t in outcomes)
        report["arms"][name] = {
            **{f"hit@{k}": round(sum(r is not None and r <= k for r in ranks) / len(items), 3) for k in ks},
            "mrr@10": round(sum(1 / r for r in ranks if r and r <= 10) / len(items), 3),
            "p95_ms": round(times[int(len(times) * 0.95)] * 1000),
        }
    return report


def save_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
