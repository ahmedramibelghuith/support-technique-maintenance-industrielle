"""Commandes : `supportai --help`."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

from . import reviews
from .app import init_database, open_core, open_worker
from .config import ROOT, get_settings
from .jobs import enqueue
from .schemas import ReviewDecision
from .textutils import extract_codes
from .zendesk.client import MockZendesk

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Assistant de support – maintenance industrielle")


@app.callback()
def _setup(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("support_ai").setLevel(logging.INFO)
    logging.getLogger("pypdf").setLevel(logging.ERROR)


def _print(data) -> None:
    typer.echo(json.dumps(data, indent=2, ensure_ascii=False, default=str))


@app.command("init-db")
def init_db() -> None:
    """Crée ou met à jour le schéma."""
    init_database(get_settings())
    typer.echo("Base prête.")


@app.command()
def ingest(limit: int = typer.Option(None, help="Nombre maximal de documents"), sync: bool = True) -> None:
    """Synchronise la source documentaire, puis indexe les documents en attente. Peut être relancé à volonté."""
    from .ingestion.parser import make_parser
    from .ingestion.pipeline import IngestionPipeline
    from .ingestion.sources import make_source

    settings = get_settings()
    with open_core(settings) as core:
        pipeline = IngestionPipeline(
            core.pool,
            make_source(settings),
            make_parser(settings),
            core.embedder,
            settings.confidential_folders,
            settings.max_document_mb,
        )
        if sync:
            _print({"sync": pipeline.sync(), "a_reindexer": pipeline.requeue_outdated()})
        _print({"traitement": pipeline.process(limit)})


@app.command()
def status() -> None:
    """État du corpus, de la file et des relectures."""
    with open_core(get_settings()) as core, core.pool.connection() as conn:

        def rows(sql: str) -> dict:
            return {r["key"]: r["n"] for r in conn.execute(sql).fetchall()}

        _print(
            {
                "documents": rows(
                    "SELECT source || '/' || status AS key, count(*) AS n FROM documents GROUP BY 1 ORDER BY 1"
                ),
                "chunks": rows(
                    "SELECT collection || '/' || embedding_model AS key, count(*) AS n FROM chunks GROUP BY 1"
                ),
                "jobs": rows("SELECT kind || '/' || status AS key, count(*) AS n FROM jobs GROUP BY 1 ORDER BY 1"),
                "relectures": rows(
                    "SELECT level || '/' || status AS key, count(*) AS n FROM reviews GROUP BY 1 ORDER BY 1"
                ),
                "echecs_ingestion": conn.execute(
                    "SELECT name, error FROM documents WHERE status = 'failed' ORDER BY id LIMIT 20"
                ).fetchall(),
            }
        )


@app.command()
def search(query: str, top_k: int = 5) -> None:
    """Teste la recherche hybride."""
    with open_core(get_settings()) as core:
        result = core.search.search(query, top_k=top_k)
    typer.echo(f"Preuve {'forte' if result.strong else 'faible'} : {result.reason}\n")
    for i, p in enumerate(result.passages, 1):
        typer.echo(f"P{i} {p.location} [{', '.join(p.matched_by)}] score={p.score:.4f}")
        typer.echo("   " + " ".join(p.content.split())[:240] + "\n")


@app.command("import-resolved")
def import_resolved(path: Path = ROOT / "data" / "tickets_resolus_synthetiques.jsonl") -> None:
    """Importe des tickets résolus (JSONL), en masquant les données personnelles avant stockage."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = 0
    with open_core(get_settings()) as core:
        for row in rows:
            reports = [core.outbound.apply(row[k]) for k in ("subject", "problem", "resolution")]
            if any(r.blocked for r in reports):
                typer.echo(f"Ignoré (contenu bloqué par le filtre) : {row['ticket_id']}")
                continue
            subject, problem, resolution = (r.text for r in reports)
            text = f"{subject}\n{problem}"
            with core.pool.connection() as conn:
                conn.execute(
                    """INSERT INTO resolved_tickets VALUES (%s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (ticket_id) DO UPDATE SET subject = EXCLUDED.subject, problem = EXCLUDED.problem,
                           resolution = EXCLUDED.resolution, codes = EXCLUDED.codes, embedding = EXCLUDED.embedding,
                           embedding_model = EXCLUDED.embedding_model""",
                    (
                        str(row["ticket_id"]),
                        subject,
                        problem,
                        resolution,
                        extract_codes(text),
                        core.embedder.embed([text])[0],
                        core.embedder.name,
                    ),
                )
            kept += 1
    typer.echo(f"{kept} tickets résolus importés.")


@app.command()
def demo() -> None:
    """Met en file tous les tickets synthétiques et les traite (ZENDESK_BACKEND=mock)."""
    settings = get_settings()
    if settings.zendesk_backend != "mock":
        raise typer.BadParameter("demo est réservé au mode mock")
    with open_worker(settings) as (core, worker):
        tickets = MockZendesk(settings.mock_tickets_path, settings.mock_outbox_path).all_tickets()
        with core.pool.connection() as conn:
            for ticket in tickets:
                enqueue(conn, "process_ticket", str(ticket["id"]), {"ticket_id": str(ticket["id"])})
        typer.echo(f"{worker.drain()} jobs traités.")
    list_reviews()


@app.command()
def worker(once: bool = typer.Option(False, help="S'arrête quand la file est vide")) -> None:
    """Traite les tickets et envoie les réponses validées."""
    with open_worker(get_settings()) as (_, instance):
        if once:
            typer.echo(f"{instance.drain()} jobs traités.")
        else:
            instance.run_forever()


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8787) -> None:
    """Lance l'API et l'écran de relecture."""
    import uvicorn

    uvicorn.run("support_ai.api.main:create_app", factory=True, host=host, port=port)


@app.command("reviews")
def list_reviews(status: str = "pending") -> None:
    """Liste les relectures."""
    with open_core(get_settings()) as core:
        for r in reviews.list_reviews(core.pool, status, 200):
            flags = (" BLOQUÉ" if r["blocked"] else "") + (f" {r['warnings']} alerte(s)" if r["warnings"] else "")
            typer.echo(f"{r['id']:>4} ticket {r['ticket_id']:<6} {r['level']:<5} {r['subject']}{flags}")


@app.command()
def review(review_id: int) -> None:
    """Affiche un brouillon et ses alertes."""
    with open_core(get_settings()) as core:
        payload = reviews.get_review(core.pool, review_id)["payload"]
    typer.echo(f"[{payload['route']['rule']}] {', '.join(payload['route']['reasons'])}")
    typer.echo(f"Généré par : {payload['draft']['generated_by']}")
    typer.echo(f"\n--- Client ---\n{payload['ticket']['body']}\n\n--- Brouillon ---\n{payload['text']}\n")
    for warning in payload["warnings"]:
        typer.echo(f"! {warning}")
    for finding in payload["findings"]:
        typer.echo(f"! filtre {finding['action']} : {finding['kind']} ({finding['excerpt']})")


@app.command()
def decide(review_id: int, action: str, reviewer: str = typer.Option(...), text: str = None, comment: str = "") -> None:
    """Décision : approve, edit (avec --text) ou reject. Le worker effectue ensuite l'envoi."""
    decision = ReviewDecision(action=action, reviewer=reviewer, final_text=text, comment=comment)
    with open_core(get_settings()) as core:
        _print(reviews.decide(core.pool, core.outbound, review_id, decision))


@app.command("eval-routing")
def eval_routing() -> None:
    """Compare le routage aux étiquettes des tickets synthétiques."""
    from .evaluation.routing import evaluate

    settings = get_settings()
    rows = MockZendesk(settings.mock_tickets_path, settings.mock_outbox_path).all_tickets()
    with open_core(settings) as core:
        _print(evaluate(core.router, rows))


@app.command("eval-retrieval")
def eval_retrieval(
    path: Path = Path("data/benchmarks/panasonic_qa_test.parquet"),
    limit: int = typer.Option(None, help="Nombre de questions"),
    output: Path = Path("data/benchmarks/retrieval_report.json"),
) -> None:
    """Mesure hit@k et MRR en texte seul, vecteur seul et hybride."""
    from .evaluation.retrieval import evaluate, index_benchmark, load_benchmark, save_report

    items = load_benchmark(path)
    with open_core(get_settings()) as core:
        documents = index_benchmark(core.search, items)
        report = {"documents": documents, **evaluate(core.search, items[:limit])}
    save_report(report, output)
    _print(report)


if __name__ == "__main__":
    app()
