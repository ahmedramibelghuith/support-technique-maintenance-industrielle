"""File de travaux dans PostgreSQL : le webhook répond tout de suite, le worker traite ensuite."""

from __future__ import annotations

import logging
import time

from langgraph.types import Command
from psycopg import Connection
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from .db import audit
from .schemas import ReviewDecision
from .zendesk.client import Zendesk

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 5
LEASE = "15 minutes"


class Busy(RuntimeError):
    """Un autre worker traite déjà ce ticket."""


def enqueue(conn: Connection, kind: str, key: str, payload: dict) -> bool:
    row = conn.execute(
        """INSERT INTO jobs (kind, dedup_key, payload) VALUES (%s, %s, %s)
           ON CONFLICT (kind, dedup_key) WHERE status = 'queued' DO NOTHING RETURNING id""",
        (kind, key, Jsonb(payload)),
    ).fetchone()
    return row is not None


class Worker:
    def __init__(self, pool: ConnectionPool, graph, zendesk: Zendesk):
        self.pool = pool
        self.graph = graph
        self.zendesk = zendesk

    def run_forever(self, poll_s: float = 2.0) -> None:
        log.info("Worker démarré")
        while True:
            try:
                if not self.run_once():
                    time.sleep(poll_s)
            except Exception:  # base momentanément indisponible : on attend, on ne meurt pas
                log.exception("Erreur de la boucle du worker")
                time.sleep(10)

    def drain(self) -> int:
        count = 0
        while self.run_once():
            count += 1
        return count

    def run_once(self) -> bool:
        job = self._claim()
        if job is None:
            return False
        try:
            if job["kind"] == "process_ticket":
                self._process_ticket(job["payload"]["ticket_id"])
            else:
                self._resume_review(job["payload"]["review_id"])
        except Busy:
            self._release(job, "queued", None, delay_s=15, count_attempt=False)
        except Exception as exc:
            log.exception("Job %s en échec", job["id"])
            final = job["attempts"] >= MAX_ATTEMPTS
            self._release(job, "failed" if final else "queued", exc, delay_s=min(10 * 2 ** job["attempts"], 600))
            if final:
                self._alert(job)
        else:
            self._release(job, "done", None)
        return True

    def _claim(self) -> dict | None:
        with self.pool.connection() as conn:
            return conn.execute(
                f"""UPDATE jobs SET status = 'running', attempts = attempts + 1, locked_at = now()
                    WHERE id = (
                        SELECT id FROM jobs
                        WHERE (status = 'queued' AND run_after <= now())
                           OR (status = 'running' AND locked_at < now() - interval '{LEASE}')
                        ORDER BY run_after, id LIMIT 1 FOR UPDATE SKIP LOCKED)
                    RETURNING *"""
            ).fetchone()

    def _release(
        self, job: dict, status: str, exc: Exception | None, delay_s: float = 0, count_attempt: bool = True
    ) -> None:
        with self.pool.connection() as conn:
            if status == "queued":
                newer = conn.execute(
                    "SELECT 1 FROM jobs WHERE kind = %s AND dedup_key = %s AND status = 'queued' AND id <> %s",
                    (job["kind"], job["dedup_key"], job["id"]),
                ).fetchone()
                if newer:  # un job identique attend déjà : il prend le relais
                    status = "done"
            conn.execute(
                """UPDATE jobs SET status = %s, error = %s, locked_at = NULL,
                       run_after = now() + make_interval(secs => %s), attempts = attempts - %s
                   WHERE id = %s""",
                (
                    status,
                    f"{type(exc).__name__}: {exc}"[:500] if exc else None,
                    delay_s,
                    int(not count_attempt),
                    job["id"],
                ),
            )

    def _alert(self, job: dict) -> None:
        """Un ticket que l'assistant n'arrive pas à traiter ne doit pas rester invisible."""
        with self.pool.connection() as conn:
            ticket_id = job["payload"].get("ticket_id")
            if ticket_id is None:
                row = conn.execute(
                    "SELECT ticket_id FROM reviews WHERE id = %s", (job["payload"]["review_id"],)
                ).fetchone()
                ticket_id = row["ticket_id"] if row else None
            audit(conn, "job_failed", "system", ticket_id, job_id=job["id"], kind=job["kind"])
        if ticket_id:
            try:
                self.zendesk.add_note(
                    ticket_id, "[Assistant] Traitement automatique en échec : à prendre en charge.", ["ia_echec"]
                )
            except Exception:
                log.exception("Alerte impossible sur le ticket %s", ticket_id)

    # ------------------------------------------------------------------ traitements
    def _process_ticket(self, ticket_id: str) -> None:
        with self.pool.connection() as lock:
            self._lock(lock, ticket_id)
            ticket = self.zendesk.get_ticket(ticket_id)
            if ticket is None:
                return
            with self.pool.connection() as conn:
                conn.execute(
                    """UPDATE reviews SET status = 'superseded', decided_at = now()
                       WHERE ticket_id = %s AND thread_id <> %s AND status = 'pending'""",
                    (ticket.id, ticket.thread_id),
                )
            self._advance(ticket.thread_id, {"ticket": ticket.model_dump(mode="json")})

    def _resume_review(self, review_id: int) -> None:
        with self.pool.connection() as lock:
            review = lock.execute("SELECT * FROM reviews WHERE id = %s", (review_id,)).fetchone()
            self._lock(lock, review["ticket_id"])
            action = {"approved": "approve", "edited": "edit", "rejected": "reject"}[review["status"]]
            decision = ReviewDecision(
                action=action,
                reviewer=review["reviewer"],
                final_text=review["final_text"],
                comment=review["comment"] or "",
            )
            self._advance(review["thread_id"], None, Command(resume=decision.model_dump(mode="json")))

    @staticmethod
    def _lock(conn: Connection, ticket_id: str) -> None:
        """Verrou libéré à la fin de la transaction, donc même si le processus meurt."""
        row = conn.execute("SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0)) AS ok", (ticket_id,)).fetchone()
        if not row["ok"]:
            raise Busy(ticket_id)

    def _advance(self, thread_id: str, start: dict | None, resume: Command | None = None) -> None:
        """Démarre, reprend après une panne, ou transmet la décision, selon l'état enregistré du graphe."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if snapshot.interrupts:
            if resume is not None:
                self.graph.invoke(resume, config)
        elif snapshot.next:
            self.graph.invoke(None, config)
        elif not snapshot.values and start is not None:
            self.graph.invoke(start, config)
