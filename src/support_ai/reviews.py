"""File de relecture : lecture et décision. Une décision est prise une seule fois."""

from __future__ import annotations

from psycopg_pool import ConnectionPool

from .db import audit
from .jobs import enqueue
from .schemas import Finding, ReviewDecision
from .security.outbound import OutboundFilter


class ReviewNotFound(LookupError):
    pass


class ReviewConflict(RuntimeError):
    """Déjà traitée par quelqu'un d'autre, ou remplacée par un nouveau message du client."""


class ReviewBlocked(RuntimeError):
    def __init__(self, message: str, findings: list[Finding] | None = None):
        super().__init__(message)
        self.findings = findings or []


def list_reviews(pool: ConnectionPool, status: str = "pending", limit: int = 50) -> list[dict]:
    """Les alertes de sécurité d'abord, puis les plus anciennes."""
    with pool.connection() as conn:
        return conn.execute(
            """SELECT id, ticket_id, level, status, created_at, payload->'ticket'->>'subject' AS subject,
                      jsonb_array_length(coalesce(payload->'warnings', '[]')) AS warnings,
                      (payload->>'blocked')::boolean AS blocked
               FROM reviews WHERE status = %s ORDER BY (level = 'HUMAN') DESC, created_at LIMIT %s""",
            (status, limit),
        ).fetchall()


def get_review(pool: ConnectionPool, review_id: int) -> dict:
    with pool.connection() as conn:
        row = conn.execute("SELECT * FROM reviews WHERE id = %s", (review_id,)).fetchone()
    if row is None:
        raise ReviewNotFound(review_id)
    return row


def decide(pool: ConnectionPool, outbound: OutboundFilter, review_id: int, decision: ReviewDecision) -> dict:
    with pool.connection() as conn:
        row = conn.execute("SELECT * FROM reviews WHERE id = %s FOR UPDATE", (review_id,)).fetchone()
        if row is None:
            raise ReviewNotFound(review_id)
        if row["status"] != "pending":
            raise ReviewConflict(f"Relecture déjà clôturée ({row['status']})")

        payload = row["payload"]
        final_text = None
        if decision.action == "approve":
            if payload["blocked"]:
                raise ReviewBlocked("Le filtre sortant bloque ce brouillon : il faut le modifier")
            if not (payload["text"] or "").strip():
                raise ReviewBlocked("Aucun brouillon à approuver : rédiger une réponse")
            final_text = payload["text"]
        elif decision.action == "edit":
            report = outbound.apply(decision.final_text or "", payload["ticket"].get("requester_email", ""))
            if report.blocked:
                raise ReviewBlocked("Le texte modifié contient des données interdites", report.findings)
            if not report.text.strip():
                raise ReviewBlocked("Réponse vide")
            final_text = report.text

        status = {"approve": "approved", "edit": "edited", "reject": "rejected"}[decision.action]
        conn.execute(
            """UPDATE reviews SET status = %s, reviewer = %s, final_text = %s, comment = %s, decided_at = now()
               WHERE id = %s""",
            (status, decision.reviewer, final_text, decision.comment, review_id),
        )
        # Même transaction : une décision enregistrée est forcément suivie d'effet.
        enqueue(conn, "resume_review", str(review_id), {"review_id": review_id})
        audit(conn, f"review_{status}", decision.reviewer, row["ticket_id"], review_id=review_id)
    return {"id": review_id, "status": status, "final_text": final_text}
