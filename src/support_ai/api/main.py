"""API HTTP : webhook Zendesk et relecture humaine. Aucun modèle n'est chargé dans ce processus."""

# Pas de `from __future__ import annotations` ici : FastAPI doit pouvoir évaluer l'alias local `Reviewer`,
# sinon l'authentification devient un simple paramètre d'URL.
import hmac
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .. import reviews
from ..app import make_outbound
from ..config import Settings, get_settings
from ..db import make_pool
from ..jobs import enqueue
from ..schemas import ReviewDecision
from ..zendesk.client import verify_webhook

_PAGE = (Path(__file__).parent / "review.html").read_text(encoding="utf-8")
MAX_WEBHOOK_BYTES = 64 * 1024


class DecisionIn(BaseModel):
    action: Literal["approve", "edit", "reject"]
    final_text: str | None = Field(None, max_length=20_000)
    comment: str = Field("", max_length=2_000)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    outbound = make_outbound(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with make_pool(settings.database_url) as pool:
            app.state.pool = pool
            yield

    app = FastAPI(
        title="Support technique – relecture", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )

    def reviewer(authorization: Annotated[str, Header()] = "") -> str:
        """Le nom du relecteur vient du jeton, jamais du corps de la requête."""
        given = authorization.removeprefix("Bearer ").encode()
        found = None
        for name, token in settings.reviewer_tokens.items():
            if hmac.compare_digest(given, token.get_secret_value().encode()):
                found = name
        if found is None:
            raise HTTPException(401, "Jeton de relecteur invalide", {"WWW-Authenticate": "Bearer"})
        return found

    Reviewer = Annotated[str, Depends(reviewer)]

    @app.get("/health")
    def health(request: Request) -> dict:
        with request.app.state.pool.connection(timeout=3) as conn:
            conn.execute("SELECT 1")
        return {"status": "ok"}

    @app.post("/webhooks/zendesk", status_code=202)
    async def zendesk_webhook(request: Request) -> dict:
        secret = settings.zendesk_webhook_secret.get_secret_value()
        if not secret:
            raise HTTPException(503, "Webhook non configuré")
        body = b""
        async for part in request.stream():
            body += part
            if len(body) > MAX_WEBHOOK_BYTES:
                raise HTTPException(413)
        signature = request.headers.get("x-zendesk-webhook-signature", "")
        timestamp = request.headers.get("x-zendesk-webhook-signature-timestamp", "")
        if not verify_webhook(secret, signature, timestamp, body):
            raise HTTPException(401, "Signature invalide")
        try:
            ticket_id = str(int(json.loads(body)["ticket_id"]))
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(422, 'Corps attendu : {"ticket_id": "{{ticket.id}}"}') from exc

        def push() -> bool:
            with request.app.state.pool.connection() as conn:
                return enqueue(conn, "process_ticket", ticket_id, {"ticket_id": ticket_id})

        return {"queued": await run_in_threadpool(push)}

    @app.get("/api/reviews")
    def list_reviews(
        request: Request,
        _: Reviewer,
        status: Literal["pending", "approved", "edited", "rejected", "superseded"] = "pending",
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[dict]:
        return reviews.list_reviews(request.app.state.pool, status, limit)

    @app.get("/api/reviews/{review_id}")
    def get_review(request: Request, review_id: int, _: Reviewer) -> dict:
        try:
            return reviews.get_review(request.app.state.pool, review_id)
        except reviews.ReviewNotFound as exc:
            raise HTTPException(404, "Relecture inconnue") from exc

    @app.post("/api/reviews/{review_id}/decision")
    def decide(request: Request, review_id: int, body: DecisionIn, name: Reviewer) -> dict:
        decision = ReviewDecision(reviewer=name, **body.model_dump())
        try:
            return reviews.decide(request.app.state.pool, outbound, review_id, decision)
        except reviews.ReviewNotFound as exc:
            raise HTTPException(404, "Relecture inconnue") from exc
        except reviews.ReviewConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except reviews.ReviewBlocked as exc:
            raise HTTPException(422, {"message": str(exc), "findings": [f.model_dump() for f in exc.findings]}) from exc

    @app.get("/", response_class=HTMLResponse)
    def page() -> HTMLResponse:
        return HTMLResponse(
            _PAGE,
            headers={
                "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
            },
        )

    return app
