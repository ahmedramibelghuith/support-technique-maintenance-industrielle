"""Accès Zendesk : API réelle, ou version simulée sur fichiers JSONL."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Protocol

import httpx

from ..config import Settings
from ..schemas import Ticket
from ..textutils import clean_text

log = logging.getLogger(__name__)


class ZendeskError(RuntimeError):
    """L'opération n'a pas eu lieu : on peut réessayer."""


class ZendeskUncertain(RuntimeError):
    """Délai dépassé après l'envoi : la réponse est peut-être partie. Ne pas réessayer automatiquement."""


class Zendesk(Protocol):
    def get_ticket(self, ticket_id: str) -> Ticket | None:
        """None si le ticket n'attend pas de réponse (dernier message écrit par un agent, ticket clos…)."""

    def reply(self, ticket_id: str, text: str, tags: list[str]) -> None: ...

    def add_note(self, ticket_id: str, text: str, tags: list[str]) -> None: ...


class ZendeskClient:
    def __init__(self, subdomain: str, email: str, api_token: str, client: httpx.Client | None = None):
        self._http = client or httpx.Client(timeout=30)
        self._http.base_url = f"https://{subdomain}.zendesk.com/api/v2/"
        self._http.auth = httpx.BasicAuth(f"{email}/token", api_token)

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        ticket = self._get(f"tickets/{int(ticket_id)}.json")["ticket"]
        if ticket["status"] in ("closed", "solved"):
            return None
        page = self._get(
            f"tickets/{int(ticket_id)}/comments.json", {"include": "users", "sort_order": "desc", "per_page": 30}
        )
        users = {u["id"]: u for u in page.get("users", [])}
        comments = [c for c in page["comments"] if c.get("public")]

        def from_customer(comment: dict) -> bool:
            return users.get(comment["author_id"], {}).get("role") == "end-user"

        if not comments or not from_customer(comments[0]):
            return None
        # Les messages successifs du client depuis la dernière réponse d'un agent forment la demande.
        count = next((i for i, c in enumerate(comments) if not from_customer(c)), len(comments))
        latest, older = comments[:count], comments[count : count + 6]
        requester = users.get(ticket["requester_id"]) or users[comments[0]["author_id"]]
        return Ticket(
            id=str(ticket["id"]),
            subject=clean_text(ticket.get("subject") or ""),
            body=clean_text("\n\n".join(c["plain_body"] or "" for c in reversed(latest))),
            history=clean_text(
                "\n\n".join(
                    f"{'Client' if from_customer(c) else 'Support'} : {c['plain_body']}" for c in reversed(older)
                )
            ),
            requester_name=requester.get("name") or "",
            requester_email=requester.get("email") or "",
            comment_id=str(comments[0]["id"]),
            updated_at=ticket.get("updated_at", ""),
            tags=ticket.get("tags", []),
        )

    def reply(self, ticket_id: str, text: str, tags: list[str]) -> None:
        self._comment(ticket_id, text, public=True, extra={"status": "pending"})
        self._tag(ticket_id, tags)

    def add_note(self, ticket_id: str, text: str, tags: list[str]) -> None:
        self._comment(ticket_id, text, public=False)
        self._tag(ticket_id, tags)

    def _comment(self, ticket_id: str, text: str, public: bool, extra: dict | None = None) -> None:
        body = {"ticket": {"comment": {"body": text, "public": public}, **(extra or {})}}
        try:
            response = self._http.put(f"tickets/{int(ticket_id)}.json", json=body)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            raise ZendeskError(f"Connexion impossible : {exc}") from exc
        except httpx.TransportError as exc:
            raise ZendeskUncertain(str(exc)) from exc
        if response.status_code >= 500:
            raise ZendeskUncertain(f"HTTP {response.status_code}")
        if response.is_error:
            raise ZendeskError(f"HTTP {response.status_code}")

    def _tag(self, ticket_id: str, tags: list[str]) -> None:
        """PUT ajoute des tags sans remplacer les existants. Un échec ici est sans gravité."""
        if not tags:
            return
        try:
            self._http.put(f"tickets/{int(ticket_id)}/tags.json", json={"tags": tags}).raise_for_status()
        except httpx.HTTPError as exc:
            log.warning("Tags non ajoutés au ticket %s : %s", ticket_id, exc)

    def _get(self, path: str, params: dict | None = None) -> dict:
        for attempt in range(4):
            try:
                response = self._http.get(path, params=params)
            except httpx.TransportError as exc:
                if attempt == 3:
                    raise ZendeskError(str(exc)) from exc
                time.sleep(2**attempt)
                continue
            if (response.status_code == 429 or response.status_code >= 500) and attempt < 3:
                time.sleep(min(float(response.headers.get("Retry-After") or 2**attempt), 60))
                continue
            if response.is_error:
                raise ZendeskError(f"GET {path} : HTTP {response.status_code}")
            return response.json()
        raise ZendeskError(f"GET {path} : trop d'échecs")


class MockZendesk:
    """Lit les tickets dans un JSONL et écrit ce qui serait envoyé dans une « boîte d'envoi »."""

    def __init__(self, tickets_path: Path, outbox: Path):
        self._tickets = tickets_path
        self._outbox = outbox

    def all_tickets(self) -> list[dict]:
        lines = self._tickets.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        fields = Ticket.model_fields
        for raw in self.all_tickets():
            if str(raw["id"]) == str(ticket_id):
                return Ticket(**{k: v for k, v in raw.items() if k in fields})
        raise ZendeskError(f"Ticket {ticket_id} inconnu")

    def reply(self, ticket_id: str, text: str, tags: list[str]) -> None:
        self._write("reply", ticket_id, text, tags)

    def add_note(self, ticket_id: str, text: str, tags: list[str]) -> None:
        self._write("internal_note", ticket_id, text, tags)

    def _write(self, kind: str, ticket_id: str, text: str, tags: list[str]) -> None:
        self._outbox.parent.mkdir(parents=True, exist_ok=True)
        with self._outbox.open("a", encoding="utf-8") as out:
            out.write(
                json.dumps({"kind": kind, "ticket_id": ticket_id, "text": text, "tags": tags}, ensure_ascii=False)
                + "\n"
            )


def verify_webhook(secret: str, signature: str, timestamp: str, body: bytes, now: float | None = None) -> bool:
    """Signature Zendesk : base64(HMAC-SHA256(timestamp + corps)). Rejette aussi les rejeux de plus de 10 min."""
    expected = base64.b64encode(hmac.new(secret.encode(), timestamp.encode() + body, hashlib.sha256).digest())
    if not hmac.compare_digest(expected, signature.encode()):
        return False
    try:
        sent_at = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return False
    return abs((now if now is not None else time.time()) - sent_at) <= 600


def make_zendesk(settings: Settings) -> Zendesk:
    if settings.zendesk_backend == "api":
        return ZendeskClient(
            settings.zendesk_subdomain, settings.zendesk_email, settings.zendesk_api_token.get_secret_value()
        )
    return MockZendesk(settings.mock_tickets_path, settings.mock_outbox_path)
