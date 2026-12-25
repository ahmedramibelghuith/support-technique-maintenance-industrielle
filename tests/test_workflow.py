"""Tests de bout en bout sur PostgreSQL, avec le LLM substitut et Zendesk simulé."""

import base64
import hashlib
import hmac
import json
import shutil
from datetime import UTC, datetime

import pytest
from conftest import make_pdf
from fastapi.testclient import TestClient

from support_ai import reviews
from support_ai.api.main import create_app
from support_ai.app import open_core, open_worker
from support_ai.ingestion.parser import PypdfParser
from support_ai.ingestion.pipeline import IngestionPipeline
from support_ai.ingestion.sources import LocalFolderSource
from support_ai.jobs import enqueue
from support_ai.llm import StubLLM, ToolCall, Turn
from support_ai.schemas import LLMAnswer, ReviewDecision
from support_ai.zendesk.client import ZendeskError, ZendeskUncertain

pytestmark = pytest.mark.db


def pipeline(core, folder):
    return IngestionPipeline(core.pool, LocalFolderSource(folder), PypdfParser(), core.embedder, ["confidentiel"])


def ingest(core, folder):
    p = pipeline(core, folder)
    return p.sync(), p.process()


def write_tickets(settings, *tickets):
    base = {"requester_name": "Camille", "requester_email": "camille@example.com", "comment_id": "1"}
    settings.mock_tickets_path.write_text("\n".join(json.dumps(base | t) for t in tickets), encoding="utf-8")


def submit(core, ticket_id="1"):
    with core.pool.connection() as conn:
        enqueue(conn, "process_ticket", ticket_id, {"ticket_id": ticket_id})


def replies(settings):
    if not settings.mock_outbox_path.exists():
        return []
    rows = [json.loads(line) for line in settings.mock_outbox_path.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["kind"] == "reply"]


def decide(core, review_id, action="approve", text=None):
    return reviews.decide(
        core.pool, core.outbound, review_id, ReviewDecision(action=action, reviewer="camille", final_text=text)
    )


def retry_now(core):
    with core.pool.connection() as conn:
        conn.execute("UPDATE jobs SET run_after = now()")


# ---------------------------------------------------------------- ingestion et recherche
def test_ingestion_is_incremental(settings, corpus):
    with open_core(settings) as core:
        assert ingest(core, corpus) == ({"created": 2, "deleted": 0}, {"indexed": 2})
        assert ingest(core, corpus) == ({"unchanged": 2, "deleted": 0}, {})

        shutil.move(corpus / "variateurs" / "VX200.pdf", corpus / "VX200.pdf")
        sync, processed = ingest(core, corpus)
        assert sync == {"created": 1, "unchanged": 1, "deleted": 1} and processed == {"indexed": 1}

        make_pdf(
            corpus / "VX200.pdf",
            [["1 Nouvelle version", "Le couple de serrage des bornes de puissance passe à 6 Nm sur ce variateur."]],
        )
        assert ingest(core, corpus)[0]["updated"] == 1
        found = " ".join(p.content for p in core.search.search("couple de serrage des bornes").passages)
        assert "6 Nm" in found and "4,5 Nm" not in found


def test_corrupted_pdf_fails_without_blocking_others(settings, corpus):
    (corpus / "casse.pdf").write_bytes(b"%PDF-1.4 n'importe quoi")
    with open_core(settings) as core:
        _, processed = ingest(core, corpus)
        assert processed == {"indexed": 2, "retry": 2, "failed": 1}


def test_hybrid_search(settings, corpus):
    with open_core(settings) as core:
        ingest(core, corpus)
        result = core.search.search("Que signifie le défaut f0021 ?")
        assert result.strong and "F0021" in result.passages[0].content and "code" in result.passages[0].matched_by
        assert result.passages[0].page_start == 2
        # Insensible aux accents
        assert core.search.search("deceleration surtension", arms=("fts",)).passages
        # Confidentiel : jamais renvoyé, même en cherchant son code exact
        assert all("F0099" not in p.content for p in core.search.search("défaut F0099 VX900").passages)
        for odd in ("", "   ", "\\ ' \" & | ! ( ) :*", "'\\'; DROP TABLE chunks; --", "🔧"):
            core.search.search(odd)


def test_rare_terms_outweigh_common_ones(settings, corpus):
    filler = [f"Le moteur de la pompe numéro {i} entraîne la pompe par un accouplement standard." for i in range(40)]
    for i in range(12):
        make_pdf(corpus / f"pompe{i}.pdf", [[f"1 Pompe {i}", *filler]])
    make_pdf(
        corpus / "presse.pdf",
        [["1 Presse", "Le presse-étoupe se resserre progressivement, machine en rotation lente."]],
    )
    with open_core(settings) as core:
        ingest(core, corpus)
        found = core.search.search(
            "Sur le moteur de la pompe, comment régler le presse-étoupe ?", arms=("fts",)
        ).passages
        assert found[0].document_name == "presse.pdf"
        with core.pool.connection() as conn:
            terms = conn.execute(
                "SELECT * FROM query_terms('pompe pompe presse-étoupe inexistant', 'manuals', 2)"
            ).fetchall()
        assert len(terms) == 2 and all(t["idf"] > 1 for t in terms)


# ---------------------------------------------------------------- parcours d'un ticket
def test_n2_ticket_waits_for_approval_then_is_sent_once(settings, corpus):
    write_tickets(
        settings, {"id": "1", "subject": "Défaut F0021", "body": "Que signifie le défaut F0021 sur le variateur ?"}
    )
    with open_worker(settings) as (core, worker):
        ingest(core, corpus)
        submit(core)
        submit(core)  # webhook reçu deux fois
        assert worker.drain() == 1
        [pending] = reviews.list_reviews(core.pool)
        assert pending["level"] == "N2"
        payload = reviews.get_review(core.pool, pending["id"])["payload"]
        assert "court-circuit" in payload["text"] and "Sources : VX200.pdf, p. 2" in payload["text"]
        assert replies(settings) == []  # rien ne part sans validation

        decide(core, pending["id"])
        with pytest.raises(reviews.ReviewConflict):
            decide(core, pending["id"], "reject")
        worker.drain()
        assert [r["text"] for r in replies(settings)] == [payload["text"]]

        submit(core)  # le même message n'est pas retraité
        worker.drain()
        assert len(replies(settings)) == 1 and reviews.list_reviews(core.pool) == []


def test_every_level_and_rejection(settings, corpus):
    write_tickets(
        settings,
        {"id": "1", "subject": "Notice", "body": "Pouvez-vous m'envoyer la notice de la pompe ?"},
        {
            "id": "2",
            "subject": "Panne",
            "body": "Le variateur VX200 s'arrête parfois sans raison, surtension du bus continu ?",
        },
        {"id": "3", "subject": "Accident", "body": "Un opérateur est blessé."},
    )
    with open_worker(settings) as (core, worker):
        ingest(core, corpus)
        for i in "123":
            submit(core, i)
        worker.drain()
        pending = {r["ticket_id"]: r for r in reviews.list_reviews(core.pool)}
        assert {k: v["level"] for k, v in pending.items()} == {"1": "N1", "2": "N3", "3": "HUMAN"}
        assert reviews.list_reviews(core.pool)[0]["ticket_id"] == "3"  # sécurité en tête
        with pytest.raises(reviews.ReviewBlocked):
            decide(core, pending["3"]["id"])  # rien à approuver
        decide(core, pending["2"]["id"], "reject")
        decide(core, pending["1"]["id"])
        worker.drain()
        assert [r["ticket_id"] for r in replies(settings)] == ["1"]


class ScriptedLLM(StubLLM):
    """Joue un modèle qui se trompe : outil inconnu, mauvais arguments, citation et couple inventés, fuite."""

    name = "scripted"

    def __init__(self, answer):
        self.answer = answer
        self.seen = []

    def chat(self, messages, tools):
        self.seen = messages
        step = sum(m["role"] == "assistant" for m in messages)
        script = [
            ("delete_ticket", "{}"),
            ("search_documentation", '{"q": 1}'),
            ("search_documentation", '{"query": "F0021"}'),
        ]
        name, arguments = script[min(step, 2)]
        return Turn("", [ToolCall(f"call{step:05}", name, arguments)])

    def structured(self, messages, schema):
        return LLMAnswer(**self.answer)


def run_scripted(settings, corpus, answer):
    write_tickets(settings, {"id": "1", "subject": "Panne", "body": "Le variateur s'arrête parfois."})
    worker_context = open_worker(settings)
    core, worker = worker_context.__enter__()
    ingest(core, corpus)
    llm = ScriptedLLM(answer)
    worker.graph.nodes["n3_agent"].bound.func.__self__.s.llm = llm
    submit(core)
    worker.drain()
    return worker_context, core, worker, llm


def test_agent_errors_are_contained(settings, corpus):
    answer = {
        "sufficient": True,
        "answer": "Serrer à 99 Nm. Contact interne : 192.168.1.4",
        "citations": ["P1", "P77"],
        "missing_information": [],
        "confidence": "high",
    }
    context, core, worker, llm = run_scripted(settings, corpus, answer)
    try:
        tool_messages = [m["content"] for m in llm.seen if m["role"] == "tool"]
        assert "outil inconnu" in tool_messages[0] and "arguments invalides" in tool_messages[1]
        assert sum(m["role"] == "assistant" for m in llm.seen) == settings.agent_max_steps - 1  # boucle bornée
        payload = reviews.get_review(core.pool, 1)["payload"]
        warnings = " ".join(payload["warnings"])
        assert "P77" in warnings and "99 Nm" in warnings
        assert "192.168" not in payload["text"] and payload["draft"]["citations"] == ["P1"]
    finally:
        context.__exit__(None, None, None)


def test_blocked_draft_needs_a_clean_edit(settings, corpus):
    answer = {
        "sufficient": True,
        "answer": "Même panne que chez Usine Dupont.",
        "citations": [],
        "missing_information": [],
        "confidence": "low",
    }
    context, core, worker, _ = run_scripted(settings, corpus, answer)
    try:
        with pytest.raises(reviews.ReviewBlocked):
            decide(core, 1)
        with pytest.raises(reviews.ReviewBlocked):
            decide(core, 1, "edit", "Comme à l'usine dupont")
        decide(core, 1, "edit", "Contrôlez le câble. Tél. 06 12 34 56 78")
        worker.drain()
        assert replies(settings)[0]["text"] == "Contrôlez le câble. Tél. [téléphone retiré]"
    finally:
        context.__exit__(None, None, None)


# ---------------------------------------------------------------- incidents
def prepare_n1(settings, core, worker):
    write_tickets(settings, {"id": "1", "subject": "Notice", "body": "Pouvez-vous m'envoyer la notice de la pompe ?"})
    submit(core)
    worker.drain()
    return reviews.list_reviews(core.pool)[0]["id"]


def test_new_customer_message_supersedes_the_draft(settings):
    with open_worker(settings) as (core, worker):
        first = prepare_n1(settings, core, worker)
        write_tickets(
            settings,
            {"id": "1", "subject": "Notice", "body": "Finalement, un opérateur est blessé.", "comment_id": "2"},
        )
        submit(core)
        worker.drain()
        [current] = reviews.list_reviews(core.pool)
        assert current["level"] == "HUMAN" and reviews.get_review(core.pool, first)["status"] == "superseded"


def test_message_arriving_just_after_approval_cancels_the_send(settings):
    with open_worker(settings) as (core, worker):
        review = prepare_n1(settings, core, worker)
        decide(core, review)
        write_tickets(settings, {"id": "1", "subject": "Notice", "body": "Autre chose", "comment_id": "2"})
        worker.drain()
        assert replies(settings) == []


def test_zendesk_failure_is_retried_but_uncertain_send_is_not(settings, monkeypatch):
    with open_worker(settings) as (core, worker):
        real, errors = worker.zendesk.reply, [ZendeskError("422"), None]

        def flaky(*args):
            if error := errors.pop(0):
                raise error
            real(*args)

        monkeypatch.setattr(worker.zendesk, "reply", flaky)
        decide(core, prepare_n1(settings, core, worker))
        worker.drain()
        assert replies(settings) == []
        retry_now(core)
        worker.drain()
        assert len(replies(settings)) == 1


def test_uncertain_send_is_never_repeated(settings, monkeypatch):
    calls = []
    with open_worker(settings) as (core, worker):

        def timeout(*args):
            calls.append(args)
            raise ZendeskUncertain("délai")

        monkeypatch.setattr(worker.zendesk, "reply", timeout)
        decide(core, prepare_n1(settings, core, worker))
        worker.drain()
        retry_now(core)
        worker.drain()
        with core.pool.connection() as conn:
            assert conn.execute("SELECT status FROM publications").fetchone()["status"] == "uncertain"
    assert len(calls) == 1


# ---------------------------------------------------------------- API
def sign(body: bytes) -> dict:
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    digest = hmac.new(b"s3cret", stamp.encode() + body, hashlib.sha256).digest()
    return {
        "X-Zendesk-Webhook-Signature": base64.b64encode(digest).decode(),
        "X-Zendesk-Webhook-Signature-Timestamp": stamp,
    }


def test_api(settings):
    with open_worker(settings) as (core, worker), TestClient(create_app(settings)) as client:
        write_tickets(
            settings, {"id": "1", "subject": "Notice", "body": "Pouvez-vous m'envoyer la notice de la pompe ?"}
        )
        assert client.get("/health").json() == {"status": "ok"}
        body = b'{"ticket_id": "1"}'
        assert client.post("/webhooks/zendesk", content=body).status_code == 401
        assert client.post("/webhooks/zendesk", content=body, headers=sign(body)).json() == {"queued": True}
        assert client.post("/webhooks/zendesk", content=b"[]", headers=sign(b"[]")).status_code == 422
        worker.drain()

        assert client.get("/api/reviews").status_code == 401
        assert client.get("/api/reviews", headers={"Authorization": "Bearer "}).status_code == 401
        auth = {"Authorization": "Bearer " + "c" * 32}
        [review] = client.get("/api/reviews", headers=auth).json()
        url = f"/api/reviews/{review['id']}/decision"
        leak = client.post(url, headers=auth, json={"action": "edit", "final_text": "mot de passe : azerty12"})
        assert leak.status_code == 422 and leak.json()["detail"]["findings"][0]["kind"] == "credential"
        assert client.post(url, headers=auth, json={"action": "approve"}).json()["status"] == "approved"
        assert client.post(url, headers=auth, json={"action": "approve"}).status_code == 409
        assert client.get("/api/reviews/999", headers=auth).status_code == 404
        assert "default-src 'none'" in client.get("/").headers["content-security-policy"]
        worker.drain()
        assert len(replies(settings)) == 1
