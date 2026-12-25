from __future__ import annotations

import os
import uuid
from pathlib import Path

import psycopg
import pytest

from support_ai.config import Settings


def make_pdf(path: Path, pages: list[list[str]]) -> Path:
    """PDF minimal (texte Latin-1, police Helvetica) écrit à la main : pas de dépendance de plus."""
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    kids = []
    for lines in pages:

        def esc(s: str) -> str:
            return s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")

        stream = ("BT /F1 11 Tf 50 800 Td 14 TL " + " ".join(f"({esc(line)}) Tj T*" for line in lines) + " ET").encode(
            "cp1252"
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        content = len(objects)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>"
            % content
        )
        kids.append(len(objects))
    objects[1] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (len(kids), b" ".join(b"%d 0 R" % k for k in kids))
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(
        b"%010d 00000 n \n" % o for o in offsets
    )
    out += b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path


VARIATEUR = [
    [
        "1 Mise en service du variateur VX200",
        "Le variateur VX200 alimente les moteurs asynchrones des convoyeurs de la ligne.",
        "Avant toute intervention, consigner les énergies et attendre la décharge des condensateurs.",
        "Le couple de serrage des bornes de puissance est de 4,5 Nm sur le variateur VX200.",
    ],
    [
        "2 Codes de défaut",
        "Le défaut F0021 signale un court-circuit à la terre dans le câble du moteur.",
        "Pour le défaut F0021, débrancher le câble moteur et mesurer son isolement.",
        "Le défaut F0007 signale une surtension du bus continu pendant la décélération.",
    ],
]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    folder = tmp_path / "corpus"
    make_pdf(folder / "variateurs" / "VX200.pdf", VARIATEUR)
    make_pdf(
        folder / "Confidentiel" / "projet.pdf",
        [
            [
                "1 Projet interne",
                "Le défaut F0099 du variateur VX900 est un secret de fabrication de l'atelier.",
                "Ne pas communiquer le défaut F0099 aux clients de la ligne avant la sortie.",
            ]
        ],
    )
    return folder


@pytest.fixture(scope="session")
def database_url():
    """Base jetable, créée puis supprimée : les tests ne touchent jamais à la base de développement."""
    admin = os.environ.get("TEST_DATABASE_URL")
    if not admin:
        pytest.skip("TEST_DATABASE_URL non définie")
    name = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    url = admin.rsplit("/", 1)[0] + "/" + name
    from support_ai.app import init_database

    try:
        init_database(Settings(_env_file=None, database_url=url))
        yield url
    finally:
        with psycopg.connect(admin, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture
def settings(database_url: str, corpus: Path, tmp_path: Path) -> Settings:
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "TRUNCATE documents, chunks, sync_state, lexeme_stats, resolved_tickets, jobs, reviews, publications, audit_log,"
            " checkpoints, checkpoint_blobs, checkpoint_writes RESTART IDENTITY CASCADE"
        )
    return Settings(
        _env_file=None,
        database_url=database_url,
        local_corpus_dir=corpus,
        mock_tickets_path=tmp_path / "tickets.jsonl",
        mock_outbox_path=tmp_path / "outbox.jsonl",
        reviewer_tokens={"camille": "c" * 32},
        zendesk_webhook_secret="s3cret",
        dlp_blocked_terms=["Usine Dupont"],
        dlp_allowed_contacts=["support@example.com"],
    )
