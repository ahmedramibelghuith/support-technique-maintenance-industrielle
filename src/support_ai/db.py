"""Accès PostgreSQL : pool, schéma, journal d'audit."""

from __future__ import annotations

from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from .config import ROOT


def init_schema(database_url: str) -> None:
    sql = (ROOT / "sql" / "001_schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(sql)


def make_pool(database_url: str, max_size: int = 10) -> ConnectionPool:
    """Pool applicatif. Lancer `init_schema` avant : le type `vector` doit exister."""
    return ConnectionPool(
        database_url,
        min_size=1,
        max_size=max_size,
        kwargs={"row_factory": dict_row},
        configure=_configure,
        open=True,
    )


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)
    conn.commit()


def make_checkpoint_pool(database_url: str) -> ConnectionPool:
    """Pool dédié au checkpointer LangGraph, qui exige l'autocommit."""
    return ConnectionPool(
        database_url,
        min_size=1,
        max_size=4,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )


def audit(conn: psycopg.Connection, event: str, actor: str, ticket_id: str | None = None, **details: Any) -> None:
    """Trace un événement. Ne jamais y mettre le texte des tickets : uniquement des identifiants et décisions."""
    conn.execute(
        "INSERT INTO audit_log (ticket_id, actor, event, details) VALUES (%s, %s, %s, %s)",
        (ticket_id, actor, event, Jsonb(details)),
    )
