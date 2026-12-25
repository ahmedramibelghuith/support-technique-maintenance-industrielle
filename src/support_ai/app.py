"""Assemblage des composants à partir de la configuration."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from .agent.graph import Services, build_graph
from .agent.tools import ToolBox
from .config import Settings
from .db import init_schema, make_checkpoint_pool, make_pool
from .embeddings import Embedder, make_embedder
from .jobs import Worker
from .llm import make_llm
from .retrieval.hybrid import HybridSearch
from .routing.macros import MacroBook
from .routing.router import Router
from .security.outbound import OutboundFilter
from .zendesk.client import make_zendesk


@dataclass
class Core:
    settings: Settings
    pool: ConnectionPool
    embedder: Embedder
    search: HybridSearch
    router: Router
    macros: MacroBook
    outbound: OutboundFilter


def make_outbound(settings: Settings) -> OutboundFilter:
    return OutboundFilter(settings.dlp_blocked_terms, settings.dlp_allowed_contacts)


def init_database(settings: Settings) -> None:
    init_schema(settings.database_url)
    with make_checkpoint_pool(settings.database_url) as pool:
        PostgresSaver(pool).setup()


@contextmanager
def open_core(settings: Settings) -> Iterator[Core]:
    with make_pool(settings.database_url) as pool:
        embedder = make_embedder(settings)
        search = HybridSearch(pool, embedder, settings.retrieval_top_k, settings.retrieval_candidates, settings.rrf_k)
        macros = MacroBook.load(settings.macros_path)
        yield Core(settings, pool, embedder, search, Router(macros, search), macros, make_outbound(settings))


@contextmanager
def open_worker(settings: Settings) -> Iterator[tuple[Core, Worker]]:
    with open_core(settings) as core, make_checkpoint_pool(settings.database_url) as checkpoints:
        zendesk = make_zendesk(settings)
        services = Services(
            pool=core.pool,
            router=core.router,
            macros=core.macros,
            llm=make_llm(settings),
            toolbox=ToolBox(core.pool, core.search, core.embedder),
            outbound=core.outbound,
            zendesk=zendesk,
            agent_max_steps=settings.agent_max_steps,
            draft_note=settings.zendesk_draft_note,
        )
        graph = build_graph(services, PostgresSaver(checkpoints))
        yield core, Worker(core.pool, graph, zendesk)
