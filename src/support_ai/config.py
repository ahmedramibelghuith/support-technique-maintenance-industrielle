"""Configuration lue dans l'environnement (.env)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://support:support@localhost:5440/support"

    # Modèles
    llm_backend: Literal["stub", "vllm"] = "stub"
    llm_base_url: str = "http://localhost:8000/v1"
    llm_model: str = "mistralai/Ministral-3-8B-Instruct-2512"
    llm_api_key: SecretStr = SecretStr("local")
    llm_timeout_s: float = 120
    llm_max_tokens: int = 1200
    embedding_backend: Literal["hashing", "bge-m3"] = "hashing"
    embedding_model: str = "BAAI/bge-m3"
    embedding_base_url: str = ""
    pdf_parser: Literal["pypdf", "docling"] = "pypdf"
    docling_artifacts_path: str = ""
    allow_model_download: bool = False

    # Documents
    document_source: Literal["local", "sharepoint"] = "local"
    local_corpus_dir: Path = Path("data/corpus")
    max_document_mb: int = 150
    sharepoint_tenant_id: str = ""
    sharepoint_client_id: str = ""
    sharepoint_client_secret: SecretStr = SecretStr("")
    sharepoint_drive_id: str = ""
    # Un document dont le chemin contient un de ces dossiers est classé confidentiel.
    confidential_folders: list[str] = ["confidentiel", "confidential", "interne-rd"]

    # Recherche
    retrieval_top_k: int = 6
    retrieval_candidates: int = 40
    rrf_k: int = 60
    n2_min_similarity: float = Field(0.55, description="Seuil cosinus BGE-M3, à calibrer sur vos tickets")

    # Agent
    agent_max_steps: int = 6

    # Zendesk
    zendesk_backend: Literal["mock", "api"] = "mock"
    zendesk_subdomain: str = ""
    zendesk_email: str = ""
    zendesk_api_token: SecretStr = SecretStr("")
    zendesk_webhook_secret: SecretStr = SecretStr("")
    zendesk_draft_note: bool = True
    mock_tickets_path: Path = ROOT / "data" / "tickets_synthetiques.jsonl"
    mock_outbox_path: Path = Path("data/outbox.jsonl")

    macros_path: Path = ROOT / "data" / "macros.yaml"

    # Sécurité
    reviewer_tokens: dict[str, SecretStr] = {}
    dlp_blocked_terms: list[str] = []
    dlp_allowed_contacts: list[str] = []

    @model_validator(mode="after")
    def _check_backends(self) -> Settings:
        if self.zendesk_backend == "api":
            self._require("zendesk_subdomain", "zendesk_email", "zendesk_api_token", "zendesk_webhook_secret")
        if self.document_source == "sharepoint":
            self._require("sharepoint_drive_id")
        for name, token in self.reviewer_tokens.items():
            if len(token.get_secret_value()) < 24:
                raise ValueError(f"REVIEWER_TOKENS : le jeton de « {name} » doit faire au moins 24 caractères")
        return self

    def _require(self, *names: str) -> None:
        def is_empty(value: object) -> bool:
            return not (value.get_secret_value() if isinstance(value, SecretStr) else value)

        missing = [n.upper() for n in names if is_empty(getattr(self, n))]
        if missing:
            raise ValueError(f"Variables manquantes : {', '.join(missing)}")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    # LangGraph embarque LangSmith, qui enverrait le contenu des tickets dans le cloud si une variable
    # d'environnement l'activait. On le coupe ici, quelle que soit la configuration de la machine.
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
        os.environ[name] = "false"
    if not settings.allow_model_download:
        # Lu par huggingface_hub, transformers, sentence-transformers et docling.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return settings
