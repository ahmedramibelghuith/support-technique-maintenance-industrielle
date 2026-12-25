"""Sources documentaires : SharePoint (Microsoft Graph) ou dossier local, derrière la même interface."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import unquote

import httpx

from ..config import Settings

log = logging.getLogger(__name__)
GRAPH = "https://graph.microsoft.com/v1.0"


@dataclass
class SourceItem:
    external_id: str
    name: str = ""
    path: str = ""
    web_url: str | None = None
    version_tag: str = ""
    deleted: bool = False


@dataclass
class SyncBatch:
    items: list[SourceItem]
    cursor: str | None  # à enregistrer avec les éléments, dans la même transaction
    full: bool  # True : la liste est exhaustive, ce qui n'y figure pas a disparu


class DocumentSource(Protocol):
    name: str

    def changes(self, cursor: str | None) -> SyncBatch: ...

    def download(self, external_id: str, target: Path, max_bytes: int) -> None: ...


class TooLargeError(RuntimeError):
    pass


class LocalFolderSource:
    name = "local"

    def __init__(self, root: Path):
        self.root = root.resolve()

    def changes(self, cursor: str | None) -> SyncBatch:
        if not self.root.is_dir():
            # Sans ce contrôle, un disque non monté ferait passer tout le corpus en « supprimé ».
            raise FileNotFoundError(f"Dossier de corpus introuvable : {self.root}")
        items = []
        for path in sorted(p for p in self.root.rglob("*") if p.suffix.lower() == ".pdf" and p.is_file()):
            relative = path.relative_to(self.root).as_posix()
            stat = path.stat()
            items.append(SourceItem(relative, path.name, relative, None, f"{stat.st_mtime_ns}-{stat.st_size}"))
        return SyncBatch(items, None, full=True)

    def download(self, external_id: str, target: Path, max_bytes: int) -> None:
        source = (self.root / external_id).resolve()
        if not source.is_relative_to(self.root):
            raise ValueError("Chemin hors du corpus")
        if source.stat().st_size > max_bytes:
            raise TooLargeError(f"{external_id} dépasse la taille maximale")
        target.write_bytes(source.read_bytes())


class DeltaExpired(RuntimeError):
    """HTTP 410 : le jeton delta est périmé, il faut tout réénumérer."""


class SharePointSource:
    """Bibliothèque SharePoint suivie par requête delta : seuls les changements sont relus."""

    name = "sharepoint"

    def __init__(self, drive_id: str, token: Callable[[], str], client: httpx.Client | None = None):
        self._drive = drive_id
        self._token = token
        self._http = client or httpx.Client(timeout=httpx.Timeout(30, read=120), follow_redirects=True)

    def changes(self, cursor: str | None) -> SyncBatch:
        try:
            return self._enumerate(cursor)
        except DeltaExpired:
            log.warning("Jeton delta expiré : réénumération complète")
            return self._enumerate(None)

    def _enumerate(self, cursor: str | None) -> SyncBatch:
        latest: dict[str, SourceItem] = {}
        url: str | None = cursor or f"{GRAPH}/drives/{self._drive}/root/delta"
        delta_link = None
        while url:
            page = self._get(url).json()
            for raw in page.get("value", []):
                if item := self._to_item(raw):
                    # Un élément peut apparaître plusieurs fois : la dernière occurrence fait foi.
                    latest.pop(item.external_id, None)
                    latest[item.external_id] = item
            url = page.get("@odata.nextLink")
            delta_link = page.get("@odata.deltaLink", delta_link)
        return SyncBatch(list(latest.values()), delta_link, full=cursor is None)

    @staticmethod
    def _to_item(raw: dict) -> SourceItem | None:
        if "deleted" in raw:  # le nom peut manquer : on transmet l'identifiant, ignoré s'il est inconnu
            return SourceItem(raw["id"], deleted=True)
        name = raw.get("name", "")
        if "file" not in raw:
            return None
        if not name.lower().endswith(".pdf"):  # un PDF renommé en .docx doit sortir de l'index
            return SourceItem(raw["id"], deleted=True)
        parent = unquote(raw.get("parentReference", {}).get("path", "")).partition("root:")[2]
        return SourceItem(
            external_id=raw["id"],
            name=name,
            path=f"{parent}/{name}".lstrip("/"),
            web_url=raw.get("webUrl"),
            version_tag=raw.get("cTag") or raw.get("eTag", ""),
        )

    def download(self, external_id: str, target: Path, max_bytes: int) -> None:
        # Graph redirige vers une URL pré-signée ; httpx retire l'en-tête Authorization
        # quand l'hôte change, le jeton n'est donc pas transmis à un autre domaine.
        url = f"{GRAPH}/drives/{self._drive}/items/{external_id}/content"
        headers = {"Authorization": f"Bearer {self._token()}"}
        with self._http.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            size = 0
            with target.open("wb") as out:
                for block in response.iter_bytes(1 << 20):
                    size += len(block)
                    if size > max_bytes:
                        raise TooLargeError(f"{external_id} dépasse la taille maximale")
                    out.write(block)

    def _get(self, url: str) -> httpx.Response:
        if not url.startswith(GRAPH + "/"):  # le curseur vient de la base : ne pas envoyer le jeton ailleurs
            raise ValueError("URL Graph inattendue")
        for attempt in range(6):
            try:
                response = self._http.get(url, headers={"Authorization": f"Bearer {self._token()}"})
            except httpx.TransportError:
                if attempt == 5:
                    raise
                time.sleep(2**attempt)
                continue
            if response.status_code == 410:
                raise DeltaExpired
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                delay = float(response.headers.get("Retry-After") or 2**attempt)
                time.sleep(min(delay, 120) + random.random())  # noqa: S311
                continue
            response.raise_for_status()
            return response
        raise RuntimeError("Microsoft Graph indisponible")


def _graph_token(settings: Settings) -> Callable[[], str]:
    """Secret d'application si fourni, sinon identité managée / Azure CLI. Le cache est géré par azure-identity."""
    from azure.identity import ClientSecretCredential, DefaultAzureCredential

    secret = settings.sharepoint_client_secret.get_secret_value()
    credential = (
        ClientSecretCredential(settings.sharepoint_tenant_id, settings.sharepoint_client_id, secret)
        if secret
        else DefaultAzureCredential()
    )
    return lambda: credential.get_token("https://graph.microsoft.com/.default").token


def make_source(settings: Settings) -> DocumentSource:
    if settings.document_source == "sharepoint":
        return SharePointSource(settings.sharepoint_drive_id, _graph_token(settings))
    return LocalFolderSource(settings.local_corpus_dir)


def iter_batches(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
