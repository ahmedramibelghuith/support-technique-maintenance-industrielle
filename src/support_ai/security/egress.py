"""Garantit que le LLM et les embeddings sont bien servis à l'intérieur de l'infrastructure."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit


class EgressError(RuntimeError):
    pass


def assert_private_endpoint(url: str) -> None:
    """Refuse toute URL dont une adresse résolue est publique (ex. https://api.openai.com)."""
    host = urlsplit(url).hostname
    if not host:
        raise EgressError(f"URL de modèle invalide : {url!r}")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except socket.gaierror as exc:
        raise EgressError(f"Hôte de modèle introuvable : {host}") from exc
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if not (ip.is_private or ip.is_loopback) or ip.is_unspecified:
            raise EgressError(
                f"{host} résout vers {ip}, une adresse publique : les données sortiraient de l'infrastructure"
            )
