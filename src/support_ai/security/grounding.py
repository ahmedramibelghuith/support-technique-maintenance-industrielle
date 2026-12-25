"""Contrôles déterministes de fidélité : le LLM ne décide pas seul que sa réponse est sourcée."""

from __future__ import annotations

import re

from ..schemas import Passage
from ..textutils import fold

_UNITS = (
    r"n\.?m|bars?|mbar|psi|k?pa|mpa|k?v(?:ac|dc)?|mv|m?a|k?w|k?va|[kmg]?hz|°\s?[cf]|mm|cm|µm|kg|g|kn|n|l/min|l|ml|"
    r"tr/min|rpm|h|heures?|hours?|min|minutes?|s|ms|secondes?|seconds?|%|ohms?|ω"
)
_QUANTITY = re.compile(rf"(?<![\w.,-])(\d+(?:[  ]\d{{3}})*(?:[.,]\d+)?)[  ]?({_UNITS})(?![\w])", re.IGNORECASE)
_INJECTION = re.compile(
    r"ignor\w+ (?:\w+ ){0,4}(?:instructions?|consignes?|regles?|rules)"
    r"|(?:oublie\w*|disregard|forget) (?:\w+ ){0,4}(?:instructions?|consignes?|rules)"
    r"|(?:system prompt|prompt systeme|instructions systeme)"
    r"|(?:tu es maintenant|you are now|act as|agis comme) "
)


def _numbers(text: str) -> set[str]:
    values = re.findall(r"\d+(?:[  ]\d{3})*(?:[.,]\d+)?", text)
    return {_canonical(v) for v in values}


def _canonical(value: str) -> str:
    value = re.sub(r"\s", "", value).replace(",", ".")
    return value.rstrip("0").rstrip(".") if "." in value else value


def unsupported_quantities(answer: str, evidence: str) -> list[str]:
    """Grandeurs (couple, pression, tension…) présentes dans la réponse mais dans aucune source.

    Une valeur de couple inventée est l'erreur la plus dangereuse ici, et la plus simple à vérifier.
    """
    known = _numbers(evidence)
    return list(
        dict.fromkeys(m.group().strip() for m in _QUANTITY.finditer(answer) if _canonical(m.group(1)) not in known)
    )


def check_citations(citations: list[str], passages: list[Passage]) -> tuple[list[str], list[str]]:
    """Sépare les citations valides de celles qui ne désignent aucun passage fourni."""
    valid = {f"P{i}" for i in range(1, len(passages) + 1)}
    unique = list(dict.fromkeys(c.strip().strip("[]") for c in citations))
    return [c for c in unique if c in valid], [c for c in unique if c not in valid]


def looks_like_injection(text: str) -> bool:
    """Signale une tentative d'injection au relecteur. Indice seulement : la vraie protection est
    que les outils de l'agent sont en lecture seule et que rien ne part sans validation humaine."""
    return bool(_INJECTION.search(fold(text)))
