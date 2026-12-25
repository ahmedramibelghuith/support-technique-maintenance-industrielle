"""Filtrage des données sortantes : dernier contrôle avant qu'un texte parte chez le client.

Deux actions :
- `redact` : la valeur est masquée et la réponse peut partir après relecture ;
- `block`  : la réponse ne peut pas partir en l'état, un humain doit la réécrire.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ..schemas import FilterReport, Finding
from ..textutils import clean_text, fold


def _luhn(value: str) -> bool:
    digits = [int(c) for c in value if c.isdigit()]
    if not 13 <= len(digits) <= 19 or len(set(digits)) == 1:
        return False
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d > 4 else d * 2) for i, d in enumerate(reversed(digits)))
    return total % 10 == 0


def _iban(value: str) -> bool:
    compact = re.sub(r"\s", "", value).upper()
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1


def _nir(value: str) -> bool:
    """Numéro de sécurité sociale : clé = 97 - (numéro mod 97)."""
    compact = re.sub(r"\s", "", value).upper().replace("2A", "19").replace("2B", "18")
    return len(compact) == 15 and compact.isdigit() and 97 - int(compact[:13]) % 97 == int(compact[13:])


@dataclass(frozen=True)
class Rule:
    kind: str
    pattern: re.Pattern[str]
    action: str
    replacement: str = ""
    check: Callable[[str], bool] | None = None


_I = re.IGNORECASE
RULES: tuple[Rule, ...] = (
    # Secrets : leur présence signale un problème en amont, on bloque.
    Rule("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "block"),
    Rule(
        "api_key", re.compile(r"\b(?:sk-[\w-]{20,}|gh[pousr]_\w{30,}|xox[abprs]-[\w-]{10,}|AKIA[0-9A-Z]{16})"), "block"
    ),
    Rule("jwt", re.compile(r"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{5,}"), "block"),
    Rule(
        "credential",
        re.compile(
            r"\b(?:mot de passe|mdp|password|passwd|pwd|secret|token|api[_ -]?key)\s*(?:est|is)?\s*[:=]\s*\S{4,}", _I
        ),
        "block",
    ),
    Rule("connection_string", re.compile(r"\b\w+(?:\+\w+)?://[^\s:/@]+:[^\s@]+@\S+"), "block"),
    Rule(
        "confidential_marking",
        re.compile(
            r"\b(?:diffusion restreinte|strictement confidentiel|company confidential|internal use only|"
            r"usage interne uniquement|ne pas diffuser)\b",
            _I,
        ),
        "block",
    ),
    Rule("prompt_leak", re.compile(r"</?(?:passage|ticket)\b[^>]*>|\[INST\]|\[/?SYSTEM_PROMPT\]"), "block"),
    # Infrastructure interne
    Rule("sharepoint_link", re.compile(r"https?://[\w.-]*sharepoint\.com\S*", _I), "redact", "[lien interne retiré]"),
    Rule(
        "internal_host",
        re.compile(r"\b(?:https?://)?(?:[\w-]+\.)+(?:local|lan|intra|internal|corp)\b(?:[:/]\S*)?", _I),
        "redact",
        "[adresse interne retirée]",
    ),
    Rule(
        "private_ip",
        re.compile(
            r"(?<![\d.])(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})(?![\d.])"
        ),
        "redact",
        "[adresse IP retirée]",
    ),
    Rule("unc_path", re.compile(r"\\\\[\w.-]+\\[^\s,;]+"), "redact", "[chemin interne retiré]"),
    # Données personnelles
    Rule("iban", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{2,4}){3,8}\b"), "redact", "[IBAN retiré]", _iban),
    Rule(
        "nir",
        re.compile(r"(?<!\d)[12] ?\d{2} ?\d{2} ?(?:\d{2}|2[AB]) ?\d{3} ?\d{3} ?\d{2}(?!\d)"),
        "redact",
        "[numéro retiré]",
        _nir,
    ),
    Rule("payment_card", re.compile(r"(?<![\d.])\d(?:[ -]?\d){12,18}(?![\d.])"), "redact", "[numéro retiré]", _luhn),
    Rule("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "redact", "[adresse e-mail retirée]"),
    Rule(
        "phone",
        re.compile(r"(?<![\w.-])(?:(?:\+|00)33[ .-]?(?:\(0\)[ .-]?)?|0)[1-9](?:[ .-]?\d{2}){4}(?![\w-])"),
        "redact",
        "[téléphone retiré]",
    ),
)


def _mask(value: str) -> str:
    value = value.strip()
    return value[:3] + "…" if len(value) > 6 else "…"


class OutboundFilter:
    def __init__(self, blocked_terms: Iterable[str] = (), allowed_contacts: Iterable[str] = ()):
        self._terms = [t for t in blocked_terms if t.strip()]
        self._allowed = {self._contact(c) for c in allowed_contacts}

    @staticmethod
    def _contact(value: str) -> str:
        return value.lower() if "@" in value else re.sub(r"\D", "", value)

    def apply(self, text: str, recipient_email: str = "") -> FilterReport:
        """`recipient_email` : le client peut relire sa propre adresse, pas celle d'un tiers."""
        # Les caractères invisibles serviraient à couper un motif en deux.
        text = clean_text(text)
        findings: list[Finding] = []
        allowed = self._allowed | ({recipient_email.lower()} if recipient_email else set())

        for rule in RULES:

            def handle(match: re.Match[str], rule: Rule = rule) -> str:
                value = match.group()
                if rule.check and not rule.check(value):
                    return value
                if rule.kind in ("email", "phone") and self._contact(value) in allowed:
                    return value
                findings.append(Finding(kind=rule.kind, action=rule.action, excerpt=_mask(value)))
                return rule.replacement if rule.action == "redact" else value

            text = rule.pattern.sub(handle, text)

        folded = fold(text)
        for term in self._terms:
            if re.search(rf"(?<!\w){re.escape(fold(term))}(?!\w)", folded):
                findings.append(Finding(kind="blocked_term", action="block", excerpt=_mask(term)))
        return FilterReport(text=text, findings=findings)
