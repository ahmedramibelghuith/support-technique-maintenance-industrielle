"""Fonctions de texte partagées par l'ingestion, la recherche et le routage."""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Référence alphanumérique : F0003, SRVO-050, 6ES7214-1AG40-0XB0…
_CODE = re.compile(
    r"(?<![\w-])(?=[A-Z0-9/.-]*\d)(?=[A-Z0-9/.-]*[A-Z])[A-Z0-9]{1,10}(?:[-/.][A-Z0-9]{1,10}){0,4}(?![\w-])"
)
# Code annoncé par un mot : « alarme 401 », « erreur e-42 », « fault code 12 »
_ANNOUNCED = re.compile(
    r"\b(?:code|erreur|d[ée]faut|alarme?|fault|error|alarm)s?"
    r"(?:\s+(?:code|n°|no\.?|num[ée]ro|d[ée]faut|erreur))?\s*[:#]?\s*"
    r"((?:[a-z]{1,5}[- ]?)?\d{1,5}(?:[-.]\d{1,4})?)\b",
    re.IGNORECASE,
)
_QUANTITY = re.compile(
    r"^\d+(?:[.,/-]\d+)*(?:MM|CM|M|KM|KG|G|T|V|VAC|VDC|KV|MV|A|MA|W|KW|MW|VA|KVA|HZ|KHZ|MHZ|GHZ|BAR|MBAR|PSI|PA|KPA|"
    r"MPA|NM|N|KN|L|ML|H|S|MS|MIN|C|F|K|RPM|TR|DB|OHM|PCS|X|D|E|ST|ND|RD|TH|AWG|BIT|KB|MB|GB)$"
)


def clean_text(text: str) -> str:
    """Retire ce que PostgreSQL refuse (NUL, surrogates isolés) et les caractères invisibles.

    Pas de normalisation NFKC : elle transformerait « mm² » en « mm2 » et « ½ » en « 1⁄2 ».
    """
    text = text.encode("utf-8", "replace").decode("utf-8")
    return _CONTROL.sub(" ", text.translate(_ZERO_WIDTH))


def fold(text: str) -> str:
    """Minuscules sans accents, pour comparer des mots-clés."""
    decomposed = unicodedata.normalize("NFKD", text.replace("’", "'"))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def normalize_code(code: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", code.upper())


def extract_codes(text: str) -> list[str]:
    """Codes défaut et références produit, normalisés (« SRVO-050 » et « srvo 050 » -> « SRVO050 »)."""
    found: dict[str, None] = {}
    for match in _CODE.finditer(text):
        raw = match.group()
        if not _QUANTITY.match(raw):
            found[normalize_code(raw)] = None
    for match in _ANNOUNCED.finditer(text):
        raw = match.group(1)
        if not _QUANTITY.match(raw.upper()) or raw.isdigit():
            found[normalize_code(raw)] = None
    return [c for c in found if len(c) >= 2]


_STOPWORDS = {
    "fr": set(
        [
            "le",
            "la",
            "les",
            "des",
            "une",
            "est",
            "dans",
            "pour",
            "avec",
            "sur",
            "que",
            "qui",
            "ne",
            "pas",
            "vous",
            "nous",
            "du",
            "et",
            "au",
            "aux",
            "cette",
            "sont",
        ]
    ),
    "en": set(
        [
            "the",
            "and",
            "of",
            "to",
            "in",
            "is",
            "for",
            "with",
            "on",
            "that",
            "this",
            "are",
            "not",
            "you",
            "be",
            "or",
            "from",
            "by",
            "when",
            "must",
        ]
    ),
    "de": set(
        [
            "der",
            "die",
            "das",
            "und",
            "ist",
            "nicht",
            "mit",
            "auf",
            "den",
            "dem",
            "ein",
            "eine",
            "zu",
            "von",
            "für",
            "wird",
            "bei",
            "oder",
            "sie",
        ]
    ),
}
FTS_CONFIGS = {"fr": "fr_unaccent", "en": "english", "de": "german"}


def detect_language(text: str) -> str | None:
    """Heuristique par mots-outils : suffisante pour choisir une configuration FTS."""
    words = re.findall(r"[a-zà-ÿß]+", text[:20_000].lower())
    if len(words) < 20:
        return None
    scores = {lang: sum(w in stop for w in words) for lang, stop in _STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] / len(words) > 0.05 else None


def extract_fault_codes(text: str) -> list[str]:
    """Uniquement les codes annoncés comme des défauts, pas les références produit."""
    return list(dict.fromkeys(normalize_code(m.group(1)) for m in _ANNOUNCED.finditer(text)))
