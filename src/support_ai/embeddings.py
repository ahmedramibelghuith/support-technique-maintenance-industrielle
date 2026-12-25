"""Embeddings denses 1024 dimensions : BGE-M3, ou un substitut sans modèle pour le développement."""

from __future__ import annotations

import hashlib
import re
from functools import cached_property
from typing import Protocol

import numpy as np

from .config import Settings
from .security.egress import assert_private_endpoint
from .textutils import fold

DIMENSION = 1024


class Embedder(Protocol):
    name: str
    min_similarity: float  # seuil « preuve forte », propre à chaque espace vectoriel

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Sac de mots haché, sans téléchargement.

    Il mesure un recouvrement lexical, PAS le sens : il sert à faire tourner la chaîne de bout en bout.
    Aucune mesure de qualité faite avec lui ne dit quoi que ce soit de BGE-M3.
    """

    name = "hashing-v1"
    min_similarity = 0.20

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIMENSION), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]{3,}", fold(text)):
                digest = hashlib.blake2b(word[:7].encode(), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % DIMENSION
                out[row, index] += 1.0 if digest[4] & 1 else -1.0
        out = np.sign(out) * np.sqrt(np.abs(out))
        return _normalize(out)


class LocalBgeM3:
    """BGE-M3 dans le processus, via sentence-transformers (extra `ml`)."""

    def __init__(self, model: str, min_similarity: float):
        self.name = model
        self.min_similarity = min_similarity

    @cached_property
    def _model(self):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.name)
        model.max_seq_length = 1024  # nos chunks sont courts ; 8192 par défaut coûte cher en mémoire
        return model

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)


class RemoteBgeM3:
    """BGE-M3 servi en local derrière une API compatible OpenAI."""

    def __init__(self, base_url: str, model: str, min_similarity: float):
        from openai import OpenAI

        assert_private_endpoint(base_url)
        self.name = model
        self.min_similarity = min_similarity
        self._client = OpenAI(base_url=base_url, api_key="local")

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 32):
            response = self._client.embeddings.create(model=self.name, input=texts[start : start + 32])
            vectors += [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
        return _normalize(np.asarray(vectors, dtype=np.float32))


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """Norme 1. Un vecteur nul (texte vide) donnerait une distance cosinus NaN : on lui fixe une direction."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    empty = norms[:, 0] == 0
    matrix[empty, 0] = 1.0
    norms[empty] = 1.0
    return matrix / norms


def make_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "hashing":
        return HashingEmbedder()
    if settings.embedding_base_url:
        return RemoteBgeM3(settings.embedding_base_url, settings.embedding_model, settings.n2_min_similarity)
    return LocalBgeM3(settings.embedding_model, settings.n2_min_similarity)
