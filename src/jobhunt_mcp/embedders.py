"""Embedders: turn text into vectors. All are optional; keyword search needs none."""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "nomic-embed-text"
DEFAULT_ST_MODEL = "all-MiniLM-L6-v2"


class Embedder(Protocol):
    """Anything with a stable ``name`` and a batch ``embed`` method.

    ``embed`` returns an (n, dim) float32 array of L2-normalised rows, so cosine
    similarity is a plain dot product.
    """

    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class FakeEmbedder:
    """Deterministic feature-hashing embedder for tests and the offline benchmark.

    Each word and each character trigram is hashed into one of ``dim`` buckets, so texts
    that share words (or near-words such as "interview"/"interviews") end up close.
    It has no semantic knowledge: it behaves like a fuzzy bag-of-words.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"fake-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, self._bucket(f"w:{word}")] += 1.0
                padded = f"^{word}$"
                for i in range(len(padded) - 2):
                    out[row, self._bucket(f"t:{padded[i : i + 3]}")] += 0.3
        return normalise(out)

    def _bucket(self, feature: str) -> int:
        digest = hashlib.md5(feature.encode(), usedforsecurity=False).digest()
        return int.from_bytes(digest[:4], "little") % self.dim


class OllamaEmbedder:
    """Embeddings from a local Ollama server (``/api/embed``)."""

    def __init__(self, model: str = DEFAULT_OLLAMA_MODEL, base_url: str = DEFAULT_OLLAMA_URL) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.name = f"ollama:{model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        import httpx

        response = httpx.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=60.0,
        )
        response.raise_for_status()
        return normalise(np.array(response.json()["embeddings"]))


class SentenceTransformerEmbedder:
    """Embeddings from a sentence-transformers model (optional extra: ``pip install .[st]``)."""

    def __init__(self, model: str = DEFAULT_ST_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install the extra: "
                "uv sync --extra sentence-transformers"
            ) from exc
        self.name = f"st:{model}"
        self._model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return normalise(self._model.encode(texts))


EMBEDDER_CHOICES = ("none", "fake", "ollama", "sentence-transformers")


def make_embedder(kind: str | None = None) -> Embedder | None:
    """Build an embedder by name. ``kind`` defaults to ``$JOBHUNT_EMBEDDER`` or ``none``.

    Returns None for ``none``, which means keyword-only memory search.
    Model names come from ``$OLLAMA_EMBED_MODEL`` / ``$OLLAMA_BASE_URL`` / ``$ST_MODEL``.
    """
    kind = (kind or os.environ.get("JOBHUNT_EMBEDDER") or "none").strip().lower()
    if kind == "none":
        return None
    if kind == "fake":
        return FakeEmbedder()
    if kind == "ollama":
        return OllamaEmbedder(
            os.environ.get("OLLAMA_EMBED_MODEL", DEFAULT_OLLAMA_MODEL),
            os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL),
        )
    if kind in ("sentence-transformers", "st"):
        return SentenceTransformerEmbedder(os.environ.get("ST_MODEL", DEFAULT_ST_MODEL))
    raise ValueError(f"Unknown embedder {kind!r}; choose one of {', '.join(EMBEDDER_CHOICES)}")
