"""Optional, cached sentence-embedding similarity for meeting idea matching.

The core application stays lightweight: semantic matching is opt-in and lazily
loads Sentence Transformers only when SEMANTIC_MATCHING_ENABLED=true.
If the optional package/model is unavailable, callers receive None and can
continue with the deterministic keyword matcher.
"""

from __future__ import annotations

import logging
import math
import os
from collections import OrderedDict
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CACHE_SIZE = 512


class SemanticEmbeddingEngine:
    """Small lazy embedding adapter with an in-memory LRU text cache."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        cache_size: int = DEFAULT_CACHE_SIZE,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_size = max(1, cache_size)
        self._model = model
        self._load_attempted = model is not None
        self._unavailable = False
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()

    def _load_model(self) -> Any | None:
        if self._model is not None:
            return self._model
        if self._load_attempted or self._unavailable:
            return None

        self._load_attempted = True
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:  # Optional dependency/model download must never break meetings.
            self._unavailable = True
            logger.warning(
                "Semantic matching unavailable (%s). Falling back to keyword matching.",
                exc,
            )
            return None
        return self._model

    @staticmethod
    def _normalise_text(text: str) -> str:
        return " ".join(text.strip().lower().split())

    def _embed(self, text: str) -> tuple[float, ...] | None:
        key = self._normalise_text(text)
        if not key:
            return None

        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        model = self._load_model()
        if model is None:
            return None

        try:
            encoded = model.encode(
                key,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            # Sentence Transformers normally returns a NumPy vector for a
            # single string. Never truth-test ndarray values: NumPy raises
            # "truth value is ambiguous" for multi-element arrays.
            dimensions = getattr(encoded, "ndim", 1)
            if dimensions > 1:
                if len(encoded) != 1:
                    return None
                encoded = encoded[0]
            elif len(encoded) > 0 and isinstance(encoded[0], (list, tuple)):
                # Also support lightweight list-based test doubles.
                if len(encoded) != 1:
                    return None
                encoded = encoded[0]
            if hasattr(encoded, "tolist"):
                encoded = encoded.tolist()
            vector = tuple(float(value) for value in encoded)
            if not vector or not all(math.isfinite(value) for value in vector):
                return None
        except Exception as exc:
            logger.warning("Could not encode meeting text (%s).", exc)
            return None

        self._cache[key] = vector
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return vector

    def similarity(self, text_a: str, text_b: str) -> float | None:
        """Return cosine similarity in [-1, 1], or None when unavailable."""
        if not text_a or not text_b:
            return None

        vector_a = self._embed(text_a)
        vector_b = self._embed(text_b)
        if vector_a is None or vector_b is None or len(vector_a) != len(vector_b):
            return None

        dot = sum(a * b for a, b in zip(vector_a, vector_b))
        norm_a = math.sqrt(sum(value * value for value in vector_a))
        norm_b = math.sqrt(sum(value * value for value in vector_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return None
        return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


_default_engine: SemanticEmbeddingEngine | None = None


def semantic_similarity(text_a: str, text_b: str) -> float | None:
    """Feature-flagged public API used by the rules engine."""
    enabled = os.getenv("SEMANTIC_MATCHING_ENABLED", "false").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return None

    global _default_engine
    if _default_engine is None:
        model_name = os.getenv("SEMANTIC_MODEL_NAME", DEFAULT_MODEL_NAME).strip()
        _default_engine = SemanticEmbeddingEngine(model_name=model_name or DEFAULT_MODEL_NAME)
    return _default_engine.similarity(text_a, text_b)
