"""
Embedder — wraps sentence-transformers for batched text embedding, with optional Ollama support.
"""
import logging
from functools import lru_cache

import numpy as np
import requests

from backend.config import settings

logger = logging.getLogger(__name__)


class Embedder:
    """Singleton-friendly wrapper around embedding models (sentence-transformers or Ollama)."""

    def __init__(self, model_name: str | None = None, use_ollama: bool = False):
        self._model_name = model_name or settings.embedding_model
        self._use_ollama = use_ollama and settings.ollama_enabled
        self._model = None

    def _load(self):
        if self._model is None and not self._use_ollama:
            logger.info(f"Loading embedding model: {self._model_name}")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            logger.info("Embedding model loaded.")
        elif self._use_ollama:
            logger.info(f"Using Ollama embeddings (model: {settings.ollama_model})")

    def encode(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        """
        Encode a list of texts into dense vectors.
        Returns a list of float lists (JSON-serialisable).
        """
        self._load()
        if not texts:
            return []
        
        if self._use_ollama:
            return self._encode_ollama(texts)
        else:
            vecs: np.ndarray = self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return vecs.tolist()

    def _encode_ollama(self, texts: list[str]) -> list[list[float]]:
        """
        Encode texts using Ollama's embedding endpoint.
        """
        embeddings = []
        for text in texts:
            try:
                response = requests.post(
                    f"{settings.ollama_api_url}/api/embeddings",
                    json={"model": settings.ollama_model, "prompt": text},
                    timeout=30,
                )
                response.raise_for_status()
                embedding = response.json().get("embedding", [])
                if embedding:
                    embeddings.append(embedding)
                else:
                    logger.warning(f"Empty embedding from Ollama for text: {text[:50]}...")
                    embeddings.append([0.0] * self.dimension)
            except Exception as e:
                logger.error(f"Failed to encode with Ollama: {e}")
                embeddings.append([0.0] * self.dimension)
        return embeddings

    def encode_one(self, text: str) -> list[float]:
        """Encode a single text string."""
        return self.encode([text])[0]

    @property
    def dimension(self) -> int:
        self._load()
        if self._use_ollama:
            # For Ollama, we need to get dimension from a test embedding or use a default
            try:
                test_embedding = self._encode_ollama(["test"])[0]
                return len(test_embedding)
            except Exception:
                logger.warning("Failed to determine Ollama embedding dimension, using 384")
                return 384
        return self._model.get_sentence_embedding_dimension()


# Module-level singleton
_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    """
    Get or create the global embedder instance.
    Uses Ollama by default if ollama_enabled is True.
    """
    global _embedder
    if _embedder is None:
        use_ollama = settings.ollama_enabled
        if use_ollama:
            logger.info("Initializing global embedder with Ollama (Mistral)")
        _embedder = Embedder(use_ollama=use_ollama)
    return _embedder
