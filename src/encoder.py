# Online Semantic Search API - Text Encoder
# Generates normalized embeddings for text queries using sentence-transformers

import logging
import threading
from typing import List, Optional

import numpy as np

from .config import MODEL_NAME, DEVICE

logger = logging.getLogger(__name__)


class TextEncoder:
    """Lazy-loading sentence transformer text encoder for server-side embedding generation."""

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def load_model(self) -> None:
        """Thread-safe loading of the SentenceTransformer model."""
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return

            logger.info(f"Loading SentenceTransformer model: {MODEL_NAME} on device: {DEVICE}")
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(MODEL_NAME, device=DEVICE)
                logger.info(f"SentenceTransformer model '{MODEL_NAME}' loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load SentenceTransformer model '{MODEL_NAME}': {e}")
                raise

    def encode_text(self, text: str) -> List[float]:
        """
        Generate L2-normalized embedding for a text query string.

        Args:
            text: Query string to encode

        Returns:
            List of floats representing the embedding vector
        """
        if not text or not text.strip():
            raise ValueError("Query text cannot be empty")

        if self._model is None:
            self.load_model()

        logger.debug(f"Encoding query text: '{text[:50]}...'")
        embedding = self._model.encode(
            text,
            normalize_embeddings=True,  # L2 normalization
            convert_to_numpy=True
        )

        return embedding.astype(np.float32).tolist()

    def is_loaded(self) -> bool:
        """Check if the model is currently loaded in memory."""
        return self._model is not None


# Global singleton instance
text_encoder = TextEncoder()
