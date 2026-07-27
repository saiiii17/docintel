"""Embedding: wrap the embedding model behind one interface.

Uses sentence-transformers when available. Falls back to a deterministic
hashing embedder if the model can't be downloaded (offline demo/tests) — the
pipeline stays runnable and the interface is identical, so real embeddings
drop in with zero code changes elsewhere.
"""
import hashlib
import numpy as np
from .config import settings


class Embedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.embedding_model
        self.dim = settings.embedding_dim
        self._model = None
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            if hasattr(self._model, "get_embedding_dimension"):
                self.dim = self._model.get_embedding_dimension()
            else:
                self.dim = self._model.get_sentence_embedding_dimension()
            self.backend = "sentence-transformers"
        except Exception:
            self.backend = "hash-fallback"   # offline-safe stand-in

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) array of L2-normalized vectors.

        Normalizing here means dot product == cosine similarity downstream
        (Week 5, Day 2) — cheaper search, same ranking.
        """
        if self._model is not None:
            vecs = self._model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)
        return np.vstack([self._hash_embed(t) for t in texts])

    def _hash_embed(self, text: str) -> np.ndarray:
        """Deterministic bag-of-words hashing embedder (fallback only).

        Not semantic — just keeps the pipeline runnable offline. Real model
        replaces this transparently.
        """
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in text.lower().split():
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec
