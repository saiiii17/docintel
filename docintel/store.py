"""Vector store: hold chunk vectors and search them.

Week 5: in-memory brute-force (flat) search — exact, O(n), correct baseline.
Week 6: swap this class for a real vector DB (pgvector/Chroma) with ANN/HNSW —
the interface (add / search) stays the same, so nothing else changes.
"""
import numpy as np
from .models import Chunk, SearchResult
from .embed import Embedder
from .config import settings


class VectorStore:
    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or Embedder()
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None   # (n, dim), L2-normalized

    def add(self, chunks: list[Chunk]) -> None:
        """Embed and index a batch of chunks (the 'indexing' phase)."""
        if not chunks:
            return
        new_vecs = self.embedder.encode([c.text for c in chunks])
        self.chunks.extend(chunks)
        self.vectors = new_vecs if self.vectors is None else np.vstack([self.vectors, new_vecs])

    def search(self, query: str,
               top_k: int | None = None,
               threshold: float | None = None,
               where: dict | None = None) -> list[SearchResult]:
        """Semantic search: embed query -> cosine similarity -> top-k above threshold.

        `where` is an equality filter on chunk metadata (e.g. {"source": "billing.txt"}),
        applied before ranking — mirrors the metadata filter ChromaStore passes to Chroma.
        """
        top_k = top_k or settings.top_k
        threshold = settings.similarity_threshold if threshold is None else threshold
        if self.vectors is None or len(self.chunks) == 0:
            return []

        if where:
            candidates = [i for i, c in enumerate(self.chunks)
                          if all(c.metadata.get(k) == v for k, v in where.items())]
        else:
            candidates = list(range(len(self.chunks)))
        if not candidates:
            return []

        q = self.embedder.encode([query])[0]              # (dim,)
        # vectors are normalized, so dot product == cosine similarity
        scores = self.vectors[candidates] @ q               # (len(candidates),)

        # rank high->low, keep top_k, drop anything below the threshold
        order = np.argsort(scores)[::-1][:top_k]
        results = [
            SearchResult(chunk=self.chunks[candidates[i]], score=float(scores[i]))
            for i in order if scores[i] >= threshold
        ]
        return results

    def __len__(self) -> int:
        return len(self.chunks)
