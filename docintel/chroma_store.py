"""Vector store: Chroma-backed persistent index.

Week 6: swaps the Week 5 in-memory VectorStore for a real vector DB with
ANN indexing (HNSW) and on-disk persistence. Same add / search interface
as VectorStore, so it's swappable with it (and with BM25Store/HybridRetriever)
without touching anything else in the pipeline.
"""
import os

import chromadb
from .models import Chunk, SearchResult
from .embed import Embedder
from .config import settings

# Overridable via env var because "./chroma_db" only works where the current
# working directory is actually writable. In a Lambda container (Part F),
# everything outside /tmp is the read-only image filesystem — writing here
# would crash on first upsert. Local dev leaves CHROMA_PERSIST_DIR unset and
# gets the same "./chroma_db" as before; the Dockerfile sets it to /tmp/chroma_db.
DEFAULT_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
DEFAULT_COLLECTION = "docintel"


class ChromaStore:
    def __init__(self, embedder: Embedder | None = None,
                 persist_directory: str = DEFAULT_PERSIST_DIR,
                 collection_name: str = DEFAULT_COLLECTION,
                 reset: bool = False):
        self.embedder = embedder or Embedder()
        self._client = chromadb.PersistentClient(path=persist_directory)
        if reset:
            try:
                self._client.delete_collection(name=collection_name)
            except chromadb.errors.NotFoundError:
                pass   # nothing to reset on first run
        # cosine space so distances line up with our L2-normalized embeddings
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[Chunk]) -> None:
        """Embed and upsert a batch of chunks (the 'indexing' phase).

        upsert, not add: re-indexing a chunk_id that already exists overwrites
        it in place instead of raising or duplicating. That's what makes
        delete_document + re-add safe for updating a changed source document.
        """
        if not chunks:
            return
        vecs = self.embedder.encode([c.text for c in chunks])
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=vecs.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{"doc_id": c.doc_id, "source": c.source, **c.metadata} for c in chunks],
        )

    def search(self, query: str,
               top_k: int | None = None,
               threshold: float | None = None,
               where: dict | None = None) -> list[SearchResult]:
        """Semantic search: embed query -> Chroma ANN lookup -> top-k above threshold.

        Chroma returns cosine DISTANCE (0 = identical, 2 = opposite), not
        similarity, and nests every field one level deep because its query
        API is batched (you can pass multiple query_embeddings at once) — we
        only ever send one, so every field access below takes [0]. Getting
        either of these wrong doesn't crash: it silently inverts the ranking
        (treating distance as if it were similarity) or throws a confusing
        index error, so both are called out explicitly rather than left
        implicit in the code.
        """
        top_k = top_k or settings.top_k
        threshold = settings.similarity_threshold if threshold is None else threshold
        count = self._collection.count()
        if count == 0:
            return []

        q = self.embedder.encode([query])[0]
        res = self._collection.query(
            query_embeddings=[q.tolist()],
            n_results=min(top_k, count),
            where=where,
        )

        results = []
        ids = res["ids"][0]                 # [0]: first (only) query in the batch
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        distances = res["distances"][0]
        for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
            similarity = 1.0 - distance     # cosine distance -> cosine similarity
            if similarity < threshold:
                continue
            meta = dict(meta)
            doc_id = meta.pop("doc_id")
            source = meta.pop("source")
            chunk = Chunk(chunk_id=chunk_id, doc_id=doc_id, source=source, text=text, metadata=meta)
            results.append(SearchResult(chunk=chunk, score=float(similarity)))
        return results

    def delete_document(self, doc_id: str) -> None:
        """Delete every chunk belonging to one document (e.g. before re-indexing it)."""
        self._collection.delete(where={"doc_id": doc_id})

    def __len__(self) -> int:
        return self._collection.count()
