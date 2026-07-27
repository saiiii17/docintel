"""Cross-encoder reranking: trade recall breadth for precision at the top.

Week 8: hybrid retrieval (dense + BM25 + RRF) is a bi-encoder-family approach
at heart — every chunk gets embedded/tokenized ONCE, independently of any
query, and a query is scored against those precomputed representations
cheaply (a dot product, a term lookup). That independence is exactly what
makes it fast enough to search a whole corpus, and exactly why it's a coarse
signal: the chunk's representation was built without ever seeing this query.

A cross-encoder scores (query, chunk) pairs JOINTLY — it concatenates them
and runs the pair through a full transformer together, so the model can
attend across the query and the chunk at once. That produces a much sharper
relevance judgment, but it means nothing about a chunk can be precomputed:
every (query, chunk) pair needs its own full forward pass, at query time.
That's the entire reason this module exists as a second stage rather than a
replacement for hybrid retrieval — see Reranker.rerank for the latency math.
"""
from sentence_transformers import CrossEncoder

from .models import SearchResult

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, results: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        """Score every (query, chunk) pair jointly, return the top_k by that score.

        Latency scales with len(results), not with corpus size — this is the
        crux of the two-stage design. Reranking N candidates means N forward
        passes through the cross-encoder (batched internally by
        CrossEncoder.predict for throughput, but still N full transformer
        passes — unlike a bi-encoder's cosine similarity, which is a cheap
        matrix multiply against embeddings computed once at indexing time,
        there's no precomputed chunk representation a cross-encoder can
        reuse, because the model has to see the query and the chunk together
        to produce a score at all). Double the candidate count, roughly
        double the reranking latency. Rerank the whole corpus and this cost
        scales with corpus size instead of a small fixed candidate window —
        which is exactly why retrieval (cheap, corpus-wide) casts wide first
        and reranking (expensive, small-window) only narrows that shortlist.

        The scores this returns are NOT on the same scale as the input
        results' scores — a cross-encoder trained for ranking (like this
        MS MARCO model) produces raw, roughly-unbounded relevance logits, not
        a cosine similarity or a BM25 score. That's why SearchResult.score is
        REPLACED here rather than combined with the retriever's score:
        mixing them would be the same units-mismatch problem RRF was built to
        avoid in hybrid.py, just one layer further down the pipeline.
        """
        if not results:
            return []

        pairs = [(query, r.chunk.text) for r in results]
        scores = self._model.predict(pairs)

        ranked = sorted(range(len(results)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            SearchResult(chunk=results[i].chunk, score=float(scores[i]))
            for i in ranked
        ]
