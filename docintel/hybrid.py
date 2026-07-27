"""Hybrid retrieval: fuse dense (semantic) and sparse (BM25) results.

Week 6: dense embeddings win on paraphrase ("get my money back" ~ "refund
policy") but can miss exact identifiers a model has never seen as a unit.
BM25 wins on exact identifiers but can't see meaning at all — a paraphrase
with zero shared words scores 0. Hybrid runs both and fuses their rankings so
either one succeeding is enough.
"""
from .models import SearchResult


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Fuse multiple ranked id lists into one score per id.

    score(id) = sum over each ranking that contains it of 1 / (k + rank),
    rank starting at 1 (the top result in that ranking).

    We fuse by RANK, not by raw score, because dense cosine similarity is
    bounded [0, 1] while BM25 is unbounded and scales with corpus size and
    term rarity. Averaging or summing the raw scores directly would let
    whichever backend happens to produce larger numbers dominate the fused
    result regardless of which retriever is actually more confident — that's
    a units mismatch, not a relevance signal. Rank position is unitless and
    comparable across retrievers: "1st place" means the same thing whether
    it came from cosine similarity or a BM25 score.

    k=60 is RRF's standard constant from the original paper (Cormack et al.,
    2009) — it damps the score gap between rank 1 and rank 2 (1/61 vs 1/62 is
    a ~1.6% difference) so one retriever's confident #1 doesn't completely
    steamroll a result that both retrievers place respectably but not at the
    very top. Lower k sharpens the emphasis on top ranks; higher k flattens it.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(self, dense_store, sparse_store, rrf_k: int = 60):
        self.dense_store = dense_store
        self.sparse_store = sparse_store
        self.rrf_k = rrf_k

    def add(self, chunks: list) -> None:
        """Index into both backends. Same chunk objects, same chunk_ids, in
        both — RRF fuses on chunk_id, so the two rankings only line up if
        both stores are indexing identical ids for identical content.
        """
        self.dense_store.add(chunks)
        self.sparse_store.add(chunks)

    def search(self, query: str, top_k: int = 5, candidates: int = 20,
               where: dict | None = None) -> list[SearchResult]:
        """Retrieve `candidates` from each side, fuse by rank, return top_k.

        Retrieve wide, return narrow: a chunk that's #1 in BM25 but #6 in
        dense would never reach the fusion step if we only pulled dense's
        top_k=5 — it'd already be cut before RRF ever saw it. Pulling a wider
        candidate pool from each side first means a result only has to be
        good according to ONE retriever to get a chance at the final ranking;
        the other retriever's opinion (if it retrieved that chunk at all)
        just adds to its score.

        threshold=0.0 on the dense call is deliberate: with a real threshold,
        the dense store would independently decide "this doesn't count" and
        never return the chunk, so BM25 alone couldn't rescue it. RRF is
        meant to be the relevance decision here, not the per-backend
        threshold — a chunk dense considers a weak-but-nonzero match should
        still be eligible to combine with a strong BM25 result.

        `where` is forwarded to BOTH backends' search() calls, not applied
        after the fact — filtering post-fusion would still let a filtered-out
        chunk's rank in one backend contribute to another chunk's *relative*
        rank position (RRF only cares about position within the returned
        list, so removing entries after the fact shifts everyone below them).
        Filtering at the source means both rankings are already computed only
        over the allowed subset, so fusion is correct, not just close.
        """
        dense_results = self.dense_store.search(query, top_k=candidates, threshold=0.0, where=where)
        sparse_results = self.sparse_store.search(query, top_k=candidates, where=where)

        dense_ranking = [r.chunk.chunk_id for r in dense_results]
        sparse_ranking = [r.chunk.chunk_id for r in sparse_results]
        fused_scores = reciprocal_rank_fusion([dense_ranking, sparse_ranking], k=self.rrf_k)

        chunk_by_id = {r.chunk.chunk_id: r.chunk for r in dense_results + sparse_results}
        ranked_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:top_k]

        return [SearchResult(chunk=chunk_by_id[cid], score=fused_scores[cid]) for cid in ranked_ids]

    def __len__(self) -> int:
        return len(self.dense_store)
