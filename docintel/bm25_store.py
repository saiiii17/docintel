"""Sparse retrieval: keyword search over chunks via BM25.

Week 6: the sparse half of hybrid search. Dense (embedding) search is great at
paraphrase/meaning but weak on exact identifiers a model has never seen as a
coherent unit ("ERR_2043", part numbers, SKUs) — those get split into
subword pieces and lose their "this exact token matters" signal. BM25 scores
on literal term overlap, weighted by how rare/informative each term is
(IDF), so a rare exact-match token dominates the score. Same add / search
shape as VectorStore, so it's swappable with it.
"""
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from .models import Chunk, SearchResult
from .config import settings

_TOKEN_RE = re.compile(r"[^a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase, split on any run of non-alphanumeric characters.

    "ERR_2043" -> ["err", "2043"]: two tokens instead of one, and both are
    rare across a normal corpus, so BM25's IDF weights them heavily. A
    tokenizer that kept "err_2043" as one token would only match a query that
    typed the identifier exactly the same way, underscore and all.
    """
    return [t for t in _TOKEN_RE.split(text.lower()) if t]


class BM25Store:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None

    def add(self, chunks: list[Chunk]) -> None:
        """Index a batch of chunks by rebuilding BM25 over the full corpus.

        Unlike a vector index, BM25 has no incremental-update API: its score
        depends on corpus-wide statistics (document frequency per term,
        average document length) that shift whenever a document is added.
        There's no partial-rebuild path around that — every add() re-tokenizes
        and re-fits over everything indexed so far. Fine at demo/thousands-of-
        chunks scale; a real deployment would batch additions and rebuild on
        a schedule rather than per-request.
        """
        if not chunks:
            return
        self.chunks.extend(chunks)
        corpus = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(corpus)

    def search(self, query: str,
               top_k: int | None = None,
               threshold: float | None = None,
               where: dict | None = None) -> list[SearchResult]:
        """Keyword search: tokenize query -> BM25 score every chunk -> top-k.

        A BM25 score of 0 means zero term overlap with the query — not "weak
        match," but "this chunk has no lexical relationship to the query at
        all." Those are always dropped, on top of any explicit threshold,
        since keeping them would just be padding results with noise.
        """
        top_k = top_k or settings.top_k
        if self._bm25 is None or not self.chunks:
            return []

        if where:
            candidates = [i for i, c in enumerate(self.chunks)
                          if all(c.metadata.get(k) == v for k, v in where.items())]
        else:
            candidates = list(range(len(self.chunks)))
        if not candidates:
            return []

        scores = self._bm25.get_scores(_tokenize(query))   # aligned to self.chunks order
        ranked = sorted(candidates, key=lambda i: scores[i], reverse=True)

        results = []
        for i in ranked:
            score = float(scores[i])
            if score <= 0:
                break   # ranked descending, so nothing after this is non-zero either
            if threshold is not None and score < threshold:
                break
            results.append(SearchResult(chunk=self.chunks[i], score=score))
            if len(results) >= top_k:
                break
        return results

    def save(self, path: str) -> None:
        """Persist the CHUNKS, not the fitted BM25 object.

        Refitting BM25Okapi over ~500 chunks takes milliseconds, so storing
        plain JSON (readable, no pickle-loading of executable state) and
        refitting on load costs nothing measurable. This is what lets the
        prebuilt index (index_build.py) close the gap api.py's
        _seed_sample_docs docstring describes — sparse retrieval no longer
        starts empty after a process restart.
        """
        Path(path).write_text(json.dumps([c.model_dump() for c in self.chunks]))

    @classmethod
    def load(cls, path: str) -> "BM25Store":
        store = cls()
        store.add([Chunk(**c) for c in json.loads(Path(path).read_text())])
        return store

    def __len__(self) -> int:
        return len(self.chunks)
