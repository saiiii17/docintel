"""Multimodal retrieval: text (existing hybrid) and images (CLIP), fused LATE.

Late fusion vs early fusion — why late here:
  EARLY fusion would put text chunks and figures into ONE joint embedding
  space (e.g. embed every text chunk with CLIP's text tower too) and run one
  search. That would mean replacing the MiniLM + BM25 + RRF text path — which
  already works and which AgentDesk depends on — with CLIP's text tower,
  which truncates at 77 tokens (a 500-char chunk often exceeds that) and was
  trained to match short alt-text against images, not passages against
  questions. Text retrieval quality would drop to buy a single index.
  LATE fusion keeps each modality on the retriever that's good at it — the
  existing hybrid pipeline for text, CLIP for images — runs them in
  parallel, and merges the CANDIDATE SETS. The text path is byte-for-byte the
  path that already worked; images are purely additive.

What late fusion has to solve is the merge: hybrid's RRF scores and CLIP
cosine similarities are different units, so they can't be sorted together.
They don't have to be — the merged set goes to ONE reranker that scores
every candidate on the same scale. The cross-encoder is text-only, so an
image candidate is scored on (PDF caption + OCR text of the crop) — see
visual.py. That text is used only to SCORE the image against the query;
the evidence handed to generation is the image itself. Alternatives
considered and rejected:
  - Rerank images on CLIP similarity: a different scale from cross-encoder
    logits (CLIP cosine sits in ~0.1-0.45, measured), so one merged ranking
    would need a calibration mapping fitted on data this corpus doesn't have
    enough of — the same units mismatch hybrid.py's RRF exists to avoid.
  - Score images on a generated caption: see why captioning is a trap below.
OCR text carries the chart's title, axis labels, and printed values — the
exact tokens a numeric question matches on — and OCR doesn't have to be
perfect to rank well ("Dils" for "Drills" still scores the right chart top).

Why captioning is a trap for chart content (and why it's only an eval
baseline here, not the main path): a caption is a lossy summary written
before anyone knows the question. "A bar chart showing quarterly revenue
rising through FY2025" is a good caption and a useless one for "what was
Q3 revenue?" — the 52.3 got summarized away. Captioners also round, skip
unlabeled points, and confidently misread axes, and once the caption is
indexed instead of the pixels there's no way to recover what was dropped.
Keeping the image as the evidence and only using text to rank it means the
model that answers always sees the exact values.
"""
from concurrent.futures import ThreadPoolExecutor

from .config import settings
from .models import SearchResult


class MultimodalRetriever:
    """Same search() signature as HybridRetriever, so rag() takes either."""

    def __init__(self, text_retriever, image_store, image_candidates: int | None = None):
        self.text_retriever = text_retriever
        self.image_store = image_store
        self.image_candidates = image_candidates or settings.image_candidates
        self._pool = ThreadPoolExecutor(max_workers=2)

    def add(self, chunks: list) -> None:
        self.text_retriever.add(chunks)

    def search(self, query: str, top_k: int = 5, candidates: int = 20,
               where: dict | None = None) -> list[SearchResult]:
        """Text and image searches run in parallel; the result is their UNION.

        No cross-modality sorting happens here, deliberately — the scores
        aren't comparable (see module docstring). Ordering is the reranker's
        job. Text keeps its existing `top_k` budget; images add up to
        image_candidates on top rather than competing for text's slots.
        """
        text_f = self._pool.submit(self.text_retriever.search, query, top_k=top_k,
                                   candidates=candidates, where=where)
        image_f = self._pool.submit(self.image_store.search, query, top_k=self.image_candidates,
                                    where=where) if len(self.image_store) else None
        results = text_f.result()
        if image_f is not None:
            results = results + image_f.result()
        return results

    def __len__(self) -> int:
        return len(self.text_retriever)
