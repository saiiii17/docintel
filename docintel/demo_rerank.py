"""Demo: hybrid retrieval vs cross-encoder reranking, side by side.

Run:  python -m docintel.demo_rerank
No LLM/API key needed — this only exercises retrieval + reranking.

The corpus is built so the chunk that actually answers the query is
outranked by two decoys under hybrid retrieval:
  - pricing.txt repeats "subscription" heavily (term-frequency bait for BM25,
    and enough lexical overlap to also pull the dense embedding close) but
    never says how to cancel one.
  - returns.txt is about cancelling a RETURN, not a subscription — "cancel"
    appears prominently, again enough shared vocabulary to rank well, but
    it's answering a different question.
  - billing.txt has the real answer, in one plain sentence, without
    repeating query words for emphasis.
A cross-encoder reads query and chunk together instead of scoring on
vocabulary overlap, so it should recognize billing.txt as the one that
actually answers the question and pull it up in rank.
"""
from .ingest import load_text
from .chunk import chunk_document
from .chroma_store import ChromaStore
from .bm25_store import BM25Store
from .hybrid import HybridRetriever
from .rerank import Reranker

SAMPLE_DOCS = {
    "billing.txt": (
        "Our refund policy allows returns within 30 days of purchase. "
        "Refunds are processed to the original payment method within 5-7 "
        "business days. Subscriptions can be cancelled anytime from the "
        "Billing page."
    ),
    "pricing.txt": (
        "We offer three subscription tiers: Basic subscription, Pro "
        "subscription, and Enterprise subscription. Compare subscription "
        "pricing and subscription features on our subscription plans page "
        "before choosing a subscription."
    ),
    "returns.txt": (
        "You can cancel a return request within 24 hours of submitting it. "
        "Visit the Returns page and click 'Cancel Return' to stop the "
        "process before it ships back to us."
    ),
    "shipping.txt": (
        "Standard shipping takes 3-5 business days. Express shipping "
        "arrives next day if ordered before 2pm. We ship to over 40 "
        "countries."
    ),
    "account_help.txt": (
        "To reset your password, go to Settings then Security and click "
        "'Reset password'. Two-factor authentication adds an extra login "
        "step for security."
    ),
}

QUERY = "How do I cancel my subscription?"


def build_retriever() -> HybridRetriever:
    dense = ChromaStore(reset=True, collection_name="rerank_demo")
    sparse = BM25Store()
    retriever = HybridRetriever(dense_store=dense, sparse_store=sparse)
    for source, text in SAMPLE_DOCS.items():
        doc = load_text(source=source, text=text)
        chunks = chunk_document(doc, chunk_size=500, overlap=0)   # short docs -> 1 chunk each
        retriever.add(chunks)
    return retriever


def show(label: str, results) -> None:
    print(f"{label}:")
    for rank, r in enumerate(results, start=1):
        preview = r.chunk.text[:65].replace("\n", " ")
        print(f"  {rank}. [{r.score:8.4f}] ({r.chunk.source}) {preview}...")
    print()


def main():
    retriever = build_retriever()
    reranker = Reranker()

    print(f"Q: {QUERY!r}\n")

    hybrid_results = retriever.search(QUERY, top_k=5)
    show("HYBRID  (before reranking)", hybrid_results)

    wide = retriever.search(QUERY, top_k=20)          # cast wide
    reranked = reranker.rerank(QUERY, wide, top_k=5)   # narrow with cross-encoder
    show("RERANKED (after cross-encoder)", reranked)

    hybrid_rank = next((i for i, r in enumerate(hybrid_results, 1) if r.chunk.source == "billing.txt"), None)
    reranked_rank = next((i for i, r in enumerate(reranked, 1) if r.chunk.source == "billing.txt"), None)
    print(f"billing.txt (the actual answer) — hybrid rank: {hybrid_rank}, reranked rank: {reranked_rank}")


if __name__ == "__main__":
    main()
