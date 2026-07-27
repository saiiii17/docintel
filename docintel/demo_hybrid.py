"""Demo: dense vs sparse vs hybrid retrieval, side by side.

Run:  python -m docintel.demo_hybrid

Two queries are chosen to break each retriever alone in a different way:
  - "ERR_2043"                    — exact identifier, no real "meaning" to
                                     embed; BM25 should win, dense may miss it.
  - "how do I get my money back"  — paraphrase with ~zero shared words with
                                     the refund-policy text; dense should win,
                                     BM25 should return nothing.
Hybrid should get both right, since a chunk only needs ONE retriever to rank
it highly to place well after RRF fusion.
"""
from .ingest import load_text
from .chunk import chunk_document
from .chroma_store import ChromaStore
from .bm25_store import BM25Store
from .hybrid import HybridRetriever

SAMPLE_DOCS = {
    "errors.txt": (
        "ERR_2043 indicates a gateway timeout when the payment service takes "
        "too long to respond. Retry the request after a few seconds. If it "
        "persists, check the upstream provider's status page."
    ),
    "billing.txt": (
        "Our refund policy allows returns within 30 days of purchase. "
        "Refunds are processed to the original payment method within 5-7 "
        "business days. Subscriptions can be cancelled anytime from the "
        "Billing page."
    ),
    "shipping.txt": (
        "Standard shipping takes 3-5 business days. Express shipping arrives "
        "next day if ordered before 2pm. Tracking numbers are emailed once "
        "your order leaves the warehouse."
    ),
    "account_help.txt": (
        "To reset your password, go to Settings then Security and click "
        "'Reset password'. Two-factor authentication adds an extra login "
        "step for security."
    ),
}

QUERIES = [
    "ERR_2043",
    "how do I get my money back",
]


def build_retriever() -> HybridRetriever:
    dense = ChromaStore(reset=True, collection_name="hybrid_demo")
    sparse = BM25Store()
    hybrid = HybridRetriever(dense_store=dense, sparse_store=sparse)
    for source, text in SAMPLE_DOCS.items():
        doc = load_text(source=source, text=text)
        chunks = chunk_document(doc, chunk_size=500, overlap=0)   # short docs -> 1 chunk each
        hybrid.add(chunks)
    return hybrid


def show(label: str, results) -> None:
    print(f"  {label}:")
    if not results:
        print("    -> no results")
        return
    for r in results:
        preview = r.chunk.text[:60].replace("\n", " ")
        print(f"    [{r.score:.4f}] ({r.chunk.source}) {preview}...")


def main():
    hybrid = build_retriever()
    print(f"Indexed {len(hybrid)} chunks into both backends.\n")

    for query in QUERIES:
        print(f"Q: {query!r}")
        dense_results = hybrid.dense_store.search(query, top_k=3, threshold=0.0)
        sparse_results = hybrid.sparse_store.search(query, top_k=3)
        hybrid_results = hybrid.search(query, top_k=3)

        show("DENSE  only", dense_results)
        show("SPARSE only", sparse_results)
        show("HYBRID     ", hybrid_results)
        print()


if __name__ == "__main__":
    main()
