"""Demo: the full pipeline end to end.

Run:  python -m docintel.main               # in-memory store (Week 5)
      python -m docintel.main --store chroma  # persistent Chroma store (Week 6)
Shows: ingest -> chunk -> embed -> index -> semantic search.
"""
import argparse
from .ingest import load_text
from .chunk import chunk_document
from .store import VectorStore
from .chroma_store import ChromaStore

SAMPLE_DOCS = {
    "account_help.txt": (
        "To reset your password, go to Settings then Security and click "
        "'Reset password'. You will receive a recovery email with a link. "
        "Two-factor authentication adds an extra login step for security. "
        "If you are locked out, contact support at help@acme.com."
    ),
    "billing.txt": (
        "Our refund policy allows returns within 30 days of purchase. "
        "Refunds are processed to the original payment method within 5-7 "
        "business days. Subscriptions can be cancelled anytime from the "
        "Billing page. Annual plans are billed once per year."
    ),
    "shipping.txt": (
        "Standard shipping takes 3-5 business days. Express shipping arrives "
        "next day if ordered before 2pm. We ship to over 40 countries. "
        "Tracking numbers are emailed once your order leaves the warehouse."
    ),
}


def build_store(backend: str = "memory") -> VectorStore | ChromaStore:
    store = ChromaStore(reset=True) if backend == "chroma" else VectorStore()
    print(f"Store backend: {backend}")
    print(f"Embedding backend: {store.embedder.backend} "
          f"(dim={store.embedder.dim})")
    if store.embedder.backend == "hash-fallback":
        print("  NOTE: sentence-transformers not installed -> using the "
              "keyword-hash fallback.\n  Semantic matches WON'T work until you "
              "`pip install sentence-transformers`.\n  (This is Day 1's "
              "keyword-vs-semantic gap, live.)")
    print()
    for source, text in SAMPLE_DOCS.items():
        doc = load_text(source=source, text=text)          # ingest
        chunks = chunk_document(doc, chunk_size=200, overlap=40)  # chunk
        store.add(chunks)                                   # embed + index
        print(f"  indexed {source}: {len(chunks)} chunk(s)")
    print(f"\nTotal chunks in store: {len(store)}\n")
    return store


def demo_search(store: VectorStore):
    queries = [
        "how do I recover my login?",     # should match account_help (no shared words!)
        "when will my package arrive?",   # should match shipping
        "can I get my money back?",       # should match billing
        "what is the meaning of life?",   # should match NOTHING (threshold filters it)
    ]
    for q in queries:
        print(f"Q: {q}")
        results = store.search(q, top_k=2)
        if not results:
            print("   -> no relevant context found (below threshold)\n")
            continue
        for r in results:
            preview = r.chunk.text[:70].replace("\n", " ")
            print(f"   [{r.score:.3f}] ({r.chunk.source}) {preview}...")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", choices=["memory", "chroma"], default="memory",
                        help="which VectorStore backend to run the demo against")
    args = parser.parse_args()

    store = build_store(backend=args.store)
    demo_search(store)
