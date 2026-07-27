"""Demo: full RAG — retrieve, generate, cite.

Run:  python -m docintel.demo_generate
Needs GROQ_API_KEY set (in .env or the environment) — see README.

Three questions, chosen to exercise the three grounding behaviors:
  - fully answerable   -> answers with a citation
  - partially answerable -> answers the covered part, flags what's missing
  - out of scope        -> refuses with the exact NO_INFO_MESSAGE
"""
import logging

from dotenv import load_dotenv

from .ingest import load_text
from .chunk import chunk_document
from .chroma_store import ChromaStore
from .bm25_store import BM25Store
from .hybrid import HybridRetriever
from .rerank import Reranker
from .generate import rag, LLMClient

# Loading .env and configuring logging are application-entry-point concerns,
# not library concerns — generate.py itself never touches either, so it stays
# usable in contexts (tests, a future API server) that manage both differently.
load_dotenv()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

SAMPLE_DOCS = {
    "billing.txt": {
        "page": 1,
        "text": (
            "Our refund policy allows returns within 30 days of purchase. "
            "Refunds are processed to the original payment method within 5-7 "
            "business days. Subscriptions can be cancelled anytime from the "
            "Billing page."
        ),
    },
    "shipping.txt": {
        "page": 1,
        "text": (
            "Standard domestic shipping takes 3-5 business days. Express "
            "domestic shipping arrives next day if ordered before 2pm. "
            "Tracking numbers are emailed once your order leaves the warehouse."
        ),
    },
    "account_help.txt": {
        "page": 1,
        "text": (
            "To reset your password, go to Settings then Security and click "
            "'Reset password'. Two-factor authentication adds an extra login "
            "step for security."
        ),
    },
    "errors.txt": {
        "page": 1,
        "text": (
            "ERR_2043 indicates a gateway timeout when the payment service "
            "takes too long to respond. Retry the request after a few seconds."
        ),
    },
}

QUESTIONS = [
    "What is the refund policy?",
    "What's the refund policy, and how long does international shipping take?",
    "Who is the CEO of this company?",
]


def build_retriever() -> HybridRetriever:
    dense = ChromaStore(reset=True, collection_name="rag_demo")
    sparse = BM25Store()
    retriever = HybridRetriever(dense_store=dense, sparse_store=sparse)
    for source, doc_info in SAMPLE_DOCS.items():
        doc = load_text(source=source, text=doc_info["text"], metadata={"page": doc_info["page"]})
        chunks = chunk_document(doc, chunk_size=500, overlap=0)   # short docs -> 1 chunk each
        retriever.add(chunks)
    return retriever


def show(result: dict) -> None:
    print(f"A: {result['answer']}")
    if result["sources"]:
        print("   Sources:")
        for s in result["sources"]:
            page = f", p.{s['page']}" if s.get("page") is not None else ""
            print(f"     [{s['index']}] {s['source']}{page}")
    print()


def main():
    retriever = build_retriever()
    llm_client = LLMClient()   # reads GROQ_API_KEY / GROQ_MODEL from env
    reranker = Reranker()      # instantiated once — loading the cross-encoder is the expensive part

    for question in QUESTIONS:
        print(f"Q: {question}")
        result = rag(question, retriever, llm_client, reranker, top_k=4)
        show(result)


if __name__ == "__main__":
    main()
