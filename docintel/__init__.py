"""DocIntel — production RAG platform."""
from .models import Document, Chunk, SearchResult
from .config import settings
from .ingest import load_text, load_file
from .chunk import chunk_document, chunk_fixed, chunk_recursive
from .embed import Embedder
from .store import VectorStore
from .chroma_store import ChromaStore
from .bm25_store import BM25Store
from .hybrid import reciprocal_rank_fusion, HybridRetriever
from .generate import (
    format_context, validate_citations, generate_answer, rag, rag_stream,
    LLMClient, SYSTEM_PROMPT, NO_INFO_MESSAGE,
)
from .rerank import Reranker

__all__ = [
    "Document", "Chunk", "SearchResult", "settings",
    "load_text", "load_file", "chunk_document", "chunk_fixed", "chunk_recursive", "Embedder",
    "VectorStore", "ChromaStore", "BM25Store",
    "reciprocal_rank_fusion", "HybridRetriever",
    "format_context", "validate_citations", "generate_answer", "rag", "rag_stream",
    "LLMClient", "SYSTEM_PROMPT", "NO_INFO_MESSAGE",
    "Reranker",
]
