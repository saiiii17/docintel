# DocIntel — Production RAG Platform

A document-intelligence platform: upload documents, ask questions, get grounded, cited answers — with an automated quality-evaluation harness.

## What it does
- Ingests documents (PDF / DOCX / TXT), cleans and chunks them — recursive chunking respects paragraph/sentence boundaries by default, with the original fixed-size splitter kept as an explicit fallback
- Embeds chunks and indexes them for semantic search (Chroma, persistent) alongside a BM25 keyword index
- Hybrid retrieval (dense embeddings + BM25) fused with Reciprocal Rank Fusion, then narrowed with cross-encoder reranking
- Generates answers grounded in retrieved context, with inline `[n]` citations resolved back to filename + page
- Refuses to answer when the context doesn't support it (no hallucination) — verified, not just claimed
- Measures answer quality with a RAGAS eval harness (faithfulness, answer relevancy, context precision, context recall)
- **Multimodal:** charts/tables that exist only as images in PDFs are cropped, OCR-confidence-gated, embedded with CLIP in a separate index, retrieved in parallel with text (late fusion), reranked together, and sent to a vision model as pixels — answers cite the page and return a cropped-image URL
- **Confidence-gated review queue:** low-OCR-confidence figures are indexed but marked unverified; answers citing them say so
- **Adaptive retrieval (opt-in):** rerank-score + LLM sufficiency gate, multi-query then HyDE reformulation, capped retries, honest "insufficient evidence"
- **CI regression gate:** retrieval recall@10 on a 105-question golden set, compared to a stored baseline on every push; generation metrics tracked separately
- Served via a streaming FastAPI endpoint (Server-Sent Events), containerized, deployed to AWS Lambda behind a Function URL with real response streaming

## Architecture
Two pipelines:
- **Indexing (offline):** documents → ingest (PDF/DOCX/TXT) → chunk → embed → index into ChromaStore *and* BM25Store
- **Query (online):** question → hybrid retrieve (dense + BM25 + RRF, cast wide) → cross-encoder rerank (narrow to top_k) → LLM generate with citations → validate citations → cited answer

The retrieval and storage layers are all built behind the same `add(chunks)` / `search(query, top_k, threshold, where)` interface — `VectorStore` (in-memory), `ChromaStore` (persistent), `BM25Store` (sparse), and `HybridRetriever` (fused) are interchangeable at every call site that uses them.

## Build history
- **Week 5:** project skeleton, in-memory ingest/chunk/embed/search (`main.py`, `store.py`)
- **Week 6:** persistent vector DB (`chroma_store.py`), BM25 sparse retrieval (`bm25_store.py`), hybrid search with RRF fusion (`hybrid.py`)
- **Week 7:** PDF/DOCX ingestion (`ingest.py`), recursive chunking (`chunk.py`), grounded generation with citations (`generate.py`), FastAPI streaming service (`api.py`)
- **Week 8:** cross-encoder reranking (`rerank.py`) — query rewriting / HyDE / parent-child retrieval / contextual compression deliberately deferred unless the eval harness (Week 9) shows they're actually needed
- **Week 9:** RAGAS eval harness (`eval.py`, `eval_data.py`), Dockerized, deployed to AWS Lambda (Function URL, response streaming) — see `Dockerfile` and `deploy.sh`

- **Post-Week 9:** multimodal retrieval (`visual.py`, `image_store.py`, `multimodal.py`), prebuilt index shipped in the image (`index_build.py`), adaptive retrieval (`generate.retrieve_adaptive`), retrieval eval + CI gate (`retrieval_eval.py`, `chart_eval.py`, `tests/`, `.github/workflows/`). Default LLM moved to `qwen/qwen3.8-27b` after Groq decommissioned `llama-3.1-8b-instant`.

## Stack
Python · sentence-transformers (bi-encoder + cross-encoder) · Chroma · rank-bm25 · FastAPI · Groq (OpenAI-compatible LLM API) · RAGAS · Docker · AWS Lambda (container image + Function URL + Lambda Web Adapter)

## Structure
```
docintel/
  config.py          # settings — model names, chunk size/strategy, top_k, thresholds
  models.py           # Pydantic models: Document, Chunk, SearchResult
  ingest.py           # load + clean documents: .txt, .pdf (page-by-page), .docx (incl. tables)
  chunk.py            # chunk_recursive (default) + chunk_fixed (baseline), dispatched via chunk_document
  embed.py            # embedding model wrapper (bi-encoder, + offline hash fallback)
  store.py            # VectorStore — in-memory brute-force baseline
  chroma_store.py      # ChromaStore — persistent vector DB (Chroma), same interface as VectorStore
  bm25_store.py        # BM25Store — sparse/keyword retrieval
  hybrid.py            # HybridRetriever — dense + BM25 fused with Reciprocal Rank Fusion
  rerank.py            # Reranker — cross-encoder reranking (precision stage after hybrid recall)
  generate.py          # LLMClient, SYSTEM_PROMPT, generate_answer, rag/rag_stream, citation validation
  api.py               # FastAPI app — /query, /query/stream (SSE), /health
  eval.py              # RAGAS eval harness — runs the real pipeline, scores it, compares runs
  eval_data.py          # Labeled eval corpus + question set (full / partial / out-of-scope)
  visual.py            # PDF figure extraction, crops, OCR confidence gate + review queue
  image_store.py       # CLIP image index (image tower at build time, text tower at runtime)
  multimodal.py        # MultimodalRetriever — text + image search in parallel, late fusion
  index_build.py       # builds the whole index offline (run inside docker build)
  retrieval_eval.py    # recall@k / MRR / nDCG on GOLDEN_SET, config comparison
  chart_eval.py        # chart-only answer accuracy: text-only vs caption-only vs multimodal
  main.py              # Week 5/6 demo — VectorStore/ChromaStore only, no hybrid/rerank/generate
  demo_hybrid.py        # Demo — dense vs sparse vs hybrid retrieval, side by side
  demo_rerank.py        # Demo — hybrid retrieval vs cross-encoder reranking, side by side
  demo_generate.py      # Demo — full RAG: retrieve, rerank, generate, cite (needs GROQ_API_KEY)
scripts/make_chart_report.py  # generates the synthetic chart PDF (exact ground truth)
tests/                 # CI gate (recall@10 vs eval/baseline_retrieval.json) + /query contract test
eval/                  # stored baseline + real eval run outputs
requirements.txt
requirements-dev.txt   # build/test-only deps (OCR, pytest) — not in the runtime image
Dockerfile             # Container image for AWS Lambda (Lambda Web Adapter, response streaming)
deploy.sh              # AWS CLI commands: build, push to ECR, create Lambda, attach Function URL
.env                   # GROQ_API_KEY (gitignored) — see QUICKSTART
```

See QUICKSTART.md for which demo to run when, and what each one needs.
