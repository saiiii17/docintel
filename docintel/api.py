"""FastAPI query service: HTTP surface over the RAG pipeline.

Week 7 + resume line: retrieval, reranking, and generation already exist
(hybrid.py, rerank.py, generate.py) — this module exposes them over HTTP. The
interesting design decision here isn't what the endpoints do, it's WHEN the
pipeline gets built: everything expensive (the embedding model, the
cross-encoder, the Chroma client) is constructed once at module import time,
not inside a request handler. Model loading costs seconds; a request should
cost milliseconds. A warm process pays the load cost once, on startup —
including a Lambda container reused across warm invocations (Part F).
"""
import json
import logging
import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .ingest import load_file
from .chunk import chunk_document
from .chroma_store import ChromaStore, DEFAULT_PERSIST_DIR
from .bm25_store import BM25Store
from .config import settings
from .hybrid import HybridRetriever
from .image_store import ImageStore
from .multimodal import MultimodalRetriever
from .rerank import Reranker
from .generate import rag, rag_stream, LLMClient

load_dotenv()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

INDEX_DIR = Path(settings.index_dir)


def _open_prebuilt_chroma() -> ChromaStore | None:
    """Open the index index_build.py baked into the image, if there is one.

    Chroma needs a WRITABLE directory even to read (sqlite), and only /tmp
    is writable on Lambda, so the baked copy is copied there — a few MB,
    milliseconds — instead of being re-embedded from the PDFs (measured
    91.4s cold start before this). The copy goes into its own subdirectory
    keyed by the manifest's build time, so a stale ./chroma_db left over
    from the old seed-at-startup path can never be mixed with a newer
    prebuilt BM25 index (RRF fuses on chunk_id; mismatched ids would
    silently degrade hybrid to one backend).
    """
    manifest = INDEX_DIR / "manifest.json"
    if not manifest.exists():
        return None
    built_at = json.loads(manifest.read_text())["built_at"]
    target = Path(DEFAULT_PERSIST_DIR) / "prebuilt"
    marker = target / ".built_at"
    if not marker.exists() or marker.read_text() != built_at:
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(INDEX_DIR / "chroma", target)
        marker.write_text(built_at)
    return ChromaStore(persist_directory=str(target))


# --- Pipeline, built once at import time, not per-request -------------------
_prebuilt = _open_prebuilt_chroma()
if _prebuilt is not None:
    _dense = _prebuilt
    _sparse = BM25Store.load(str(INDEX_DIR / "bm25_chunks.json"))
    _images = ImageStore.load(INDEX_DIR)
else:
    _dense = ChromaStore()   # persistent — opens whatever's already in ./chroma_db
    _sparse = BM25Store()    # in-memory only; see _seed_sample_docs() for why that matters
    _images = ImageStore()   # no prebuilt index -> text-only, exactly the pre-Part-A behavior
_text_retriever = HybridRetriever(dense_store=_dense, sparse_store=_sparse)
_retriever = MultimodalRetriever(_text_retriever, _images)
_reranker = Reranker()
_llm_client = LLMClient()

# Real documents dropped in by hand (PDF/DOCX/TXT) rather than synthetic
# one-paragraph demo text — resolved relative to the project root, not the
# current working directory, so `python -m docintel.api` and `uvicorn
# docintel.api:app` behave the same regardless of where they're launched from.
SAMPLE_DOCS_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def _seed_sample_docs() -> None:
    """Index every supported file in SAMPLE_DOCS_DIR so /query is testable
    against real content right after startup.

    Uses load_file(), not load_text() — that's what makes PDF/DOCX work here
    at all. load_file() returns a LIST of Documents per file (one per page
    for a PDF; see ingest.py), so this loops over both files and, per file,
    the page-Documents load_file() produced — a single 60-page PDF becomes
    60 separate Documents here, each independently chunked and indexed with
    its own page number intact for citations.

    A real known gap, surfaced rather than hidden: ChromaStore is persistent
    (./chroma_db survives a process restart) but BM25Store is NOT — it has no
    save/load path and is rebuilt from scratch on every process start (see
    its Week 6 docstring on why BM25 can't be incrementally updated at all,
    let alone persisted the way a vector index can). That means after a real
    restart with real previously-indexed documents, dense retrieval still
    sees everything ever indexed, but sparse retrieval sees NOTHING until
    documents are re-added within this process's lifetime — hybrid search
    silently degrades to dense-only until that happens. There is currently no
    code path that reads Chroma's persisted chunks back out to rehydrate
    BM25Store (ChromaStore doesn't expose a "list everything" method to do
    that with). This seed step keeps BOTH backends populated for THIS
    process's lifetime; it is a workaround for demoing/testing the API, not a
    fix for the underlying asymmetry — a real fix needs either a BM25
    persistence layer or a startup rehydration read from Chroma.

    Gated on len(_dense), the PERSISTENT store, not len(_sparse) — this was
    caught empirically, not anticipated: gating on _sparse (always 0 on a
    fresh process, since it's in-memory) meant every process restart
    re-seeded the sample docs into Chroma. ChromaStore.add() uses upsert(),
    which dedupes by chunk_id, but chunk_id is a fresh random UUID every time
    a Chunk is constructed (see models.py) — so upsert's dedup never actually
    fires across restarts, and repeated restarts silently accumulated
    duplicate copies of the same documents into ./chroma_db. Gating on the
    persistent store's own count avoids that; it does NOT fix sparse staying
    empty after a restart with pre-existing dense content — that's the
    documented gap above, not a new one.
    """
    if _prebuilt is not None or len(_dense) > 0:
        return
    if not SAMPLE_DOCS_DIR.is_dir():
        logger.warning("No sample_docs/ directory at %s — starting with an empty index.", SAMPLE_DOCS_DIR)
        return

    files_indexed, total_chunks = 0, 0
    for path in sorted(SAMPLE_DOCS_DIR.iterdir()):
        if path.suffix.lower() not in (".txt", ".pdf", ".docx"):
            continue
        try:
            docs = load_file(str(path))
        except ValueError as e:
            logger.warning("Skipping %s: %s", path.name, e)
            continue
        for doc in docs:
            chunks = chunk_document(doc)
            _text_retriever.add(chunks)
            total_chunks += len(chunks)
        files_indexed += 1

    logger.warning("Seeded %d chunk(s) from %d file(s) in %s into both retrieval backends.",
                    total_chunks, files_indexed, SAMPLE_DOCS_DIR)


_seed_sample_docs()


# --- Request / response models -----------------------------------------------
# Tying back to Week 1/4: Pydantic gives request validation for free (a
# missing `question` or a wrong type is a 422 before this code ever runs) and
# response_model gives a documented, typed contract instead of "whatever dict
# generate_answer() happened to return."

# Contract rule for everything below: existing fields keep their names,
# types, and meaning (AgentDesk's search_documents reads `answer` and
# `cited` in production); new fields are only ever ADDED, with defaults, so
# an old client that ignores them sees exactly the response it always did.

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    candidates: int = 20
    where: dict | None = None   # metadata filter — see hybrid.py / generate.py (Part A)
    adaptive: bool | None = None   # added: None -> settings.adaptive_retrieval (Part C)


class Source(BaseModel):
    index: int
    source: str
    page: int | None = None
    # added (multimodal):
    modality: str = "text"            # "text" | "image"
    image_url: str | None = None      # cropped figure, so a chart-derived claim is visually checkable
    verified: bool = True             # False -> low OCR confidence, in the review queue (Part B)


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    cited: list[int]
    retrieval: dict | None = None     # added: attempts / queries / scores / evidence (Part C)


class HealthResponse(BaseModel):
    status: str
    indexed_chunks_dense: int
    indexed_chunks_sparse: int
    indexed_images: int = 0           # added


# --- App ----------------------------------------------------------------

app = FastAPI(title="DocIntel", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Cheap, local-only check: reports process state, makes no network calls.

    Deliberately does NOT ping the LLM provider on every health check — a
    health check needs to be fast and not itself become a source of load or
    cost. Dense and sparse chunk counts are reported separately, not just a
    combined total, because they can legitimately diverge (see
    _seed_sample_docs docstring) and a caller debugging "why did hybrid
    return nothing" needs to see that divergence, not a single misleading sum.
    """
    return HealthResponse(
        status="ok",
        indexed_chunks_dense=len(_dense),
        indexed_chunks_sparse=len(_sparse),
        indexed_images=len(_images),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, request: Request) -> QueryResponse:
    result = rag(req.question, _retriever, _llm_client, _reranker,
                 top_k=req.top_k, candidates=req.candidates, where=req.where,
                 adaptive=req.adaptive)
    for src in result["sources"]:
        image_id = src.pop("image_id", None)
        if image_id:
            src["image_url"] = str(request.url_for("get_image", image_id=image_id))
    return QueryResponse(**result)


_IMAGE_IDS = {c.chunk_id for c in _images.chunks}


@app.get("/images/{image_id}", name="get_image")
def get_image(image_id: str) -> FileResponse:
    """Serve a cropped figure by chunk_id.

    Looked up against the index's own id set rather than joined onto a path
    directly, so a crafted id like "../../etc/passwd" is a 404, not a read.
    """
    if image_id not in _IMAGE_IDS:
        raise HTTPException(status_code=404, detail="unknown image")
    return FileResponse(INDEX_DIR / "crops" / f"{image_id}.png", media_type="image/png")


def _sse_event(token: str) -> str:
    """Format one SSE data frame, escaping embedded newlines correctly.

    A naive f"data: {token}\\n\\n" breaks the moment a token contains its own
    newline (an LLM emitting "\\n\\n" mid-stream for a paragraph break is
    routine) — a blank line inside a data field terminates the SSE event
    early, so the rest of that token gets parsed as a NEW event with no
    "data:" prefix and most clients drop it. Per the SSE spec, a multi-line
    payload needs "data: " repeated on every line of that one field.
    """
    payload = token.replace("\n", "\ndata: ")
    return f"data: {payload}\n\n"


@app.post("/query/stream")
def query_stream(req: QueryRequest) -> StreamingResponse:
    """Server-Sent Events: each generated token arrives as its own frame.

    SSE over a bare chunked-text stream because it's a one-line client-side
    parsing contract (split on blank lines, strip "data: ") that works with
    the browser's native EventSource and with any plain HTTP client, and it
    has an explicit per-event frame boundary — a raw text stream leaves the
    client guessing where one chunk ends and the next begins, especially
    across intermediary buffering (proxies, the Lambda Web Adapter in Part F).

    As generate.py's rag_stream() docstring already covers: this only hides
    GENERATION latency. Retrieval and reranking still run synchronously
    before the first byte of the response goes out — this handler blocks on
    both before the StreamingResponse's generator produces its first event.

    The try/except inside the generator is load-bearing, not defensive
    boilerplate — verified by actually triggering it, not assumed. A
    StreamingResponse commits its 200 status and headers the moment the
    generator starts yielding, which happens before rag_stream() has made
    its LLM call. If that call then fails (bad key, rate limit, transient
    network error — anything), there is no way to change the status code
    anymore; without this except clause, the connection just truncates
    silently and the client sees an empty 200 with no way to distinguish
    "the answer was empty" from "the request broke halfway through." An SSE
    `event: error` frame is the only remaining channel to signal failure
    once the response has already started.
    """
    def event_stream():
        try:
            for token in rag_stream(req.question, _retriever, _llm_client, _reranker,
                                     top_k=req.top_k, candidates=req.candidates, where=req.where,
                                     adaptive=req.adaptive):
                yield _sse_event(token)
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.exception("rag_stream failed mid-generation")
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
