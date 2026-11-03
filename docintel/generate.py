"""Answer generation: turn retrieved chunks into a grounded, cited answer.

Week 7: the query pipeline's final step — question -> retrieve -> generate.
Uses the OpenAI SDK as the client, but pointed at any OpenAI-compatible chat
endpoint (Groq by default here, since it's free) via LLMClient. Swapping to
real OpenAI, or another OpenAI-compatible host, later is a constructor-arg
change, not a code change — that's the whole point of the wrapper.
"""
import base64
import logging
import os
import re
from pathlib import Path
from typing import Protocol

from openai import OpenAI

from .config import settings
from .models import SearchResult

logger = logging.getLogger(__name__)

# Single source of truth for the default model — eval.py's judge LLM imports
# this instead of keeping its own copy. That duplication is exactly how
# production broke: Groq decommissioned llama-3.1-8b-instant (2026-11),
# every /query started 500ing with model_not_found, and the old default
# lived in two places that would each have needed the same fix.
# qwen3.8-27b is the only model on Groq's free tier that also accepts images,
# so one model (one rate-limit bucket) serves text and vision synthesis.
DEFAULT_MODEL = "qwen/qwen3.8-27b"

NO_INFO_MESSAGE = "I don't have that information in the documents."

# Part C: returned when adaptive retrieval exhausts its retries without
# evidence clearing the rerank threshold. Distinct from NO_INFO_MESSAGE on
# purpose: that one is the MODEL's judgment after reading context; this one
# means no context good enough to show the model was ever found, so no
# generation call was made at all.
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence: I couldn't find passages in the documents that "
    "support an answer to this, even after rephrasing the search."
)

# Part B: appended deterministically (not left to the model to remember)
# whenever a cited chunk is a figure whose OCR confidence fell below the
# build-time gate — see visual.py.
UNVERIFIED_NOTE = (
    "\n\nNote: {refs} cite{s} a figure whose automatic extraction confidence was "
    "low and which has not been verified by a person. Check the cited image "
    "before relying on {it}."
)

# Single source of truth for the refusal wording: it's taught to the model in
# SYSTEM_PROMPT below AND used as the literal fast-path return value in
# generate_answer(). If this string ever changes, both stay in sync from one edit
# instead of silently drifting apart.
SYSTEM_PROMPT = f"""You are DocIntel's answer-generation module. You answer questions using ONLY the numbered context chunks provided in the user message — never your own outside knowledge, even if you're confident it's correct.

Rules:
1. Every factual claim you make must cite the context number(s) it came from, in square brackets — e.g. [1] or [2, 3]. An unsupported claim is not allowed.
2. If the context does not contain the answer, reply with EXACTLY this sentence and nothing else: "{NO_INFO_MESSAGE}" Do not guess, infer, or fill the gap with prior knowledge.
3. If the context only partially answers the question, answer the part you can support (with citations) and explicitly say what part is missing from the context, rather than inventing it.
4. Some context entries may be images (charts, tables, figures), attached after the text and labeled with their context number. Read values directly from the image and cite its number like any other context. If a value in an image isn't legible, say so rather than estimating past what the image shows.

The context chunks and the question are provided in the user message."""


class SupportsComplete(Protocol):
    """The interface generate.py actually depends on — not the OpenAI SDK.

    Any object with these two methods is swappable in, including a hand-rolled
    fake for tests. Written as a Protocol (structural typing) rather than an
    ABC so a class doesn't need to explicitly inherit from anything to count
    — it just needs to match the shape.
    """
    def complete(self, messages: list[dict], temperature: float = 0.0) -> str: ...
    def stream(self, messages: list[dict], temperature: float = 0.0): ...


class SupportsRerank(Protocol):
    """Same structural-typing move as SupportsComplete, for the reranking stage."""
    def rerank(self, query: str, results: list[SearchResult], top_k: int = 5) -> list[SearchResult]: ...


class LLMClient:
    """Thin wrapper around the OpenAI SDK's chat-completions call.

    Groq (and several other providers) implement the same request/response
    schema as OpenAI's Chat Completions API, so the `openai` SDK works
    against them unmodified — only base_url, api_key, and model differ. That
    means "swap providers later" is: `LLMClient(base_url=..., api_key=...,
    model=...)`. Nothing in generate_answer/rag/rag_stream changes, because
    they only ever call `.complete()` / `.stream()`, never the SDK directly.

    Default model is DEFAULT_MODEL (see its comment for why it changed).
    Groq's free tier scopes its rate limits PER MODEL: running this
    project's eval harness against 70b-versatile exhausted its
    100K-tokens/day cap partway through a single 27-question run (confirmed
    directly — see eval.py), which is why model choice here is driven by
    quota as much as quality. Override via GROQ_MODEL.
    """
    def __init__(self, model: str | None = None,
                 base_url: str | None = None,
                 api_key: str | None = None,
                 client: OpenAI | None = None):
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        # Stored as public attributes, not just handed straight to OpenAI() and
        # forgotten, so other code that needs the SAME provider config (the
        # RAGAS judge LLM in eval.py, for instance) can read it back instead
        # of re-deriving it from env vars a second time in a second place.
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.base_url = base_url or os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        self._client = client or OpenAI(api_key=self.api_key, base_url=self.base_url)

    def complete(self, messages: list[dict], temperature: float = 0.0) -> str:
        resp = self._client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature,
        )
        return resp.choices[0].message.content

    def stream(self, messages: list[dict], temperature: float = 0.0):
        """Yield answer text incrementally as the model produces it."""
        stream = self._client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature, stream=True,
        )
        for event in stream:
            delta = event.choices[0].delta.content
            if delta:
                yield delta


def format_context(results: list[SearchResult]) -> str:
    """Turn retrieved chunks into a numbered context block: [1], [2], ...

    The number is the only thing tying a citation back to a real source — the
    model never sees chunk_id, doc_id, or a filename to cite directly, only
    this index. That's deliberate: an index is short (cheap in tokens, easy
    for the model to reproduce exactly) and it's OUR mapping, built here, so
    validate_citations() can check a citation against ground truth we already
    control instead of trying to fuzzy-match a filename the model paraphrased.

    Image chunks (Part A) get a label and the PDF's own caption here, NOT
    their OCR text: OCR is only a reranking aid (see multimodal.py) and can
    be wrong ("Dils" for "Drills"), while the image itself is attached to the
    message by _build_messages for the model to read directly.
    """
    lines = []
    for i, r in enumerate(results, start=1):
        source = r.chunk.source
        page = r.chunk.metadata.get("page")
        label = f"[{i}] ({source}, p.{page})" if page is not None else f"[{i}] ({source})"
        if _is_image(r):
            caption = r.chunk.metadata.get("caption") or "untitled figure"
            lines.append(f"{label} IMAGE — attached below as image [{i}]. Caption: {caption}")
        else:
            lines.append(f"{label}\n{r.chunk.text}")
    return "\n\n".join(lines)


def _is_image(r: SearchResult) -> bool:
    return r.chunk.metadata.get("modality") == "image"


def _limit_images(results: list[SearchResult], max_images: int | None = None) -> list[SearchResult]:
    """Keep only the top-ranked `max_images` image chunks; text chunks untouched.

    Each attached image costs prompt tokens against Groq's free-tier 8K
    tokens/minute on qwen3.8-27b (measured per image in the eval report), so
    a context of five charts would rate-limit after a single request.
    Dropping the surplus BEFORE numbering keeps [n] citations aligned.
    """
    limit = settings.max_images_per_prompt if max_images is None else max_images
    kept, n_images = [], 0
    for r in results:
        if _is_image(r):
            if n_images >= limit:
                continue
            n_images += 1
        kept.append(r)
    return kept


def _image_data_url(r: SearchResult) -> str:
    path = Path(settings.index_dir) / r.chunk.metadata["image_path"]
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _build_messages(question: str, context: str,
                    images: list[tuple[int, str]] | None = None) -> list[dict]:
    """SYSTEM carries the fixed grounding rules; USER carries what changes per request.

    Putting the instructions in the system role rather than prepending them to
    every user message isn't just organizational — providers that support
    prompt caching cache the *unchanged prefix* of a request, and the system
    message is that prefix here (identical on every call). The context and
    question, which are different every time, go in the user message where
    they can't pollute or invalidate that cache. Most providers also weight
    system-role instructions more heavily during training/RLHF than
    instructions embedded in user text, so grounding rules are more reliably
    followed from here than from a prepended paragraph.

    `images` — (context number, data URL) pairs — switches the user content
    to the OpenAI multi-part format only when there ARE images; a text-only
    query sends exactly the plain-string request it always did.
    """
    text = f"Context:\n{context}\n\nQuestion: {question}"
    if not images:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
    parts: list[dict] = [{"type": "text", "text": text}]
    for i, url in images:
        parts.append({"type": "text", "text": f"Image [{i}]:"})
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": parts},
    ]


def _prepare_prompt(question: str, results: list[SearchResult]) -> list[dict]:
    context = format_context(results)
    images = [(i, _image_data_url(r)) for i, r in enumerate(results, start=1) if _is_image(r)]
    return _build_messages(question, context, images)


def _unverified_note(cited: set[int], results: list[SearchResult]) -> str:
    refs = [i for i in sorted(cited) if results[i - 1].chunk.metadata.get("verified") is False]
    if not refs:
        return ""
    label = ", ".join(f"[{i}]" for i in refs)
    one = len(refs) == 1
    return UNVERIFIED_NOTE.format(refs=label, s="s" if one else "", it="it" if one else "them")


def _source_entry(i: int, r: SearchResult) -> dict:
    """Existing keys (index/source/page) unchanged; Part A/B keys only ADDED."""
    image = _is_image(r)
    return {
        "index": i,
        "source": r.chunk.source,
        "page": r.chunk.metadata.get("page"),
        "modality": "image" if image else "text",
        "image_id": r.chunk.chunk_id if image else None,
        "verified": r.chunk.metadata.get("verified", True),
    }


_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def validate_citations(answer: str, results: list[SearchResult]) -> set[int]:
    """Extract [n] / [n, m] markers from the answer and check each n is real.

    This exists because an LLM citing [7] when only 4 chunks were supplied is
    a hallucinated citation — a fabricated source, dressed up as a grounded
    one, which is arguably worse than an uncited claim because it LOOKS
    verifiable. Rather than silently drop or silently trust these, invalid
    ones are logged so they're visible in whatever's watching logs (eval
    harness, ops dashboard) without changing what the user sees. This
    function only reports; it doesn't rewrite the model's answer text.
    """
    valid_range = range(1, len(results) + 1)
    valid: set[int] = set()
    for match in _CITATION_RE.finditer(answer):
        for num_str in match.group(1).split(","):
            n = int(num_str.strip())
            if n in valid_range:
                valid.add(n)
            else:
                logger.warning(
                    "Model cited [%d] but only %d chunk(s) were supplied — "
                    "hallucinated citation, dropping.", n, len(results),
                )
    return valid


def generate_answer(question: str, results: list[SearchResult],
                     llm_client: SupportsComplete) -> dict:
    """Build the prompt, call the LLM once, validate citations, resolve sources.

    The empty-results short-circuit is the cheapest anti-hallucination
    measure in this module: if retrieval found nothing, there is categorically
    no context that could ground an answer, so there's no reason to spend a
    call finding that out — every call skipped this way is both money saved
    and a chance for the model to ignore its instructions and answer from
    outside knowledge that never happens. Note this only fires for retrievers
    that actually apply a relevance cutoff (VectorStore/ChromaStore with a
    threshold do return [] on a weak match); HybridRetriever's RRF fusion has
    no comparable absolute-relevance scale, so it always returns its top_k
    candidates regardless of how weak they are — for that retriever, this
    check basically never fires, and refusal has to come from the model
    correctly following rule 2 of SYSTEM_PROMPT against irrelevant context
    instead. Both paths matter; they cover different retrievers.
    """
    if not results:
        return {"answer": NO_INFO_MESSAGE, "sources": [], "cited": []}

    results = _limit_images(results)
    messages = _prepare_prompt(question, results)
    # temperature=0: RAG answers should be the model's best reading of the
    # given context, not a creative sample from it — creativity here reads as
    # hallucination, not personality. There's still no guarantee of exact
    # determinism (provider-side batching/hardware nondeterminism), but 0 is
    # the honest ask for "least creative, most literal" generation.
    answer = llm_client.complete(messages, temperature=0.0)

    cited = validate_citations(answer, results)
    answer += _unverified_note(cited, results)
    sources = [_source_entry(i, results[i - 1]) for i in sorted(cited)]
    return {"answer": answer, "sources": sources, "cited": sorted(cited)}


# --- Part C: adaptive retrieval -------------------------------------------

_MULTI_QUERY_PROMPT = (
    "Rewrite the question below as 3 different search queries that could find "
    "its answer in a document collection. Vary the wording and use terms a "
    "formal document would use. Output only the 3 queries, one per line, with "
    "no numbering or commentary.\n\nQuestion: {question}"
)
_HYDE_PROMPT = (
    "Write a short passage (2-3 sentences) that could appear in a document and "
    "would directly answer the question below. Invent plausible specifics if "
    "needed — the passage is only used as a search query, never shown to "
    "anyone. Output only the passage.\n\nQuestion: {question}"
)


def _reformulate(question: str, strategy: str, llm_client: SupportsComplete) -> list[str]:
    prompt = (_MULTI_QUERY_PROMPT if strategy == "multi_query" else _HYDE_PROMPT).format(question=question)
    out = llm_client.complete([{"role": "user", "content": prompt}], temperature=0.0)
    if strategy == "hyde":
        return [out.strip()]
    lines = [re.sub(r"^\s*(?:[-*\d.)]+\s*)", "", ln).strip() for ln in out.splitlines()]
    return [ln for ln in lines if ln][:3]


_SUFFICIENCY_PROMPT = (
    "Question: {question}\n\nExcerpts:\n{excerpts}\n\n"
    "Reply YES if the excerpts answer ANY part of the question, even if other parts "
    "of it are not covered at all. Reply NO only if nothing in them helps answer it. "
    "Reply with only YES or NO."
)


def _evidence_judged_sufficient(question: str, results: list[SearchResult],
                                llm_client: SupportsComplete) -> bool:
    """Cheap second-opinion gate, only consulted when the rerank score is weak.

    Why it exists, from measurement rather than caution: on the golden set,
    answerable questions whose CORRECT passage was ranked #1 scored as low as
    -8.56 on the cross-encoder, while an out-of-scope question ("Halden's net
    profit") scored +5.08 because a topically-adjacent revenue chart matched.
    The MS MARCO cross-encoder measures topical relevance, not answerability,
    so a score threshold ALONE would have refused questions the system
    answers correctly today. Top 3 excerpts, truncated (images contribute
    caption + OCR text, not pixels) so the check stays a few hundred tokens
    against qwen3.8-27b's 8K tokens/minute.
    """
    excerpts = "\n".join(f"- {r.chunk.text[:400]}" for r in results[:3])
    reply = llm_client.complete(
        [{"role": "user", "content": _SUFFICIENCY_PROMPT.format(question=question, excerpts=excerpts)}],
        temperature=0.0,
    )
    return reply.strip().upper().startswith("YES")


_STRATEGIES = ["original", "multi_query", "hyde"]


def retrieve_adaptive(question: str, retriever, reranker: SupportsRerank,
                      llm_client: SupportsComplete,
                      top_k: int = 5, candidates: int = 20, where: dict | None = None,
                      max_attempts: int | None = None,
                      threshold: float | None = None) -> tuple[list[SearchResult], dict]:
    """Retrieve -> rerank -> self-assess; if evidence is weak, reformulate and retry.

    Self-assessment, two gates, cheapest first:
      1. cross-encoder top score (against the ORIGINAL question) >=
         settings.evidence_score_threshold -> sufficient, no LLM call. Most
         queries stop here.
      2. otherwise a YES/NO LLM sufficiency check on the top 3 excerpts —
         see _evidence_judged_sufficient for the measured reason gate 1
         can't be trusted alone.
    Only if BOTH say weak does it reformulate. Reranking against the
    original question, never the reformulation, keeps scores comparable
    across attempts: a HyDE passage would happily "match" its own invented
    specifics.

    Attempts: 1 = original query; 2 = multi-query (3 LLM rephrasings,
    candidates unioned); 3 = HyDE (an LLM-written hypothetical answer
    passage used as the search query). The candidate pool ACCUMULATES across
    attempts, so a retry can add evidence but never lose what attempt 1
    found — top score is monotonically non-decreasing by construction.

    The cap mirrors AgentDesk's MAX_ATTEMPTS: an explicit counter, checked
    BEFORE spending another LLM call, so a question the corpus can't answer
    costs at most (max_attempts - 1) cheap reformulation calls and then
    stops — returning evidence="insufficient" so the caller answers
    honestly instead of generating from thin context.
    """
    max_attempts = settings.max_retrieval_attempts if max_attempts is None else max_attempts
    threshold = settings.evidence_score_threshold if threshold is None else threshold

    pool: dict[str, SearchResult] = {}
    trace = {"adaptive": True, "attempts": 0, "strategies": [], "queries": [], "top_scores": [], "llm_checks": []}
    attempts = 0
    while True:
        attempts += 1
        strategy = _STRATEGIES[min(attempts, len(_STRATEGIES)) - 1]
        queries = [question] if strategy == "original" else _reformulate(question, strategy, llm_client)
        for q in queries:
            for r in retriever.search(q, top_k=candidates, where=where):
                pool.setdefault(r.chunk.chunk_id, r)
        results = reranker.rerank(question, list(pool.values()), top_k=top_k)
        top = results[0].score if results else float("-inf")

        trace["attempts"] = attempts
        trace["strategies"].append(strategy)
        trace["queries"].append(queries)
        trace["top_scores"].append(round(top, 3))
        if top >= threshold:
            trace["evidence"] = "sufficient"
            return results, trace
        judged = bool(results) and _evidence_judged_sufficient(question, results, llm_client)
        trace["llm_checks"].append(judged)
        if judged:
            trace["evidence"] = "sufficient"
            return results, trace
        if attempts >= max_attempts:
            trace["evidence"] = "insufficient"
            return results, trace


def _retrieve(question, retriever, llm_client, reranker, top_k, candidates, where, adaptive):
    if adaptive:
        return retrieve_adaptive(question, retriever, reranker, llm_client, top_k, candidates, where)
    wide_results = retriever.search(question, top_k=candidates, where=where)
    results = reranker.rerank(question, wide_results, top_k=top_k)
    top = round(results[0].score, 3) if results else None
    return results, {"adaptive": False, "attempts": 1, "strategies": ["original"],
                     "queries": [[question]], "top_scores": [top], "evidence": None}


def rag(question: str, retriever, llm_client: SupportsComplete, reranker: SupportsRerank,
        top_k: int = 5, candidates: int = 20, where: dict | None = None,
        adaptive: bool | None = None) -> dict:
    """Two-stage retrieval, then generate: cast wide, rerank narrow, ground the answer.

    Stage 1 (recall): ask the retriever for `candidates` results — wide, on
    purpose. Stage 2 (precision): the cross-encoder reranks that shortlist
    and keeps the best `top_k`. Only the reranked top_k ever reaches the
    prompt. This is what lets hybrid retrieval stay cheap and corpus-wide
    while the expensive per-pair cross-encoder scoring stays confined to a
    small, fixed-size window — see rerank.py's Reranker.rerank docstring for
    why that split exists at all.

    Naming note, because it's a real trap: `candidates` here is how many
    results THIS function asks the retriever for (its top_k argument) before
    handing them to the reranker. If `retriever` happens to be a
    HybridRetriever, IT has its own separate `candidates` parameter on
    HybridRetriever.search — that one controls how many results each of
    dense/BM25 individually contributes before RRF fusion produces its final
    ranked list. The two are unrelated parameters that happen to share a
    name at two different pipeline stages: one is "how wide does hybrid cast
    before fusing," the other is "how wide does rag() cast before reranking."

    `where` is forwarded straight to retriever.search() — a metadata filter
    (e.g. {"doc_id": "..."} or a tenant/customer key) narrows what's eligible
    to retrieve BEFORE reranking ever sees it, not after. Filtering after
    reranking would mean spending cross-encoder passes scoring chunks that
    were never going to be allowed in the answer anyway.

    `adaptive` (default settings.adaptive_retrieval) swaps the single
    retrieve->rerank pass for retrieve_adaptive(). The returned dict gains a
    "retrieval" key (attempts, queries, scores, evidence) — added alongside
    answer/sources/cited, never replacing them.
    """
    adaptive = settings.adaptive_retrieval if adaptive is None else adaptive
    results, trace = _retrieve(question, retriever, llm_client, reranker, top_k, candidates, where, adaptive)
    if trace["evidence"] == "insufficient":
        return {"answer": INSUFFICIENT_EVIDENCE_MESSAGE, "sources": [], "cited": [], "retrieval": trace}
    out = generate_answer(question, results, llm_client)
    out["retrieval"] = trace
    return out


def rag_stream(question: str, retriever, llm_client: SupportsComplete, reranker: SupportsRerank,
               top_k: int = 5, candidates: int = 20, where: dict | None = None,
               adaptive: bool | None = None):
    """Streaming variant of rag(): same two-stage retrieve-then-rerank, but
    yields answer text incrementally instead of returning a finished dict.

    IMPORTANT — streaming changes PERCEIVED latency only. Time-to-first-token
    drops a lot (the user sees words appear almost immediately instead of
    waiting for the whole answer), but total wall-clock time to produce the
    complete answer, and total cost (tokens billed), are unchanged by
    streaming itself — same model, same token count, same compute. It's a UX
    improvement, not a throughput or cost optimization. Note the retrieval +
    reranking stages above are NOT streamed either way — they're synchronous,
    blocking work that has to finish before the first generation token can
    even be requested, so streaming only ever hides generation latency, not
    retrieval or reranking latency.

    Trade-off this creates: citation validation needs the complete answer
    text, which doesn't exist until the last token has streamed — there's no
    way to validate mid-stream. This generator validates against the fully
    accumulated text after the stream ends and logs any invalid citation, but
    by then the text (including any hallucinated citation) has already been
    shown to the user token by token. If an answer must pass validation
    BEFORE the user sees it, that requires blocking on the full response —
    use rag(), not rag_stream().
    """
    adaptive = settings.adaptive_retrieval if adaptive is None else adaptive
    results, trace = _retrieve(question, retriever, llm_client, reranker, top_k, candidates, where, adaptive)
    if trace["evidence"] == "insufficient":
        yield INSUFFICIENT_EVIDENCE_MESSAGE
        return
    if not results:
        yield NO_INFO_MESSAGE
        return

    results = _limit_images(results)
    messages = _prepare_prompt(question, results)

    accumulated = []
    for token in llm_client.stream(messages, temperature=0.0):
        accumulated.append(token)
        yield token

    cited = validate_citations("".join(accumulated), results)   # logs only; already shown to the user
    note = _unverified_note(cited, results)
    if note:
        yield note   # Part B: the warning still arrives, as the stream's last frame
