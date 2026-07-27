"""Answer generation: turn retrieved chunks into a grounded, cited answer.

Week 7: the query pipeline's final step — question -> retrieve -> generate.
Uses the OpenAI SDK as the client, but pointed at any OpenAI-compatible chat
endpoint (Groq by default here, since it's free) via LLMClient. Swapping to
real OpenAI, or another OpenAI-compatible host, later is a constructor-arg
change, not a code change — that's the whole point of the wrapper.
"""
import logging
import os
import re
from typing import Protocol

from openai import OpenAI

from .models import SearchResult

logger = logging.getLogger(__name__)

NO_INFO_MESSAGE = "I don't have that information in the documents."

# Single source of truth for the refusal wording: it's taught to the model in
# SYSTEM_PROMPT below AND used as the literal fast-path return value in
# generate_answer(). If this string ever changes, both stay in sync from one edit
# instead of silently drifting apart.
SYSTEM_PROMPT = f"""You are DocIntel's answer-generation module. You answer questions using ONLY the numbered context chunks provided in the user message — never your own outside knowledge, even if you're confident it's correct.

Rules:
1. Every factual claim you make must cite the context number(s) it came from, in square brackets — e.g. [1] or [2, 3]. An unsupported claim is not allowed.
2. If the context does not contain the answer, reply with EXACTLY this sentence and nothing else: "{NO_INFO_MESSAGE}" Do not guess, infer, or fill the gap with prior knowledge.
3. If the context only partially answers the question, answer the part you can support (with citations) and explicitly say what part is missing from the context, rather than inventing it.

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

    Default model is llama-3.1-8b-instant, not the larger 70b-versatile —
    deliberately. Groq's free tier scopes its rate limits PER MODEL, and
    caps them lower for bigger/more-expensive models: running this project's
    eval harness against 70b-versatile exhausted its 100K-tokens/day cap
    partway through a single 27-question run (confirmed directly — see
    eval.py). The 8b-instant model is faster, uses fewer tokens per call
    (shorter reasoning), AND draws from a separate, larger daily quota — for
    a free-tier-constrained app, that's three independent reasons to prefer
    it as the default, not a quality-vs-cost tradeoff made carelessly.
    Override via GROQ_MODEL when a harder question set genuinely needs the
    bigger model's reasoning quality.
    """
    def __init__(self, model: str | None = None,
                 base_url: str | None = None,
                 api_key: str | None = None,
                 client: OpenAI | None = None):
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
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
    """
    lines = []
    for i, r in enumerate(results, start=1):
        source = r.chunk.source
        page = r.chunk.metadata.get("page")
        label = f"[{i}] ({source}, p.{page})" if page is not None else f"[{i}] ({source})"
        lines.append(f"{label}\n{r.chunk.text}")
    return "\n\n".join(lines)


def _build_messages(question: str, context: str) -> list[dict]:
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
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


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

    context = format_context(results)
    messages = _build_messages(question, context)
    # temperature=0: RAG answers should be the model's best reading of the
    # given context, not a creative sample from it — creativity here reads as
    # hallucination, not personality. There's still no guarantee of exact
    # determinism (provider-side batching/hardware nondeterminism), but 0 is
    # the honest ask for "least creative, most literal" generation.
    answer = llm_client.complete(messages, temperature=0.0)

    cited = validate_citations(answer, results)
    sources = [
        {"index": i, "source": results[i - 1].chunk.source, "page": results[i - 1].chunk.metadata.get("page")}
        for i in sorted(cited)
    ]
    return {"answer": answer, "sources": sources, "cited": sorted(cited)}


def rag(question: str, retriever, llm_client: SupportsComplete, reranker: SupportsRerank,
        top_k: int = 5, candidates: int = 20, where: dict | None = None) -> dict:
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
    """
    wide_results = retriever.search(question, top_k=candidates, where=where)
    results = reranker.rerank(question, wide_results, top_k=top_k)
    return generate_answer(question, results, llm_client)


def rag_stream(question: str, retriever, llm_client: SupportsComplete, reranker: SupportsRerank,
               top_k: int = 5, candidates: int = 20, where: dict | None = None):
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
    wide_results = retriever.search(question, top_k=candidates, where=where)
    results = reranker.rerank(question, wide_results, top_k=top_k)
    if not results:
        yield NO_INFO_MESSAGE
        return

    context = format_context(results)
    messages = _build_messages(question, context)

    accumulated = []
    for token in llm_client.stream(messages, temperature=0.0):
        accumulated.append(token)
        yield token

    validate_citations("".join(accumulated), results)   # logs only; already shown to the user
