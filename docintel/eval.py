"""RAGAS evaluation harness: score the real pipeline against a labeled question set.

Week 9 Day 4. Four metrics, deliberately split across the two halves of the
pipeline instead of one blended "RAG quality" number:
- faithfulness:      does the answer only claim what the retrieved context
                      supports? Scores generate.py's grounding rules directly.
- answer_relevancy:  does the answer actually address the question asked?
                      Also scores generation.
- context_precision: of what got retrieved+reranked, how much was relevant?
                      Scores retrieval/reranking, NOT generation.
- context_recall:    of what the ground truth needed, how much did retrieval
                      actually find? Also scores retrieval, not generation.

A regression that shows up in faithfulness/answer_relevancy but NOT
context_precision/context_recall points at the LLM or the prompt. A
regression in the other direction points at hybrid.py or rerank.py. Blending
all four into one score would throw that diagnostic information away.

TOKEN BUDGET, read before running the full suite: a real run against Groq's
free tier exhausted its 100K-tokens/day cap partway through 27 questions and
then spent 3+ hours retrying against a limit that wasn't coming back until
the next day. RAGAS is why the multiplier is so much worse than "27
questions" suggests — every row needs 1 generation call PLUS one judge-LLM
call per metric (4 here), so 27 questions is 108 judge calls, not 27. Three
things below exist specifically because of that, not speculatively:
  1. generate_eval_dataset() and score_dataset() are SEPARATE, and
     generate_eval_dataset() caches its (cheap, ~len(questions) calls)
     output to disk. Scoring is what burns the real budget (4x the calls,
     against a judge model) — if a scoring run gets rate-limited, retrying
     it should never have to re-spend the generation tokens that already
     succeeded.
  2. score_dataset()'s default RunConfig fails fast (2 retries, short wait)
     instead of ragas's default (10 retries, up to 60s wait each) — a DAILY
     quota exhaustion cannot be fixed by retrying within the same session,
     so retrying for hours against one is pure waste. Fail in under a
     minute, see the NaNs, decide what to do next.
  3. Both generate_eval_dataset() and score_dataset() accept a `questions`
     subset, so the 27-question suite can be split into smaller batches run
     across several days instead of exhausting a day's budget in one call.
"""
import json
import logging
import os
from pathlib import Path

import numpy as np
from datasets import Dataset
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.dataset_schema import EvaluationResult
from ragas.embeddings.base import BaseRagasEmbeddings
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
from ragas.run_config import RunConfig

from .bm25_store import BM25Store
from .chroma_store import ChromaStore
from .chunk import chunk_document
from .embed import Embedder
from .eval_data import EVAL_CORPUS, EVAL_QUESTIONS
from .generate import generate_answer, LLMClient, DEFAULT_MODEL
from .hybrid import HybridRetriever
from .ingest import load_text
from .rerank import Reranker

load_dotenv()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]
METRIC_NAMES = [m.name for m in METRICS]

DEFAULT_CACHE_PATH = "eval_cache.json"

# Fails fast on purpose — see the module docstring's TOKEN BUDGET section.
# ragas's own default (max_retries=10, max_wait=60, timeout=180) is tuned for
# transient network issues, not a daily quota that won't recover for hours.
#
# max_workers is lowered from ragas's default of 16 for a SEPARATE reason,
# found empirically while testing this exact config: Groq's free tier caps
# smaller/faster models (llama-3.1-8b-instant, this project's default at the
# time — see LLMClient) much harder on tokens-PER-MINUTE than the larger model was
# (6000 TPM, observed directly). 16 concurrent judge calls blow straight
# through a 6000 TPM ceiling in the first couple of seconds, which looks
# identical to a daily-quota exhaustion in the logs (repeated 429s) but is
# actually a completely different, much-shorter-lived limit that lower
# concurrency avoids hitting in the first place rather than retrying around.
FAST_FAIL_RUN_CONFIG = RunConfig(max_retries=2, max_wait=15, timeout=30, max_workers=3)


class _DocIntelRagasEmbeddings(BaseRagasEmbeddings):
    """Adapts docintel's own Embedder to the interface ragas's embedding-based
    metrics (context_precision, context_recall, answer_relevancy) need.

    Groq — this project's LLM provider, chosen specifically because it's free
    (see generate.py's LLMClient) — has no embeddings endpoint at all, and
    requiring a real OpenAI key just to run an eval would contradict the
    entire reason Groq was picked. This reuses the exact same local
    sentence-transformers model already used for indexing and querying
    everywhere else, so the eval harness needs no extra API key and no extra
    dependency, and stays consistent with config.py's rule that document and
    query embeddings must come from the same model.
    """
    def __init__(self, embedder: Embedder | None = None):
        super().__init__()
        self._embedder = embedder or Embedder()

    def embed_query(self, text: str) -> list[float]:
        return self._embedder.encode([text])[0].tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.encode(texts).tolist()

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)


def build_pipeline(collection_name: str = "eval") -> tuple[HybridRetriever, LLMClient, Reranker]:
    """A fresh, isolated index for eval runs.

    reset=True so every run scores the CURRENT state of eval_data.EVAL_CORPUS
    — not whatever chunks a previous eval run, or api.py's own persistent
    ./chroma_db collection, happened to leave behind. Eval numbers need to be
    reproducible from eval_data.py alone, not dependent on what else has been
    indexed into the shared store recently.
    """
    dense = ChromaStore(reset=True, collection_name=collection_name)
    sparse = BM25Store()
    retriever = HybridRetriever(dense_store=dense, sparse_store=sparse)
    for source, text in EVAL_CORPUS.items():
        doc = load_text(source=source, text=text)
        retriever.add(chunk_document(doc))
    return retriever, LLMClient(), Reranker()


def _judge_llm() -> ChatOpenAI:
    """A LangChain-wrapped chat model for RAGAS's LLM-as-judge metrics,
    pointed at the SAME provider/model docintel's own LLMClient uses — read
    from the same GROQ_* env vars LLMClient itself reads (including the same
    generate.DEFAULT_MODEL default), rather than a second, easy-to-forget set
    of eval-only config that could quietly drift onto a different, lower-quota
    model than generation actually uses.
    """
    return ChatOpenAI(
        model=os.getenv("GROQ_MODEL", DEFAULT_MODEL),
        api_key=os.getenv("GROQ_API_KEY"),
        base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        temperature=0.0,
    )


def generate_eval_dataset(collection_name: str = "eval", top_k: int = 4, candidates: int = 20,
                           questions: list[dict] | None = None,
                           cache_path: str | Path = DEFAULT_CACHE_PATH,
                           use_cache: bool = True) -> dict:
    """Run the real retrieve -> rerank -> generate pipeline over `questions`
    (default: all of EVAL_QUESTIONS), returning a {question, answer, contexts,
    ground_truth} dict ready for score_dataset(). Cached to `cache_path`.

    This is deliberately the CHEAP phase (~len(questions) LLM calls — one
    generation per question) kept separate from score_dataset() (~4x as many
    — one judge call per metric per question). If use_cache=True and
    cache_path already exists, this returns the cached dataset WITHOUT
    calling the LLM at all — so retrying a scoring run that got rate-limited
    never has to re-spend generation tokens on rows that already succeeded.
    Delete the cache file (or pass use_cache=False) to force regeneration —
    e.g. after changing the corpus, the retriever, or the prompt.

    Deliberately calls retriever.search() -> reranker.rerank() ->
    generate_answer() directly — the exact same three calls rag() makes
    internally, in the same order — rather than calling rag() itself. rag()'s
    return contract is, by design (Week 7), just {answer, sources, cited}; it
    doesn't expose the raw context chunks that were actually shown to the
    model. RAGAS's context_precision/context_recall need EXACTLY those
    chunks, not a fresh, separate retriever.search() call made after the
    fact — reranking can reorder or drop candidates, so a second unrelated
    search could easily return different chunks than the ones generation
    actually saw, which would score faithfulness against the wrong context
    entirely. Same pipeline, captured mid-flight, not a parallel simplified path.
    """
    cache_path = Path(cache_path)
    if use_cache and cache_path.exists():
        logger.warning("Loading cached eval dataset from %s (no LLM calls made). "
                        "Delete this file or pass use_cache=False to regenerate.", cache_path)
        return json.loads(cache_path.read_text())

    questions = EVAL_QUESTIONS if questions is None else questions
    retriever, llm_client, reranker = build_pipeline(collection_name)

    q_list, answers, contexts, ground_truths = [], [], [], []
    for item in questions:
        wide = retriever.search(item["question"], top_k=candidates)
        results = reranker.rerank(item["question"], wide, top_k=top_k)
        gen = generate_answer(item["question"], results, llm_client)

        q_list.append(item["question"])
        answers.append(gen["answer"])
        ground_truths.append(item["ground_truth"])
        contexts.append([r.chunk.text for r in results] if results else [""])

    dataset = {"question": q_list, "answer": answers, "contexts": contexts, "ground_truth": ground_truths}
    cache_path.write_text(json.dumps(dataset, indent=2))
    return dataset


def score_dataset(dataset: dict, run_config: RunConfig | None = None) -> EvaluationResult:
    """Run RAGAS's four metrics over an already-generated dataset.

    This is the EXPENSIVE phase — ~4 judge-LLM calls per row — kept separate
    from generate_eval_dataset() specifically so it can be retried without
    burning generation tokens again. run_config defaults to
    FAST_FAIL_RUN_CONFIG (2 retries, 15s max wait) rather than ragas's own
    much more patient default — see the module docstring's TOKEN BUDGET note
    for why a patient retry policy is actively harmful against a daily quota.
    """
    ragas_dataset = Dataset.from_dict(dataset)
    return evaluate(
        ragas_dataset,
        metrics=METRICS,
        llm=_judge_llm(),
        embeddings=_DocIntelRagasEmbeddings(),
        raise_exceptions=False,   # one bad row -> NaN for that row, not a crashed eval run
        run_config=run_config or FAST_FAIL_RUN_CONFIG,
    )


def run_eval(collection_name: str = "eval", top_k: int = 4, candidates: int = 20,
             questions: list[dict] | None = None,
             cache_path: str | Path = DEFAULT_CACHE_PATH,
             use_cache: bool = True,
             run_config: RunConfig | None = None) -> EvaluationResult:
    """generate_eval_dataset() -> score_dataset(), composed. See both for the
    caching/fast-fail behavior that makes retrying this after a rate limit
    cheap instead of starting over from question 1.
    """
    dataset = generate_eval_dataset(collection_name, top_k, candidates, questions, cache_path, use_cache)
    return score_dataset(dataset, run_config=run_config)


def _mean(result: EvaluationResult, metric: str) -> float:
    return float(np.nanmean(result[metric]))


def print_report(result: EvaluationResult, questions: list[dict] | None = None,
                  label: str = "Eval run") -> None:
    """Aggregate scores, plus a breakdown by question category.

    `questions` should be the SAME list passed to generate_eval_dataset() —
    defaults to the full EVAL_QUESTIONS, but if you scored a subset (see the
    TOKEN BUDGET note on batching), pass that same subset here too, or the
    category breakdown will misalign with what was actually scored.

    The aggregate alone hides exactly the thing an eval harness exists to
    show: "faithfulness is 0.86" doesn't say whether that 0.86 is uniformly
    mediocre or a strong full/partial-answer score dragged down by the
    out-of-scope refusal case being formatted in a way RAGAS's faithfulness
    metric doesn't parse cleanly. Breaking down by category (full / partial /
    out_of_scope) turns "something's slightly off" into "the partial-answer
    case specifically regressed" — the second one is actionable, the first
    isn't.
    """
    questions = EVAL_QUESTIONS if questions is None else questions
    print(f"=== {label} ===")
    print(f"{len(questions)} questions "
          f"({sum(1 for q in questions if q['category'] == 'full')} full, "
          f"{sum(1 for q in questions if q['category'] == 'partial')} partial, "
          f"{sum(1 for q in questions if q['category'] == 'out_of_scope')} out-of-scope)\n")

    print("Aggregate:")
    for metric in METRIC_NAMES:
        print(f"  {metric:20s} {_mean(result, metric):.4f}")

    print("\nBy category:")
    categories = [q["category"] for q in questions]
    for category in ("full", "partial", "out_of_scope"):
        idx = [i for i, c in enumerate(categories) if c == category]
        print(f"  {category}:")
        for metric in METRIC_NAMES:
            scores = [result[metric][i] for i in idx]
            print(f"    {metric:18s} {float(np.nanmean(scores)):.4f}")
    print()


def compare_runs(before: EvaluationResult, after: EvaluationResult,
                  before_label: str = "before", after_label: str = "after") -> None:
    """Print aggregate scores for two eval runs side by side, with the delta.

    This is the actual point of building an eval harness at all — a single
    run's numbers are close to meaningless without a baseline. "faithfulness:
    0.81 -> 0.93 (+0.12)" is a concrete result to put in a PR description or
    an interview answer; "faithfulness is 0.93" on its own answers "compared
    to what?" with nothing.
    """
    print(f"{'metric':20s} {before_label:>12s} {after_label:>12s} {'delta':>10s}")
    for metric in METRIC_NAMES:
        b, a = _mean(before, metric), _mean(after, metric)
        delta = a - b
        sign = "+" if delta >= 0 else ""
        print(f"{metric:20s} {b:>12.4f} {a:>12.4f} {sign}{delta:.4f}")


if __name__ == "__main__":
    dataset = generate_eval_dataset()
    result = score_dataset(dataset)
    print_report(result, label="DocIntel eval")


# =============================================================================
# Part D: generation metrics on the golden set — kept apart from retrieval
# =============================================================================
# Only the two GENERATION metrics run here (faithfulness, answer_relevancy).
# Retrieval quality is scored by retrieval_eval.py with recall@k/MRR/nDCG
# against labeled evidence — deterministic and free — so it's never mixed
# into, or blended with, these LLM-judged numbers. See retrieval_eval.py's
# docstring for why the two halves stay separate.
#
# chart_only is EXCLUDED from RAGAS on purpose: RAGAS's judge is text-only,
# so "Q3 revenue was 52.3 [1]" against an image context can't be checked —
# the judge would see only the caption/OCR text and mark a correct
# pixel-derived claim unfaithful (or an OCR-copied wrong one faithful).
# chart_only's generation metric is chart_eval.py's deterministic accuracy
# against the data the charts were rendered from.
#
# Budget: ~4 judge calls/row on a 200K tokens/DAY free cap -> the full set
# takes several days. generate_golden_dataset() is resumable row by row and
# paced (PACE_SECONDS), the same fail-soft pattern as the TOKEN BUDGET notes.

GENERATION_METRICS = [faithfulness, answer_relevancy]
GENERATION_CACHE = Path(__file__).resolve().parent.parent / "eval" / "generation_cache.json"
PACE_SECONDS = 3.0


def generate_golden_dataset(questions: list[dict] | None = None, top_k: int = 5,
                            cache_path: Path = GENERATION_CACHE) -> dict:
    import time
    from .config import settings
    from .eval_data import GOLDEN_SET
    from .retrieval_eval import build_retriever

    questions = [q for q in (GOLDEN_SET if questions is None else questions) if q["category"] != "chart_only"]
    rows = json.loads(cache_path.read_text()) if cache_path.exists() else []
    done = {r["question"] for r in rows}
    retriever, _ = build_retriever(settings.chunk_size, hybrid=True, images=True, index_dir=settings.index_dir)
    reranker, llm = Reranker(), LLMClient()
    for q in questions:
        if q["question"] in done:
            continue
        results = reranker.rerank(q["question"], retriever.search(q["question"], top_k=20, candidates=20), top_k=top_k)
        gen = generate_answer(q["question"], results, llm)
        rows.append({"question": q["question"], "answer": gen["answer"], "category": q["category"],
                     "contexts": [r.chunk.text for r in results] or [""], "ground_truth": q["ground_truth"]})
        cache_path.parent.mkdir(exist_ok=True)
        cache_path.write_text(json.dumps(rows, indent=1))
        time.sleep(PACE_SECONDS)
    return {k: [r[k] for r in rows] for k in ("question", "answer", "contexts", "ground_truth", "category")}


def score_generation(dataset: dict, run_config: RunConfig | None = None) -> dict:
    """Faithfulness + answer relevancy, aggregate and per category."""
    cats = dataset["category"]
    ds = {k: v for k, v in dataset.items() if k != "category"}
    result = evaluate(Dataset.from_dict(ds), metrics=GENERATION_METRICS, llm=_judge_llm(),
                      embeddings=_DocIntelRagasEmbeddings(), raise_exceptions=False,
                      run_config=run_config or FAST_FAIL_RUN_CONFIG)
    out = {"n": len(cats), "aggregate": {m.name: float(np.nanmean(result[m.name])) for m in GENERATION_METRICS}}
    for c in ("full", "partial", "out_of_scope"):
        idx = [i for i, x in enumerate(cats) if x == c]
        if idx:
            out[c] = {"n": len(idx), **{m.name: float(np.nanmean([result[m.name][i] for i in idx]))
                                       for m in GENERATION_METRICS}}
    return out
