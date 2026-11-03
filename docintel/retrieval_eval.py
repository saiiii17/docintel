"""Retrieval-only evaluation: recall@k, MRR, nDCG@10 against eval_data.GOLDEN_SET.

Kept SEPARATE from eval.py's RAGAS generation metrics on purpose, and never
blended with them into one score. The two halves fail for different reasons
and are fixed in different files:
  - retrieval metrics drop  -> chunk.py / hybrid.py / rerank.py / multimodal.py
    (the right passage never reached the prompt — no prompt can fix that)
  - generation metrics drop -> generate.py's prompt or the LLM
    (the right passage was there and the model misused or ignored it)
A blended "RAG score" moving 3 points tells you neither which half moved
nor in which direction the other half went; it can even hide a retrieval
regression behind a generation improvement. Retrieval metrics are also
deterministic and free (no LLM, no judge), which is what makes them usable
as a CI gate at all — a RAGAS run costs judge-LLM quota and varies run to run.

Definitions (k = 5, 10; the ranked list is the final reranked list, cut at 10):
  recall@k  fraction of a question's evidence items found in its top k
  MRR       1 / rank of the first relevant chunk (0 if none in top 10)
  nDCG@10   binary-relevance nDCG; ideal = all evidence items ranked first
Out-of-scope questions have no evidence, so recall is undefined for them;
they're reported separately as the top rerank score (what Part C's
evidence threshold has to sit below).

Run:  python -m docintel.retrieval_eval            # all configs -> eval/retrieval_results.json
      python -m docintel.retrieval_eval --default  # just the shipped config
"""
import argparse
import json
import math
import re
import tempfile
import time
from difflib import SequenceMatcher
from pathlib import Path

from .bm25_store import BM25Store
from .chroma_store import ChromaStore
from .config import settings
from .eval_data import EVAL_CORPUS, GOLDEN_SET
from .hybrid import HybridRetriever
from .image_store import ImageStore
from .multimodal import MultimodalRetriever
from .rerank import Reranker

CATEGORIES = ("full", "partial", "chart_only", "out_of_scope")
ANSWERABLE = ("full", "partial", "chart_only")
RESULTS_DIR = Path(__file__).resolve().parent.parent / "eval"


def _norm(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub("[​﻿\x08]", "", text)   # zero-width / BOM / backspace junk in the ISO PDF's text layer
    return re.sub(r"\s+", " ", text).strip().lower()


def chunk_matches(chunk, evidence: dict, min_overlap: float = 0.8) -> bool:
    """Is this chunk the evidence item? Content-based, so it works at any chunk_size.

    A span counts as found if >=80% of it appears contiguously in one chunk:
    at chunk_size=300 a 100-char span can straddle a chunk boundary, and
    the chunk holding most of it IS the passage a reader would need.
    """
    if "image" in evidence:
        return chunk.chunk_id == evidence["image"]
    if chunk.source != evidence["source"]:
        return False
    span, text = _norm(evidence["span"]), _norm(chunk.text)
    if span in text:
        return True
    m = SequenceMatcher(None, span, text, autojunk=False).find_longest_match(0, len(span), 0, len(text))
    return m.size >= min_overlap * len(span)


def validate_golden_set(docs_dir: str | Path = "sample_docs", image_ids: set[str] | None = None) -> list[str]:
    """Every span must occur verbatim (whitespace/quote-normalized) in its source."""
    from .ingest import load_file

    texts = {name: _norm(t) for name, t in EVAL_CORPUS.items()}
    for path in Path(docs_dir).glob("*.pdf"):
        texts[path.name] = _norm(" ".join(d.text for d in load_file(str(path))))
    problems = []
    for q in GOLDEN_SET:
        for ev in q["evidence"]:
            if "image" in ev:
                if image_ids is not None and ev["image"] not in image_ids:
                    problems.append(f"missing image {ev['image']!r}: {q['question']}")
            elif _norm(ev["span"]) not in texts.get(ev["source"], ""):
                problems.append(f"span not in {ev['source']}: {ev['span']!r}")
    return problems


def score_ranking(ranked_chunks: list, evidence: list[dict]) -> dict:
    found_at: dict[int, int] = {}          # evidence index -> 1-based rank first found
    rel = []
    for rank, chunk in enumerate(ranked_chunks[:10], start=1):
        hit = False
        for e_i, ev in enumerate(evidence):
            if chunk_matches(chunk, ev):
                hit = True
                found_at.setdefault(e_i, rank)
        rel.append(1 if hit else 0)
    n = len(evidence)
    first = next((i + 1 for i, r in enumerate(rel) if r), None)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(n, 10)))
    return {
        "recall@5": sum(1 for r in found_at.values() if r <= 5) / n,
        "recall@10": len(found_at) / n,
        "mrr": 1 / first if first else 0.0,
        "ndcg@10": dcg / idcg if idcg else 0.0,
    }


class _DenseOnly:
    """Dense store behind HybridRetriever's search signature, for the dense-only config."""
    def __init__(self, dense):
        self.dense = dense

    def search(self, query, top_k=5, candidates=20, where=None):
        return self.dense.search(query, top_k=top_k, threshold=0.0, where=where)

    def __len__(self):
        return len(self.dense)


def build_retriever(chunk_size: int, hybrid: bool, images: bool, index_dir: str | Path,
                    docs_dir: str | Path = "sample_docs", strategy: str | None = None):
    from .index_build import text_chunks

    chunks = text_chunks(docs_dir, chunk_size=chunk_size, overlap=min(settings.chunk_overlap, chunk_size // 5),
                         strategy=strategy, extra_texts=EVAL_CORPUS)
    tmp = tempfile.mkdtemp(prefix="docintel-eval-")
    dense = ChromaStore(persist_directory=tmp, collection_name="eval", reset=True)
    sparse = BM25Store()
    if hybrid:
        text = HybridRetriever(dense, sparse)
        text.add(chunks)
    else:
        dense.add(chunks)
        text = _DenseOnly(dense)
    if not images:
        return text, len(chunks)
    return MultimodalRetriever(text, ImageStore.load(index_dir)), len(chunks)


def run_config(name: str, retriever, reranker: Reranker | None, questions: list[dict],
               adaptive_llm=None, pace_seconds: float = 3.0) -> dict:
    from .generate import retrieve_adaptive

    rows = []
    t0 = time.time()
    for q in questions:
        trace = None
        if adaptive_llm is not None:
            ranked, trace = retrieve_adaptive(q["question"], retriever, reranker, adaptive_llm, top_k=10, candidates=20)
            if trace["attempts"] > 1:
                time.sleep(pace_seconds * (trace["attempts"] - 1))   # Groq free tier degrades under burst load
        else:
            cands = retriever.search(q["question"], top_k=20, candidates=20)
            ranked = reranker.rerank(q["question"], cands, top_k=10) if reranker else cands[:10]
        row = {"question": q["question"], "category": q["category"],
               "top_score": round(ranked[0].score, 3) if ranked else None,
               "top_ids": [r.chunk.chunk_id for r in ranked[:3]],
               "top_sources": [(r.chunk.source, r.chunk.metadata.get("page")) for r in ranked[:3]]}
        if trace:
            # Attempt 1 IS the default config's retrieval, so "did the retry help"
            # is answered by diffing this row against the default run's row.
            row["adaptive"] = {k: trace[k] for k in ("attempts", "top_scores", "evidence", "strategies", "queries", "llm_checks")}
        if q["evidence"]:
            row.update(score_ranking([r.chunk for r in ranked], q["evidence"]))
        rows.append(row)
    return {"config": name, "seconds": round(time.time() - t0, 1), "rows": rows, "summary": summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    out = {}
    for cat in CATEGORIES + ("answerable",):
        sel = [r for r in rows if (r["category"] in ANSWERABLE if cat == "answerable" else r["category"] == cat)]
        if not sel:
            continue
        if cat == "out_of_scope":
            scores = sorted(r["top_score"] for r in sel if r["top_score"] is not None)
            out[cat] = {"n": len(sel), "top_score_max": scores[-1] if scores else None,
                        "top_score_median": scores[len(scores) // 2] if scores else None}
            continue
        out[cat] = {"n": len(sel), **{m: round(sum(r[m] for r in sel) / len(sel), 4)
                                      for m in ("recall@5", "recall@10", "mrr", "ndcg@10")}}
    return out


def default_metrics(index_dir: str | Path | None = None) -> dict:
    """The shipped config only — what the CI gate runs."""
    index_dir = index_dir or settings.index_dir
    retriever, _ = build_retriever(settings.chunk_size, hybrid=True, images=True, index_dir=index_dir,
                                   strategy=settings.chunking_strategy)
    return run_config("default", retriever, Reranker(), GOLDEN_SET)


def print_table(results: list[dict]) -> None:
    hdr = f"{'config':38s} {'R@5':>6s} {'R@10':>6s} {'MRR':>6s} {'nDCG':>6s} | {'full R@10':>9s} {'part R@10':>9s} {'chart R@10':>10s} | {'OOS max':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        s = r["summary"]
        a = s["answerable"]
        print(f"{r['config']:38s} {a['recall@5']:6.3f} {a['recall@10']:6.3f} {a['mrr']:6.3f} {a['ndcg@10']:6.3f} | "
              f"{s['full']['recall@10']:9.3f} {s['partial']['recall@10']:9.3f} {s['chart_only']['recall@10']:10.3f} | "
              f"{s['out_of_scope']['top_score_max']:7.2f}")


def run_all(index_dir: str | Path | None = None, include_adaptive: bool = True) -> list[dict]:
    index_dir = index_dir or settings.index_dir
    reranker = Reranker()
    results = []
    base = settings.chunk_size

    def go(name, chunk_size=base, hybrid=True, images=True, rerank=True, strategy="recursive"):
        retriever, n = build_retriever(chunk_size, hybrid, images, index_dir, strategy=strategy)
        res = run_config(name, retriever, reranker if rerank else None, GOLDEN_SET)
        res["text_chunks"] = n
        results.append(res)
        print(f"  done {name} ({n} text chunks, {res['seconds']}s)", flush=True)
        return retriever

    default_retriever = go(f"DEFAULT hybrid+rerank+images cs={base}")
    for cs in (300, 800):
        go(f"chunk_size={cs}", chunk_size=cs)
    go(f"fixed chunking cs={base}", strategy="fixed")
    go("dense-only (no BM25)", hybrid=False)
    go("text-only (no images)", images=False)
    go("no reranker (text-only, RRF order)", images=False, rerank=False)
    go("dense-only, no reranker, text-only", hybrid=False, images=False, rerank=False)
    if include_adaptive:
        from .generate import LLMClient
        res = run_config("adaptive retrieval ON", default_retriever, reranker, GOLDEN_SET, adaptive_llm=LLMClient())
        results.append(res)
        print(f"  done adaptive ({res['seconds']}s)", flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--default", action="store_true", help="only the shipped config")
    p.add_argument("--no-adaptive", action="store_true")
    p.add_argument("--out", default=str(RESULTS_DIR / "retrieval_results.json"))
    a = p.parse_args()
    problems = validate_golden_set(image_ids={c.chunk_id for c in ImageStore.load(settings.index_dir).chunks})
    if problems:
        raise SystemExit("Golden set invalid:\n  " + "\n  ".join(problems))
    results = [default_metrics()] if a.default else run_all(include_adaptive=not a.no_adaptive)
    RESULTS_DIR.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))
    print_table(results)
