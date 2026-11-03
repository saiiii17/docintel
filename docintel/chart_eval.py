"""Chart-only answer accuracy: text-only vs caption-only vs multimodal.

Three pipelines answer the same 15 chart_only questions (eval_data.CHART_QUESTIONS),
graded deterministically against the data the charts were rendered from —
no LLM judge, so the numbers are exact and repeatable:
  text_only     the pre-Part-A pipeline: hybrid + rerank over extracted text.
                Sees figure captions (they're in the PDF text layer) but no pixels.
  caption_only  the baseline Part A explicitly rejects as the main path: every
                figure captioned ONCE by the vision model at index time
                (without knowing any question), captions indexed as text, the
                text LLM answers from captions. Captions cached in
                eval/captions.json so the baseline is reproducible.
  multimodal    the shipped path: CLIP image retrieval in parallel with
                text, merged rerank, the image itself sent to the vision model.

Paced (PACE_SECONDS between generation calls) because Groq's free tier
degrades under burst load and image prompts are large against an 8K
tokens/minute limit — measured image token cost is printed per run.

Run:  python -m docintel.chart_eval   (writes eval/chart_results.json)
"""
import base64
import json
import re
import time
from pathlib import Path

from dotenv import load_dotenv

from .config import settings
from .eval_data import CHART_QUESTIONS, CHART_UNLABELED_QUESTIONS
from .generate import LLMClient, rag
from .image_store import ImageStore
from .models import Chunk
from .rerank import Reranker
from .retrieval_eval import RESULTS_DIR, build_retriever

PACE_SECONDS = 3.0
CAPTION_PROMPT = ("Write a descriptive caption for this figure, suitable for indexing it in a "
                  "document search system. Describe what it shows.")
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


class _BackoffLLM:
    """Eval-only wrapper: Groq returns 503 "over capacity" on qwen3.8-27b
    during busy periods (observed mid-run). Back off exponentially rather
    than lose a 45-call run to one transient error. Production keeps the
    SDK's default retry policy — a user request shouldn't wait minutes.
    """
    def __init__(self, inner, attempts: int = 6):
        self.inner, self.attempts = inner, attempts

    def complete(self, messages, temperature=0.0):
        from openai import APIStatusError
        for i in range(self.attempts):
            try:
                return self.inner.complete(messages, temperature=temperature)
            except APIStatusError as e:
                if e.status_code not in (429, 500, 502, 503) or i == self.attempts - 1:
                    raise
                wait = 10 * 2 ** i
                print(f"    groq {e.status_code}, backing off {wait}s", flush=True)
                time.sleep(wait)


def grade_chart_answer(answer: str, expected: list[dict]) -> bool:
    numbers = [float(n.replace(",", "")) for n in _NUM_RE.findall(answer)]
    low = answer.lower()
    for check in expected:
        if "number" in check:
            if not any(abs(n - check["number"]) <= check["tol"] + 1e-9 for n in numbers):
                return False
        elif not any(s.lower() in low for s in check["any"]):
            return False
    return True


def captions(index_dir: str | Path, llm: LLMClient, cache: Path = RESULTS_DIR / "captions.json") -> dict[str, str]:
    """One generic caption per figure, generated once and cached."""
    if cache.exists():
        return json.loads(cache.read_text())
    out = {}
    for c in ImageStore.load(index_dir).chunks:
        b64 = base64.b64encode((Path(index_dir) / c.metadata["image_path"]).read_bytes()).decode()
        out[c.chunk_id] = llm.complete([{"role": "user", "content": [
            {"type": "text", "text": CAPTION_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}], temperature=0.0)
        time.sleep(PACE_SECONDS * 3)
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def run(index_dir: str | Path | None = None, questions: list[dict] | None = None,
        out_name: str = "chart_results.json") -> dict:
    load_dotenv(".env")
    questions = CHART_QUESTIONS if questions is None else questions
    index_dir = index_dir or settings.index_dir
    llm, reranker = _BackoffLLM(LLMClient()), Reranker()

    text_only, _ = build_retriever(settings.chunk_size, hybrid=True, images=False, index_dir=index_dir)
    multimodal, _ = build_retriever(settings.chunk_size, hybrid=True, images=True, index_dir=index_dir)
    caption_only, _ = build_retriever(settings.chunk_size, hybrid=True, images=False, index_dir=index_dir)
    caps = captions(index_dir, llm)
    caption_only.add([
        Chunk(chunk_id=f"cap-{c.chunk_id}", doc_id=c.doc_id, source=c.source, text=caps[c.chunk_id],
              metadata={"page": c.metadata["page"], "modality": "caption"})
        for c in ImageStore.load(index_dir).chunks
    ])

    # Resumable, row by row: a run that hits Groq's 200K tokens/DAY cap
    # mid-way (it happened — see eval report) keeps every graded row and
    # the next invocation only pays for what's missing.
    out_path = RESULTS_DIR / out_name
    results = json.loads(out_path.read_text()) if out_path.exists() else {"conditions": {}, "rows": []}
    done = {(r["condition"], r["question"]) for r in results["rows"]}
    RESULTS_DIR.mkdir(exist_ok=True)
    for name, retriever in [("text_only", text_only), ("caption_only", caption_only), ("multimodal", multimodal)]:
        for q in questions:
            if (name, q["question"]) in done:
                continue
            t = time.time()
            out = rag(q["question"], retriever, llm, reranker, top_k=5, candidates=20, adaptive=False)
            ok = grade_chart_answer(out["answer"], q["expected"])
            results["rows"].append({
                "condition": name, "question": q["question"], "correct": ok, "answer": out["answer"],
                "expected": q["ground_truth"], "seconds": round(time.time() - t, 2),
                "cited_modalities": [s["modality"] for s in out["sources"]],
                "cited_unverified": [s["index"] for s in out["sources"] if not s["verified"]],
            })
            out_path.write_text(json.dumps(results, indent=1))
            print(f"  {name:12s} {'OK ' if ok else 'BAD'} {q['question'][:60]} -> {out['answer'][:90]!r}", flush=True)
            # ~770 prompt tokens per image (measured) x up to 2 images vs 8K TPM
            time.sleep(PACE_SECONDS * (8 if name == "multimodal" else 1))
        rows = [r for r in results["rows"] if r["condition"] == name and r["question"] in {q["question"] for q in questions}]
        correct = sum(r["correct"] for r in rows)
        results["conditions"][name] = {"correct": correct, "n": len(rows),
                                       "accuracy": round(correct / len(rows), 3) if rows else None}
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / out_name).write_text(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    import sys
    if "--unlabeled" in sys.argv:
        r = run(questions=CHART_UNLABELED_QUESTIONS, out_name="chart_results_unlabeled.json")
    else:
        r = run()
    for name, c in r["conditions"].items():
        print(f"{name:14s} {c['correct']}/{c['n']}  accuracy={c['accuracy']:.3f}")
