# DocIntel — Quickstart

## 1. Set up
```bash
cd docintel
python -m venv .venv && source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

## 2. Set your LLM API key
Generation (`generate.py`, `api.py`, `eval.py`) needs an LLM. This project uses
[Groq](https://console.groq.com) by default — it's free and exposes an
OpenAI-compatible API, so the `openai` SDK works against it unmodified with
just a different `base_url`.

Create a `.env` file in the project root (already gitignored):
```
GROQ_API_KEY=your-real-key-here
```
`GROQ_MODEL` and `GROQ_BASE_URL` are also read from the environment if you
want to point at a different model or an actually-OpenAI-compatible provider
instead — see `generate.py`'s `LLMClient` for the exact env vars and defaults.

Retrieval-only demos (`main.py`, `demo_hybrid.py`, `demo_rerank.py`) don't
call an LLM at all and work with no key set.

## 3. Which script to run
| Script | What it shows | Needs GROQ_API_KEY? |
|---|---|---|
| `python -m docintel.main` | Week 5/6 baseline: `VectorStore`/`ChromaStore` only — no hybrid, no rerank, no generation. `--store chroma` switches backends. | No |
| `python -m docintel.demo_hybrid` | Dense vs BM25 vs hybrid retrieval, side by side, on queries chosen to break each retriever alone in a different way. | No |
| `python -m docintel.demo_rerank` | Hybrid retrieval vs cross-encoder reranking — watch a correct-but-buried result move to #1 after reranking. | No |
| `python -m docintel.demo_generate` | The full pipeline: retrieve → rerank → generate → cite, across a fully-answerable, a partially-answerable, and an out-of-scope question. | **Yes** |
| `uvicorn docintel.api:app --reload` | The FastAPI service — `/query`, `/query/stream` (SSE), `/health`. Seeds a small sample corpus on first startup. | **Yes**, for `/query*` (`/health` doesn't need it) |
| `python -m docintel.eval` | Runs the RAGAS eval harness against 27 labeled questions. See the Python-version note below — **do not run this in the main `.venv`.** | **Yes** |

First run of anything that embeds text downloads the embedding model
(~80MB) and, the first time reranking runs, the cross-encoder — both are
cached locally after that.

## 4. Running the eval harness — separate environment required
`ragas` (and the `nest_asyncio` it depends on to bridge sync/async code) is
**not compatible with Python 3.14** as of this writing — `nest_asyncio`
patches asyncio globally at import time, and that patch is broken under
3.14's stricter `asyncio.timeout()` semantics, causing every single RAGAS
metric call to fail with `RuntimeError: Timeout should be used inside a
task`. This was confirmed with an isolated repro (nothing to do with this
project's own code) — see `eval.py`'s module docstring.

If your main `.venv` is on Python 3.14, create a second, eval-only
environment on Python 3.11 or 3.12:
```bash
python3.12 -m venv .venv-eval
source .venv-eval/bin/activate
pip install -r requirements.txt
python -m docintel.eval
```
Everything else in this project runs fine under 3.14; only `ragas`'s
synchronous `evaluate()` entry point is affected.

`eval.py` prints an aggregate score per metric plus a breakdown by question
category (full / partial / out-of-scope) — the category breakdown matters
more than the aggregate: it tells you *which part* of the corpus a change
affected instead of one blended number. Use `compare_runs(before, after)` to
diff two runs (e.g. before/after changing `chunk_size`, or the reranker
model) side by side with deltas.

## 5. What each file does
See the Structure section in README.md — it's kept in sync with the actual
file list, not duplicated here.

## 6. Try it yourself
- Change `chunk_size` / `chunking_strategy` / `top_k` / `similarity_threshold` in `config.py` and re-run a demo to watch results shift.
- Compare `chunk_fixed` vs `chunk_recursive` directly (both importable from `docintel.chunk`) on a multi-paragraph document — recursive keeps sentences intact, fixed cuts wherever the character count lands.
- Add your own documents to any demo's `SAMPLE_DOCS` dict and re-run.
- Run `eval.py`, change something (a prompt, a chunk size, the reranker model), run it again, and use `compare_runs()` to see whether it actually helped.

## 7. Deploying
See `Dockerfile` and `deploy.sh` — container image (not a zip package, since
the bundled model weights push well past the zip-package size limit) running
on AWS Lambda behind a Function URL configured for `RESPONSE_STREAM`, via the
[AWS Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter)
(not API Gateway — API Gateway buffers the full response and can't stream
chunks incrementally the way a Function URL can).
