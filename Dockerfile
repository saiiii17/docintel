# DocIntel — container image for AWS Lambda, via the Lambda Web Adapter.
#
# Container image (not a zip package) because the embedding model + BM25
# index + cross-encoder weights push well past the 250MB unzipped zip-package
# limit; container images go up to 10GB. The Lambda Web Adapter is what makes
# this a normal FastAPI/uvicorn app with ZERO Lambda-specific code in api.py
# — it translates Lambda's invoke protocol into a plain HTTP request against
# the app, and (per AWS_LWA_INVOKE_MODE below) forwards a streaming HTTP
# response as a real streamed Lambda response instead of buffering it whole.
# Three stages (Part A): `base` holds the shared Python deps; `indexer` adds
# build-time-only tools (OCR, the CLIP image tower), builds the whole index,
# and is then thrown away; `runtime` copies only the finished index files
# and the CLIP TEXT tower. OCR, onnxruntime, and ~350MB of CLIP vision
# weights never reach the image Lambda has to pull on a cold start.
FROM public.ecr.aws/docker/library/python:3.12-slim AS base


WORKDIR /app

COPY requirements.txt .
# CPU-only torch, installed BEFORE requirements.txt, on purpose: pip's default
# Linux wheel for torch is the CUDA build, which drags in ~2GB of nvidia_*
# packages (cuDNN, cuBLAS, NCCL, ...) that a GPU-less Lambda function can
# never use — pure image bloat with zero benefit, and slower every cold
# start since a bigger image takes longer to pull. Installing the CPU wheel
# first means sentence-transformers (pulled in by requirements.txt below)
# finds torch already satisfied and never reaches for the CUDA build at all.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Pin the HuggingFace cache to a FIXED path, independent of $HOME — this is
# load-bearing, not a nice-to-have, found via a real deployment failure:
# huggingface_hub resolves its default cache under $HOME/.cache/huggingface,
# and $HOME differs between build time and run time. `docker build` runs as
# root with HOME=/root, so without this the model bakes into
# /root/.cache/huggingface — but AWS Lambda's execution environment sets
# HOME=/tmp, a fresh EMPTY directory on every cold start. Runtime code then
# looks in /tmp/.cache/huggingface, finds nothing, and — correctly obeying
# HF_HUB_OFFLINE below — fails fast with "couldn't connect ... and couldn't
# find them in the cached files" instead of hanging on a network call.
# Setting HF_HOME here, before the download step, makes build time and run
# time agree on the same absolute path regardless of what $HOME is.
ENV HF_HOME=/opt/hf_cache

# Found via a real deployment log, not preemptively: torch's oneDNN backend
# and HuggingFace's Rust tokenizers both try to autodetect CPU
# count/topology from /sys/devices/system/cpu/* on startup. Lambda's
# Firecracker sandbox doesn't expose that the way real hardware does
# ("Error in cpuinfo: failed to parse the list of possible/present
# processors"), and the fallback/retry path both libraries take after that
# failure was observed adding tens of seconds of dead time to cold start
# before model loading even began. Setting thread counts explicitly means
# neither library needs to probe for anything — they're just told the
# answer upfront.
ENV OMP_NUM_THREADS=1
ENV TOKENIZERS_PARALLELISM=false


# --- indexer: build the index at build time, not on every cold start --------
# Measured before this existed: 91.4s from cold start to first /health
# response, a large part of it _seed_sample_docs() re-chunking and
# re-embedding every PDF. Adding CLIP image embedding at cold start on top
# would have made it worse; precomputing it here makes it free at runtime.
FROM base AS indexer
# Build-stage-only overrides, found via a failed build: (1) the CLIP weight
# download over HF's Xet backend stalled ~100 min and then died with a 401
# when its CAS token expired — plain HTTPS LFS doesn't have that failure
# mode; (2) OMP_NUM_THREADS=1 is a RUNTIME lesson (Lambda's Firecracker CPU
# probing), but inherited here it made embedding the corpus take ~10 min.
# Neither ENV leaks into the runtime stage, which starts again FROM base.
ENV HF_HUB_DISABLE_XET=1
ENV OMP_NUM_THREADS=4
RUN pip install --no-cache-dir rapidocr==3.10.0 onnxruntime==1.31.1
COPY docintel/ ./docintel/
COPY sample_docs/ ./sample_docs/
RUN python -m docintel.index_build --docs sample_docs --out /opt/index
# Save ONLY the CLIP text tower + tokenizer as a standalone model dir. The HF
# cache entry it came from holds both towers (~600MB); this dir is ~250MB.
RUN python -c "from transformers import CLIPTextModelWithProjection, CLIPTokenizer; \
m='openai/clip-vit-base-patch16'; \
CLIPTextModelWithProjection.from_pretrained(m).save_pretrained('/opt/models/clip-text'); \
CLIPTokenizer.from_pretrained(m).save_pretrained('/opt/models/clip-text')"

# --- runtime: what Lambda actually runs --------------------------------------
FROM base AS runtime
ENV HF_HUB_DISABLE_XET=1
# The adapter binary, copied straight into the image rather than attached as
# a classic Lambda Layer: container-image Lambda functions don't support
# Layers at all. Lambda auto-discovers anything at /opt/extensions/ as an
# extension regardless of whether /opt came from a Layer mount (zip
# packages) or was baked into the image at build time (container images) —
# same discovery mechanism, different delivery method. Check
# https://github.com/awslabs/aws-lambda-web-adapter/releases for the current
# tag before deploying; pin a specific version, don't float on :latest.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

COPY docintel/ ./docintel/
# sample_docs/ — the real PDFs api.py's _seed_sample_docs() indexes at
# startup. Missing this COPY was a real deployment bug, found by testing:
# the container ran fine, /health returned 200, but every query answered
# "I don't have that information" because the index was genuinely empty —
# SAMPLE_DOCS_DIR.is_dir() was False at runtime with no local copy present.
# With the prebuilt index below it's only the fallback path, but kept so a
# missing index degrades to the old behavior instead of an empty one.
COPY sample_docs/ ./sample_docs/
COPY --from=indexer /opt/index /opt/index
COPY --from=indexer /opt/models/clip-text /opt/models/clip-text
# Found in production, not in local testing: save_pretrained() wrote
# model.safetensors as mode 0600. Local `docker run` is root, so it read
# fine; Lambda runs the container as an unprivileged user, so CLIP failed to
# load on the first image search (safetensors reports EACCES as "No such
# file or directory") and every /query 500'd. Make everything shipped under
# /opt readable by any user.
RUN chmod -R a+rX /opt/models /opt/index
# api.py loads the prebuilt index from here (copying Chroma's few MB to
# /tmp, the only writable path); the query-side CLIP encoder loads from the
# text-only model dir, never from the Hub.
ENV DOCINTEL_INDEX_DIR=/opt/index
ENV DOCINTEL_CLIP_TEXT_MODEL=/opt/models/clip-text

# Pre-download the embedding model and cross-encoder INTO the image at build
# time, not at first request. Two independent reasons this matters, not one:
#   1. Cold-start latency: a Lambda cold start already pays container-init
#      cost; adding a multi-hundred-MB HuggingFace Hub download on top of
#      that (Part D's "load once at import" only helps once the import
#      itself doesn't need the network) would make every cold start far
#      worse than it needs to be.
#   2. Reliability: a Lambda function often runs with no outbound internet
#      access at all (e.g. in a VPC with no NAT gateway) — in that case a
#      runtime download doesn't just add latency, it hangs until timeout and
#      the function never serves a request. Baking the weights into the
#      image's filesystem means the running container needs no network
#      access to the model hubs, ever.
RUN python -c "from docintel.embed import Embedder; from docintel.rerank import Reranker; \
from docintel.image_store import ClipTextEncoder; Embedder(); Reranker(); ClipTextEncoder()"

# HF_HUB_OFFLINE, set AFTER the download step above (which needs network),
# forces sentence-transformers/huggingface_hub to skip even the version-check
# network call it normally makes before falling back to cache — without
# this, a request in a no-internet Lambda would still attempt one network
# round-trip per cold start before giving up and using the local cache,
# which is exactly the slow/hanging failure mode the RUN step above exists
# to avoid.
ENV HF_HUB_OFFLINE=1

# Only /tmp is writable in a Lambda execution environment — everything else
# is the read-only image filesystem. See chroma_store.py's DEFAULT_PERSIST_DIR
# for why this is an env var rather than a hardcoded path.
ENV CHROMA_PERSIST_DIR=/tmp/chroma_db

# RESPONSE_STREAM, not the adapter's default BUFFERED mode: BUFFERED holds
# the entire handler response until it's complete before returning anything,
# which would silently defeat /query/stream's entire purpose — the client
# would still receive one lump delivery, just fronted by a Lambda Function
# URL instead of a plain server. RESPONSE_STREAM forwards each chunk to the
# client as the adapter receives it from uvicorn, preserving real
# incremental delivery through Lambda.
ENV AWS_LWA_INVOKE_MODE=RESPONSE_STREAM
ENV PORT=8000

EXPOSE 8000

# --proxy-headers: the Function URL terminates HTTPS and the adapter speaks
# plain HTTP to uvicorn, so without honoring X-Forwarded-Proto the
# image_url values /query returns would say http:// for an https-only URL.
CMD ["uvicorn", "docintel.api:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
