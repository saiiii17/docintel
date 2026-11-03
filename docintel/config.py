"""Central configuration. One place to tune every knob."""
import os

from pydantic import BaseModel


class Settings(BaseModel):
    # embedding model — MUST be the same for documents and queries (Week 5, Day 1 rule)
    embedding_model: str = "all-MiniLM-L6-v2"   # 384-dim, fast, runs locally
    embedding_dim: int = 384

    # chunking (Week 7 Day 3: recursive is the default — see chunk.py).
    # Env-overridable so the CI regression gate can be pointed at a
    # deliberately bad config without editing code (see tests/).
    chunk_size: int = int(os.getenv("DOCINTEL_CHUNK_SIZE") or 500)      # characters per chunk
    chunk_overlap: int = int(os.getenv("DOCINTEL_CHUNK_OVERLAP") or 50)  # overlap so context isn't cut mid-thought
    chunking_strategy: str = (os.getenv("DOCINTEL_CHUNKING_STRATEGY") or "recursive")   # "recursive" | "fixed"

    # retrieval
    top_k: int = 3               # how many chunks to return
    similarity_threshold: float = 0.25   # drop weak matches -> return nothing if all weak

    # similarity metric
    metric: str = "cosine"

    # --- Multimodal (charts/tables that exist only as images) ---------------
    # Prebuilt index (text + images) produced by index_build.py at Docker
    # build time — see Dockerfile. Local dev: `python -m docintel.index_build`.
    index_dir: str = os.getenv("DOCINTEL_INDEX_DIR", "./index")
    # CLIP ViT-B/16 over SigLIP: tied on text->chart retrieval over this
    # corpus (R@1 0.93, MRR 0.967 both, measured) with a 63M-param text
    # tower vs SigLIP's 110M and no sentencepiece dependency. Image tower is
    # only ever loaded at BUILD time; the runtime ships the text tower alone.
    clip_model: str = "openai/clip-vit-base-patch16"
    clip_text_model: str = os.getenv("DOCINTEL_CLIP_TEXT_MODEL", "openai/clip-vit-base-patch16")
    image_candidates: int = 5          # images pulled per query, in parallel with text
    max_images_per_prompt: int = 2     # each image costs ~1K+ prompt tokens against an 8K TPM limit

    # Part B — confidence gate for chart/table regions (see visual.py for the
    # measured distribution these were chosen from).
    ocr_confidence_threshold: float = 0.85
    min_ocr_boxes: int = 3

    # Part C — adaptive retrieval (see generate.retrieve_adaptive).
    adaptive_retrieval: bool = os.getenv("DOCINTEL_ADAPTIVE", "0") == "1"   # off until calibrated; see eval report
    evidence_score_threshold: float = float(os.getenv("DOCINTEL_EVIDENCE_THRESHOLD", "0.0"))
    max_retrieval_attempts: int = 3    # 1 original + 2 reformulations (multi-query, then HyDE)


settings = Settings()
