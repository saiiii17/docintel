"""Central configuration. One place to tune every knob."""
from pydantic import BaseModel


class Settings(BaseModel):
    # embedding model — MUST be the same for documents and queries (Week 5, Day 1 rule)
    embedding_model: str = "all-MiniLM-L6-v2"   # 384-dim, fast, runs locally
    embedding_dim: int = 384

    # chunking (Week 7 Day 3: recursive is the default — see chunk.py)
    chunk_size: int = 500        # characters per chunk
    chunk_overlap: int = 50      # overlap so context isn't cut mid-thought
    chunking_strategy: str = "recursive"   # "recursive" | "fixed" (fixed = original baseline)

    # retrieval
    top_k: int = 3               # how many chunks to return
    similarity_threshold: float = 0.25   # drop weak matches -> return nothing if all weak

    # similarity metric
    metric: str = "cosine"


settings = Settings()
