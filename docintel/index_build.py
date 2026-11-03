"""Build the full retrieval index offline: text (Chroma + BM25) and images (CLIP).

Runs inside `docker build` (see Dockerfile), so a Lambda cold start LOADS an
index instead of building one. Before this, api.py's _seed_sample_docs()
re-chunked and re-embedded every sample PDF on every cold start — measured
91.4s to first /health response on 2026-11-03 — and adding CLIP image
embedding at cold start on top of that would have made it worse. Now the
expensive work happens once, at build time, and is shipped as files:

  <out>/chroma/              dense text index (copied to /tmp at startup; Chroma needs a writable dir)
  <out>/bm25_chunks.json     sparse index chunks (refit in ms on load)
  <out>/image_vectors.npy    CLIP image embeddings, one row per figure crop
  <out>/image_chunks.json    figure chunks: page, crop path, caption, OCR confidence, verified
  <out>/crops/*.png          the cropped figures themselves (served by GET /images/{chunk_id})
  <out>/review_queue.json    Part B: low-confidence regions awaiting a human
  <out>/manifest.json        what was built, with which models/settings

Run locally:  python -m docintel.index_build  [--docs sample_docs] [--out index]
"""
import argparse
import json
import time
from pathlib import Path

from .bm25_store import BM25Store
from .chroma_store import ChromaStore
from .chunk import chunk_document
from .config import settings
from .hybrid import HybridRetriever
from .ingest import load_file
from .models import Chunk

SUPPORTED = (".txt", ".pdf", ".docx")


def text_chunks(docs_dir: str | Path, chunk_size: int | None = None, overlap: int | None = None,
                strategy: str | None = None, extra_texts: dict[str, str] | None = None) -> list[Chunk]:
    """Every text chunk for a docs directory — the same ingest+chunk path api.py always used."""
    from .ingest import load_text

    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).iterdir()):
        if path.suffix.lower() in SUPPORTED:
            for doc in load_file(str(path)):
                chunks.extend(chunk_document(doc, chunk_size, overlap, strategy))
    for source, text in (extra_texts or {}).items():
        chunks.extend(chunk_document(load_text(source=source, text=text), chunk_size, overlap, strategy))
    return chunks


def image_chunks(docs_dir: str | Path, out_dir: str | Path) -> tuple[list[Chunk], list[dict]]:
    """Every figure crop in every PDF, with Part B's review decisions applied."""
    from .visual import extract_image_chunks

    decisions_path = Path(docs_dir) / "review_decisions.json"
    approved = set()
    if decisions_path.exists():
        approved = {cid for cid, status in json.loads(decisions_path.read_text()).items() if status == "approved"}

    chunks, review = [], []
    for path in sorted(Path(docs_dir).glob("*.pdf")):
        c, r = extract_image_chunks(path, Path(out_dir) / "crops")
        chunks += c
        review += r
    for c in chunks:
        if c.chunk_id in approved:
            c.metadata["verified"] = True
    for r in review:
        if r["chunk_id"] in approved:
            r["status"] = "approved"
    return chunks, review


def embed_images(chunks: list[Chunk], out_dir: str | Path):
    from PIL import Image
    from .image_store import ClipImageEncoder

    if not chunks:
        import numpy as np
        return np.zeros((0, 512), dtype="float32")
    images = [Image.open(Path(out_dir) / c.metadata["image_path"]).convert("RGB") for c in chunks]
    return ClipImageEncoder().encode(images)


def build(docs_dir: str | Path = "sample_docs", out_dir: str | Path | None = None) -> dict:
    from .image_store import ImageStore
    from .visual import write_review_queue

    out = Path(out_dir or settings.index_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    texts = text_chunks(docs_dir)
    dense = ChromaStore(persist_directory=str(out / "chroma"), reset=True)
    sparse = BM25Store()
    HybridRetriever(dense_store=dense, sparse_store=sparse).add(texts)
    sparse.save(str(out / "bm25_chunks.json"))
    t_text = time.time() - t0

    imgs, review = image_chunks(docs_dir, out)
    store = ImageStore()
    store.add(imgs, embed_images(imgs, out))
    store.save(out)
    write_review_queue(review, out / "review_queue.json")

    manifest = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "text_chunks": len(texts), "image_chunks": len(imgs),
        "unverified_image_chunks": sum(1 for c in imgs if not c.metadata["verified"]),
        "embedding_model": settings.embedding_model, "clip_model": settings.clip_model,
        "chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
        "chunking_strategy": settings.chunking_strategy,
        "ocr_confidence_threshold": settings.ocr_confidence_threshold, "min_ocr_boxes": settings.min_ocr_boxes,
        "seconds_text": round(t_text, 1), "seconds_total": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--docs", default="sample_docs")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    print(json.dumps(build(a.docs, a.out), indent=2))
