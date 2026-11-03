"""Image index: CLIP embeddings of chart/figure crops, separate from the text stores.

Separate on purpose (late fusion — see multimodal.py): CLIP vectors live in
a different embedding space (512-d, image-text contrastive) from the MiniLM
text vectors (384-d, text-text). Putting both in one collection would make
their similarity scores look comparable when they aren't.

Brute-force numpy, same shape as store.VectorStore, rather than a second
Chroma collection: the corpus has tens of images, so exact search is
microseconds, and the whole index ships as two small files (vectors .npy +
chunks .json) that load without copying a sqlite DB into /tmp.

Build/runtime split, which is the whole Lambda story for this module:
  - BUILD time (index_build.py, inside `docker build`): the CLIP image tower
    embeds every crop once. That tower never ships in the runtime image.
  - RUN time: only the CLIP text tower is loaded, to embed the query.
    Image vectors are read from disk, never recomputed on a cold start.
"""
import json
from pathlib import Path

import numpy as np

from .config import settings
from .models import Chunk, SearchResult


class ClipTextEncoder:
    """Query-side CLIP: text tower + projection only (~63M params)."""
    def __init__(self, model_name: str | None = None):
        import torch
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer

        self._torch = torch
        name = model_name or settings.clip_text_model
        self._tok = CLIPTokenizer.from_pretrained(name)
        self._model = CLIPTextModelWithProjection.from_pretrained(name).eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._torch.no_grad():
            batch = self._tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
            vecs = self._model(**batch).text_embeds
            vecs = self._torch.nn.functional.normalize(vecs, dim=-1)
        return vecs.numpy().astype(np.float32)


class ClipImageEncoder:
    """Build-time only: image tower + projection."""
    def __init__(self, model_name: str | None = None):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self._torch = torch
        name = model_name or settings.clip_model
        self._proc = CLIPImageProcessor.from_pretrained(name)
        self._model = CLIPVisionModelWithProjection.from_pretrained(name).eval()

    def encode(self, images) -> np.ndarray:
        with self._torch.no_grad():
            vecs = self._model(**self._proc(images=images, return_tensors="pt")).image_embeds
            vecs = self._torch.nn.functional.normalize(vecs, dim=-1)
        return vecs.numpy().astype(np.float32)


class ImageStore:
    def __init__(self, text_encoder=None):
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self._text_encoder = text_encoder   # lazy: an empty store never loads CLIP

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def search(self, query: str, top_k: int | None = None,
               threshold: float | None = None, where: dict | None = None) -> list[SearchResult]:
        """Same signature as every other store. No threshold by default:
        CLIP text-image cosine lives in a narrow ~0.1-0.45 band (measured), so
        an absolute cutoff here would be a guess — relevance is decided later
        by the reranker, same reason hybrid.py passes threshold=0.0 to dense.
        """
        top_k = top_k or settings.image_candidates
        if self.vectors is None or not self.chunks:
            return []
        idx = [i for i, c in enumerate(self.chunks)
               if not where or all(c.metadata.get(k) == v or (k == "source" and c.source == v)
                                   for k, v in where.items())]
        if not idx:
            return []
        if self._text_encoder is None:
            self._text_encoder = ClipTextEncoder()
        q = self._text_encoder.encode([query])[0]
        scores = self.vectors[idx] @ q
        order = np.argsort(-scores)[:top_k]
        return [SearchResult(chunk=self.chunks[idx[i]], score=float(scores[i]))
                for i in order if threshold is None or scores[i] >= threshold]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        np.save(d / "image_vectors.npy", self.vectors if self.vectors is not None else np.zeros((0, 512), np.float32))
        (d / "image_chunks.json").write_text(json.dumps([c.model_dump() for c in self.chunks], indent=1))

    @classmethod
    def load(cls, directory: str | Path, text_encoder=None) -> "ImageStore":
        d = Path(directory)
        store = cls(text_encoder=text_encoder)
        if (d / "image_chunks.json").exists():
            chunks = [Chunk(**c) for c in json.loads((d / "image_chunks.json").read_text())]
            store.add(chunks, np.load(d / "image_vectors.npy"))
        return store

    def __len__(self) -> int:
        return len(self.chunks)
