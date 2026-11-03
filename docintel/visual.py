"""Visual ingestion: pull chart/table/figure regions out of PDF pages as images.

Gap this closes: ingest.py indexes page.get_text(), which is blind to any
value that exists only as pixels — a bar's height, a number printed inside a
raster chart, a scanned table. A question whose answer lives there could
never be answered, however good retrieval is.

What becomes an image chunk: every EMBEDDED RASTER image on a page, at
least 1 inch on both sides. That size floor is measured, not cosmetic: across
sample_docs/ it drops exactly the logos and 1px rule lines and keeps every
real figure. Vector-drawn charts (bars drawn as PDF paths) are deliberately
NOT extracted here: their labels and numbers are already in the text layer
page.get_text() indexes, and region-clustering get_drawings() output across
this corpus would mostly re-index table borders whose text is already
searchable. That's a scope decision to revisit if a corpus shows up with
vector charts that carry values only as geometry.

Chunk text for an image chunk = the PDF's own nearby caption + OCR text of
the crop. That text is a SCORING AID for the cross-encoder (so image and text
candidates land on one comparable score scale — see multimodal.py), never the
evidence: generation is handed the image itself. Image chunks go into the
ImageStore (CLIP), never into the text stores, so OCR text never becomes a
text-retrieval path either.

Part B — confidence gate. Each region is OCR'd at build time and gets
`verified: False` (plus a review-queue entry) when EITHER
  - mean OCR box confidence < settings.ocr_confidence_threshold (0.85), or
  - fewer than settings.min_ocr_boxes (3) text boxes were detected at all.
Measured on all 13 qualifying images in sample_docs/: the 12 clean
charts/figures scored mean confidence 0.944-1.000 with 8-33 boxes each; the
deliberately degraded scan (halden fig8) scored 0.692 with 1 box. 0.85 sits in
the gap. Per-box MINIMUM confidence was rejected as the signal — a perfectly
clean chart had one box at 0.61. Honest limit: that separation rests on one
positive example; the threshold should be re-derived as real bad scans show up.
Flagged regions are still indexed (hiding them would silently lose content),
but every answer citing one says so — see generate.py.
"""
import io
import json
from pathlib import Path

from .config import settings
from .models import Chunk

MIN_REGION_PT = 72          # 1 inch at PDF's 72pt/inch
CROP_DPI = 144              # 2x: sharp enough for small axis labels, ~150KB per crop


def _caption_below(page, rect) -> str:
    """The PDF's own caption: the first text block starting just under the image."""
    best = ""
    best_gap = 60.0
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        gap = y0 - rect.y1
        overlaps = min(x1, rect.x1) - max(x0, rect.x0) > 0
        if 0 <= gap < best_gap and overlaps and text.strip():
            best, best_gap = " ".join(text.split()), gap
    return best


def _ocr(png: bytes, engine) -> tuple[str, float, int]:
    import numpy as np
    from PIL import Image

    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    out = engine(img)
    texts = list(out.txts or [])
    scores = [float(s) for s in (out.scores or [])]
    confidence = sum(scores) / len(scores) if scores else 0.0
    return " ".join(texts), confidence, len(texts)


def extract_image_chunks(pdf_path: str | Path, crops_dir: str | Path, ocr_engine=None) -> tuple[list[Chunk], list[dict]]:
    """Return (image chunks, review-queue entries) for one PDF, writing crops to crops_dir.

    chunk_id is DETERMINISTIC here ("img-<stem>-p<page>-<n>"), unlike text
    chunks' random UUIDs (models.py, untouched): the crop file on disk, the
    /images/<chunk_id> URL, and the eval golden set all need to name the same
    figure across rebuilds. Passed explicitly, so Chunk's default is unchanged.
    """
    import fitz

    if ocr_engine is None:
        from rapidocr import RapidOCR   # build-time only — not installed in the runtime image
        ocr_engine = RapidOCR()

    pdf_path, crops_dir = Path(pdf_path), Path(crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)
    chunks, review = [], []
    with fitz.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            n = 0
            for xref, *_ in page.get_images(full=True):
                for rect in page.get_image_rects(xref):
                    if rect.width < MIN_REGION_PT or rect.height < MIN_REGION_PT:
                        continue
                    chunk_id = f"img-{pdf_path.stem}-p{page_num}-{n}"
                    n += 1
                    png = page.get_pixmap(clip=rect, dpi=CROP_DPI).tobytes("png")
                    (crops_dir / f"{chunk_id}.png").write_bytes(png)

                    ocr_text, confidence, boxes = _ocr(png, ocr_engine)
                    verified = confidence >= settings.ocr_confidence_threshold and boxes >= settings.min_ocr_boxes
                    caption = _caption_below(page, rect)
                    chunks.append(Chunk(
                        chunk_id=chunk_id,
                        doc_id=pdf_path.stem,
                        source=pdf_path.name,
                        text=f"{caption}\n{ocr_text}".strip(),
                        metadata={
                            "page": page_num,
                            "modality": "image",
                            "image_path": f"crops/{chunk_id}.png",
                            "caption": caption,
                            "bbox": [round(v, 1) for v in rect],
                            "ocr_confidence": round(confidence, 3),
                            "ocr_boxes": boxes,
                            "verified": verified,
                        },
                    ))
                    if not verified:
                        review.append({
                            "chunk_id": chunk_id, "source": pdf_path.name, "page": page_num,
                            "image_path": f"crops/{chunk_id}.png", "caption": caption,
                            "ocr_confidence": round(confidence, 3), "ocr_boxes": boxes,
                            "reason": (f"mean OCR confidence {confidence:.3f} < {settings.ocr_confidence_threshold}"
                                       if confidence < settings.ocr_confidence_threshold
                                       else f"only {boxes} text box(es) detected (< {settings.min_ocr_boxes})"),
                            "status": "pending",
                        })
    return chunks, review


def write_review_queue(entries: list[dict], path: str | Path) -> None:
    """A plain JSON file shipped inside the image — no DynamoDB, no new service.

    A reviewer clears an entry by setting status to "approved" (or fixing the
    source) and rebuilding; index_build.py honors approvals by marking that
    chunk verified.
    """
    Path(path).write_text(json.dumps(entries, indent=2))
