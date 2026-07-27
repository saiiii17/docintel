"""Chunking: split a Document into retrieval-sized Chunks.

Chunk size + overlap is the #1 quality lever in RAG. Two strategies live here:
- chunk_fixed: the original Week 5 character-sliding-window splitter. Kept as
  a documented baseline/fallback — it's simple, has zero assumptions about
  document structure, and is useful for comparison ("did recursive splitting
  actually help?") or for text that has no natural structure to respect
  anyway (already-normalized single-line data, for instance).
- chunk_recursive: Week 7 Day 3's default (see config.py). Splits on the
  boundary most likely to be a real semantic break — paragraphs first, then
  lines, then sentences, then words — only falling back to a mid-word
  character cut if nothing else gets a piece small enough. chunk_fixed cuts
  at a fixed character offset regardless of what's there; chunk_recursive
  only cuts where something is already naturally ending.
"""
from .models import Document, Chunk
from .config import settings


def chunk_fixed(doc: Document,
                 chunk_size: int | None = None,
                 overlap: int | None = None) -> list[Chunk]:
    """Character-based sliding window with overlap — the original baseline splitter.

    Overlap matters: without it, a sentence split across a boundary loses its
    context and neither chunk retrieves well. Overlap keeps the seam readable
    in both chunks. This strategy has no concept of "sentence" or "paragraph"
    at all, though — it can and will cut mid-word. chunk_recursive exists
    specifically to fix that; this one stays for comparison and as a fallback.
    """
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap if overlap is not None else settings.chunk_overlap
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = doc.text
    chunks: list[Chunk] = []
    start = 0
    step = chunk_size - overlap        # how far the window advances each time

    while start < len(text):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(Chunk(
                doc_id=doc.doc_id,
                source=doc.source,
                text=piece,
                metadata=doc.metadata,
            ))
        start += step

    return chunks


# Priority order: try to cut at a paragraph break; if a paragraph is still too
# big, try a line break within it; still too big, try a sentence boundary;
# still too big, fall back to word boundaries; and only if a single "word" is
# itself bigger than chunk_size does anything reach the hard character cut.
_SEPARATORS = ["\n\n", "\n", ". ", " "]


def chunk_recursive(doc: Document,
                     chunk_size: int | None = None,
                     overlap: int | None = None,
                     separators: list[str] | None = None) -> list[Chunk]:
    """Split on the highest-priority natural boundary that gets pieces small
    enough, recursing to the next boundary type only where it doesn't.

    Note chunk_size here is a target, not a hard byte-exact limit the way it
    is in chunk_fixed: a merged chunk can run a handful of characters past it
    when respecting a separator (keeping ". " attached to the sentence it
    ends) would otherwise mean cutting mid-word to hit the number exactly.
    That's a deliberate trade — a few characters of overrun in exchange for
    never severing a sentence — not an approximation error to fix.
    """
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap if overlap is not None else settings.chunk_overlap
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    separators = _SEPARATORS if separators is None else separators

    pieces = _split_text(doc.text, chunk_size, separators)
    texts = _merge_pieces(pieces, chunk_size, overlap)

    return [
        Chunk(doc_id=doc.doc_id, source=doc.source, text=t, metadata=doc.metadata)
        for t in texts if t.strip()
    ]


def _split_text(text: str, chunk_size: int, separators: list[str]) -> list[tuple[str, str]]:
    """Recursively split text into (piece, trailing_separator) pairs.

    The separator travels as a SUFFIX of the piece it followed in the
    original text, not a prefix of the next piece: "purchase. Refunds"
    splits into ("purchase", ". ") and ("Refunds", ...) — a period belongs
    at the end of the sentence it closes, not the start of the next one.
    Get the direction backwards and merged chunks read "purchase" / ". Refunds
    are..." with a stray leading period, instead of "purchase." / "Refunds
    are...". A piece still too big at the current separator recurses into the
    NEXT separator down the priority list; the LAST sub-piece produced by
    that recursion inherits the outer trailing separator (it's still the
    boundary between this piece and whatever comes after it), while the
    others keep whatever separator the inner split used.
    """
    if len(text) <= chunk_size:
        return [(text, "")]

    if not separators:
        # last resort: no natural boundary left to try, cut on raw characters
        hard_pieces = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
        return [(p, "") for p in hard_pieces]

    sep, *rest = separators
    parts = text.split(sep) if sep else list(text)
    last = len(parts) - 1

    result: list[tuple[str, str]] = []
    for i, part in enumerate(parts):
        trailing_sep = sep if i < last else ""
        if len(part) <= chunk_size:
            result.append((part, trailing_sep))
        else:
            sub_pieces = _split_text(part, chunk_size, rest)
            sub_last = len(sub_pieces) - 1
            for j, (sub_text, sub_sep) in enumerate(sub_pieces):
                result.append((sub_text, trailing_sep if j == sub_last else sub_sep))
    return result


def _merge_pieces(pieces: list[tuple[str, str]], chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack (piece, separator) pairs into chunks up to ~chunk_size,
    carrying trailing pieces worth up to `overlap` characters into the next
    chunk so a boundary isn't a hard information cliff between chunks.
    """
    chunks: list[str] = []
    buffer: list[tuple[str, str]] = []
    buffer_len = 0

    def render(buf: list[tuple[str, str]]) -> str:
        return "".join(text + sep for text, sep in buf).strip()

    for text, sep in pieces:
        piece_len = len(sep) + len(text)
        if buffer and buffer_len + piece_len > chunk_size:
            chunks.append(render(buffer))

            kept: list[tuple[str, str]] = []
            kept_len = 0
            for t, s in reversed(buffer):
                add_len = len(s) + len(t)
                if kept_len + add_len > overlap:
                    break
                kept.insert(0, (t, s))
                kept_len += add_len
            buffer, buffer_len = kept, kept_len

        buffer.append((text, sep))
        buffer_len += piece_len

    if buffer:
        chunks.append(render(buffer))

    return [c for c in chunks if c]


def chunk_document(doc: Document,
                    chunk_size: int | None = None,
                    overlap: int | None = None,
                    strategy: str | None = None) -> list[Chunk]:
    """Chunk a document using the configured strategy (settings.chunking_strategy
    by default — "recursive" as of Week 7 Day 3). Pass strategy="fixed"
    explicitly to use the original baseline splitter for comparison or demos.
    """
    strategy = strategy or settings.chunking_strategy
    if strategy == "recursive":
        return chunk_recursive(doc, chunk_size, overlap)
    if strategy == "fixed":
        return chunk_fixed(doc, chunk_size, overlap)
    raise ValueError(f"Unknown chunking strategy: {strategy!r}. Use 'recursive' or 'fixed'.")
