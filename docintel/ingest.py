"""Ingestion: turn raw files into clean Document objects.

Week 5: TXT + a plain-text passthrough (keeps the pipeline runnable with no heavy deps).
Week 7 Day 2: PDF (via PyMuPDF) and DOCX (via python-docx) loaders, behind the
same load_text()-backed interface — every format ends up calling load_text()
to build its Document(s), so cleaning and Document construction logic exists
in exactly one place regardless of source format.
"""
import re
from pathlib import Path
from .models import Document


def clean_text(text: str) -> str:
    """Normalize whitespace and strip junk. Cleaning quality directly affects retrieval."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)        # collapse runs of spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)     # collapse excessive blank lines
    return text.strip()


def load_text(source: str, text: str, metadata: dict | None = None) -> Document:
    """Ingest raw text directly (useful for demos, APIs, and tests)."""
    return Document(source=source, text=clean_text(text), metadata=metadata or {})


def load_file(path: str) -> list[Document]:
    """Load a document from disk. Returns a LIST of Documents, not one.

    That's a deliberate interface choice, not an accident of the PDF case:
    a single .txt or .docx file is one logical Document (a 1-element list),
    but a single .pdf file is genuinely N logical Documents — one per page —
    because page identity is a property of the source file, not of a chunk.
    Making every format return a list means callers (chunking, indexing loops)
    never need an if/else on "is this a list or a single Document"; they
    always iterate. load_file() had no other callers yet in this codebase, so
    this is a clean interface change, not a breaking one.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".txt":
        raw = p.read_text(encoding="utf-8", errors="ignore")
        return [load_text(source=p.name, text=raw)]
    if suffix == ".pdf":
        return _load_pdf(p)
    if suffix == ".docx":
        return [_load_docx(p)]
    raise ValueError(f"Unsupported file type: {suffix!r}. Supported: .txt, .pdf, .docx")


def _load_pdf(path: Path) -> list[Document]:
    """One Document per page, each stamped with its page number in metadata.

    Page number has to be captured HERE, at ingestion, because it's a
    property of the page object PyMuPDF hands us while iterating the PDF —
    once that text has been merged into a Document and later split into
    Chunks, there's no way to recover which original page a given chunk's
    text came from. Citing "p.7" to a user only works if page 7 was recorded
    before chunking ever ran.

    A blank page inside an otherwise normal PDF (a real, common thing —
    section dividers, intentional spacers) is skipped, not an error. The
    whole-document check below is for the different, actual failure case:
    every page came back empty, which usually means the PDF is scanned
    images with no embedded text layer (needs OCR) rather than a normal PDF
    with a blank page in it.
    """
    import fitz   # pymupdf — imported lazily so .txt-only usage never needs it installed

    docs = []
    with fitz.open(path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text()
            if text.strip():
                docs.append(load_text(source=path.name, text=text, metadata={"page": page_num}))

    if not docs:
        raise ValueError(
            f"{path.name}: no extractable text on any page. This usually means "
            f"the PDF is scanned images rather than a real text layer — it needs "
            f"OCR before it can be ingested. Indexing it as-is would silently "
            f"add zero-content chunks to the store."
        )
    return docs


def _load_docx(path: Path) -> Document:
    """One Document for the whole file — DOCX has no reliable page metadata.

    Unlike a PDF, a .docx file doesn't store page boundaries as a queryable
    property of its content: pagination is a rendering-time concept (it
    depends on the reader's page size, margins, and font), not something
    python-docx exposes per-paragraph. So, honestly: no "page" key gets
    stamped here, unlike _load_pdf. Citations for DOCX sources will resolve
    to a filename only, not a page number.
    """
    import docx   # python-docx — imported lazily, same reasoning as pymupdf above

    d = docx.Document(str(path))

    parts = [para.text for para in d.paragraphs if para.text.strip()]
    parts += [_table_to_markdown(table) for table in d.tables]
    text = "\n\n".join(parts)

    if not text.strip():
        raise ValueError(
            f"{path.name}: no extractable text found in paragraphs or tables. "
            f"If this file has visible content, it's likely embedded as images "
            f"or objects that python-docx can't read as text."
        )
    return load_text(source=path.name, text=text)


def _table_to_markdown(table) -> str:
    """Render a docx table as a markdown table.

    doc.paragraphs alone silently skips every table in the file — python-docx
    exposes tables through a completely separate doc.tables collection, so
    both have to be walked, or table content just vanishes with no error.
    Markdown's `| a | b |` grid is used instead of flattening cells into
    plain prose because flattening loses which value belongs to which
    row/column — "| Plan | Price |\n| Pro | $20 |" still reads as a
    Plan/Price pairing to both the embedder and the LLM; "Plan Price Pro $20"
    does not.
    """
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    if not rows:
        return ""
    header, *body = rows
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)
