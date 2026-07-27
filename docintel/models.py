"""Data models. Pydantic gives us validation + typed access everywhere (Week 1)."""
from pydantic import BaseModel, Field
from typing import Optional
import uuid


class Document(BaseModel):
    """A source document before chunking."""
    doc_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    source: str                      # filename or path
    text: str                        # cleaned full text
    metadata: dict = Field(default_factory=dict)


class Chunk(BaseModel):
    """A piece of a document — the unit we embed and retrieve."""
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    doc_id: str                      # which document it came from (for citations)
    source: str                      # carried through for easy citation
    text: str
    metadata: dict = Field(default_factory=dict)


class SearchResult(BaseModel):
    """A retrieved chunk plus its relevance score."""
    chunk: Chunk
    score: float
