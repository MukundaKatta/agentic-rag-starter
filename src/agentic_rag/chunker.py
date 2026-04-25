"""Sliding-window text chunker. Stdlib only."""

from __future__ import annotations

from dataclasses import dataclass

from agentic_rag.loader import Document


@dataclass
class Chunk:
    """A contiguous slice of a Document."""

    id: str
    doc_id: str
    source: str
    text: str
    start: int
    end: int


def chunk(doc: Document, max_chars: int = 800, overlap: int = 100) -> list[Chunk]:
    """Split a document into character-windowed chunks with overlap.

    Args:
        doc: The source Document.
        max_chars: Maximum characters per chunk.
        overlap: Characters of overlap between adjacent chunks.

    Returns:
        Ordered list of Chunks.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be in [0, max_chars)")

    text = doc.text
    n = len(text)
    if n == 0:
        return []

    chunks: list[Chunk] = []
    step = max_chars - overlap
    start = 0
    idx = 0
    while start < n:
        end = min(start + max_chars, n)
        piece = text[start:end]
        chunks.append(
            Chunk(
                id=f"{doc.id}#{idx}",
                doc_id=doc.id,
                source=doc.source,
                text=piece,
                start=start,
                end=end,
            )
        )
        idx += 1
        if end == n:
            break
        start += step
    return chunks
