"""Chunker tests."""

import pytest

from agentic_rag.chunker import chunk
from agentic_rag.loader import Document


def test_chunk_respects_max_chars_and_overlap():
    text = "abcdefghij" * 30  # 300 chars
    doc = Document(id="t.txt", source="t.txt", text=text)
    chunks = chunk(doc, max_chars=100, overlap=20)

    # Every chunk must be <= max_chars.
    for c in chunks:
        assert len(c.text) <= 100

    # Step is 100 - 20 = 80; for 300 chars that yields starts at 0,80,160,240
    assert [c.start for c in chunks] == [0, 80, 160, 240]
    # Last chunk ends at 300.
    assert chunks[-1].end == 300

    # Overlap: chunk[i].text endswith chunk[i+1].text[:overlap]? At least the
    # textual content must match across the boundary.
    for i in range(len(chunks) - 1):
        a = chunks[i].text
        b = chunks[i + 1].text
        assert a[-20:] == b[:20]


def test_chunk_empty_doc_returns_empty():
    doc = Document(id="e", source="e", text="")
    assert chunk(doc) == []


def test_chunk_short_doc_single_chunk():
    doc = Document(id="s", source="s", text="hello world")
    chunks = chunk(doc, max_chars=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].text == "hello world"


def test_chunk_invalid_args():
    doc = Document(id="x", source="x", text="abc")
    with pytest.raises(ValueError):
        chunk(doc, max_chars=0)
    with pytest.raises(ValueError):
        chunk(doc, max_chars=10, overlap=10)
    with pytest.raises(ValueError):
        chunk(doc, max_chars=10, overlap=11)
