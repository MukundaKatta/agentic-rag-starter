"""BM25 index sanity tests."""

from agentic_rag.chunker import Chunk
from agentic_rag.index import BM25Index


def _mk(id: str, text: str) -> Chunk:
    return Chunk(id=id, doc_id=id, source=id, text=text, start=0, end=len(text))


def test_top1_is_correct_doc():
    idx = BM25Index()
    idx.add(_mk("a", "Refunds are issued within 30 days of purchase."))
    idx.add(_mk("b", "Our shipping policy supports priority delivery."))
    idx.add(_mk("c", "Warranty covers manufacturing defects only."))
    idx.add(_mk("d", "We accept payments by card, bank transfer, and wallet."))

    hits = idx.search("How long do refunds take?", k=1)
    assert hits, "expected at least one hit"
    top, score = hits[0]
    assert top.id == "a"
    assert score > 0


def test_search_empty_index_returns_empty():
    idx = BM25Index()
    assert idx.search("anything") == []


def test_search_unknown_terms_returns_empty():
    idx = BM25Index()
    idx.add(_mk("a", "Hello world."))
    assert idx.search("zzzzz qqqqq") == []


def test_search_respects_k():
    idx = BM25Index()
    for i in range(5):
        idx.add(_mk(f"c{i}", f"refund refund document number {i}"))
    hits = idx.search("refund", k=3)
    assert len(hits) == 3
