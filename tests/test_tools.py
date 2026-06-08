"""Tests for the tool registry (search, expand_query, final_answer)."""

from agentic_rag.chunker import Chunk
from agentic_rag.index import BM25Index
from agentic_rag.tools import (
    default_toolset,
    make_expand_query_tool,
    make_final_answer_tool,
    make_search_tool,
)


def _mk(id: str, text: str) -> Chunk:
    return Chunk(id=id, doc_id=id, source=id, text=text, start=0, end=len(text))


def test_expand_query_adds_synonyms():
    expand = make_expand_query_tool().fn
    out = expand("refund options")
    assert out.startswith("refund options ")
    assert "money" in out and "return" in out


def test_expand_query_handles_punctuation_and_case():
    expand = make_expand_query_tool().fn
    # A trailing '?' must not stop the keyword from matching.
    assert "delivery" in expand("Shipping?")
    # Capitalisation must not matter either.
    assert "guarantee" in expand("WARRANTY claim")


def test_expand_query_no_match_returns_query_unchanged():
    expand = make_expand_query_tool().fn
    assert expand("unrelated words here") == "unrelated words here"


def test_expand_query_does_not_duplicate_synonyms():
    expand = make_expand_query_tool().fn
    out = expand("refund refund")
    # The synonym block for 'refund' should be appended exactly once.
    assert out.count("return money back policy") == 1


def test_search_tool_returns_serialisable_hits():
    idx = BM25Index()
    idx.add(_mk("a", "Refunds are issued within 30 days."))
    idx.add(_mk("b", "We ship worldwide."))
    search = make_search_tool(idx).fn
    hits = search("refunds", k=2)
    assert hits and hits[0]["id"] == "a"
    # Every hit must expose the expected serialisable fields.
    for h in hits:
        assert set(h) == {"id", "doc_id", "source", "text", "score"}
        assert isinstance(h["score"], float)


def test_final_answer_tool_normalises_citations():
    final = make_final_answer_tool().fn
    assert final("done") == {"text": "done", "citations": []}
    assert final("done", ["a", "b"]) == {"text": "done", "citations": ["a", "b"]}


def test_default_toolset_exposes_expected_tools():
    idx = BM25Index()
    tools = default_toolset(idx)
    assert set(tools) == {"search", "expand_query", "final_answer"}
