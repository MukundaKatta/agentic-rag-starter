"""Tool registry. Tools are simple callables; `search` is closure-bound to an index."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from agentic_rag.chunker import Chunk
from agentic_rag.index import BM25Index


@dataclass
class ToolSpec:
    """Description of a tool exposed to the agent."""

    name: str
    description: str
    fn: Callable[..., Any]


def make_search_tool(index: BM25Index) -> ToolSpec:
    """Build a `search` tool bound to the given index."""

    def _search(query: str, k: int = 5) -> list[dict]:
        hits = index.search(query, k=k)
        out: list[dict] = []
        for chunk, score in hits:
            out.append(
                {
                    "id": chunk.id,
                    "doc_id": chunk.doc_id,
                    "source": chunk.source,
                    "text": chunk.text,
                    "score": float(score),
                }
            )
        return out

    return ToolSpec(
        name="search",
        description="Search the knowledge index. Args: {query: str, k?: int}.",
        fn=_search,
    )


def make_expand_query_tool() -> ToolSpec:
    """Trivial query-expansion helper. Stdlib-only synonym table."""

    SYNONYMS = {
        "refund": "refund return money back policy",
        "cancel": "cancel cancellation cancellations refund",
        "shipping": "shipping ship delivery courier postage",
        "warranty": "warranty guarantee coverage repair",
    }

    def _expand(query: str) -> str:
        # Match on word tokens (case-insensitive, punctuation-stripped) so that
        # queries like "refund?" or "Shipping," still trigger expansion.
        seen: set[str] = set()
        extra: list[str] = []
        for token in re.findall(r"[A-Za-z]+", query.lower()):
            if token in SYNONYMS and token not in seen:
                seen.add(token)
                extra.append(SYNONYMS[token])
        if not extra:
            return query
        return query + " " + " ".join(extra)

    return ToolSpec(
        name="expand_query",
        description="Expand a query with simple synonyms. Args: {query: str}.",
        fn=_expand,
    )


def make_final_answer_tool() -> ToolSpec:
    """Identity tool used to terminate the agent loop."""

    def _final(text: str, citations: list[str] | None = None) -> dict:
        return {"text": text, "citations": list(citations or [])}

    return ToolSpec(
        name="final_answer",
        description="Return the final answer to the user. Args: {text: str, citations: [chunk_id]}.",
        fn=_final,
    )


def default_toolset(index: BM25Index) -> dict[str, ToolSpec]:
    """Standard toolset wired up to a BM25Index."""
    tools = [
        make_search_tool(index),
        make_expand_query_tool(),
        make_final_answer_tool(),
    ]
    return {t.name: t for t in tools}


# Re-export Chunk so tests can do `from agentic_rag.tools import Chunk` if useful.
__all__ = [
    "Chunk",
    "ToolSpec",
    "default_toolset",
    "make_expand_query_tool",
    "make_final_answer_tool",
    "make_search_tool",
]
