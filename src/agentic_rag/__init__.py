"""Agentic RAG Starter: a small, dependency-light kit for building agentic RAG."""

from agentic_rag import tools
from agentic_rag.agent import Agent, AgentResult, Step
from agentic_rag.chunker import Chunk, chunk
from agentic_rag.index import BM25Index
from agentic_rag.llm import LLM, RuleBasedLLM
from agentic_rag.loader import Document, load_documents

__all__ = [
    "Agent",
    "AgentResult",
    "BM25Index",
    "Chunk",
    "Document",
    "LLM",
    "RuleBasedLLM",
    "Step",
    "chunk",
    "load_documents",
    "tools",
]

__version__ = "0.1.0"
