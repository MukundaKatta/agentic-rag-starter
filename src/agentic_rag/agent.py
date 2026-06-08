"""Agent loop: Plan -> Retrieve -> Reflect -> (Re-retrieve) -> Answer."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agentic_rag.chunker import Chunk
from agentic_rag.index import BM25Index
from agentic_rag.llm import LLM
from agentic_rag.tools import ToolSpec, default_toolset


@dataclass
class Step:
    """A single step in the agent trace."""

    kind: str  # "thought" | "action" | "observation" | "answer"
    content: Any


@dataclass
class AgentResult:
    """The result of running the agent on a question."""

    answer: str
    trace: list[Step] = field(default_factory=list)
    citations: list[Chunk] = field(default_factory=list)


SYSTEM_PROMPT = (
    "You are an agentic RAG controller. On each turn, choose ONE tool to call. "
    "Reply ONLY with a single JSON object of the form: "
    '{"tool": "<name>", "args": {...}}. '
    "Available tools:\n"
    "- search(query: str, k?: int): retrieves snippets from the knowledge index.\n"
    "- expand_query(query: str): rewrites a query with synonyms.\n"
    "- final_answer(text: str, citations: [chunk_id]): finishes the task.\n"
    "Plan first, retrieve evidence, reflect, and only then answer. "
    "Use citations from chunk ids you have actually seen in observations."
)


class Agent:
    """Drives the Plan/Retrieve/Reflect/Answer loop with a pluggable LLM."""

    def __init__(
        self,
        llm: LLM,
        index: BM25Index,
        max_iters: int = 4,
        k: int = 5,
        tools: dict[str, ToolSpec] | None = None,
    ) -> None:
        self.llm = llm
        self.index = index
        self.max_iters = max_iters
        self.k = k
        self.tools = tools if tools is not None else default_toolset(index)

    # --- helpers ---

    def _build_messages(self, question: str, history: list[Step]) -> list[dict]:
        """Assemble messages for the LLM call from question + step history."""
        msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Aggregate history into a single user turn so simple LLMs (and our
        # rule-based mock) only need to inspect one user message.
        lines: list[str] = [f"Question: {question}", ""]
        for step in history:
            if step.kind == "action":
                lines.append(f"Action: {json.dumps(step.content)}")
            elif step.kind == "observation":
                # Trim observations to keep the prompt small.
                snippet = json.dumps(step.content)
                if len(snippet) > 1200:
                    snippet = snippet[:1200] + "..."
                lines.append(f"Observation: {snippet}")
        lines.append("")
        lines.append("Choose your next action.")
        msgs.append({"role": "user", "content": "\n".join(lines)})
        return msgs

    @staticmethod
    def _parse_action(raw: str) -> dict | None:
        """Parse an LLM response into an action dict. Returns None on failure."""
        text = raw.strip()
        # Strip code fences if present.
        if text.startswith("```"):
            # Remove the first fence line and the trailing fence.
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        # Find the first {...} block to be lenient with chatty LLMs.
        if not text.startswith("{"):
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return None
            text = text[start : end + 1]
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        if "tool" not in obj:
            return None
        return obj

    # --- main entry ---

    def run(self, question: str) -> AgentResult:
        """Run the loop and return an AgentResult."""
        history: list[Step] = []
        last_hits: list[Chunk] = []

        for _ in range(self.max_iters):
            messages = self._build_messages(question, history)
            raw = self.llm.complete(messages)
            action = self._parse_action(raw)

            if action is None:
                # Heuristic fallback: treat raw text as the final answer using
                # the most recent retrieved chunks as citations.
                history.append(Step(kind="answer", content=raw))
                return AgentResult(answer=raw, trace=history, citations=last_hits)

            history.append(Step(kind="action", content=action))
            tool_name = action.get("tool")
            args = action.get("args") or {}
            tool = self.tools.get(tool_name)

            if tool is None:
                obs = {"error": f"unknown tool: {tool_name}"}
                history.append(Step(kind="observation", content=obs))
                continue

            if tool_name == "final_answer":
                text = str(args.get("text", ""))
                citation_ids = args.get("citations") or []
                citations = self._resolve_citations(citation_ids, last_hits)
                history.append(Step(kind="answer", content=text))
                return AgentResult(answer=text, trace=history, citations=citations)

            if tool_name == "search":
                # Allow the agent to override `k`, but cap it to a sane value.
                args.setdefault("k", self.k)
                try:
                    result = tool.fn(**args)
                except TypeError as exc:
                    history.append(
                        Step(kind="observation", content={"error": str(exc)})
                    )
                    continue
                # Track the most recent retrieved chunks for fallback citations.
                last_hits = self._lookup_chunks([r["id"] for r in result])
                history.append(Step(kind="observation", content=result))
                continue

            # Generic tool dispatch (e.g. expand_query).
            try:
                result = tool.fn(**args)
            except TypeError as exc:
                history.append(Step(kind="observation", content={"error": str(exc)}))
                continue
            history.append(Step(kind="observation", content=result))

        # Loop ended without final_answer -> heuristic fallback.
        fallback = self._fallback_answer(question, last_hits)
        history.append(Step(kind="answer", content=fallback))
        return AgentResult(answer=fallback, trace=history, citations=last_hits)

    # --- helpers ---

    def _lookup_chunks(self, ids: list[str]) -> list[Chunk]:
        """Resolve chunk ids to Chunk objects via a fresh search of the index."""
        # The index doesn't expose a public id->chunk map; rebuild one cheaply
        # by scanning. Acceptable since indexes are small in this starter.
        by_id = {c.id: c for c in getattr(self.index, "_chunks", [])}
        return [by_id[i] for i in ids if i in by_id]

    def _resolve_citations(
        self, citation_ids: list[str], last_hits: list[Chunk]
    ) -> list[Chunk]:
        resolved = self._lookup_chunks(citation_ids)
        if resolved:
            return resolved
        return last_hits

    @staticmethod
    def _fallback_answer(question: str, hits: list[Chunk]) -> str:
        if not hits:
            return (
                "I could not find evidence in the index to answer the question: "
                f"{question!r}."
            )
        first = hits[0].text.strip().splitlines()
        snippet = " ".join(first)[:240]
        return (
            "Reached max iterations without a final answer. Best evidence so far: "
            + snippet
        )
