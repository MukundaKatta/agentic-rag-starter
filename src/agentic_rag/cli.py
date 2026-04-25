"""Command-line entry point: `arag ask "question" path1 [path2 ...]`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from agentic_rag.agent import Agent, AgentResult
from agentic_rag.chunker import chunk
from agentic_rag.index import BM25Index
from agentic_rag.llm import LLM
from agentic_rag.loader import load_documents


class _QuestionRoutedLLM:
    """Default LLM for the CLI: retrieves once, then writes a final answer.

    On step 1, issues a `search` action with the user's question. On step 2,
    composes a `final_answer` that surfaces the most recent observation
    snippet so the CLI is useful out of the box without API keys.
    """

    def __init__(self, question: str) -> None:
        self.question = question
        self._step = 0

    def complete(self, messages: list[dict]) -> str:
        self._step += 1
        if self._step == 1:
            return json.dumps({"tool": "search", "args": {"query": self.question}})
        last = messages[-1]["content"] if messages else ""
        snippet = ""
        marker = "Observation:"
        if marker in last:
            tail = last.rsplit(marker, 1)[-1]
            snippet = tail.strip()[:200]
        text = "Top match: " + (snippet if snippet else "(no observation)")
        return json.dumps(
            {"tool": "final_answer", "args": {"text": text, "citations": []}}
        )


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="arag",
        description="Agentic RAG starter CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask a question over a set of documents.")
    ask.add_argument("question", help="The natural-language question.")
    ask.add_argument("paths", nargs="+", help="Document paths or globs.")
    ask.add_argument("--k", type=int, default=5, help="Top-k chunks per search.")
    ask.add_argument(
        "--max-iters",
        type=int,
        default=4,
        help="Maximum agent iterations.",
    )
    ask.add_argument(
        "--llm",
        choices=["rule-based", "none"],
        default="rule-based",
        help="LLM backend (rule-based is built-in; none disables the LLM).",
    )
    ask.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    return parser.parse_args(argv)


def _format_text(result: AgentResult) -> str:
    lines: list[str] = ["Answer:", result.answer]
    if result.citations:
        lines.append("")
        lines.append("Citations:")
        for c in result.citations:
            lines.append(f"  - {c.id}  ({c.source})")
    return "\n".join(lines)


def _format_json(result: AgentResult) -> str:
    payload = {
        "answer": result.answer,
        "citations": [
            {"id": c.id, "doc_id": c.doc_id, "source": c.source}
            for c in result.citations
        ],
        "trace": [{"kind": s.kind, "content": s.content} for s in result.trace],
    }
    return json.dumps(payload, indent=2)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))

    if args.command != "ask":
        print("Unknown command", file=sys.stderr)
        return 2

    docs = load_documents(args.paths)
    if not docs:
        print("No documents found for the given paths.", file=sys.stderr)
        return 1

    index = BM25Index()
    for doc in docs:
        for ch in chunk(doc):
            index.add(ch)

    if args.llm == "none":
        # Retrieve-only flow.
        hits = index.search(args.question, k=args.k)
        if args.as_json:
            print(
                json.dumps(
                    {
                        "answer": hits[0][0].text if hits else "",
                        "citations": [
                            {"id": c.id, "source": c.source} for c, _ in hits
                        ],
                    },
                    indent=2,
                )
            )
        else:
            if not hits:
                print("No matches found.")
            else:
                top = hits[0][0]
                print("Answer:")
                print(top.text)
                print("")
                print("Citations:")
                for c, _ in hits:
                    print(f"  - {c.id}  ({c.source})")
        return 0

    llm: LLM = _QuestionRoutedLLM(args.question)
    agent = Agent(llm=llm, index=index, max_iters=args.max_iters, k=args.k)
    result = agent.run(args.question)

    if args.as_json:
        print(_format_json(result))
    else:
        print(_format_text(result))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
