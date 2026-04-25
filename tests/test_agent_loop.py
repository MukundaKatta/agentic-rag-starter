"""End-to-end agent loop test using a scripted RuleBasedLLM."""

import json

from agentic_rag.agent import Agent
from agentic_rag.chunker import Chunk
from agentic_rag.index import BM25Index
from agentic_rag.llm import RuleBasedLLM


def _mk(id: str, text: str) -> Chunk:
    return Chunk(id=id, doc_id=id, source=id, text=text, start=0, end=len(text))


def test_agent_runs_search_then_final_answer():
    idx = BM25Index()
    idx.add(_mk("a", "Refunds are issued within 30 days of purchase."))
    idx.add(_mk("b", "Our shipping policy supports priority delivery."))

    script = [
        json.dumps({"tool": "search", "args": {"query": "refunds purchase"}}),
        json.dumps(
            {
                "tool": "final_answer",
                "args": {
                    "text": "Refunds within 30 days.",
                    "citations": ["a"],
                },
            }
        ),
    ]
    llm = RuleBasedLLM(script=script)
    agent = Agent(llm=llm, index=idx, max_iters=4, k=2)

    result = agent.run("How do I get a refund?")

    assert result.answer == "Refunds within 30 days."
    assert [c.id for c in result.citations] == ["a"]
    # Trace: action(search), observation, action(final_answer), answer
    kinds = [s.kind for s in result.trace]
    assert kinds == ["action", "observation", "action", "answer"]
    # The observation should be a list of search hits.
    obs = result.trace[1].content
    assert isinstance(obs, list) and obs and obs[0]["id"] == "a"


def test_agent_falls_back_to_last_hits_when_citations_missing():
    idx = BM25Index()
    idx.add(_mk("only", "Single doc text."))
    script = [
        json.dumps({"tool": "search", "args": {"query": "doc"}}),
        json.dumps(
            {"tool": "final_answer", "args": {"text": "ok", "citations": []}}
        ),
    ]
    llm = RuleBasedLLM(script=script)
    result = Agent(llm=llm, index=idx).run("anything")
    assert result.citations and result.citations[0].id == "only"


def test_agent_handles_unknown_tool():
    idx = BM25Index()
    idx.add(_mk("x", "hello"))
    script = [
        json.dumps({"tool": "no_such_tool", "args": {}}),
        json.dumps({"tool": "final_answer", "args": {"text": "done"}}),
    ]
    llm = RuleBasedLLM(script=script)
    result = Agent(llm=llm, index=idx).run("q")
    assert result.answer == "done"
    # Observation must record an error for the unknown tool.
    obs = [s for s in result.trace if s.kind == "observation"]
    assert obs and obs[0].content.get("error", "").startswith("unknown tool")


def test_agent_heuristic_fallback_on_unparseable_response():
    idx = BM25Index()
    idx.add(_mk("c", "Some content."))
    llm = RuleBasedLLM(script=["this is not JSON at all"])
    result = Agent(llm=llm, index=idx).run("question")
    assert result.answer == "this is not JSON at all"
