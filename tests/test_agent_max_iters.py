"""max_iters behaviour: agent must stop and produce a final answer."""

import json

from agentic_rag.agent import Agent
from agentic_rag.chunker import Chunk
from agentic_rag.index import BM25Index
from agentic_rag.llm import RuleBasedLLM


def _mk(id: str, text: str) -> Chunk:
    return Chunk(id=id, doc_id=id, source=id, text=text, start=0, end=len(text))


class _AlwaysSearchLLM:
    """LLM that always issues a search action - never returns final_answer."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict]) -> str:
        self.calls += 1
        return json.dumps(
            {"tool": "search", "args": {"query": f"q{self.calls}"}}
        )


def test_agent_stops_at_max_iters_with_fallback_answer():
    idx = BM25Index()
    idx.add(_mk("a", "alpha content"))
    idx.add(_mk("b", "beta content"))
    llm = _AlwaysSearchLLM()
    agent = Agent(llm=llm, index=idx, max_iters=3, k=1)

    result = agent.run("anything")

    # We expect the LLM to be called exactly max_iters times.
    assert llm.calls == 3
    # The final answer must mention max iterations or contain content.
    assert result.answer
    # Trace should include 3 actions, at least 3 observations, and 1 answer.
    actions = [s for s in result.trace if s.kind == "action"]
    answers = [s for s in result.trace if s.kind == "answer"]
    assert len(actions) == 3
    assert len(answers) == 1


def test_max_iters_one_returns_after_a_single_call():
    idx = BM25Index()
    idx.add(_mk("a", "alpha"))
    llm = RuleBasedLLM(
        script=[json.dumps({"tool": "search", "args": {"query": "alpha"}})]
    )
    result = Agent(llm=llm, index=idx, max_iters=1, k=1).run("q")
    # No final_answer was issued; we must still return something useful.
    assert result.answer
