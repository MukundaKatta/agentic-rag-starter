# agentic-rag-starter

A small, dependency-light starter kit for building **agentic** RAG systems in Python.

## What is "agentic" RAG?

A basic Retrieval-Augmented Generation pipeline does one retrieval and answers from
the snippets it found. An *agentic* RAG system runs a short loop where a controller
decides whether the retrieved evidence is good enough, optionally rewrites the query,
fetches more, and only then writes a final answer with citations. Concretely, this
project ships the loop **Plan -> Retrieve -> Reflect -> (Re-retrieve) -> Answer** with
a pluggable LLM, a hand-rolled BM25 index, and a deterministic mock LLM so the whole
thing runs and tests cleanly without any API keys or vector databases.

## Install

```bash
pip install -e .
# optional dev deps
pip install -e ".[dev]"
```

Requires Python 3.10+. The runtime has no third-party dependencies (`pytest` is
dev-only).

## Quick start

```python
from agentic_rag import Agent, BM25Index, Document, RuleBasedLLM, chunk
import json

docs = [
    Document(id="refunds", source="refunds.md", text="Refunds are issued within 30 days."),
    Document(id="shipping", source="shipping.md", text="We ship worldwide."),
]
index = BM25Index()
for d in docs:
    for c in chunk(d):
        index.add(c)

llm = RuleBasedLLM(script=[
    json.dumps({"tool": "search", "args": {"query": "refund policy"}}),
    json.dumps({"tool": "final_answer", "args": {"text": "Refunds within 30 days.", "citations": ["refunds#0"]}}),
])
result = Agent(llm=llm, index=index).run("How do refunds work?")
print(result.answer)
print([c.id for c in result.citations])
```

## CLI

The package installs an `arag` command:

```bash
arag ask "How do refunds work?" docs/*.md
arag ask "How do refunds work?" docs/*.md --json
arag ask "How do refunds work?" docs/*.md --llm none   # retrieve-only
```

Default `--llm rule-based` runs the loop end-to-end with the built-in mock so the
CLI works without any API keys.

## Architecture

```
+------------+    +-----------+    +-----------+    +-----------+
|    Plan    | -> | Retrieve  | -> |  Reflect  | -> |  Answer   |
| (LLM picks |    | (BM25 top |    | (enough?  |    | (final_   |
|  a tool)   |    |  k chunks)|    |  refine?) |    |  answer)  |
+------------+    +-----------+    +-----------+    +-----------+
       ^                                  |
       |                                  v
       +------------- loop ----- search again? -----+
```

Tools:
- `search(query, k)` - top-k chunks from the BM25 index.
- `expand_query(query)` - simple synonym expansion.
- `final_answer(text, citations)` - terminates the loop.

## Plug in a real LLM

Implement a class with a single `complete(messages) -> str` method and pass it to
the `Agent`:

```python
class MyLLM:
    def complete(self, messages):
        # messages = [{"role": "...", "content": "..."}, ...]
        return your_provider.chat(messages).text
```

The agent expects each LLM reply to be a single JSON object of the form
`{"tool": "search", "args": {"query": "..."}}` or
`{"tool": "final_answer", "args": {"text": "...", "citations": [...]}}`.
Non-JSON responses fall back to a heuristic that returns the raw text and the
most recently retrieved chunks as citations.

## Layout

```
src/agentic_rag/
    __init__.py
    agent.py        # Agent loop
    chunker.py      # sliding-window chunker
    cli.py          # `arag` entry point
    index.py        # BM25 index
    llm.py          # LLM protocol + RuleBasedLLM mock
    loader.py       # document loader (with glob)
    tools.py        # tool registry
tests/
    test_agent_loop.py
    test_agent_max_iters.py
    test_chunker.py
    test_cli.py
    test_index.py
    test_llm_rule_based.py
```

## Run tests

```bash
python -m pytest -q
```

## License

MIT - see [LICENSE](LICENSE).
