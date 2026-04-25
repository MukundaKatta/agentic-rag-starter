"""Tests for the deterministic RuleBasedLLM mock."""

import json

from agentic_rag.llm import RuleBasedLLM


def test_substring_rule_returns_value():
    action = json.dumps({"tool": "search", "args": {"query": "refund policy"}})
    llm = RuleBasedLLM(rules={"refund": action})
    out = llm.complete([{"role": "user", "content": "How do I get a refund?"}])
    assert out == action


def test_default_when_no_rule_matches():
    llm = RuleBasedLLM(default="DEFAULT")
    out = llm.complete([{"role": "user", "content": "completely unrelated"}])
    assert out == "DEFAULT"


def test_first_matching_rule_wins():
    llm = RuleBasedLLM(rules={"shipping": "ship", "ship": "wrong"})
    # 'shipping' is checked first because dicts preserve insertion order.
    out = llm.complete([{"role": "user", "content": "shipping question"}])
    assert out == "ship"


def test_uses_last_user_message():
    llm = RuleBasedLLM(rules={"refund": "R"}, default="D")
    msgs = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "what about a refund?"},
    ]
    assert llm.complete(msgs) == "R"


def test_list_value_consumed_in_order():
    llm = RuleBasedLLM(rules={"go": ["A", "B"]}, default="D")
    msg = [{"role": "user", "content": "go"}]
    assert llm.complete(msg) == "A"
    assert llm.complete(msg) == "B"
    # Exhausted.
    assert llm.complete(msg) == "D"


def test_script_takes_precedence():
    llm = RuleBasedLLM(rules={"x": "X"}, default="D", script=["S1", "S2"])
    msg = [{"role": "user", "content": "x"}]
    assert llm.complete(msg) == "S1"
    assert llm.complete(msg) == "S2"
    # Falls back to rules.
    assert llm.complete(msg) == "X"
