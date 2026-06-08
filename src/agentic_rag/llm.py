"""LLM protocol and a deterministic rule-based mock for tests/demos."""

from __future__ import annotations

from typing import Iterable, Protocol, runtime_checkable


Message = dict  # {"role": "system"|"user"|"assistant", "content": str}


@runtime_checkable
class LLM(Protocol):
    """Minimal LLM interface. One method: complete(messages) -> str."""

    def complete(self, messages: list[Message]) -> str:  # pragma: no cover - protocol
        ...


class RuleBasedLLM:
    """Deterministic LLM mock.

    Looks up the *last* user message; returns the value of the first rule
    whose key is a substring of the user message. Otherwise returns the
    configured default response.

    If the value is a list, return the next item in sequence on each call
    (simulating multi-step agent transcripts). The list is consumed; once
    exhausted, the default is returned.
    """

    def __init__(
        self,
        rules: dict[str, str | list[str]] | None = None,
        default: str = '{"tool": "final_answer", "args": {"text": "I do not know.", "citations": []}}',
        script: Iterable[str] | None = None,
    ) -> None:
        self.rules: dict[str, str | list[str]] = dict(rules or {})
        self.default = default
        # Script: a global, ordered queue of responses returned on each call.
        # When set, `script` takes precedence over `rules` and overrides the default
        # ordering until exhausted.
        self._script: list[str] = list(script or [])
        # Per-rule sequences are lists; track per-rule cursor.
        self._cursors: dict[str, int] = {
            k: 0 for k, v in self.rules.items() if isinstance(v, list)
        }

    def _last_user(self, messages: list[Message]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return str(msg.get("content", ""))
        return ""

    def complete(self, messages: list[Message]) -> str:
        if self._script:
            return self._script.pop(0)

        user = self._last_user(messages)
        for key, value in self.rules.items():
            if key in user:
                if isinstance(value, list):
                    cursor = self._cursors.get(key, 0)
                    if cursor < len(value):
                        self._cursors[key] = cursor + 1
                        return value[cursor]
                    # Exhausted -> fall through to default.
                    return self.default
                return value
        return self.default
