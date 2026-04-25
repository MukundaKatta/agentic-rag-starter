"""CLI smoke test: write tiny md files, run main, assert output."""

import json
import sys

import pytest

from agentic_rag.cli import main


def _write_corpus(tmp_path):
    a = tmp_path / "refunds.md"
    a.write_text(
        "# Refunds\n\nRefunds are issued within 30 days of purchase. "
        "Contact support to request a refund.\n",
        encoding="utf-8",
    )
    b = tmp_path / "shipping.md"
    b.write_text(
        "# Shipping\n\nWe ship worldwide. Priority shipping is available.\n",
        encoding="utf-8",
    )
    return a, b


def test_cli_ask_text_output(tmp_path, capsys, monkeypatch):
    a, b = _write_corpus(tmp_path)
    argv = ["arag", "ask", "How do refunds work?", str(a), str(b)]
    monkeypatch.setattr(sys, "argv", argv)

    rc = main()

    out = capsys.readouterr().out
    assert rc == 0
    assert "Answer:" in out
    # Non-empty body line below "Answer:".
    body = out.split("Answer:", 1)[1].strip()
    assert body, "expected a non-empty answer body"


def test_cli_ask_json_output(tmp_path, capsys, monkeypatch):
    a, b = _write_corpus(tmp_path)
    argv = ["arag", "ask", "How do refunds work?", str(a), str(b), "--json"]
    monkeypatch.setattr(sys, "argv", argv)

    rc = main()
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert "answer" in payload
    assert isinstance(payload.get("trace"), list)
    assert isinstance(payload.get("citations"), list)


def test_cli_glob(tmp_path, capsys, monkeypatch):
    _write_corpus(tmp_path)
    argv = ["arag", "ask", "shipping", str(tmp_path / "*.md")]
    monkeypatch.setattr(sys, "argv", argv)

    rc = main()
    out = capsys.readouterr().out
    assert rc == 0
    assert "Answer:" in out


def test_cli_no_documents(tmp_path, capsys, monkeypatch):
    argv = ["arag", "ask", "anything", str(tmp_path / "missing.md")]
    monkeypatch.setattr(sys, "argv", argv)

    rc = main()
    err = capsys.readouterr().err
    assert rc == 1
    assert "No documents" in err


def test_cli_llm_none_runs_retrieve_only(tmp_path, capsys, monkeypatch):
    a, _ = _write_corpus(tmp_path)
    argv = ["arag", "ask", "refunds", str(a), "--llm", "none"]
    monkeypatch.setattr(sys, "argv", argv)

    rc = main()
    out = capsys.readouterr().out
    assert rc == 0
    assert "Refunds" in out or "Answer:" in out


@pytest.fixture(autouse=True)
def _isolate_argv(monkeypatch):
    # Prevent leakage between tests if someone forgets to override sys.argv.
    yield
