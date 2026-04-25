"""Document loader. Supports plain files and glob patterns. Stdlib only."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Iterable


@dataclass
class Document:
    """A loaded source document."""

    id: str
    source: str
    text: str


def _expand_paths(paths: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        # If path contains a glob meta, expand; otherwise treat as literal.
        if any(ch in p for ch in "*?[]"):
            matches = sorted(glob.glob(p, recursive=True))
            out.extend(matches)
        else:
            out.append(p)
    # Stable de-dup while preserving order.
    seen: set[str] = set()
    uniq: list[str] = []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def load_documents(paths: Iterable[str]) -> list[Document]:
    """Load documents from the given paths (with glob support).

    Each file becomes one Document. Non-existent paths are silently skipped.
    """
    docs: list[Document] = []
    for path in _expand_paths(paths):
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        doc_id = os.path.basename(path)
        docs.append(Document(id=doc_id, source=path, text=text))
    return docs
