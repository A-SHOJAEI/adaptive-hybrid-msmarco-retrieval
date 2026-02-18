"""Text tokenization utilities for BM25."""
from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Simple whitespace + alphanumeric tokenizer for BM25."""
    return TOKEN_RE.findall(text.lower())
