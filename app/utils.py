"""Utility helpers for text preprocessing."""

from __future__ import annotations

import re
import unicodedata


def clean_article_text(text: str) -> str:
    """Normalize unicode, collapse whitespace, and strip the text."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t]+", " ", text)          # collapse horizontal whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)        # collapse excessive newlines
    return text.strip()


def truncate_text(text: str, max_chars: int = 12_000) -> str:
    """Truncate text to *max_chars* to stay within LLM token limits.

    The default of 12 000 characters is a safe margin for most models
    when combined with the system prompt.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[...truncated...]"
