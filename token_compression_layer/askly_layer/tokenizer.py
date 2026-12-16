"""Token counts. Never mislabel estimates as exact BPE."""
from __future__ import annotations
import re

class TokenCounter:
    def __init__(self) -> None:
        try:
            import tiktoken
            self._enc = tiktoken.get_encoding("cl100k_base")
            self.name = "cl100k_base"
            self.exact = True
        except (ImportError, OSError, ValueError):
            self._enc = None
            self.name = "word_punctuation_estimate"
            self.exact = False

    def count(self, text: str) -> int:
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        return len(re.findall(r"\w+|[^\w\s]", text, re.UNICODE))

    def trim(self, text: str, limit: int) -> str:
        if limit <= 0:
            return ""
        if self._enc is not None:
            tokens = self._enc.encode(text, disallowed_special=())
            return self._enc.decode(tokens[:limit])
        # Conservative fallback: never claim exact budget with an estimate.
        words = list(re.finditer(r"\w+|[^\w\s]", text, re.UNICODE))
        return text[:words[min(limit, len(words))-1].end()] if words else ""
