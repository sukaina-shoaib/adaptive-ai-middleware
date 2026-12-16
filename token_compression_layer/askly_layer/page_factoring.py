"""Compatibility entry point for exact page/slide AST and Map factoring."""
from dataclasses import dataclass
from .neural_factoring import factor_semantic_pages

@dataclass(frozen=True)
class FactoredResult:
    text: str
    entries: int
    occurrences: int

def factor_repeated_page_lines(markdown: str, *, min_pages: int = 3) -> FactoredResult:
    result = factor_semantic_pages(markdown, exact_only=True, min_occurrences=min_pages, page_only=True)
    return FactoredResult(result.text, result.groups, result.lines_factored)
