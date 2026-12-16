"""Simple AST/ADT node types. Tree handles hierarchy; List order; Map content interning."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any

@dataclass
class DocumentNode:
    node_id: str
    kind: str
    title: str = ""
    text: str = ""
    page: int | None = None
    slide: int | None = None
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    children: list["DocumentNode"] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass
class DocumentTree:
    document_id: str
    filename: str
    root: DocumentNode
    sha256: str
    warnings: list[str] = field(default_factory=list)
    assets: list[dict[str, Any]] = field(default_factory=list)

    def ordered_nodes(self) -> list[DocumentNode]:
        result: list[DocumentNode] = []
        def visit(node: DocumentNode) -> None:
            result.append(node)
            for child in node.children:
                visit(child)
        visit(self.root)
        return result

@dataclass
class ContextChunk:
    node_id: str
    title: str
    text: str
    source: str
    page: int | None
    slide: int | None
    kind: str
    parent_titles: list[str] = field(default_factory=list)
    score: float = 0.0

    def citation(self) -> str:
        place = f"p.{self.page}" if self.page is not None else (f"slide {self.slide}" if self.slide is not None else self.node_id)
        return f"{self.source} | {place} | {self.node_id}"
