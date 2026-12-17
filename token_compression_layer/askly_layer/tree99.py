"""Source-mapped hierarchical AST for pasted text and Markdown."""
from dataclasses import dataclass, field
from collections import Counter
import re

# These patterns describe document layout, not vocabulary or phrase replacements.
SPACED_HEADING = re.compile(r"[A-Z](?:[ \t]+[A-Z]){4,}")
BULLET = re.compile(r"^[ \t]*(?:[-*+•–—]|\d+[.)])[ \t]+")
FIELD = re.compile(r"^[^:\n]{1,40}:[ \t]+")
FENCE = re.compile(r"^[ \t]*([`~])\1{2,}")
UNSAFE = re.compile(r'[`<>\[\]{}|\\/@=]|\x00')
WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)

@dataclass
class Node:
    kind: str
    start: int
    end: int
    children: list = field(default_factory=list)

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


class StructuralAST:
    """Document -> sections -> blocks -> sentences -> word leaves."""

    def __init__(self, text):
        self.text = text
        self.root = Node("document", 0, len(text))
        self.sections = []
        section = self.new_section(0)
        current = None
        position = 0
        fence = None
        for line in text.splitlines(keepends=True):
            end = position + len(line)
            value = line.rstrip("\r\n")
            stripped = value.strip()
            marker = FENCE.match(value)
            if fence or marker:
                if fence is None:
                    fence = marker.group(1)
                elif marker and marker.group(1) == fence:
                    fence = None
                kind = "protected"
            elif not stripped:
                kind = "blank"
            elif UNSAFE.search(stripped) or stripped.startswith(">") or value.startswith(("    ", "\t")):
                kind = "protected"
            elif self.is_heading(stripped):
                kind = "heading"
            elif BULLET.match(value):
                kind = "bullet"
            elif FIELD.match(stripped):
                kind = "field"
            else:
                kind = "paragraph"
            if kind == "heading":
                if section.children:
                    section.end = position
                    section = self.new_section(position)
                current = None
            # A wrapped bullet/paragraph remains one logical block; retain raw
            # line endings and only split at visible structural boundaries.
            if kind == "paragraph" and current and current.kind in ("paragraph", "bullet"):
                current.end = end
            else:
                current = Node(kind, position, end)
                section.children.append(current)
            section.end = end
            position = end
            if kind in ("blank","protected","heading","field"):
                current = None
        for block in self.blocks():
            self.add_sentences(block)
        # Every source character belongs to exactly one ordered block.
        assert "".join(text[b.start:b.end] for b in self.blocks()) == text

    def new_section(self, start):
        section = Node("section", start, start)
        self.root.children.append(section)
        self.sections.append(section)
        return section

    @staticmethod
    def is_heading(text):
        if re.fullmatch(r"#{1,6}\s+.+", text) or SPACED_HEADING.fullmatch(text):
            return True
        words = text.split()
        if not 1 <= len(words) <= 8 or not all(re.fullmatch(r"[^\W\d_]+(?:-[^\W\d_]+)*", w) for w in words):
            return False
        # Short capitalized titles and all-caps labels; no known section names.
        return all(w[0].isupper() for w in words) or (len(words)>=2 and sum(w[0].isupper() for w in words)/len(words)>=.8)

    def blocks(self):
        return [b for s in self.sections for b in s.children]

    def add_sentences(self, block):
        if block.kind not in ("paragraph", "bullet"):
            return
        raw = self.text[block.start:block.end]
        prefix = BULLET.match(raw) if block.kind == "bullet" else None
        start = prefix.end() if prefix else 0
        boundaries = [start]
        for match in re.finditer(r"[.!?](?=\s+[^\W\d_])", raw[start:]):
            end = start + match.end()
            tail = raw[end:].lstrip()
            previous = re.search(r"[^\W\d_]+$", raw[:end-1])
            if not tail or not tail[0].isupper():
                continue
            if raw[end-1]=="." and previous and len(previous.group())<=2:
                continue  # protect abbreviations
            boundaries.append(end)
        boundaries.append(len(raw))
        for a,b in zip(boundaries,boundaries[1:]):
            literal = raw[a:b]
            if not literal.strip():
                continue
            offset = block.start + a + len(literal)-len(literal.lstrip())
            value = literal.strip()
            sentence = Node("sentence" if value.endswith((".","!","?")) else "fragment", offset, offset+len(value))
            sentence.children = [Node("word",offset+m.start(),offset+m.end()) for m in WORD.finditer(value)]
            block.children.append(sentence)

    def statistics(self):
        kinds = Counter(node.kind for node in self.root.walk())
        return dict(ast_nodes=sum(kinds.values()), ast_sections=kinds["section"],
                    ast_blocks=len(self.blocks()), ast_sentences=kinds["sentence"],
                    ast_words=kinds["word"], ast_kinds=dict(kinds))

    def structural_literal_spans(self):
        """Exact source-mapped line spans for reversible phrase interning."""
        spans = []
        for block in self.blocks():
            if block.kind not in ("paragraph","bullet","field"):
                continue
            pos = block.start
            for line in self.text[block.start:block.end].splitlines(keepends=True):
                raw = line.rstrip("\r\n")
                if raw.strip() and not UNSAFE.search(raw):
                    prefix = BULLET.match(raw) or (FIELD.match(raw) if block.kind == "field" else None)
                    a = prefix.end() if prefix else 0
                    # Do not intern across Markdown metacharacters or formatting.
                    cursor=a
                    for marker in re.finditer(r"[*_~#!$]+", raw[a:]):
                        left=a+marker.start()
                        if left>cursor:
                            spans.append((pos+cursor,pos+left))
                        cursor=a+marker.end()
                    if cursor<len(raw):
                        spans.append((pos+cursor,pos+len(raw)))
                pos += len(line)
        return spans

    def normalize_headings(self):
        """Remove typographic letter spacing only on isolated all-cap headings."""
        result = self.text
        changes = []
        for block in self.blocks():
            if block.kind != "heading":
                continue
            raw = self.text[block.start:block.end]
            stripped = raw.rstrip("\r\n")
            if SPACED_HEADING.fullmatch(stripped):
                changes.append((block.start, block.start+len(stripped), re.sub(r"[ \t]+","",stripped)))
        for a,b,value in reversed(changes):
            result = result[:a]+value+result[b:]
        return result,len(changes)

    def literal_spans(self):
        """Merge disjoint literal AST spans with Markdown/OCR spans."""
        from .phrase_factoring import literal_spans as markdown_spans
        candidates = self.structural_literal_spans()
        try:
            candidates.extend(markdown_spans(self.text))
        except ImportError:
            pass  # plain structural spans remain available
        # OCR transcription is generated as quoted lines. Map the literal part
        # without touching the quote marker, uncertainty notice, or code.
        active = False
        pos = 0
        for line in self.text.splitlines(keepends=True):
            raw = line.rstrip("\r\n")
            if raw.startswith("> OCR transcription ("):
                active = True
            elif active and raw.startswith("> "):
                body = raw[2:]
                if body.strip() and not UNSAFE.search(body) and not body.startswith(("    ", "\t")):
                    candidates.append((pos+2,pos+len(raw)))
            elif not raw.startswith(">"):
                active = False
            pos += len(line)
        result = []
        # Do not merge across markup or line boundaries. Prefer the wider
        # already validated source span when the parsers overlap.
        for a,b in sorted(set(candidates),key=lambda x:(x[0],-x[1])):
            if a<b and (not result or a>=result[-1][1]):
                result.append((a,b))
        return result
