"""Exact Markdown source tree used to find reversible Tree/List/Map candidates.

Source text, including line breaks and code fences, is never rewritten while
building this AST. Candidate factoring is only accepted by the ADT codec after
its byte-for-byte reconstruction check.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import Counter
import re

_HEAD = re.compile(r'^(#{1,6})[ \t]+(.+?)\s*$')
_LIST = re.compile(r'^\s{0,3}(?:[-*+]\s|\d+[.)]\s)')
_FENCE = re.compile(r'^\s{0,3}(`{3,}|~{3,})')

@dataclass
class SyntaxNode:
    kind: str
    text: str = ''
    level: int = 0
    children: list['SyntaxNode'] = field(default_factory=list)

    def flatten(self) -> str:
        return self.text + ''.join(child.flatten() for child in self.children)

class MarkdownAST:
    def __init__(self, markdown: str):
        self.markdown = markdown
        self.root = SyntaxNode('document')
        self.blocks: list[str] = []
        self.section_count = 0
        self.kind_counts: Counter[str] = Counter()
        self._parse()
        if self.root.flatten() != markdown:
            raise AssertionError('Markdown AST cannot reconstruct source exactly')

    def _parse(self):
        lines = self.markdown.splitlines(keepends=True)
        stack: list[tuple[int, SyntaxNode]] = [(0, self.root)]
        fenced: tuple[str, int] | None = None
        block: list[str] = []
        def emit(kind: str, value: str):
            stack[-1][1].children.append(SyntaxNode(kind, value))
            self.blocks.append(value)
            self.kind_counts[kind] += 1
        def flush():
            if block:
                emit('paragraph', ''.join(block))
                block.clear()
        for line in lines:
            marker = _FENCE.match(line)
            if marker:
                char, size = marker.group(1)[0], len(marker.group(1))
                if fenced is None:
                    flush(); fenced = (char, size); block.append(line); continue
                if fenced[0] == char and size >= fenced[1] and not line[marker.end():].strip():
                    block.append(line)
                    emit('code_fence', ''.join(block)); block.clear(); fenced = None
                    continue
            if fenced is not None:
                block.append(line); continue
            heading = _HEAD.match(line)
            if heading:
                flush()
                level = len(heading.group(1))
                while len(stack) > 1 and stack[-1][0] >= level:
                    stack.pop()
                section = SyntaxNode('section', line, level)
                stack[-1][1].children.append(section)
                stack.append((level, section))
                self.blocks.append(line)
                self.kind_counts['section'] += 1
                self.section_count += 1
            elif _LIST.match(line):
                flush(); emit('list_item', line)
            elif line.lstrip().startswith('|') and '|' in line.lstrip()[1:]:
                flush(); emit('table_row', line)
            elif not line.strip():
                block.append(line); flush()
            else:
                block.append(line)
        if fenced is not None:
            emit('code_fence', ''.join(block)); block.clear()
        flush()

    def candidates(self) -> list[str]:
        """Return real source substrings for Tree, List and Map deduplication."""
        counts: Counter[str] = Counter(self.blocks)
        def walk(node: SyntaxNode):
            if node.kind == 'section':
                whole = node.flatten()
                if len(whole) > 25:
                    counts[whole] += 1
            for child in node.children:
                walk(child)
        walk(self.root)
        # Repeated sequences of adjacent leaf nodes are List ADT candidates.
        leaves = []
        def collect(node: SyntaxNode):
            if node.kind in ('list_item', 'table_row', 'paragraph'):
                leaves.append(node)
            for child in node.children: collect(child)
        collect(self.root)
        for span in (2, 3, 4):
            for i in range(max(0, len(leaves)-span+1)):
                seq = leaves[i:i+span]
                if all(n.kind == seq[0].kind for n in seq):
                    counts[''.join(n.text for n in seq)] += 1
        # Only return items occurring at least twice in the actual source.
        return sorted(
            (value for value, n in counts.items() if n >= 2 and len(value) > 20
             and self.markdown.count(value) >= 2),
            key=lambda x: (self.markdown.count(x)-1)*len(x), reverse=True)


@dataclass(frozen=True)
class ProseBlock:
    """Source span of a complete plain-text AST paragraph or simple list item."""
    start: int
    end: int
    literal: str
    text: str
    kind: str
    context: tuple[str, ...]
    place: tuple[str, int] | None


def prose_blocks(markdown: str, *, include_ocr: bool = False, ocr_paragraphs: bool = False) -> list[ProseBlock]:
    """Read CommonMark block/inline AST spans, not individual PDF lines.

    Nested lists, quotes (including OCR), tables, code, HTML, links, images and
    styled inline content are excluded. Simple unordered single-line items
    retain their bullet markers. A soft-wrapped paragraph remains one block.
    """
    from markdown_it import MarkdownIt
    tokens = MarkdownIt('commonmark').enable('table').parse(markdown)
    # markdown-it normalizes CRLF internally, but reports original line numbers.
    lines = re.findall(r'[^\r\n]*(?:\r\n|\r|\n|$)', markdown)
    if lines and not lines[-1]:
        lines.pop()
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    headings: list[tuple[int, str]] = []
    place = None
    found = []
    parents: list[str] = []
    for i, token in enumerate(tokens):
        if token.nesting == -1:
            if parents:
                parents.pop()
            continue
        if token.type == 'heading_open' and token.level == 0:
            title = tokens[i + 1].content.strip()
            level = int(token.tag[1:])
            while headings and headings[-1][0] >= level:
                headings.pop()
            match = re.fullmatch(r'(Page|Slide) ([1-9][0-9]*)', title)
            if match:
                place = (match.group(1), int(match.group(2)))
            else:
                headings.append((level, title))
        if token.type == 'paragraph_open' and token.map:
            inline = tokens[i + 1]
            a, b = token.map
            simple_list = parents == ['bullet_list_open', 'list_item_open'] and b == a + 1
            if (not parents or simple_list) and inline.type == 'inline' and inline.children and all(
                t.type in {'text', 'softbreak'} for t in inline.children
            ):
                raw = ''.join(lines[a:b]).rstrip('\r\n')
                prefix = 0
                if simple_list:
                    marker = re.match(r'^ {0,3}[-*+] +', raw)
                    if not marker:
                        raw = ''
                    else:
                        prefix = marker.end()
                # Structural guards, not linguistic substitution rules.
                literal = raw[prefix:]
                value = ' '.join(inline.content.split())
                if (literal and value and any(c.isalpha() for c in value)
                        and not literal.startswith((' ', '\t'))
                        and not re.search(r'[<>\x00]', literal)):
                    found.append(ProseBlock(offsets[a] + prefix, offsets[a] + len(raw),
                                            literal, value,
                                            'list_item' if simple_list else 'paragraph',
                                            tuple(title for _, title in headings), place))
        if token.nesting == 1:
            parents.append(token.type)
    if include_ocr:
        # Only application-generated OCR quote blocks; preserve quote markers,
        # line positions and warning. Code-like OCR stays untouched.
        for token in tokens:
            if token.type != 'blockquote_open' or not token.map or token.level != 0:
                continue
            a, b = token.map
            header = lines[a].rstrip('\r\n')
            if header != '> OCR transcription (unverified; original image authoritative):':
                continue
            if ocr_paragraphs:
                # Source-mapped sentence spans: join soft OCR wraps for retrieval,
                # but retain exact quote markers in the reversible literal.
                pending = []
                def flush():
                    if not pending:
                        return
                    first, last = pending[0], pending[-1]
                    literal = markdown[offsets[first]+2:offsets[last]+len(lines[last].rstrip('\r\n'))]
                    value = ' '.join(lines[j][2:].strip() for j in pending)
                    found.append(ProseBlock(offsets[first]+2, offsets[first]+2+len(literal), literal,
                                            value, 'ocr_sentence', ('OCR transcription', str(a)), None))
                    pending.clear()
                for j in range(a+1,b):
                    raw = lines[j].rstrip('\r\n')
                    value = raw[2:] if raw.startswith('> ') else ''
                    if not value.strip() or not any(c.isalpha() for c in value) or re.search(r'[<>`\[\]\\]',value):
                        flush()
                        continue
                    pending.append(j)
                    if value.rstrip().endswith(('.', '!', '?')) or len(pending)>=4:
                        flush()
                flush()
                continue
            for i in range(a + 1, b):
                raw = lines[i].rstrip('\r\n')
                if not raw.startswith('> '):
                    continue
                literal = raw[2:]
                if literal.strip() and any(c.isalpha() for c in literal) and not re.search(r'[<>`\[\]\\]', literal):
                    found.append(ProseBlock(offsets[i]+2, offsets[i]+len(raw), literal,
                                            literal, 'ocr_line', ('OCR transcription', str(a)), None))
        found.sort(key=lambda block: block.start)
    return found
