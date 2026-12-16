"""Conservative, model-free Markdown AST presentation optimizer.

The exact ADT transport remains canonical. These candidates are alternative
readable presentations. None remove content-bearing words or numeric values.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
from .tokenizer import TokenCounter
from .ast_optimizer import optimize_generated_image_nodes

_FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')
_HEAD = re.compile(r'^(#{1,6})[ \t]+([^\n]+?)[ \t]*$')
_PIPE = re.compile(r'^\s*\|.*\|\s*$')


def _transform(source: str, *, blanks: bool = False, headings: bool = False,
               tables: bool = False, text_fences: bool = False) -> str:
    result = []
    active = None
    blank_seen = False
    in_table = False
    for line in source.splitlines(keepends=True):
        base = line.rstrip('\r\n')
        ending = line[len(base):]
        marker = _FENCE.match(base)
        if marker:
            char, size = marker.group(1)[0], len(marker.group(1))
            if active is None:
                active = (char, size)
                if text_fences and marker.group(2).strip() == 'text':
                    base = base[:marker.start(2)]
            elif char == active[0] and size >= active[1] and not marker.group(2).strip():
                active = None
            result.append(base + ending)
            blank_seen = False
            in_table = False
            continue
        if active is not None:
            result.append(line)
            blank_seen = False
            continue
        if not base.strip():
            in_table = False
            if blanks and blank_seen:
                continue
            blank_seen = True
            result.append(ending if blanks else line)
            continue
        blank_seen = False
        if headings:
            h = _HEAD.fullmatch(base)
            if h:
                title = h.group(2).strip()
                # Only use headings with plain literal content: never rewrite
                # markup, IDs, URLs, code, punctuation-sensitive headings.
                if (3 <= len(title) <= 65 and title[-1] not in '.:!?'
                    and not re.search(r'[`*_~\[\]<>|\\]', title)):
                    base = title + ':'
        if tables and _PIPE.match(base):
            # Only spaces directly next to cell boundaries are presentation;
            # cell contents and pipes keep their exact order. Never touch
            # code fences or non-table lines.
            base = re.sub(r'\s*\|\s*', '|', base.strip())
            in_table = True
        else:
            in_table = False
        result.append(base + ending)
    return ''.join(result)


@dataclass(frozen=True)
class ReadableResult:
    text: str
    method: str
    tokens_before: int
    tokens_after: int
    exact: bool
    tokenizer: str
    candidates_checked: int


def optimize_model_markdown(markdown: str, counter: TokenCounter | None = None) -> ReadableResult:
    counter = counter or TokenCounter()
    shorter_images, _ = optimize_generated_image_nodes(markdown)
    best = markdown
    best_method = 'original_markdown'
    best_cost = (counter.count(best), len(best.encode('utf-8')))
    checked = 0
    # Optimize only presentation grammar, not the user's instructions.
    for img in (markdown, shorter_images):
        for blanks in (False, True):
            for headings in (False, True):
                for tables in (False, True):
                    for text_fences in (False, True):
                        candidate = _transform(img, blanks=blanks, headings=headings,
                                               tables=tables, text_fences=text_fences)
                        checked += 1
                        cost = (counter.count(candidate), len(candidate.encode('utf-8')))
                        if cost < best_cost:
                            best, best_cost = candidate, cost
                            used = []
                            if img != markdown: used.append('image_ast')
                            if blanks: used.append('blank_list')
                            if headings: used.append('heading_tree')
                            if tables: used.append('table_list')
                            if text_fences: used.append('text_fence_ast')
                            best_method = '+'.join(used) or 'original_markdown'
    return ReadableResult(best, best_method, counter.count(markdown), best_cost[0],
                          counter.exact, counter.name, checked)
