"""Model-input Markdown AST optimizations with an exact canonical backup.

Only generic application-generated image alt text is removed; user-authored
alt text, fences, technical content and values are unchanged. This is a
structural image-node optimization, not semantic text compression.
"""
from __future__ import annotations
import re

IMAGE = re.compile(r'!\[Embedded image\]\((assets/[^)\n]+)\)')
FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})')


def optimize_generated_image_nodes(markdown: str) -> tuple[str, int]:
    """Use Markdown empty-alt image syntax for generated, generic image labels.

    This transformation is for the model-ready *view*, never the canonical
    reversible ADT source. The included images are not changed or omitted.
    """
    output = []
    fenced = None
    replacements = 0
    for line in markdown.splitlines(keepends=True):
        m = FENCE.match(line)
        if m:
            marker = m.group(1)
            if fenced is None:
                fenced = (marker[0], len(marker))
            elif marker[0] == fenced[0] and len(marker) >= fenced[1]:
                fenced = None
            output.append(line)
            continue
        if fenced:
            output.append(line)
        else:
            line, hits = IMAGE.subn(r'![](\1)', line)
            replacements += hits
            output.append(line)
    return ''.join(output), replacements
