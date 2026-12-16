"""AST-aware image target shortening, leaving literal fenced-code blocks unchanged."""
from __future__ import annotations
import re

_IMAGE = re.compile(r'(!\[[^]\n]*\]\()assets/([^\n)]+)(\))')
_FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})')


def shorten_image_links(markdown: str, aliases: dict[str, str]) -> str:
    """Shorten Markdown media targets using verified asset names, not arbitrary text."""
    def replace(match: re.Match) -> str:
        original = match.group(2)
        return match.group(1) + 'assets/' + aliases.get(original, original) + match.group(3)

    fenced: tuple[str, int] | None = None
    output = []
    for line in markdown.splitlines(keepends=True):
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)
            if fenced is None:
                fenced = (marker[0], len(marker))
            elif marker[0] == fenced[0] and len(marker) >= fenced[1]:
                fenced = None
            output.append(line)
        elif fenced:
            output.append(line)
        else:
            output.append(_IMAGE.sub(replace, line))
    return ''.join(output)


def image_link_sources(markdown: str) -> list[str]:
    """Record every image-target occurrence outside fenced code, in source order.

    Important: duplicate image files may share the same compact alias, so a
    simple inverse alias dictionary cannot reconstruct the old paths.
    """
    sources: list[str] = []
    fenced: tuple[str, int] | None = None
    for line in markdown.splitlines(keepends=True):
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)
            if fenced is None:
                fenced = (marker[0], len(marker))
            elif marker[0] == fenced[0] and len(marker) >= fenced[1]:
                fenced = None
        elif not fenced:
            sources.extend(match.group(2) for match in _IMAGE.finditer(line))
    return sources


def restore_image_links(markdown: str, sources: list[str], aliases: dict[str, str]) -> str:
    """Restore original Markdown image paths using a per-occurrence sidecar.

    Validates each short link before replacement. Works when independent source
    images have identical bytes (and thus one shared ZIP asset), when the
    original text already uses a short-looking name, and with fenced examples.
    """
    original_index = 0
    fenced: tuple[str, int] | None = None
    output: list[str] = []
    for line in markdown.splitlines(keepends=True):
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)
            if fenced is None:
                fenced = (marker[0], len(marker))
            elif marker[0] == fenced[0] and len(marker) >= fenced[1]:
                fenced = None
            output.append(line)
            continue
        if fenced:
            output.append(line)
            continue
        def restore(match: re.Match) -> str:
            nonlocal original_index
            if original_index >= len(sources):
                raise ValueError('Extra image reference in compact Markdown')
            original = sources[original_index]
            original_index += 1
            expected = aliases.get(original, original)
            if match.group(2) != expected:
                raise ValueError('Image reference does not match alias manifest')
            return match.group(1) + 'assets/' + original + match.group(3)
        output.append(_IMAGE.sub(restore, line))
    if original_index != len(sources):
        raise ValueError('Missing image reference in compact Markdown')
    return ''.join(output)
