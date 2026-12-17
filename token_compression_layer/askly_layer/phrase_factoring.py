"""Reversible AST/ADT phrase factoring for directly routed Markdown.

AST determines eligible literal spans; ordered occurrence lists preserve positions;
a map interns repeated text. The glossary and its expansion instruction are counted.
No synonym, stopword deletion, paraphrasing, or fixed phrase dictionary is used.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import re
from itertools import product
from functools import lru_cache
from string import ascii_uppercase
from .tokenizer import TokenCounter

PREFIX = "Shared phrases: read each {marker}number as the exact phrase listed below.\n"
ALPHA_PREFIX = "Shared phrases: read each listed uppercase label as its exact phrase, including every occurrence.\n"
SEPARATOR = "\n\nDocument:\n"
MARKERS = ("@", "§", "%")
# Words are only boundary detection. Preserve characters between them verbatim.
WORD = re.compile(r"[^\W_]+(?:['’’-][^\W_]+)*", re.UNICODE)
# Break at syntax that could create a different Markdown construct or an image ref.
SYNTAX = re.compile(r"[\\`\[\]<>|*_~{}!#=$]+")
LENGTHS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32)

@dataclass(frozen=True)
class PhraseResult:
    text: str
    tokens_before: int
    tokens_after: int
    groups: int = 0
    occurrences: int = 0
    eligible_spans: int = 0
    exact_roundtrip: bool = True
    status: str = "no_net_saving"

def literal_spans(markdown: str) -> list[tuple[int, int]]:
    """Find source-mapped AST text, including OCR quotes and plain table cells.

    Never infer source offsets from normalized text. Skip complex inline objects,
    links, images, code, HTML, and any source slice that cannot be located exactly.
    """
    from markdown_it import MarkdownIt
    tokens = MarkdownIt("commonmark").enable("table").parse(markdown)
    lines = markdown.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    # MarkdownIt recognizes only CR/LF as line breaks; skip odd line separators.
    if len(lines) != len(re.split(r"\r\n|\r|\n", markdown)) - int(markdown.endswith(("\r", "\n"))):
        return []
    spans = []
    def add(a: int, b: int):
        if b <= a:
            return
        # Preserve Markdown punctuation, escaped entities and line delimiters.
        last = a
        for match in SYNTAX.finditer(markdown, a, b):
            if match.start() > last:
                spans.append((last, match.start()))
            last = match.end()
        if last < b:
            spans.append((last, b))
    for token in tokens:
        if token.type == "inline" and token.map and token.children:
            if any(c.type not in {"text", "softbreak", "hardbreak", "em_open", "em_close",
                                  "strong_open", "strong_close"} for c in token.children):
                continue
            a, b = token.map
            if not 0 <= a < b <= len(lines):
                continue
            source_lines = lines[a:b]
            pos = 0
            # Each literal inline content line must match a corresponding source
            # line exactly (list/heading/blockquote markers stay outside spans).
            for part in token.content.split("\n"):
                if not part.strip() or part.strip().startswith("OCR transcription (unverified; original image authoritative)"):
                    continue
                while pos < len(source_lines):
                    line = source_lines[pos]
                    col = line.find(part)
                    row = a + pos
                    pos += 1
                    if col >= 0:
                        if not any(ch in part for ch in ("\x00", "\r", "\n", "\\")):
                            add(offsets[row] + col, offsets[row] + col + len(part))
                        break
        elif token.type == "table_open" and token.map:
            a, b = token.map
            for row in range(a, min(b, len(lines))):
                if row == a + 1:
                    continue  # alignment/separator row
                line = lines[row].rstrip("\r\n")
                # Exclude rich cells: no risk of replacing links, code or HTML.
                if any(c in line for c in ("`", "[", "]", "<", ">", "\\")):
                    continue
                for m in re.finditer(r"[^|]+", line):
                    add(offsets[row] + m.start(), offsets[row] + m.end())
    # Generated OCR quote lines are source-mapped directly, not inferred
    # from Markdown inline normalization. Exclude code-like OCR and warnings.
    from .markdown_ast import prose_blocks
    for block in prose_blocks(markdown, include_ocr=True):
        if block.kind == 'ocr_line':
            add(block.start, block.end)
    # Ordered List ADT of disjoint source intervals.
    result = []
    for a, b in sorted(set(spans)):
        if a < b and (not result or a >= result[-1][1]):
            result.append((a, b))
    return result

def _marker(text: str):
    return next((m for m in MARKERS if not re.search(re.escape(m) + r"\d", text)), None)

def decode_phrases(payload: str) -> str:
    """Expand only our own self-contained glossary, using a single substitution."""
    alpha = payload.startswith(ALPHA_PREFIX)
    marker = next((m for m in MARKERS if payload.startswith(PREFIX.format(marker=m))), None)
    if not marker and not alpha:
        return payload
    head, sep, body = payload.partition(SEPARATOR)
    if not sep:
        raise ValueError("Incomplete phrase glossary")
    dictionary = {}
    for row in head.split("\n")[1:]:
        key, sep, val = row.partition(": ")
        pattern = r"[A-Z]{2,3}" if alpha else re.escape(marker) + r"[1-9]\d*"
        if not sep or not re.fullmatch(pattern, key) or key in dictionary or not val:
            raise ValueError("Invalid phrase definition")
        dictionary[key] = val
    def expand(match):
        key = match.group()
        if key not in dictionary:
            raise ValueError("Unknown phrase reference")
        return dictionary[key]
    pattern = (r"(?<!\w)(?:"+"|".join(map(re.escape, dictionary))+r")(?!\w)"
               if alpha else re.escape(marker) + r"\d+")
    return re.sub(pattern, expand, body)

@lru_cache(maxsize=4)
def _label_pool(tokenizer_name, extended):
    counter=TokenCounter()
    if counter.name!=tokenizer_name:return ()
    sizes=(2,3) if extended else (2,)
    return tuple(label for n in sizes for chars in product(ascii_uppercase,repeat=n)
                 if counter.count(label:=''.join(chars))==1 and counter.count(' '+label)==1)

def factor_phrases(markdown: str, counter: TokenCounter | None = None, *,
                   max_groups: int = 240, max_candidates: int = 6000,
                   max_words: int = 120_000, spans_override=None) -> PhraseResult:
    """Select nonoverlapping repeated spans by estimated gain, then exact BPE.

    Work is bounded by candidate and group budgets. No quadratic pairwise neural
    inference; every replacement is restored and the *complete* payload counted.
    """
    counter = counter or TokenCounter()
    before = counter.count(markdown)
    def fallback(status, n=0):
        return PhraseResult(markdown, before, before, eligible_spans=n, status=status)
    if before < 35:
        return fallback("too_short")
    marker = _marker(markdown)
    if not marker or markdown.startswith(ALPHA_PREFIX) or any(markdown.startswith(PREFIX.format(marker=m)) for m in MARKERS):
        return fallback("marker_collision")
    spans = literal_spans(markdown) if spans_override is None else list(spans_override)
    # Avoid large allocations for adversarial documents. Canonical still routes.
    segments = []
    word_total = 0
    counts = Counter()
    def ngrams(words):
        for i, a in enumerate(words):
            for n in LENGTHS:
                if i+n > len(words):
                    break
                b = words[i+n-1][1]
                if b-a[0] > 360:
                    break
                yield a[0], b
    for a,b in spans:
        words = [(m.start(), m.end()) for m in WORD.finditer(markdown, a, b)]
        word_total += len(words)
        if word_total > max_words:
            return fallback("size_budget", len(spans))
        if len(words) < 2:
            continue
        segments.append(words)
        for start,end in ngrams(words):
            phrase = markdown[start:end]
            # Keep literal intra-line phrases and preserve source whitespace.
            if len(phrase) >= 8 and "\n" not in phrase and "\r" not in phrase:
                counts[phrase] += 1
    ranked = sorted(((p,n) for p,n in counts.items() if n >= 2),
                    key=lambda x: (x[1]-1)*len(x[0]), reverse=True)[:max_candidates]
    # Actual BPE costs for each candidate, including its definition. Estimate
    # boundary effects conservatively, then measure full text after selection.
    viable = {}
    # A short label that tokenizes as ONE token can beat the two-token numeric
    # references for medium-length phrases. Choose dynamically from unused
    # uppercase labels; prioritize a phrase's initials when possible.
    original_words = set(re.findall(r"\b[A-Z]{2,3}\b", markdown))
    free_labels = [label for label in _label_pool(counter.name,max_groups>240)
                   if label not in original_words]
    # Custom test counters may count differently from the configured tokenizer.
    free_labels=[label for label in free_labels if counter.count(label)==1 and counter.count(" "+label)==1]
    free_set = set(free_labels)
    min_ref_cost = 1 if free_labels else counter.count(" "+marker+"100")
    for p,n in ranked:
        cost = min(counter.count(p), counter.count(" "+p))
        gain = n*(cost-min_ref_cost) - counter.count("AA: "+p+"\n")
        if gain > 0:
            viable[p] = (cost, gain)
    if not viable:
        return fallback("no_repeated_profitable_phrase", len(spans))
    occurrences = defaultdict(list)
    for words in segments:
        for a,b in ngrams(words):
            p = markdown[a:b]
            if p in viable:
                occurrences[p].append((a,b))
    best = fallback("no_net_saving", len(spans))
    # Run both compact label styles over the same AST/Map candidate inventory.
    # Compare cost *including* every definition and the expansion instruction.
    for alpha in (False, True):
        if alpha and not free_labels:
            continue
        occupied = bytearray(len(markdown))
        replacements = []
        definitions = []
        used = set()
        snapshots = []
        def render():
            parts = []
            last = 0
            for a,b,key in sorted(replacements):
                parts.extend((markdown[last:a],key))
                last = b
            parts.append(markdown[last:])
            prefix = ALPHA_PREFIX if alpha else PREFIX.format(marker=marker)
            return prefix+"\n".join(k+": "+p for k,p in definitions)+SEPARATOR+"".join(parts)
        # Prefer the highest prospective net token gain (not bytes).
        ref = 1 if alpha else counter.count(" "+marker+"100")
        ranking = sorted(viable, key=lambda p: (
            -(len(occurrences[p])*(viable[p][0]-ref)-counter.count("AA: "+p+"\n")),
            -len(p), p))
        for phrase in ranking:
            if len(definitions) >= max_groups:
                break
            if alpha:
                initials = "".join(m.group()[0].upper() for m in WORD.finditer(phrase))
                key = initials if initials in free_set-used else next((k for k in free_labels if k not in used),None)
                if key is None:
                    break
            else:
                key = marker+str(len(definitions)+1)
            found = []
            last_end = -1
            for a,b in occurrences[phrase]:
                if alpha and ((a and (markdown[a-1].isalnum() or markdown[a-1]=="_")) or
                              (b<len(markdown) and (markdown[b].isalnum() or markdown[b]=="_"))):
                    continue
                if a >= last_end and not any(occupied[a:b]):
                    found.append((a,b)); last_end = b
            if len(found) < 2:
                continue
            cost = viable[phrase][0]
            if len(found)*(cost-counter.count(" "+key)) <= counter.count(key+": "+phrase+"\n"):
                continue
            used.add(key)
            definitions.append((key,phrase))
            for a,b in found:
                occupied[a:b] = b"\x01"*(b-a)
                replacements.append((a,b,key))
            if len(definitions) in (1,4,8,16,32,64,128,192):
                snapshots.append((render(),len(definitions),len(replacements)))
        if definitions:
            snapshots.append((render(),len(definitions),len(replacements)))
        for candidate, groups, hits in snapshots:
            after = counter.count(candidate)
            if after < best.tokens_after and decode_phrases(candidate)==markdown:
                best = PhraseResult(candidate,before,after,groups,hits,len(spans),True,
                                    "exact_phrase_roundtrip_model_interpretation_unverified")
    return best
