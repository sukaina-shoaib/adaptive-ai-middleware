"""Experimental, human-readable ADT/Map reference serialization.

This does not assume a downstream language model follows references reliably.
The original text is the safe default. Exact recovery is verified by our own
parser; actual model comprehension needs independent evaluation.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import re
from .codec import Compression, ADTCodec
from .tokenizer import TokenCounter

PREFIX = 'ASKLY-REFERENCES-V1\n'
SUFFIX = '\n--- DOCUMENT ---\n'

@dataclass(frozen=True)
class SharedTextResult:
    text: str
    method: str
    tokens_before: int
    tokens_after: int
    verified: bool
    entries: int
    reason: str


def decode_shared_text(payload: str) -> str:
    """Recover text exactly, reject malformed/unknown references."""
    if not payload.startswith(PREFIX):
        return payload
    head, sep, body = payload[len(PREFIX):].partition(SUFFIX)
    if not sep:
        raise ValueError('Missing shared-text boundary')
    definitions = []
    for index, line in enumerate(head.splitlines()):
        if not line.startswith(f'[{index+1}]: '):
            raise ValueError('Invalid reference definition order')
        try:
            value = json.loads(line[len(f'[{index+1}]: '):])
        except json.JSONDecodeError as exc:
            raise ValueError('Invalid shared-text JSON') from exc
        if not isinstance(value, str):
            raise ValueError('Shared-text definitions must be strings')
        definitions.append(value)
    # Only replace valid bracket-number tokens. Repeated occurrences of references
    # in original text are guarded against before encoding.
    pattern = re.compile(r'\[([1-9][0-9]*)\]')
    def replace(match):
        n = int(match.group(1))
        if n > len(definitions):
            raise ValueError('Unknown shared-text reference')
        return definitions[n-1]
    return pattern.sub(replace, body)


def make_shared_text(compressed: Compression, safe_text: str, counter: TokenCounter | None = None) -> SharedTextResult:
    """Choose readable dictionary only if it saves *total* measured tokens.

    Validation uses the same exact Markdown as the compressed transport.
    Skip for content that already includes bracket-number references; otherwise
    literals such as [1] could be confused with dictionary markers.
    """
    counter = counter or TokenCounter()
    cost = counter.count(safe_text)
    # The ADT codec is a reversible storage format, not a code rewriter.
    # Never put opaque references into fenced code (including Python f-strings,
    # JavaScript templates, comments, CSS, SQL, JSON examples, or Markdown tables
    # represented as fenced text). Such a view could confuse a downstream LLM.
    # The lossless structural transport still runs independently.
    if re.search(r'(?m)^\s*(`{3,}|~{3,})', safe_text):
        return SharedTextResult(safe_text, 'safe_fallback', cost, cost, True, 0,
                                'code or literal fenced block: references disabled for semantic safety')
    if not compressed.entries or not compressed.compact.startswith('ADT1\t'):
        return SharedTextResult(safe_text, 'safe_fallback', cost, cost, True, 0, 'no repeated AST/ADT content to factor')
    head, _, body = compressed.compact.partition('\n')
    _, delim, raw_entries = head.split('\t', 2)
    entries = json.loads(raw_entries)
    if re.search(r'\[[1-9][0-9]*\]', compressed.baseline):
        return SharedTextResult(safe_text, 'safe_fallback', cost, cost, True, 0, 'reference markers already present in source')
    if PREFIX in compressed.baseline or SUFFIX in compressed.baseline:
        return SharedTextResult(safe_text, 'safe_fallback', cost, cost, True, 0, 'reserved reference boundary already present')
    # convert only markers emitted by the verified ADT codec
    pattern = re.compile(re.escape(delim) + r'([0-9]+)' + re.escape(delim))
    model_body = pattern.sub(lambda match: '[' + str(int(match.group(1))+1) + ']', body)
    definitions = '\n'.join(f'[{i+1}]: '+json.dumps(value,ensure_ascii=False) for i,value in enumerate(entries))
    candidate = PREFIX + definitions + SUFFIX + model_body
    try:
        verified = (ADTCodec.decode(compressed.compact) == compressed.baseline
                    and decode_shared_text(candidate) == compressed.baseline)
    except (ValueError, TypeError):
        verified = False
    if not verified:
        return SharedTextResult(safe_text, 'safe_fallback', cost, cost, False, 0, 'validation failed')
    new_cost = counter.count(candidate)
    if new_cost >= cost:
        return SharedTextResult(safe_text, 'safe_fallback', cost, cost, True, 0, 'references would not save model input tokens')
    return SharedTextResult(candidate, 'experimental_shared_adt', cost, new_cost, True, len(entries),
                            'reference expansion is deterministic, but LLM comprehension is unverified')
