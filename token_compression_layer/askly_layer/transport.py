"""Reversible, byte-oriented document transport. Never equate ZIP/gzip bytes with model tokens.

The Tree/Map/List ADT dictionary is evaluated against both direct UTF-8 and
independent gzip of canonical Markdown, so no unsupported compression credit is
assigned to the ADT algorithm. Decoder returns the exact canonical Markdown.
"""
from __future__ import annotations
from dataclasses import dataclass
import gzip
from .codec import ADTCodec

MAGIC = b'ASKLY2\n'

@dataclass(frozen=True)
class TransportResult:
    data: bytes
    method: str
    markdown_gzip_bytes: int
    adt_gzip_bytes: int
    raw_markdown_bytes: int
    verified: bool

    @property
    def reduction_percent(self):
        return round(100 * (self.raw_markdown_bytes - len(self.data)) / self.raw_markdown_bytes, 2) if self.raw_markdown_bytes else 0.0


def encode_transport(original_markdown: str, adt_payload: str) -> TransportResult:
    if ADTCodec.decode(adt_payload) != original_markdown:
        raise ValueError('ADT payload cannot reconstruct Markdown')
    plain = original_markdown.encode('utf-8')
    encoded = adt_payload.encode('utf-8')
    gz_plain = gzip.compress(plain, compresslevel=9, mtime=0)
    gz_adt = gzip.compress(encoded, compresslevel=9, mtime=0)
    # Header selects the correct decoder, with exact verification after writing.
    choices = [(MAGIC + b'P' + gz_plain, 'gzip_markdown'),
               (MAGIC + b'A' + gz_adt, 'gzip_adt_tree_map_list')]
    output, method = min(choices, key=lambda choice: len(choice[0]))
    verified = decode_transport(output) == original_markdown
    if not verified:
        raise AssertionError('Structural transport failed exact reconstruction')
    return TransportResult(output, method, len(gz_plain), len(gz_adt), len(plain), verified)


def decode_transport(data: bytes) -> str:
    if not data.startswith(MAGIC) or len(data) < len(MAGIC) + 2:
        raise ValueError('Unknown or incomplete Askly transport')
    mode = data[len(MAGIC):len(MAGIC)+1]
    if mode not in {b'P', b'A'}:
        raise ValueError('Unknown Askly transport codec')
    raw = gzip.decompress(data[len(MAGIC)+1:]).decode('utf-8')
    return raw if mode == b'P' else ADTCodec.decode(raw)
