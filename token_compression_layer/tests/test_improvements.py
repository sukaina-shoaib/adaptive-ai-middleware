"""Regression checks for the improved dynamic codec and transport output."""
import gzip
import io
import zipfile
from askly_layer.codec import ADTCodec
from askly_layer.service import CompressionService


def test_dynamic_n_granularity_compression():
    text='\n'.join(f'## Section {i}\nCloud platforms enable rapid deployment and configuration of services. Extra detail {i}.' for i in range(40))
    result=ADTCodec().compress(text)
    assert ADTCodec.decode(result.compact)==text
    assert result.tokens_after<result.tokens_before
    assert result.method=='adt1_tree_map_list'


def test_fenced_code_is_exact_after_roundtrip():
    src='```python\nprint("hello")\n```\n\n'
    result=ADTCodec().compress(src*30)
    assert ADTCodec.decode(result.compact)==src*30


def test_model_ready_measured_separately_from_compact():
    service=CompressionService()
    job=service.compress_text('## Intro\n\nCloud systems are reliable.\n\n'*40)
    stats=job.summary()
    assert stats['model_ready_text_tokens']<=job.compressed.tokens_before
    assert stats['model_ready_token_reduction_percent']>=0
    with zipfile.ZipFile(io.BytesIO(job.output_zip())) as archive:
        payload=archive.read('payload/compact.adt.gz')
        assert gzip.decompress(payload).decode('utf-8')==job.compressed.compact
        assert archive.read('original/input.md')==('## Intro\n\nCloud systems are reliable.\n\n'*40).encode()


def test_marker_collision():
    text='~0~ @0@ %0% §0§ followed by repeated text in the document.\n'*20
    result=ADTCodec().compress(text)
    assert ADTCodec.decode(result.compact)==text
