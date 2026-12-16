import gzip
import io
import zipfile
from fastapi.testclient import TestClient
from askly_layer.codec import ADTCodec
from askly_layer.transport import encode_transport, decode_transport
from askly_layer.service import CompressionService
from askly_layer.api import app


def test_unique_long_text_roundtrip():
    text = ('# Overview\n\n' + 'A typical paragraph covers IIS, security, and networking.\n\n') * 70
    compressed = ADTCodec().compress(text)
    result = encode_transport(text, compressed.compact)
    assert result.verified and decode_transport(result.data) == text
    assert len(result.data) < len(text.encode())
    assert result.method in ('gzip_markdown', 'gzip_adt_tree_map_list')


def test_empty_roundtrip():
    result = encode_transport('', '')
    assert result.verified and decode_transport(result.data) == ''


def test_invalid_transport():
    import pytest
    with pytest.raises(ValueError): decode_transport(b'invalid')


def test_transport_vs_gzip_accounting():
    text = '# Example\n\n'+('A long unique paragraph about network services.\n'*70)
    compact = ADTCodec().compress(text)
    result = encode_transport(text, compact.compact)
    assert len(result.data) == min(result.markdown_gzip_bytes, result.adt_gzip_bytes) + len(b'ASKLY2\n') + 1


def test_api_transport_export_roundtrip():
    c=TestClient(app)
    result=c.post('/v1/compress/text',json={'text': '# Summary\n\nThe network runs IIS.\n','filename':'test.md'})
    assert result.status_code == 200
    j=result.json()
    data=c.get('/v1/jobs/'+j['job_id']+'/structural-transport')
    assert data.status_code==200
    assert decode_transport(data.content)=='# Summary\n\nThe network runs IIS.\n'
    exported=c.get('/v1/jobs/'+j['job_id']+'/slim-export')
    with zipfile.ZipFile(io.BytesIO(exported.content)) as z:
        assert decode_transport(z.read('payload/structural_transport.askly'))=='# Summary\n\nThe network runs IIS.\n'
