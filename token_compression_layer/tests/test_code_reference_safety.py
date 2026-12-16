"""Never feed token-saving references inside program code to AI models."""
from askly_layer.service import CompressionService
from askly_layer.codec import ADTCodec
from askly_layer.model_reference import make_shared_text
from askly_layer.extractors import DocumentExtractor
import pytest

@pytest.mark.parametrize('extension,source', [
    ('py', 'def run():\n    print(f"Position: {value} and status: {value}")\n'),
    ('js', 'const data = `item ${id}`; // keep comments\n'),
    ('cpp', '#include <string>\n// keep this\nint main(){ return 0; }\n'),
    ('sql', "SELECT 'IMPORTANT' FROM records;\n"),
    ('html', '<script>const message = "Important";</script>'),
])
def test_code_references_always_fallback(extension, source):
    job = CompressionService().compress_file('source.'+extension, source.encode())
    assert job.experimental_reference_text() == job.model_ready()
    assert not job.dispatch_payload(mode='references')['experimental_shared_references']
    assert source.strip() in job.dispatch_payload(mode='references')['text']
    assert ADTCodec.decode(job.compressed.compact) == job.markdown.markdown

def test_repeated_fstring_code_never_gets_references():
    text = '```py\n' + ('print(f"coordinates: {v[\'input_positions\']} -> {v[\'representative_positions\']}")\n' * 35) + '```\n'
    result = make_shared_text(ADTCodec().compress(text), text)
    assert result.method == 'safe_fallback'
    assert result.text == text

def test_repetitive_prose_can_still_get_references():
    text = '## Background\n' + ('Keep repeated evidence and instructions.\n'*50)
    result = make_shared_text(ADTCodec().compress(text), text)
    assert result.tokens_after <= result.tokens_before
    assert result.verified

def test_ocr_warning_only_if_requested():
    from PIL import Image
    from io import BytesIO
    buf=BytesIO();Image.new('RGB',(12,12),'white').save(buf,format='PNG')
    a=DocumentExtractor(ocr=False).extract('image.png',buf.getvalue())
    assert not any('OCR requested but not available' in w for w in a.warnings)
