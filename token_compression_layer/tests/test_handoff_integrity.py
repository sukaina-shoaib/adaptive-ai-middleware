"""Integrity is provable; semantic equivalence of downstream LLM answers is not."""
from io import BytesIO
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from askly_layer.api import app
from askly_layer.service import CompressionService
from askly_layer.codec import ADTCodec
from askly_layer.model_reference import decode_shared_text


def test_meaning_critical_literals_survive_roundtrip():
    text = ('## Requirements\nDO NOT delete the source. Preserve 3.14, €125, '
            'SHA-256 and exceptions.\n\n' * 15)
    job = CompressionService().compress_text(text, 'requirements.md')
    info = job.handoff_audit()
    assert info['converted_markdown_exactly_reconstructed']
    assert ADTCodec.decode(job.compressed.compact) == job.markdown.markdown
    assert job.original_markdown == text
    assert 'DO NOT delete the source.' in job.dispatch_payload()['text']
    if job.experimental_reference_result().method == 'experimental_shared_adt':
        assert decode_shared_text(job.experimental_reference_text()) == job.markdown.markdown
    assert not info['model_ready_is_semantically_proven_equivalent']


def test_image_references_and_byte_preservation():
    output=BytesIO()
    Image.new('RGB', (38, 30), 'blue').save(output, 'PNG')
    raw=output.getvalue()
    job=CompressionService().compress_file('picture.png', raw)
    assert job.handoff_audit()['safe_for_model_handoff']
    assert job.dispatch_payload()['images'][0]['mime_type'] == 'image/png'
    from zipfile import ZipFile
    with ZipFile(BytesIO(job.output_zip())) as z:
        assert z.read('original/picture.png') == raw


def test_model_routing_rejects_tampered_alias_mapping():
    output=BytesIO(); Image.new('RGB',(28,28),'white').save(output,'PNG')
    job=CompressionService().compress_file('pic.png',output.getvalue())
    job.asset_aliases['image.png']='missing.png'
    assert not job.handoff_audit()['model_ready_asset_references_resolve']
    with pytest.raises(ValueError,match='Handoff integrity'):
        job.dispatch_payload()


def test_api_exposes_evidence_not_false_semantic_claims():
    client=TestClient(app)
    result=client.post('/v1/compress/text',json={'text':'Keep the deadline and all requested formats.','filename':'memo.md'})
    assert result.status_code == 200
    payload=result.json()
    assert payload['handoff_audit']['safe_for_model_handoff']
    assert payload['handoff_audit']['model_ready_is_semantically_proven_equivalent'] is False
    assert payload['ocr_requested'] is False


def test_ocr_request_does_not_claim_correct_recognition():
    output=BytesIO(); Image.new('RGB',(20,20),'white').save(output,'PNG')
    job=CompressionService().compress_file('ocr.png', output.getvalue(),ocr=True)
    assert job.summary()['ocr_requested'] is True
    assert job.handoff_audit()['ocr_recognition_verified'] is False


def test_source_code_text_unchanged_in_experimental_mode():
    src='def greet(name):\n    return f"Hello {name}" # important\n'
    job=CompressionService().compress_file('safe.py', src.encode())
    assert job.experimental_reference_text() == job.model_ready()
    assert src.strip() in job.model_ready()


def test_pdf_vector_drawings_accompanied_by_text_are_not_lost_from_vision_payload():
    import pymupdf
    pdf=pymupdf.open();page=pdf.new_page(width=230,height=180)
    page.insert_text((20,30),'Text label')
    page.draw_rect(pymupdf.Rect(30,55,190,140), color=(0,0,0), fill=(0.2,0.4,0.7))
    raw=pdf.tobytes();pdf.close()
    job=CompressionService().compress_file('diagram.pdf',raw)
    assert 'Text label' in job.model_ready()
    assert 'assets/' in job.model_ready()
    assert any(asset.path=='pdf/page_1.png' for asset in job.media_assets)
    assert job.handoff_audit()['safe_for_model_handoff']
    assert job.dispatch_payload()['images']
