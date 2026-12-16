from askly_layer.codec import ADTCodec
from askly_layer.model_reference import make_shared_text, decode_shared_text, PREFIX
from askly_layer.service import CompressionService
from fastapi.testclient import TestClient
from askly_layer.api import app
import pytest


def test_reference_dictionary_lossless_and_non_worse():
    text = ('## Risk details\nThe original evidence must be retained exactly without modification.\n\n'
            'The original evidence must be retained exactly without modification.\n') * 30
    compressed=ADTCodec().compress(text)
    result=make_shared_text(compressed, text)
    assert result.verified
    assert result.tokens_after <= result.tokens_before
    assert decode_shared_text(result.text) == text
    if result.method == 'experimental_shared_adt':
        assert result.text.startswith(PREFIX)
        assert result.entries >= 1


def test_unique_document_falls_back():
    text='This unique technical statement has no repeated material.\n'
    result=make_shared_text(ADTCodec().compress(text),text)
    assert result.text==text
    assert result.method=='safe_fallback'


def test_existing_bracket_markers_fall_back():
    text=('Section [1]: repeated descriptions of complete archive data.\n' * 15)
    result=make_shared_text(ADTCodec().compress(text),text)
    assert result.method=='safe_fallback'
    assert result.text == text


def test_invalid_reference_throws():
    with pytest.raises(ValueError):
        decode_shared_text(PREFIX+'[1]: "yes"\n--- DOCUMENT ---\n[2]')


def test_reference_endpoint_and_safe_default():
    client=TestClient(app)
    text='## Inspection\n'+('All relevant control evidence must be preserved.\n'*45)
    response=client.post('/v1/compress/text',json={'text':text,'filename':'input.md'})
    assert response.status_code==200, response.text
    job=response.json()['job_id']
    safe=client.get(f'/v1/jobs/{job}/dispatch').json()
    experimental=client.get(f'/v1/jobs/{job}/dispatch?mode=references').json()
    assert safe['mode']=='safe'
    assert not safe['experimental_shared_references']
    assert experimental['mode']=='references'
    assert experimental['reference_semantics_not_model_validated']
    assert decode_shared_text(experimental['text']) == text
    downloaded=client.get(f'/v1/jobs/{job}/model-references')
    assert downloaded.status_code==200
    assert downloaded.text==experimental['text']
    assert experimental['estimated_or_exact_text_tokens'] <= len(__import__('tiktoken').get_encoding('cl100k_base').encode(text))
