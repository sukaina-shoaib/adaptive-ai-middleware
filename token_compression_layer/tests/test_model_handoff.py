"""Regression tests: no opaque ADT markers reach the model routing service."""
import io
import re
import zipfile
from fastapi.testclient import TestClient
from askly_layer.api import app
from askly_layer.codec import ADTCodec
from askly_layer.service import CompressionService


def test_repetitive_transport_encoded_but_model_input_decoded():
    content = ('## Cloud topic\n\nCloud services provide shared computing resources.\n\n') * 70
    job = CompressionService().compress_text(content)
    assert job.compressed.entries, 'Fixture must trigger shared references'
    assert job.compressed.compact.startswith('ADT1\t')
    assert job.dispatch_payload(mode="canonical")["text"] == content
    assert job.summary()["model_ready_text_tokens"] < job.summary()["original_converted_markdown_tokens"]
    assert 'Expand references using' not in job.model_ready()
    assert '~0~' not in job.model_ready()
    assert job.dispatch_payload()['contains_opaque_adt_references'] is False
    assert ADTCodec.decode(job.compressed.compact) == content


def test_dispatch_endpoint_returns_usable_markdown_without_decoder():
    client=TestClient(app)
    body='# Title\n\n' + ('Very important repeated sentence.\n\n' * 50)
    result=client.post('/v1/compress/text', json={'text':body,'filename':'input.md'})
    assert result.status_code == 200, result.text
    data=result.json()
    routed=client.get('/v1/jobs/'+data['job_id']+'/dispatch')
    assert routed.status_code == 200
    payload=routed.json()
    assert client.get('/v1/jobs/'+data['job_id']+'/dispatch?mode=canonical').json()['text'] == body
    assert payload['text'] == data['model_ready_markdown']
    assert payload['images'] == []
    assert payload['contains_opaque_adt_references'] is False
    assert data['adt_dictionary_used_in_downstream_input'] is False


def test_image_assets_available_as_binary_separately():
    from docx import Document
    from PIL import Image
    pic=io.BytesIO()
    Image.new('RGB',(40,40),'blue').save(pic,format='PNG')
    d=Document(); d.add_paragraph('Instructions stay intact.'); d.add_picture(io.BytesIO(pic.getvalue()))
    doc=io.BytesIO();d.save(doc)
    client=TestClient(app)
    result=client.post('/v1/compress/file',files={'file':('example.docx',doc.getvalue(),'application/vnd.openxmlformats-officedocument.wordprocessingml.document')})
    assert result.status_code==200,result.text
    data=result.json()
    dispatch=client.get('/v1/jobs/'+data['job_id']+'/dispatch').json()
    assert len(dispatch['images'])==1
    asset=dispatch['images'][0]
    assert asset['path'] in dispatch['text']
    image=client.get(asset['url'])
    assert image.status_code==200
    assert len(image.content)==asset['bytes']
    assert client.get('/v1/jobs/'+data['job_id']+'/assets/a/99.png').status_code==404
    with zipfile.ZipFile(io.BytesIO(client.get('/v1/jobs/'+data['job_id']+'/slim-export').content)) as z:
        assert z.read('payload/model_ready.md').decode()==dispatch['text']
        assert z.read('payload/'+asset['path'])==image.content
