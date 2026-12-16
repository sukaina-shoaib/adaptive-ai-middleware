"""One-go regression suite: formats, preservation, API contract, OCR fallback."""
import io
import json
import zipfile
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from askly_layer.source_tree import CodeStructure
from askly_layer.service import CompressionService
from askly_layer.codec import ADTCodec
from askly_layer.api import app

@pytest.mark.parametrize('name,text',[
    ('script.py','def hello():\n    return 3\n'),
    ('client.js','const result = (a)=>a+1;\n'),
    ('component.tsx','export const App = () => <main>Hello</main>;'),
    ('main.cpp','#include <iostream>\nint main() { return 0; }'),
    ('main.rs','fn main() { println!("hello"); }'),
    ('service.go','package main\nfunc main() {}'),
    ('query.sql','SELECT * FROM records WHERE status = 1;'),
    ('component.vue','<template><div>Hi</div></template>'),
    ('script.php','<?php echo "hello"; ?>'),
    ('page.html','<h1>Hello</h1>'),
    ('script.ps1','Write-Output "Hello"'),
])
def test_code_languages_preserve_source_and_api(name,text):
    job=CompressionService().compress_file(name,text.encode())
    assert text.strip() in job.model_ready()
    assert job.summary()['exact_markdown_reconstruction_verified']
    assert ADTCodec.decode(job.compressed.compact)==job.markdown.markdown
    assert job.summary()['source_code_structure'][0]['source_exact_reconstruction']
    assert job.summary()['source_code_structure'][0]['rewrite_performed'] is False
    assert job.dispatch_payload()['text']==job.model_ready()

@pytest.mark.parametrize('ext,fmt',[
    ('png','PNG'),('jpg','JPEG'),('jpeg','JPEG'),('webp','WEBP'),
    ('gif','GIF'),('bmp','BMP'),('tif','TIFF'),('tiff','TIFF'),('ico','ICO'),
])
def test_raster_image_asset_and_dispatch(ext,fmt):
    buf=io.BytesIO()
    Image.new('RGB',(30,30),'white').save(buf,format=fmt)
    job=CompressionService().compress_file('sample.'+ext,buf.getvalue())
    assert job.summary()['exact_markdown_reconstruction_verified']
    assert len(job.media_assets)==1
    result=job.dispatch_payload(include_image_data=True)
    assert result['images'][0]['base64_data']
    assert result['image_token_cost_included'] is False
    with zipfile.ZipFile(io.BytesIO(job.output_zip())) as z:
        assert z.read('original/sample.'+ext)==buf.getvalue()


def test_svg_vector_text_and_asset_roundtrip():
    svg=b'<svg xmlns="http://www.w3.org/2000/svg"><text x="1" y="12">An important note</text></svg>'
    job=CompressionService().compress_file('diagram.svg',svg)
    assert 'An important note' in job.model_ready()
    assert 'image.svg' in job.model_ready()
    assert job.summary()['exact_markdown_reconstruction_verified']
    assert job.media_assets[0].optimized==svg
    with zipfile.ZipFile(io.BytesIO(job.output_zip())) as z:
        assert z.read('original/diagram.svg')==svg


def test_notebook_cells_in_order():
    notebook={'cells':[{'cell_type':'markdown','source':['# Intro']},
                       {'cell_type':'code','source':['print(1)\n']}],
              'metadata':{},'nbformat':4,'nbformat_minor':5}
    src=json.dumps(notebook).encode()
    job=CompressionService().compress_file('example.ipynb',src)
    assert job.model_ready().index('Intro') < job.model_ready().index('print(1)')
    assert job.summary()['exact_markdown_reconstruction_verified']


def test_api_dispatch_contains_vision_assets():
    buf=io.BytesIO(); Image.new('RGB',(20,20),'white').save(buf,format='PNG')
    client=TestClient(app)
    r=client.post('/v1/compress/file',files={'file':('upload.png',buf.getvalue(),'image/png')})
    assert r.status_code==200,r.text
    result=r.json(); job_id=result['job_id']
    payload=client.get(f'/v1/jobs/{job_id}/dispatch?include_image_data=true').json()
    assert payload['images'][0]['base64_data']
    asset=client.get(payload['images'][0]['url'])
    assert asset.status_code==200
    assert len(asset.content)>0
    assert client.get(f'/v1/jobs/{job_id}/content-audit').status_code==200
    assert client.get(f'/v1/jobs/{job_id}/slim-export').status_code==200


def test_synthetic_repeat_benchmark_positive_without_claiming_semantics():
    source='## Procedure\nVerify the permissions and the audit trail.\n\n'*40
    job=CompressionService().compress_text(source)
    r=job.summary()
    assert r['experimental_references_tokens'] <= r['model_ready_text_tokens']
    assert r['exact_markdown_reconstruction_verified']
    assert r['experimental_references_validated_by_llm'] is False


def test_unknown_or_invalid_image_rejected():
    with pytest.raises(ValueError):
        CompressionService().compress_file('x.png',b'not a real png')


def test_pdf_without_embedded_images_has_vision_page():
    import pymupdf
    doc=pymupdf.open()
    page=doc.new_page(width=180,height=180)
    page.draw_rect(pymupdf.Rect(20,20,150,160),color=(0,0,0),fill=(0.5,0.5,0.5))
    raw=doc.tobytes(); doc.close()
    job=CompressionService().compress_file('drawings.pdf',raw)
    assert len(job.media_assets)>=1
    assert 'assets/' in job.model_ready() and '.png' in job.model_ready()
    assert job.summary()['exact_markdown_reconstruction_verified']
    assert job.dispatch_payload()['images']


def test_svg_served_as_attachment_not_active_html():
    svg=b'<svg xmlns="http://www.w3.org/2000/svg"><text>Hi</text></svg>'
    r=TestClient(app).post('/v1/compress/file',files={'file':('sample.svg',svg,'image/svg+xml')})
    assert r.status_code==200
    j=r.json()
    image=TestClient(app).get(f"/v1/jobs/{j['job_id']}/assets/image.svg")
    assert image.status_code==200
    assert 'attachment' in image.headers['content-disposition']
    assert image.headers['content-security-policy']=='sandbox'
