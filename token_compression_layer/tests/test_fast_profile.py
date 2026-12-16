import ast
import asyncio
import io
import time
import tokenize
from PIL import Image,ImageDraw
from askly_layer.code_factoring import compact_python
from askly_layer.service import CompressionService
from askly_layer.codec import ADTCodec
from askly_layer.tokenizer import TokenCounter
from askly_layer.bounded_jobs import BoundedJobs
from askly_layer.ocr_quality import read_image
from askly_layer.ocr_health import ocr_status
from askly_layer.phrase_factoring import factor_phrases, decode_phrases

def test_fast_preserves_canonical_route_and_exact_asset():
    b=io.BytesIO()
    Image.new('RGB',(64,32),'white').save(b,format='PNG')
    data=b.getvalue()
    job=CompressionService(profile='fast').compress_file('image.png',data)
    m=job.summary()
    assert m['execution_profile']=='fast'
    assert m['exact_markdown_reconstruction_verified']
    assert job.dispatch_payload()['text']==job.model_ready()
    assert job.media_assets[0].original==data
    assert Image.open(io.BytesIO(job.media_assets[0].optimized)).tobytes()==Image.open(io.BytesIO(data)).tobytes()
    assert len(job.media_assets[0].optimized)<=len(data)

def test_fast_codec():
    text=('## Project planning\n\nA long recurring paragraph with a repeated statement.\n\n')*90
    codec=ADTCodec()
    result=codec.compress_fast(text)
    assert ADTCodec.decode(result.compact)==text
    assert result.tokens_after<=result.tokens_before

def test_code_lexical_roundtrip():
    source='def example(a, b):\n    # preserve this exact comment\n    value = a + b * 2\n    return value == 5\n'
    counter=TokenCounter()
    new=compact_python(source,counter)
    assert ast.dump(ast.parse(source))==ast.dump(ast.parse(new))
    assert [(t.type,t.string) for t in tokenize.generate_tokens(io.StringIO(source).readline)]==[(t.type,t.string) for t in tokenize.generate_tokens(io.StringIO(new).readline)]
    assert counter.count(new)<=counter.count(source)
    job=CompressionService(profile='fast').compress_text(source,'sample.py')
    assert job.summary()['exact_markdown_reconstruction_verified']
    assert job.dispatch_payload()['text']==job.model_ready()

def test_fast_ocr_same_recognition():
    import pytest
    if not ocr_status()['available']:pytest.skip('native OCR missing')
    from PIL import ImageFont
    im=Image.new('RGB',(1000,200),'white')
    try:font=ImageFont.truetype('DejaVuSans.ttf',48)
    except OSError:pytest.skip('test font missing')
    ImageDraw.Draw(im).text((20,60),'ASKLY OCR 123',fill='black',font=font)
    standard=read_image(im)
    fast=read_image(im,fast=True)
    assert fast.text==standard.text=='ASKLY OCR 123'
    assert fast.accepted==standard.accepted

def test_ordered_ocr_workers(monkeypatch):
    import askly_layer.ocr_health as health
    import askly_layer.ocr_quality as oq
    from docx import Document
    monkeypatch.setattr(health,'ocr_status',lambda:{'available':True,'version':'mock'})
    def fake(image,**kwargs):
        red=image.convert('RGB').getpixel((0,0))[0]
        time.sleep((255-red)/10000)
        return oq.OCRReading(f'image text {red}',95,True,False,3)
    monkeypatch.setattr(oq,'read_image',fake)
    doc=Document()
    for i in (25,100,200):
        image=io.BytesIO()
        Image.new('RGB',(50,50),(i,0,0)).save(image,format='PNG')
        image.seek(0)
        doc.add_picture(image)
        doc.add_paragraph(f'after {i}')
    f=io.BytesIO();doc.save(f)
    data=f.getvalue()
    full=CompressionService().compress_file('x.docx',data,ocr=True)
    fast=CompressionService(profile='fast',ocr_workers=3).compress_file('x.docx',data,ocr=True)
    assert fast.original_markdown==full.original_markdown
    assert fast.ocr_tasks==full.ocr_tasks and fast.ocr_tasks>=3

def test_bounded_wait_never_returns_incomplete_output():
    jobs=BoundedJobs()
    try:
        def slow():time.sleep(.15);return {'model_ready_markdown':'complete'}
        key=jobs.submit(slow)
        result=asyncio.run(jobs.wait(key,.01))
        assert result['status']=='processing' and 'model_ready_markdown' not in result
        result=asyncio.run(jobs.wait(key,2))
        assert result['status']=='complete' and result['model_ready_markdown']=='complete'
    finally:jobs.pool.shutdown()

def test_fast_api_returns_valid_completion():
    from fastapi.testclient import TestClient
    from askly_layer.api import app
    with TestClient(app) as client:
        response=client.post('/v1/compress/fast/text',json={'text':'Keep all details and original context.','filename':'sample.md'})
        assert response.status_code==200
        row=response.json()
        assert row['status']=='complete' and row['execution_profile']=='fast'
        assert row['exact_markdown_reconstruction_verified'] and row['within_10_seconds']

def test_extended_label_budget_roundtrip():
    text=''.join(('Each '+str(i)+' uses a complete source record and preserves every original constraint.\n\n') for i in range(100))
    r=factor_phrases(text,max_groups=400)
    assert r.tokens_after<=r.tokens_before
    assert decode_phrases(r.text)==text
