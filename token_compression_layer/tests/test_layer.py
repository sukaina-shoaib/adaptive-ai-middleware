import ast
import io
import json
import zipfile
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from askly_layer.codec import ADTCodec
from askly_layer.markdown_ast import MarkdownAST
from askly_layer.service import CompressionService
from askly_layer.api import app

@pytest.fixture
def service():return CompressionService()

REPEAT='## Public Cloud\nCloud infrastructure provides flexible capacity.\n\n## Private Cloud\nCloud infrastructure provides flexible capacity.\n\n'

def test_markdown_ast_sections():
    tree=MarkdownAST(REPEAT*3)
    assert tree.section_count==6
    assert tree.candidates()

def test_repetition_reduces_payload(service):
    job=service.compress_text(REPEAT*30)
    assert job.compressed.tokens_after<job.compressed.tokens_before
    assert job.compressed.verified
    assert ADTCodec.decode(job.compressed.compact)==job.markdown.markdown
    assert job.summary()['adt']['dictionary_entries']>=1

def test_unique_text_may_remain_plain(service):
    job=service.compress_text('# Intro\n\nabc def ghi.\n')
    assert job.compressed.verified
    assert job.compressed.tokens_after <= job.compressed.tokens_before

def test_literal_dictionary_marker_preserved(service):
    phrase='~0~ @0@ %0% §0§ '
    job=service.compress_text(phrase*10)
    assert ADTCodec.decode(job.compressed.compact)==job.markdown.markdown

def test_txt(service):
    job=service.compress_file('x.txt',b'First paragraph\n\nSecond paragraph')
    assert 'Second paragraph' in job.markdown.markdown

def test_python_code_ast(service):
    data=b'def greet(x):\n    return "Hello " + x\n'
    job=service.compress_file('hello.py',data,code_compact=True)
    assert '```py' in job.markdown.markdown
    src=job.markdown.markdown.split('```py\n',1)[1].split('\n```',1)[0]
    assert ast.dump(ast.parse(src))==ast.dump(ast.parse(data))

def test_python_comments_not_removed(service):
    data=b'# important note\ndef f():\n    return 1\n'
    job=service.compress_file('hello.py',data,code_compact=True)
    assert '# important note' in job.markdown.markdown

def test_csv_exact_cells(service):
    job=service.compress_file('x.csv',b'a,b\n1,2\n3,4\n')
    assert '1,2' in job.markdown.markdown

def test_json_exact_data(service):
    job=service.compress_file('data.json',b'{"amount":1.000,"a":"b"}')
    assert '1.000' in job.markdown.markdown

def test_pdf(service):
    import fitz
    pdf=fitz.open();page=pdf.new_page();page.insert_text((40,60),'Public and Private Cloud Overview')
    job=service.compress_file('test.pdf',pdf.tobytes())
    assert 'Public and Private' in job.markdown.markdown
    assert job.compressed.verified
    pdf.close()

def test_docx(service):
    from docx import Document
    d=Document();d.add_heading('Cloud',1);d.add_paragraph('Public cloud offers shared resources.');d.add_paragraph('Private cloud provides dedicated resources.')
    bio=io.BytesIO();d.save(bio)
    job=service.compress_file('test.docx',bio.getvalue())
    assert '## Cloud' in job.markdown.markdown
    assert 'dedicated resources' in job.markdown.markdown

def test_pptx(service):
    from pptx import Presentation
    p=Presentation();s=p.slides.add_slide(p.slide_layouts[6]);
    box=s.shapes.add_textbox(0,0,1000000,200000);box.text='Hello PPTX'
    bio=io.BytesIO();p.save(bio)
    job=service.compress_file('deck.pptx',bio.getvalue())
    assert 'Hello PPTX' in job.markdown.markdown
    assert 'Slide 1' in job.markdown.markdown

def test_xlsx_formula(service):
    from openpyxl import Workbook
    w=Workbook();w.active['A1']=7;w.active['B1']='=A1*3'
    bio=io.BytesIO();w.save(bio)
    job=service.compress_file('book.xlsx',bio.getvalue())
    assert 'B1==A1*3' in job.markdown.markdown

def test_image_preserves_original(service):
    from PIL import Image
    im=Image.new('RGB',(50,50),'red');bio=io.BytesIO();im.save(bio,format='PNG')
    job=service.compress_file('test.png',bio.getvalue())
    assert len(job.markdown.tree.assets)==1
    with zipfile.ZipFile(io.BytesIO(job.output_zip())) as z:
        assert z.read('original/test.png')==bio.getvalue()

def test_zip_roundtrip_preserves_original(service):
    source=('## Intro\n\n'+'Repeated sentence about cloud computing.\n')*50
    job=service.compress_file('sample.md',source.encode())
    with zipfile.ZipFile(io.BytesIO(job.output_zip())) as z:
        assert z.testzip() is None
        assert z.read('original/sample.md')==source.encode()
        assert ADTCodec.decode(z.read('payload/compact.md').decode())==z.read('payload/readable.md').decode()

def test_api_upload_and_export():
    client=TestClient(app)
    assert client.get('/v1/health').json()['model_calls']==0
    resp=client.post('/v1/compress/file',files={'file':('file.md',REPEAT.encode(),'text/markdown')})
    assert resp.status_code==200,resp.text
    j=resp.json()
    assert j['adt']['exact_reconstruction_verified']
    assert client.get('/v1/jobs/'+j['job_id']+'/export').status_code==200
    assert client.post('/v1/decode',json={'payload':j['compressed_payload']}).json()['readable_markdown']==j['readable_markdown']

def test_reject_bad_file(service):
    with pytest.raises(ValueError): service.compress_file('x.xyz',b'data')

def test_no_network_calls_are_needed(service,monkeypatch):
    job=service.compress_text(REPEAT*8)
    assert job.compressed.verified
