import ast
import io
from fastapi.testclient import TestClient
from askly_layer.markdown import DocumentToMarkdown
from askly_layer.service import CompressionService
from askly_layer.api import app


def test_python_ast_opt_in_reduces_and_preserves_ast():
    src = '''def compute(a,b):\n    total = (((a + b)))\n    result = (((total * 2)))\n    return (((result)))\n'''
    service=CompressionService()
    safe=service.compress_file('code.py',src.encode(),code_compact=False)
    compact=service.compress_file('code.py',src.encode(),code_compact=True)
    assert src.strip() in safe.model_ready()
    assert compact.markdown.code_ast_compacted
    a=compact.markdown.markdown.split('```py\n',1)[1].split('\n```',1)[0]
    assert ast.dump(ast.parse(a),include_attributes=False)==ast.dump(ast.parse(src),include_attributes=False)
    assert compact.summary()['code_ast_compacted'] is True
    assert compact._original_markdown_restored()


def test_python_ast_comments_must_be_preserved():
    src = '# business-critical comment\ndef f(x):\n    return x\n'
    job=CompressionService().compress_file('code.py',src.encode(),code_compact=True)
    assert '# business-critical comment' in job.model_ready()
    assert job.summary()['code_ast_compacted'] is False


def test_python_ast_source_with_hash_in_string_can_be_compacted():
    src = 'def fn():\n    value = "#literal"\n    return value\n'
    warnings=[]
    transformed=DocumentToMarkdown.compact_python(src,warnings)
    assert ast.dump(ast.parse(src)) == ast.dump(ast.parse(transformed))
    assert '#literal' in transformed


def test_pptx_speaker_notes_and_grouped_text():
    from pptx import Presentation
    from pptx.util import Inches
    p=Presentation()
    slide=p.slides.add_slide(p.slide_layouts[6])
    group=slide.shapes.add_group_shape()
    group.shapes.add_textbox(Inches(1),Inches(1),Inches(3),Inches(1)).text='Nested group item preserved'
    slide.notes_slide.notes_text_frame.text='Important presenter note'
    bio=io.BytesIO();p.save(bio)
    job=CompressionService().compress_file('test.pptx',bio.getvalue())
    assert 'Nested group item preserved' in job.model_ready()
    assert 'Important presenter note' in job.model_ready()
    assert job.compressed.verified


def test_code_api_upload_opt_in():
    client=TestClient(app)
    src=b'def f(a,b):\n    total = a + b\n    return total\n'
    result=client.post('/v1/compress/file', files={'file':('snippet.py',src,'text/x-python')},data={'code_compact':'true'})
    assert result.status_code==200,result.text
    assert result.json()['code_ast_rewrite_opt_in_only'] is True


def test_powerpoint_chart_series_values_extracted():
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches
    prs=Presentation()
    slide=prs.slides.add_slide(prs.slide_layouts[6])
    data=CategoryChartData()
    data.categories=['2025','2026']
    data.add_series('Revenue',[10,25])
    slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(1), Inches(6), Inches(4), data)
    stream=io.BytesIO();prs.save(stream)
    job=CompressionService().compress_file('chart.pptx',stream.getvalue())
    assert 'Revenue: 10' in job.model_ready()
    assert '25' in job.model_ready()
    assert 'chart' in ' '.join(job.content_integrity_audit()['warnings']).lower()
