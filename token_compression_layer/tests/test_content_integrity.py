import io
import json
import zipfile
from fastapi.testclient import TestClient
from askly_layer.api import app
from askly_layer.service import CompressionService


def test_markdown_audit_and_attribution():
    job = CompressionService().compress_text('# Intro\n\nCloud tech repeated.\n\nCloud tech repeated.\n')
    audit = job.content_integrity_audit()
    summary = job.summary()
    assert audit['extracted_markdown_exact_recovery_supported']
    assert not audit['content_complete_for_visual_reconstruction']
    assert 'ast_adt_text_only_token_savings_percent' in summary
    assert summary['ast_adt_text_only_tokens_saved'] == job.compressed.tokens_before - job.compressed.tokens_after
    with zipfile.ZipFile(io.BytesIO(job.slim_zip())) as z:
        assert json.loads(z.read('payload/content_audit.json')) == audit


def test_audit_api():
    c = TestClient(app)
    result = c.post('/v1/compress/text', json={'text': '## Skills\n\nPython','filename':'test.md'})
    assert result.status_code == 200
    jobid = result.json()['job_id']
    response = c.get(f'/v1/jobs/{jobid}/content-audit')
    assert response.status_code == 200
    assert response.json()['source_type'] == '.md'


def test_pptx_reports_pictures_and_layout_limitations():
    from pptx import Presentation
    p=Presentation()
    p.slides.add_slide(p.slide_layouts[5]).shapes.title.text='Title'
    b=io.BytesIO(); p.save(b)
    job=CompressionService().compress_file('test.pptx',b.getvalue())
    audit=job.content_integrity_audit()
    assert audit['source_slide_count']==1
    assert audit['source_shape_types']['text_shapes'] >= 1
    assert any('layout' in w.lower() for w in audit['warnings'])
    assert not audit['content_complete_for_visual_reconstruction']


def test_pdf_reports_vector_drawings_not_preserved_as_assets():
    import pymupdf
    pdf=pymupdf.open(); page=pdf.new_page(); page.insert_text((80,80),'Hello source')
    sh=page.new_shape(); sh.draw_rect(pymupdf.Rect(80,100,160,160)); sh.finish(); sh.commit()
    payload=pdf.tobytes(); pdf.close()
    job=CompressionService().compress_file('test.pdf',payload)
    audit=job.content_integrity_audit()
    assert audit['vector_drawing_objects'] >= 1
    assert any('vector' in w.lower() for w in audit['warnings'])


def test_docx_audit_media_count_without_dropping_original():
    from docx import Document
    d=Document(); d.add_paragraph('Hello')
    buf=io.BytesIO(); d.save(buf)
    job=CompressionService().compress_file('test.docx',buf.getvalue())
    audit=job.content_integrity_audit()
    assert audit['package_media_resources']==0
    assert not audit['visual_equivalence_to_original']
    with zipfile.ZipFile(io.BytesIO(job.output_zip())) as z:
        assert 'original/test.docx' in z.namelist()


def test_markdown_ast_source_roundtrip_and_structural_types():
    from askly_layer.markdown_ast import MarkdownAST
    sample = ('# Heading\n\n- One\n- Two\n\n|A|B|\n|1|2|\n\n'
              '~~~python\n# Not a heading\n- Not a list\n~~~\n\n## Next\nDone\n')
    tree=MarkdownAST(sample)
    assert tree.root.flatten() == sample
    assert tree.kind_counts['section'] == 2
    assert tree.kind_counts['list_item'] == 2
    assert tree.kind_counts['table_row'] == 2
    assert tree.kind_counts['code_fence'] == 1


def test_repetitive_structures_are_candidates_without_content_loss():
    from askly_layer.markdown_ast import MarkdownAST
    from askly_layer.codec import ADTCodec
    repeated = '- Cloud storage improves scalability and recovery.\n'
    text = '# A\n'+repeated*7+'# B\n'+repeated*7
    tree=MarkdownAST(text)
    assert repeated in tree.candidates()
    comp=ADTCodec().compress(text, subtree_candidates=tree.candidates())
    assert ADTCodec.decode(comp.compact)==text
