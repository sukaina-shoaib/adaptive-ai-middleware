"""Validate that media never silently disappears from compact document exports."""
import io
import re
import zipfile
from PIL import Image
from askly_layer.service import CompressionService


def _assert_resolved(job):
    with zipfile.ZipFile(io.BytesIO(job.slim_zip())) as archive:
        assert archive.testzip() is None
        md = archive.read('payload/model_ready.md').decode('utf-8')
        links = re.findall(r'!\[[^]]*\]\((assets/[^)]+)\)', md)
        for link in links:
            assert ('payload/' + link) in archive.namelist(), link
        assert len(archive.namelist()) >= len(job.media_assets) + 3
    return links


def test_word_images_packed_and_linked():
    from docx import Document
    d = Document()
    d.add_paragraph('Screenshot follows')
    image = Image.new('RGB', (140, 90), 'white')
    image.putpixel((10, 10), (5, 6, 7))
    b = io.BytesIO(); image.save(b, 'PNG')
    d.add_picture(io.BytesIO(b.getvalue()))
    raw = io.BytesIO(); d.save(raw)
    job = CompressionService().compress_file('x.docx', raw.getvalue())
    assert job.summary()['packaged_unique_images'] == 1
    links = _assert_resolved(job)
    assert len(links) == 1
    with zipfile.ZipFile(io.BytesIO(job.slim_zip())) as z:
        with Image.open(io.BytesIO(z.read('payload/' + links[0]))) as decoded:
            assert decoded.getpixel((10, 10)) == (5, 6, 7)


def test_pptx_images_packed_and_linked():
    from pptx import Presentation
    p = Presentation(); slide = p.slides.add_slide(p.slide_layouts[6])
    im = Image.new('RGB', (70, 80), 'yellow'); b = io.BytesIO(); im.save(b, 'PNG')
    slide.shapes.add_picture(io.BytesIO(b.getvalue()), 0, 0)
    out = io.BytesIO(); p.save(out)
    job = CompressionService().compress_file('x.pptx', out.getvalue())
    assert job.summary()['packaged_unique_images'] == 1
    assert len(_assert_resolved(job)) == 1


def test_pdf_embedded_image_export():
    import fitz
    im = Image.new('RGB', (80, 50), 'orange'); b = io.BytesIO(); im.save(b, 'PNG')
    doc = fitz.open(); page = doc.new_page(); page.insert_image(fitz.Rect(20, 20, 100, 70), stream=b.getvalue())
    job = CompressionService().compress_file('img.pdf', doc.tobytes()); doc.close()
    assert job.summary()['packaged_unique_images'] == 1
    assert len(_assert_resolved(job)) == 1


def test_standalone_image_export_and_preservation():
    im = Image.new('RGB', (40, 40), 'blue'); b = io.BytesIO(); im.save(b, 'PNG')
    job = CompressionService().compress_file('foo.png', b.getvalue())
    assert len(_assert_resolved(job)) == 1
    with zipfile.ZipFile(io.BytesIO(job.output_zip())) as z:
        assert z.read('original/foo.png') == b.getvalue()


def test_text_only_does_not_create_images():
    job = CompressionService().compress_text('## Heading\n\nInformation is intact.\n')
    assert job.summary()['packaged_unique_images'] == 0
    assert not _assert_resolved(job)
