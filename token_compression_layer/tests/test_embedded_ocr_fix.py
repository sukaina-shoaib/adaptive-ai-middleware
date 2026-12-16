"""End-to-end OCR on the embedded screenshots that were skipped before this fix."""
import io
import pytest
from PIL import Image, ImageDraw, ImageFont
from askly_layer.service import CompressionService
from askly_layer.ocr_health import ocr_status


def sample_png():
    img = Image.new('RGB', (1000, 200), 'white')
    font = None
    for candidate in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                      r'C:\Windows\Fonts\arial.ttf'):
        try:
            font = ImageFont.truetype(candidate, 58)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(size=52)
    ImageDraw.Draw(img).text((30, 50), 'ASKLY SCREENSHOT 123', fill='black', font=font)
    output = io.BytesIO()
    img.save(output, format='PNG')
    return output.getvalue()


@pytest.mark.skipif(not ocr_status()['available'], reason='native OCR unavailable on test runner')
def test_docx_embedded_screenshot_ocr_to_model_ready():
    from docx import Document
    doc=Document()
    doc.add_paragraph('Cloud computing laboratory')
    photo=io.BytesIO(sample_png())
    doc.add_picture(photo)
    src=io.BytesIO(); doc.save(src)
    job=CompressionService().compress_file('lab.docx',src.getvalue(),ocr=True)
    output=job.model_ready().upper()
    assert 'ASKLY SCREENSHOT' in output, output
    assert 'OCR TRANSCRIPTION' in output
    assert job.summary()['exact_markdown_reconstruction_verified']
    assert job.dispatch_payload()['images']


@pytest.mark.skipif(not ocr_status()['available'], reason='native OCR unavailable on test runner')
def test_pptx_embedded_screenshot_ocr_to_model_ready():
    from pptx import Presentation
    from pptx.util import Inches
    prs=Presentation()
    slide=prs.slides.add_slide(prs.slide_layouts[6])
    slide.shapes.add_picture(io.BytesIO(sample_png()), Inches(1), Inches(1))
    buf=io.BytesIO(); prs.save(buf)
    job=CompressionService().compress_file('lecture.pptx', buf.getvalue(),ocr=True)
    assert 'ASKLY SCREENSHOT' in job.model_ready().upper()
    assert job.summary()['exact_markdown_reconstruction_verified']
    assert job.dispatch_payload()['images']


def test_docx_ocr_off_does_not_add_transcripts():
    from docx import Document
    doc=Document()
    doc.add_paragraph('Lab instructions')
    doc.add_picture(io.BytesIO(sample_png()))
    buf=io.BytesIO(); doc.save(buf)
    job=CompressionService().compress_file('lab.docx',buf.getvalue(),ocr=False)
    assert 'ASKLY SCREENSHOT' not in job.model_ready().upper()
    assert job.summary()['exact_markdown_reconstruction_verified']
