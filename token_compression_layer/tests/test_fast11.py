"""Performance-path regressions: no source/placement or pixel loss."""
import io
from PIL import Image, ImageDraw, ImageFont, ImageChops
from askly_layer.extractors import DocumentExtractor
from askly_layer.assets import collect_assets


def test_repeated_scanned_pages_reuse_ocr_and_preserve_positions(monkeypatch):
    import pymupdf as fitz
    from askly_layer import ocr_quality, ocr_health
    monkeypatch.setattr(ocr_health, 'ocr_status', lambda: {'available': True})
    calls = []
    def reading(image, **kwargs):
        calls.append(image.size)
        return ocr_quality.OCRReading('Exact repeated scan text', 99, True, False, 4)
    monkeypatch.setattr(ocr_quality, 'read_image', reading)
    # Two genuinely identical rendered pages with an embedded raster.
    buf = io.BytesIO()
    Image.new('RGB', (200,100), 'white').save(buf, format='PNG')
    with fitz.open() as pdf:
        for _ in range(2):
            page = pdf.new_page(width=200,height=100)
            page.insert_image(page.rect,stream=buf.getvalue())
        data = pdf.tobytes()
    extractor = DocumentExtractor(ocr=True,ocr_workers=2)
    tree = extractor.extract('scan.pdf',data)
    nodes = [n for n in tree.ordered_nodes() if n.kind=='ocr_unverified']
    assert len(calls)==1 and extractor.ocr_tasks==1 and extractor.ocr_cache_hits==1
    assert [n.page for n in nodes]==[1,2]
    assert all(n.text=='Exact repeated scan text' for n in nodes)
    assert extractor.pdf_image_cache
    assets=collect_assets('scan.pdf',data,preserve_original=True,preview_paths=set(),pdf_image_cache=extractor.pdf_image_cache)
    assert assets and all(a.original==a.optimized for a in assets)


def test_fast_preview_pixel_equivalence():
    import pymupdf as fitz
    with fitz.open() as pdf:
        page=pdf.new_page(width=150,height=120)
        page.draw_rect(fitz.Rect(10,20,100,110),color=(1,0,0),fill=(0,1,0))
        data=pdf.tobytes()
    full=collect_assets('vector.pdf',data)
    fast=collect_assets('vector.pdf',data,preserve_original=True,preview_paths={'pdf/page_1.png'})
    assert len(full)==len(fast)==1
    a=Image.open(io.BytesIO(full[0].optimized)).convert('RGB')
    b=Image.open(io.BytesIO(fast[0].optimized)).convert('RGB')
    assert a.size==b.size and ImageChops.difference(a,b).getbbox() is None


def test_exact_phrase_diagnostic_for_ocr():
    from askly_layer.phrase_factoring import factor_phrases, decode_phrases
    text = ''.join(f'## Page {i}\n\n> OCR transcription (unverified; original image authoritative):\n> This repeated statement preserves the original document information.\n\n' for i in range(1,16))
    result=factor_phrases(text)
    assert result.eligible_spans>0
    assert decode_phrases(result.text)==text
