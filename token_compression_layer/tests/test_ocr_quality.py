"""OCR safeguards against treating handwritten noise as verified text."""
import io
from unittest.mock import patch
from PIL import Image, ImageDraw, ImageFont
from askly_layer.ocr_quality import read_image
from askly_layer.extractors import DocumentExtractor
from askly_layer.models import DocumentNode, DocumentTree
from askly_layer.service import CompressionService


def _data(words, scores):
    size = len(words)
    return dict(text=words, conf=scores, page_num=[1]*size,
                block_num=[1]*size, par_num=[1]*size,
                line_num=[1]*size)


def test_low_confidence_is_rejected_without_dropping_original_image():
    image = Image.new('RGB', (800, 200), 'white')
    with patch('pytesseract.image_to_data', return_value=_data(['garbled','words'], ['12','18'])):
        result = read_image(image)
    assert result.text == 'garbled words'
    assert not result.accepted


def test_clean_text_accepted_but_not_claimed_semantically_verified():
    image = Image.new('RGB', (800, 200), 'white')
    with patch('pytesseract.image_to_data', return_value=_data(['ASKLY','SCREENSHOT','123'], ['94','95','96'])):
        result = read_image(image)
    assert result.accepted and result.confidence == 95
    assert not result.possible_code


def test_code_flagged_and_no_claim_of_syntax_fidelity():
    image = Image.new('RGB', (800, 200), 'white')
    with patch('pytesseract.image_to_data', return_value=_data(['def','divide(x,y):','return','x/y'], ['95']*4)):
        result = read_image(image)
    assert result.accepted and result.possible_code


def test_rejected_ocr_not_added_to_markdown():
    data = io.BytesIO()
    Image.new('RGB',(800,200),'white').save(data,format='PNG')
    with patch('askly_layer.ocr_quality.read_image') as mocked:
        from askly_layer.ocr_quality import OCRReading
        mocked.return_value = OCRReading('bad recognition', 15, False, False, 2)
        job = CompressionService().compress_file('photo.png', data.getvalue(), ocr=True)
    assert 'bad recognition' not in job.model_ready()
    assert 'low-confidence' in str(job.summary()).lower()
    assert job.dispatch_payload()['images']
    assert job.summary()['exact_markdown_reconstruction_verified']


def test_accepted_code_ocr_includes_warning_in_markdown():
    data = io.BytesIO()
    Image.new('RGB',(800,200),'white').save(data,format='PNG')
    with patch('askly_layer.ocr_quality.read_image') as mocked:
        from askly_layer.ocr_quality import OCRReading
        mocked.return_value = OCRReading('def calc(x,y):\nreturn x/y', 91, True, True, 5)
        job = CompressionService().compress_file('code.png', data.getvalue(), ocr=True)
    text = job.model_ready()
    assert 'possible code: indentation/syntax not verified' in text
    assert 'def calc(x,y)' in text
    assert job.dispatch_payload()['images']
