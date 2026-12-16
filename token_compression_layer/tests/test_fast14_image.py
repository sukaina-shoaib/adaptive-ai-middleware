import io
from unittest.mock import patch
from PIL import Image
from askly_layer.ocr_quality import OCRReading
from askly_layer.service import CompressionService
from askly_layer.markdown_ast import prose_blocks


def test_image_ocr_route_and_exact_factoring():
    buf=io.BytesIO(); Image.new('RGB',(800,200),'white').save(buf,format='PNG')
    line='The original technical specification must remain available in every relevant document section.'
    with patch('askly_layer.ocr_quality.read_image',return_value=OCRReading('\n'.join([line]*20),95,True,False,260)):
        job=CompressionService(profile='fast').compress_file('test.png',buf.getvalue(),ocr=True)
    summary=job.summary()
    assert summary['neural_diagnostics']['eligible_blocks'] >= 20
    assert summary['model_ready_text_tokens'] < summary['original_converted_markdown_tokens']
    assert summary['exact_markdown_reconstruction_verified']
    assert summary['ocr_confidence_medians']==[95]
    assert job.media_assets[0].original==buf.getvalue()
    assert len(job.media_assets[0].optimized)<=len(buf.getvalue())


def test_ocr_opt_in_and_code_guard():
    text='> OCR transcription (unverified; original image authoritative):\n> Example text here.\n'
    assert not prose_blocks(text)
    assert len(prose_blocks(text,include_ocr=True))==1
    assert not prose_blocks(text.replace('authoritative','authoritative; possible code: indentation/syntax not verified'),include_ocr=True)
