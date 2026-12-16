from io import BytesIO
import base64
import json
import zipfile
from PIL import Image
from fastapi.testclient import TestClient
from askly_layer.api import app
from askly_layer.service import CompressionService


def sample_image(fmt):
    buf = BytesIO()
    Image.new('RGB', (32, 28), (80, 20, 30)).save(buf, format=fmt)
    return buf.getvalue()


def test_image_only_safe_fallback_png_and_jpg():
    for fmt, ext in [('PNG', 'png'), ('JPEG', 'jpg')]:
        data = sample_image(fmt)
        job = CompressionService().compress_file('picture.' + ext, data)
        info = job.summary()
        assert info['model_ready_text_tokens'] <= info['original_converted_markdown_tokens']
        assert info['optimized_readable_tokens'] <= info['original_converted_markdown_tokens']
        assert info['exact_markdown_reconstruction_verified']
        with zipfile.ZipFile(BytesIO(job.slim_zip())) as archive:
            markdown = archive.read('payload/model_ready.md').decode()
            for item in job.dispatch_payload()['images']:
                assert item['path'] in markdown
                assert 'payload/' + item['path'] in archive.namelist()
        payload = job.dispatch_payload(include_image_data=True)
        assert base64.b64decode(payload['images'][0]['base64_data']) == job.media_assets[0].optimized
        assert payload['image_token_cost_included'] is False


def test_image_api_inline_and_truthful_package():
    client = TestClient(app)
    data = sample_image('JPEG')
    resp = client.post('/v1/compress/file', files={'file':('test.jpg',data,'image/jpeg')})
    assert resp.status_code == 200, resp.text
    stats = resp.json()
    assert stats['package_is_smaller_than_source'] == (stats['lightweight_zip_bytes'] < len(data))
    assert stats['model_ready_text_tokens'] <= stats['original_converted_markdown_tokens']
    assert stats['ocr_status']['available'] in (True, False)
    returned = client.get('/v1/jobs/' + stats['job_id'] + '/dispatch?include_image_data=true')
    assert returned.status_code == 200, returned.text
    img = returned.json()['images'][0]
    binary = base64.b64decode(img['base64_data'])
    assert binary == client.get('/v1/jobs/' + stats['job_id'] + '/assets/' + img['path'].removeprefix('assets/')).content
    assert img['data_url'].startswith('data:image/jpeg;base64,')


def test_ocr_health_is_visible_and_nonfatal():
    status = TestClient(app).get('/v1/health').json()
    assert 'ocr' in status and 'available' in status['ocr']
