"""Short media refs, deduplication and actual ZIP-size checks."""
import io
import zipfile
import re
from docx import Document
from PIL import Image
from askly_layer.service import CompressionService
from askly_layer.path_optimizer import shorten_image_links


def test_short_path_rewrites_not_fenced_code():
    text = '![I](assets/word/media/image1.jpeg)\n```md\n![literal](assets/word/media/image1.jpeg)\n```\n'
    result = shorten_image_links(text, {'word/media/image1.jpeg': 'a/1.jpeg'})
    assert result.startswith('![I](assets/a/1.jpeg)')
    assert '![literal](assets/word/media/image1.jpeg)' in result


def test_repeated_image_resources_share_one_zip_entry():
    doc = Document()
    image = Image.new('RGB', (32, 32), 'red')
    image_bytes = io.BytesIO(); image.save(image_bytes, 'PNG')
    doc.add_paragraph('Before first image')
    doc.add_picture(io.BytesIO(image_bytes.getvalue()))
    doc.add_paragraph('Before second image')
    doc.add_picture(io.BytesIO(image_bytes.getvalue()))
    output = io.BytesIO(); doc.save(output)
    job = CompressionService().compress_file('two_images.docx', output.getvalue())
    md = job.model_ready()
    refs = re.findall(r'\]\((assets/[^)]+)\)', md)
    assert len(refs) >= 2
    assert refs[0] == refs[1]
    assert job.summary()['exact_markdown_reconstruction_verified']
    with zipfile.ZipFile(io.BytesIO(job.slim_zip())) as archive:
        assert archive.testzip() is None
        assert archive.namelist().count('payload/' + refs[0]) == 1
        assert len([n for n in archive.namelist() if n.startswith('payload/assets/')]) == 1
        assert archive.read('payload/model_ready.md').decode() == md


def test_original_markdown_can_be_restored_and_source_preserved():
    doc = Document()
    doc.add_heading('Cloud infrastructure', 1)
    image = Image.new('RGB', (32, 24), 'blue')
    b = io.BytesIO(); image.save(b, format='PNG')
    doc.add_picture(io.BytesIO(b.getvalue()))
    data = io.BytesIO(); doc.save(data)
    raw = data.getvalue()
    job = CompressionService().compress_file('demo.docx', raw)
    assert job.summary()['short_asset_paths_exactly_reversible']
    assert job.summary()['model_ready_text_tokens'] <= job.summary()['original_converted_markdown_tokens']
    with zipfile.ZipFile(io.BytesIO(job.output_zip())) as archive:
        assert archive.read('original/demo.docx') == raw
        assert archive.read('payload/original_converted.md').decode() == job.original_markdown
