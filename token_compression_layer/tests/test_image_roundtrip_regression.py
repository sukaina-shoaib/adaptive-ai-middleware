"""Regression for real HTTP 500: image reference round-trip assertion."""
import io
import json
import zipfile
from unittest.mock import patch

from askly_layer.assets import Asset
from askly_layer.markdown import MarkdownResult
from askly_layer.models import DocumentTree, DocumentNode
from askly_layer.path_optimizer import shorten_image_links, image_link_sources, restore_image_links
from askly_layer.service import CompressionService
from askly_layer.codec import ADTCodec


def test_two_distinct_source_images_deduplicate_without_false_failure():
    src = '![First](assets/word/media/image1.png)\n![Second](assets/word/media/image2.png)\n'
    content = b'IDENTICAL_IMAGE_BYTES'
    media = [Asset('word/media/image1.png', content, content, 'preserved_original'),
             Asset('word/media/image2.png', content, content, 'preserved_original')]
    tree = DocumentTree('id1', 'test.docx', DocumentNode('n1', 'document'), '00')
    converted = MarkdownResult(src, tree, 2, 0, 0, 0, None, False, [])
    with patch('askly_layer.service.DocumentToMarkdown.convert', return_value=converted), \
         patch('askly_layer.service.collect_assets', return_value=media):
        job = CompressionService().compress_file('test.docx', b'not-a-real-docx')
    assert job._original_markdown_restored()
    assert job.asset_aliases[media[0].path] == job.asset_aliases[media[1].path]
    assert ADTCodec.decode(job.compressed.compact) == job.markdown.markdown
    with zipfile.ZipFile(io.BytesIO(job.slim_zip())) as z:
        manifest = json.loads(z.read('payload/asset_reference_map.json'))
        assert manifest['original_image_link_sources'] == ['word/media/image1.png', 'word/media/image2.png']
        assert z.namelist().count('payload/assets/a/1.png') == 1
        restored = restore_image_links(ADTCodec.decode(job.compressed.compact), manifest['original_image_link_sources'], manifest['aliases'])
        assert restored == src


def test_original_text_with_already_short_image_link_stays_unchanged():
    src = '![User](assets/a/1.png)\n![Real](assets/word/media/image1.png)\n'
    aliases = {'word/media/image1.png': 'a/1.png'}
    encoded = shorten_image_links(src, aliases)
    assert restore_image_links(encoded, image_link_sources(src), aliases) == src
    assert encoded.count('(assets/a/1.png)') == 2


def test_code_fence_and_literal_are_not_rewritten():
    src = '```md\n![fake](assets/word/media/image1.png)\n```\n![real](assets/word/media/image1.png)\n'
    aliases = {'word/media/image1.png': 'a/1.png'}
    encoded = shorten_image_links(src, aliases)
    assert restore_image_links(encoded, image_link_sources(src), aliases) == src
    assert '![fake](assets/word/media/image1.png)' in encoded


def test_tampered_link_fails_validation():
    aliases = {'word/media/image1.png': 'a/1.png'}
    try:
        restore_image_links('![x](assets/a/2.png)', ['word/media/image1.png'], aliases)
    except ValueError:
        pass
    else:
        raise AssertionError('Corrupt alias unexpectedly restored')
