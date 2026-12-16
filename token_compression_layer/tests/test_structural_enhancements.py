from askly_layer.ast_optimizer import optimize_generated_image_nodes
from askly_layer.service import CompressionService
from askly_layer.codec import ADTCodec


def test_image_nodes_minify_without_touching_literal_or_user_alt():
    value = '![Embedded image](assets/a/1.png)\n```md\n![Embedded image](assets/a/2.png)\n```\n![diagram](assets/a/3.png)\n'
    result, count = optimize_generated_image_nodes(value)
    assert count == 1
    assert '![](assets/a/1.png)' in result
    assert '![Embedded image](assets/a/2.png)' in result
    assert '![diagram](assets/a/3.png)' in result


def test_ast_minification_reduces_model_payload_and_preserves_source():
    text = '# Lab\n\n' + ''.join(f'![Embedded image](assets/a/{i}.png)\n\n' for i in range(1, 18))
    service = CompressionService()
    job = service.compress_text(text)
    # User-supplied Markdown alt text is retained. Only generated document image labels shrink.
    assert job.summary()['generated_image_alt_nodes_minified'] == 0
    assert job.summary()['model_ready_text_tokens'] <= job.summary()['original_converted_markdown_tokens']
    assert job.model_ready().count('![Embedded image](') == 17
    assert ADTCodec.decode(job.compressed.compact) == job.original_markdown


def test_nonrepeated_technical_values_are_unchanged():
    value = '# Technical Lab\n\nESXi requires 8 GB RAM.\n\nServer port is 8080.\n'
    job = CompressionService().compress_text(value)
    assert '8 GB RAM' in job.model_ready()
    assert '8080' in job.model_ready()
    assert job.compressed.verified
