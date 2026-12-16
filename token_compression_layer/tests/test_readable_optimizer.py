from askly_layer.readable_optimizer import optimize_model_markdown
from askly_layer.service import CompressionService
from askly_layer.codec import ADTCodec


def test_unique_text_becomes_smaller_without_word_loss():
    sample = '# Skills\n\n\n**Languages:** Python, Java, PHP, SQL\n\n\n**Frameworks:** Flask, React\n'
    output=optimize_model_markdown(sample)
    assert output.tokens_after <= output.tokens_before
    for value in ('Skills', 'Languages:', 'Python', 'Java', 'PHP', 'SQL', 'Frameworks:', 'Flask', 'React'):
        assert value in output.text
    assert output.text.count('\n\n\n') == 0


def test_fences_preserve_code_content():
    sample = '# Note\n\n```python\n## Must remain exact\n\na  =  3\n```\n\n\nEnd of note.\n'
    output=optimize_model_markdown(sample)
    assert '```python\n## Must remain exact\n\na  =  3\n```' in output.text


def test_reconstruction_remains_exact_for_canonical_adt():
    text='# Project Summary\n\n\nCloud services provide storage.\n\n\nCloud services provide storage.\n'
    job=CompressionService().compress_text(text)
    assert ADTCodec.decode(job.compressed.compact)==text
    assert job.summary()['exact_markdown_reconstruction_verified']
    assert job.summary()['model_ready_text_tokens'] <= job.summary()['original_converted_markdown_tokens']


def test_image_links_are_retained_when_optimized():
    text='## Screenshots\n\n![Embedded image](assets/a/1.png)\n\n![Embedded image](assets/a/2.png)\n'
    result=optimize_model_markdown(text)
    assert '(assets/a/1.png)' in result.text
    assert '(assets/a/2.png)' in result.text


def test_model_routing_gets_readable_not_adt():
    job=CompressionService().compress_text('# Example\n\n'+'Shared repeated phrase.\n'*12)
    assert job.dispatch_payload()['text'] == job.model_ready()
    assert not job.dispatch_payload()['contains_opaque_adt_references']


def test_explicit_optional_dispatch():
    job=CompressionService().compress_text('## Skills\n\n\nFramework: FastAPI\n')
    assert job.dispatch_payload()['mode'] == 'safe'
    assert job.dispatch_payload(mode='optimized')['text'] == job.optimized_readable()


def test_optional_download_route():
    from fastapi.testclient import TestClient
    from askly_layer.api import app
    client=TestClient(app)
    res=client.post('/v1/compress/text',json={'text':'# Skills\n\n\nPython and FastAPI.','filename':'readme.md'})
    assert res.status_code == 200
    data=res.json()
    assert 'optimized_readable_tokens' in data
    jid=data['job_id']
    response=client.get(f'/v1/jobs/{jid}/model-optimized')
    assert response.status_code == 200
    assert response.text == data['optimized_readable_markdown']
    payload=client.get(f'/v1/jobs/{jid}/dispatch?mode=optimized').json()
    assert payload['text'] == response.text
    assert client.get(f'/v1/jobs/{jid}/dispatch?mode=other').status_code == 400
