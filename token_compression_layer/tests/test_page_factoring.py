from askly_layer.page_factoring import factor_repeated_page_lines
from askly_layer.service import CompressionService


def test_factor_verbatim_repetition_and_locations():
    repeated = 'An identical statement of policy and scope appears here on every page.'
    content = ''.join(f'## Page {i}\n\n{repeated}\n\nUnique fact {i}.\n' for i in range(1, 9))
    outcome = factor_repeated_page_lines(content)
    assert outcome.entries == 1
    assert outcome.occurrences == 8
    assert outcome.text.count(repeated) == 1
    assert all(f'Page {i}' in outcome.text for i in range(1, 9))
    assert all(f'Unique fact {i}' in outcome.text for i in range(1, 9))
    assert 'Repeated document statements' in outcome.text


def test_does_not_factor_ocr_or_code():
    content = ''.join(f'## Page {i}\n\n> OCR transcription (unverified):\n> A doubtful line seen repeatedly from screenshot.\n\n```python\nprint("same")\n```\n' for i in range(1, 8))
    assert factor_repeated_page_lines(content).text == content


def test_fewer_pages_not_factored():
    content = ''.join(f'## Page {i}\n\nA potentially important sentence repeated across two pages.\n' for i in (1,2))
    assert factor_repeated_page_lines(content).text == content


def test_model_routing_remains_without_opaque_reference_for_pdf_like_input():
    # PDF-specific behavior is exercised through direct factoring and handoff
    # separately because Markdown uploads are deliberately never rewritten.
    source = '## Page 1\n\nDocument body.\n'
    job = CompressionService().compress_text(source)
    assert job.model_ready() == source
    assert not job.dispatch_payload()['contains_opaque_adt_references']
