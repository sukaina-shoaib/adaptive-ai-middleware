from types import SimpleNamespace
import numpy as np
from askly_layer.markdown_ast import prose_blocks
from askly_layer.neural_factoring import factor_semantic_pages
from askly_layer.tokenizer import TokenCounter

class Mini:
    def encode(self, sentences, **kwargs):
        return [[1., 0.] for _ in sentences]

class NLI:
    # Deliberately nonstandard label order: entailment is index 2.
    config = SimpleNamespace(id2label={0: 'neutral', 1: 'contradiction', 2: 'entailment'})
    def __init__(self, accept=None):
        self.accept = accept or (lambda a,b: True)
        self.calls = []
    def predict(self, pairs, **kwargs):
        self.calls.extend(pairs)
        return np.array([[0, 0, 12] if self.accept(a,b) else [0, 12, 0] for a,b in pairs])

SENTENCE='Project planning helps software engineering teams organize their work effectively and efficiently.'

def test_factoring_keeps_pages_and_saves_tokens():
    source = ''.join(f'## Page {i}\n{SENTENCE}\n\n' for i in range(1,12))
    result = factor_semantic_pages(source, model_pair=(Mini(), NLI()))
    assert result.groups == result.exact_groups == 1
    assert result.lines_factored == 11
    assert all(f'Page {i}' in result.text for i in range(1,12))
    assert result.text.count(SENTENCE) == 1
    assert result.pairs_checked == 0
    assert result.exact_reference_roundtrip
    assert result.tokens_after < result.tokens_before

def test_different_numbers_remain_unmodified():
    source = ''.join(f'## Page {i}\nThe testing process contains {i} comprehensive software quality verification stages.\n\n' for i in range(1,6))
    assert factor_semantic_pages(source, model_pair=(Mini(),NLI())).text == source

def test_ocr_is_not_rewritten():
    source = ''.join(f'## Page {i}\n> OCR transcription (unverified):\n{SENTENCE}\n\n' for i in range(1,5))
    assert factor_semantic_pages(source, model_pair=(Mini(), NLI())).text == source

def test_neural_unavailable_does_not_delete_information():
    source = ''.join(f'## Page {i}\nThis document contains multiple essential project activities and risk management considerations in section {word}.\n\n'
                     for i,word in enumerate(['alpha','beta','gamma'],1))
    outcome = factor_semantic_pages(source)
    assert outcome.text == source
    assert outcome.status.startswith('neural_unavailable')

def test_plain_multiline_paragraphs_bullets_ocr_and_code_ast():
    text = ('## Page 1\n\nSoftware planning improves\nproject coordination.\n\n'
            '- Establish the requirements\n- Review the plan\n\n'
            '> Unverified OCR:\n> Printed data\n\n'
            '```py\n# preserve source\nprint(5)\n```\n\n'
            '| A | B |\n|---|---|\n| x | y |\n\n'
            'A normal paragraph after OCR.\n')
    blocks = prose_blocks(text)
    assert [b.text for b in blocks] == [
        'Software planning improves project coordination.',
        'Establish the requirements','Review the plan','A normal paragraph after OCR.']
    for b in blocks:
        assert text[b.start:b.end] == b.literal

def test_more_than_500_candidates_processed_and_no_quadratic_full_matrix():
    source = ''.join(f'## Page {i}\n\n{SENTENCE}\n\nDistinct page fact {i}.\n\n'
                     for i in range(1,701))
    result = factor_semantic_pages(source, model_pair=(Mini(),NLI()))
    assert result.eligible_blocks == 1400
    assert result.exact_groups == 1
    assert result.tokens_after < result.tokens_before
    assert 'Distinct page fact 700.' in result.text

def test_actual_neural_compression_and_label_mapping():
    variants = [
        'Software project planning enables the engineering team to coordinate its tasks and manage the work efficiently throughout development.',
        'Planning a software project allows the engineering team to coordinate its tasks and manage development work efficiently.',
        'The engineering team can coordinate its development tasks and manage the work efficiently through software project planning.',
    ]
    # Exact duplicate map is shared with neural stage; each unique variant
    # is only validated directly against an actual representative.
    source = ''.join(f'## Page {i}\n\n{variants[i%3]}\n\n' for i in range(1,10))
    nli = NLI()
    result = factor_semantic_pages(source, model_pair=(Mini(), nli))
    assert result.semantic_groups == 1
    assert result.pairs_checked == 3 and result.nli_directions == 6
    assert len(nli.calls) == 6
    assert result.tokens_after < result.tokens_before
    assert not result.exact_reference_roundtrip

def test_no_transitive_merge_on_unvalidated_pair():
    variants = [
        'Planning a software project helps the engineering team coordinate its scheduled development tasks efficiently and responsibly.',
        'Software project planning assists the engineering team with efficient coordination of all its scheduled development tasks.',
        'The engineering team uses software project planning for effective coordination of its tasks throughout the development schedule.',
    ]
    source = ''.join(f'## Page {i}\n\n{variants[i%3]}\n\n' for i in range(12,21))
    nli = NLI(lambda a,b: not (a==variants[0] and b==variants[2] or a==variants[2] and b==variants[0]))
    result = factor_semantic_pages(source, model_pair=(Mini(), nli))
    assert result.semantic_groups == 1
    assert variants[2] in result.text
    assert result.tokens_after < result.tokens_before

def test_rejection_and_unknown_label_mapping_keep_unique_content():
    a = 'Planning a software project helps the engineering team coordinate its scheduled development tasks efficiently and responsibly.'
    b = 'Planning a software project hinders the engineering team from coordinating its scheduled development tasks efficiently and responsibly.'
    source = f'## Page 1\n\n{a}\n\n## Page 2\n\n{b}\n'
    output = factor_semantic_pages(source, model_pair=(Mini(), NLI(lambda a,b: False)))
    assert output.text == source and output.pairs_checked == 1
    nli = NLI(); nli.config = SimpleNamespace(id2label={0:'LABEL_0',1:'LABEL_1',2:'LABEL_2'})
    output = factor_semantic_pages(source, model_pair=(Mini(),nli))
    assert output.text == source and 'NLI label mapping' in output.status

def test_canonical_dispatch_retains_original_and_reference_cost_is_counted():
    from askly_layer.service import CompressionService
    text = ''.join(f'## Part {i}\n\n{SENTENCE}\n\n' for i in range(1,30))
    job = CompressionService().compress_text(text)
    assert job.dispatch_payload('canonical')['text'] == text
    assert job.dispatch_payload()['text'] == job.model_ready()
    assert job.model_ready() != text
    assert TokenCounter().count(job.model_ready()) < TokenCounter().count(text)
    assert job.summary()['exact_markdown_reconstruction_verified']

def test_exact_repeated_lines_inside_unique_multiline_paragraphs():
    repeated = 'This recurring line is shared across the document and contains the project description.'
    source = ''.join(f'## Page {i}\n\n{repeated}\nUnique page detail {i}.\n\n' for i in range(1,21))
    result = factor_semantic_pages(source, exact_only=True)
    assert result.exact_line_groups == 1
    assert result.tokens_after < result.tokens_before
    assert all(f'Unique page detail {i}.' in result.text for i in range(1,21))
    assert result.text.count(repeated) == 1

def test_all_vector_pages_have_previews_including_page_26():
    import pymupdf
    from askly_layer.service import CompressionService
    pdf = pymupdf.open()
    for i in range(27):
        page = pdf.new_page(width=100,height=100)
        page.draw_rect(pymupdf.Rect(10,10,80,80))
        page.insert_text((10,10),f'Page data {i+1}')
    job = CompressionService().compress_file('many.pdf',pdf.tobytes())
    assert len([a for a in job.media_assets if a.path.startswith('pdf/page_')]) == 27
    assert '## Page 27' in job.model_ready()
    assert job.handoff_audit()['model_ready_asset_references_resolve']
