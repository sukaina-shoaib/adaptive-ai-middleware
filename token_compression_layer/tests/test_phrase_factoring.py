from askly_layer.phrase_factoring import factor_phrases, decode_phrases
from askly_layer.tokenizer import TokenCounter
from askly_layer.service import CompressionService
from askly_layer.path_optimizer import image_link_sources

PHRASE='distributed application development requires careful resource allocation and consistent technical documentation'
def test_phrase_reuse_inside_unique_blocks_and_direct_routing():
    text=''.join(f'## Topic {i}\n\nIn project {i}, {PHRASE}.\n\n' for i in range(35))
    result=factor_phrases(text)
    assert result.groups and result.tokens_after < result.tokens_before
    assert decode_phrases(result.text)==text
    job=CompressionService().compress_text(text)
    assert job.dispatch_payload()['text']==job.model_ready()
    assert job.summary()['model_ready_phrase_groups']>0
    assert job.dispatch_payload('canonical')['text']==text

def test_protected_code_links_and_ocr_tables():
    text=''.join(f'> OCR item {i}: {PHRASE}.\n\n' for i in range(30))
    text+='| Condition | Value |\n|---|---|\n'+''.join(f'| {PHRASE} | {i} |\n' for i in range(20))
    code='\n```python\n'+('print("'+PHRASE+'")\n')*10+'```\n'
    links='\n[Protected link](https://example.com/resource)\n![alt](assets/p.png)\n'
    text+=code+links
    result=factor_phrases(text)
    assert result.groups
    assert code in result.text and links in result.text
    assert image_link_sources(result.text)==image_link_sources(text)
    assert decode_phrases(result.text)==text

def test_marker_collision_and_unique_content():
    text='@1 §1 %1\n'+(PHRASE+'\n\n')*12
    assert factor_phrases(text).text==text
    unique='A brief unrelated paragraph with no repeated information.'
    assert factor_phrases(unique).text==unique

def test_number_constraints_every_occurrence_preserved_crlf():
    text=''.join(f'- Request {i}: {PHRASE}; must not exceed {i}% for account {i}.\r\n' for i in range(1,25))
    result=factor_phrases(text)
    assert result.groups
    assert decode_phrases(result.text)==text
    assert TokenCounter().count(result.text)==result.tokens_after

def test_code_file_default_not_rewritten():
    code=('print("'+PHRASE+'")\n')*20
    job=CompressionService().compress_text(code,filename='file.py')
    assert job.model_ready()==job.markdown.markdown
    assert not job.summary()['model_ready_phrase_groups']

def test_verified_ast_layout_keeps_structure_and_preserves_fences():
    from askly_layer.layout_factoring import normalize_layout, _signature, _parser
    original='# Title\n\nSome text wraps across\nseveral lines.\n\n## Next section\n\n```python\nprint(  2  )\n```\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n'
    new=normalize_layout(original)
    assert _signature(_parser().parse(original))==_signature(_parser().parse(new))
    assert TokenCounter().count(new)<=TokenCounter().count(original)
    assert '```python\nprint(  2  )\n```' in new
