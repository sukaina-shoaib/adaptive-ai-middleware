from test_prompt_ast import Mini, NLI, A, B
from askly_layer.prompt_ast import factor_prompt
from askly_layer.phrase_factoring import literal_spans

def test_scope_alternative_and_diagnostics():
    source=A+' '+B
    nli=NLI(lambda a,b: (a in (A,B) and b in (A,B)) or (a==source and b==B) or (b==source and a==B))
    r=factor_prompt(source,model_pair=(Mini(),nli))
    assert r.text==B or r.text==source
    assert r.rejection_counts.get('scope_nli',0)>=1

def test_ocr_spans_are_source_mapped():
    text='> OCR transcription (unverified; original image authoritative):\n> Repeated technical statement.\n> Repeated technical statement.\n'
    spans=literal_spans(text)
    assert sum(text[a:b]=='Repeated technical statement.' for a,b in spans)==2
