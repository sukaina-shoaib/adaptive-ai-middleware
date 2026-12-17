import json
from unittest.mock import patch
import numpy as np
from askly_layer import packet_ast_v99 as v
from askly_layer.tree99 import StructuralAST
from askly_layer.tokenizer import TokenCounter
from askly_layer.phrase_factoring import decode_phrases

class Mini:
    def encode(self, values, **kw):
        return np.ones((len(values),4))
class NLI: pass
counter=TokenCounter()
r=v.PacketASTReducer(counter,(Mini(),NLI()))
cv="""Example Student
Software Engineering Student · Example University
S U M M A R Y
Fourth-year student with practical experience building full-stack applications and machine
learning systems. Comfortable working across the stack from database design to interfaces.
Looking to contribute to a team where I can learn quickly.
S K I L L S
Languages: Python, Java, SQL
Frameworks: Flask, Spring Boot, React
P R O J E C T S
Weather Forecasting Web App
Python · Flask · SQL
– Developed a live platform that pulls real-time data from a third-party API and displays forecasts
with personalized alerts.
– Structured the back end using MVC architecture and three design patterns.
E D U C A T I O N
B.Sc. Software Engineering 2023 – 2027
"""
unique="Explain the provided PDF document in a structured and detailed manner."
bad="Pulls real-time data from a third-party API."
near="The application provides weather forecasts for multiple cities. The application provides forecasts for cities."
contradiction="Explain why access is allowed. Explain why access is denied."
protected="Keep exactly 5 examples. Keep exactly 5 examples."
repeat="Explain binary search in simple terms. Explain binary search in simple terms."
code="\x60\x60\x60python\nS U M M A R Y\nprint('hello')\n\x60\x60\x60"
long="\n".join("Section "+str(i)+": The application provides real time weather forecasts for multiple cities and supports personalised user alerts." for i in range(16))
tree=StructuralAST(cv)
stats=tree.statistics()
assert stats['ast_sections']>=4 and stats['ast_blocks']>=10 and stats['ast_sentences']>=4,stats
assert ''.join(cv[b.start:b.end] for b in tree.blocks())==cv
assert StructuralAST(code).normalize_headings()[0]==code
print('CV AST:',{k:stats[k] for k in ('ast_sections','ast_blocks','ast_sentences','ast_words')})
with patch.object(v,'_nli_batch',lambda model,pairs,**kw:[True]*len(pairs)):
    for value in [unique,bad,contradiction,protected,code]:
        actual,a=r.prompt(value)
        assert actual==value,(value,actual,a)
    actual,a=r.prompt(near)
    assert actual==near.split('. ')[0]+'.', (actual,a)
    assert a['embedded_nodes']>0 and a['pairs_checked']>0
    assert r.prompt(repeat)[0]==repeat.split('. ')[0]+'.'
    with patch.object(v,'_nli_batch',lambda *args,**kwargs:[False]*len(args[1])):
        assert r.prompt(near)[0]==near
    # Distinct CV content remains; spaced headers normalized.
    doc,a=r.document(cv)
    assert 'third-party API' in doc and 'S U M M A R Y' not in doc and 'SUMMARY' in doc
    assert a['heading_layout_edits']>=4 and a['candidate_pairs']>0
    assert a['embedded_nodes']>0 and a['pairs_checked']>0,(doc,a)
    print('CV:',counter.count(cv),'->',counter.count(doc),counter.name, 'heading edits',a['heading_layout_edits'])
    out,a=r.document(long)
    assert decode_phrases(out)==long and a['exact_roundtrip']
    assert counter.count(out)<counter.count(long),a
    print('Repeated document:',counter.count(long),'->',counter.count(out),counter.name)
    unit={'unit_id':'G1','prompt':repeat,'atomic':True,'source_material':{'D1':{'text':long,'kind':'document'}}}
    out,m=v.compress_unit(unit,None,counter,r.model_pair)
    assert decode_phrases(json.loads(out.split(v.MARKER,1)[1])['D1']['text'])==long
    assert m['before']-m['after']==m['content_tokens_saved']+m['envelope_tokens_saved']+m['serialization_boundary_delta']
    assert m['content_tokens_saved']==m['ast_adt_tokens_saved']+m['layout_tokens_saved']
print('PASS: actual AST offsets and phrase codec, mocked MiniLM/NLI, sentence guards, exact source reconstruction, metrics')
