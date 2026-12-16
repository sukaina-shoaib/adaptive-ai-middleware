"""Prompt-specific instruction AST pruning, with controlled model doubles."""
from types import SimpleNamespace
import numpy as np
from askly_layer.prompt_ast import PromptAST, factor_prompt
from askly_layer.service import CompressionService
from askly_layer import prompt_ast

A='Explain cloud computing in simple words.'
B='Use simple words when explaining cloud computing.'

class Mini:
    def encode(self, texts, **kwargs):
        return np.asarray([[1.,0.] for _ in texts])

class NLI:
    config=SimpleNamespace(id2label={0:'neutral',1:'contradiction',2:'entailment'})
    def __init__(self, accept): self.accept=accept;self.calls=[]
    def predict(self,pairs,**kwargs):
        self.calls.extend(pairs)
        return np.asarray([[0,0,12] if self.accept(a,b) else [0,12,0] for a,b in pairs])

def test_single_paragraph_instructions_and_direct_pruning():
    source=A+'\n'+B
    assert len(PromptAST(source).nodes)==2
    nli=NLI(lambda a,b:True)
    r=factor_prompt(source,model_pair=(Mini(),nli))
    assert r.text==A
    assert r.prompt_pruned_instructions==1
    assert r.unique_blocks_embedded==2
    assert r.pairs_checked==3
    assert r.prompt_context_pairs_checked==2
    assert len(nli.calls)==6

def test_protect_numeric_variants_and_separate_scopes():
    source='Use exactly 3 replicas. Use exactly 5 replicas.\n\n'+A+'\n\n'+B
    r=factor_prompt(source,model_pair=(Mini(),NLI(lambda a,b:True)))
    assert r.text==source and r.prompt_pruned_instructions==0

def test_reject_non_equivalent_or_negated_instruction():
    source='Use a public server. Do not use a public server.'
    r=factor_prompt(source,model_pair=(Mini(),NLI(lambda a,b:False)))
    assert r.text==source and r.pairs_checked==1

def test_whole_scope_rollback_on_context_rejection():
    source=A+' '+B
    r=factor_prompt(source,model_pair=(Mini(),NLI(lambda a,b: a==A and b==B or a==B and b==A)))
    assert r.text==source and r.prompt_pruned_instructions==0 and r.prompt_context_pairs_checked>0

def test_final_global_rollback():
    source=A+' '+B+'\n\nPreserve YAML inputs.'
    nli=NLI(lambda a,b: 'Preserve YAML inputs.' not in a and 'Preserve YAML inputs.' not in b)
    r=factor_prompt(source,model_pair=(Mini(),nli))
    assert r.text==source and r.status=='prompt_whole_validation_rejected'

def test_service_prompt_and_canonical_handoff(monkeypatch):
    monkeypatch.setattr(prompt_ast,'_models',lambda:(Mini(),NLI(lambda a,b:True)))
    source=A+' '+B
    job=CompressionService(profile='fast').compress_prompt(source)
    assert job.model_ready()==A
    assert job.dispatch_payload('canonical')['text']==source
    assert job.dispatch_payload()['text']==A
    m=job.summary()
    assert m['prompt_mode'] and m['prompt_pruned_instructions']==1
    assert m['model_ready_ast_adt_tokens_saved']>0
    assert m['model_ready_reference_groups']==0
    assert m['exact_markdown_reconstruction_verified']
    assert not job.dispatch_payload()['readable_statement_references']

def test_unavailable_models_keep_original(monkeypatch):
    def fail():raise RuntimeError('offline')
    monkeypatch.setattr(prompt_ast,'_models',fail)
    r=factor_prompt(A+' '+B)
    assert r.text==A+' '+B and 'unavailable' in r.status

def test_structured_markdown_excluded():
    source='- '+A+'\n- '+B+'\n\n> '+A+' '+B+'\n\n```text\n'+A+' '+B+'\n```\n'
    assert factor_prompt(source,model_pair=(Mini(),NLI(lambda a,b:True))).text==source

def test_shared_tail_lift_retains_instruction_in_plain_language():
    shared='Every explanation must preserve technical accuracy and use simple language.'
    source='\n\n'.join(f'Explain topic {i}. '+shared for i in range(1,6))
    result=factor_prompt(source,model_pair=(Mini(),NLI(lambda a,b:True)))
    assert result.text.startswith(shared+'\n\n')
    assert result.text.count(shared)==1
    assert all(f'Explain topic {i}.' in result.text for i in range(1,6))
    assert result.prompt_pruned_instructions==4
    assert result.prompt_context_pairs_checked==6
    assert result.tokens_after<result.tokens_before
    denied=factor_prompt(source,model_pair=(Mini(),NLI(lambda a,b:False)))
    assert denied.text==source and not denied.prompt_pruned_instructions

def test_shared_lift_not_allowed_if_scope_does_not_cover_every_paragraph():
    shared='Provide clear examples and preserve accuracy.'
    source='Explain networking. '+shared+'\n\nExplain storage. '+shared+'\n\nExplain containers.'
    assert factor_prompt(source,model_pair=(Mini(),NLI(lambda a,b:False))).text==source

def test_upstream_optimized_prompt_validation_rejects_fact_change():
    from askly_layer.prompt_ast import validate_optimized_prompt
    original='Use 3 replicas in the deployment.'
    candidate='Use 2 replicas in the deployment.'
    selected,audit=validate_optimized_prompt(original,candidate,model_pair=(Mini(),NLI(lambda a,b:True)))
    assert selected==original and not audit['accepted']

def test_upstream_optimized_prompt_validation_uses_both_models():
    from askly_layer.prompt_ast import validate_optimized_prompt
    selected,audit=validate_optimized_prompt(A,B,model_pair=(Mini(),NLI(lambda a,b:True)))
    assert selected==B and audit['accepted'] and audit['nli_pairs_checked']==1
    selected,audit=validate_optimized_prompt(A,B,model_pair=(Mini(),NLI(lambda a,b:False)))
    assert selected==A and not audit['accepted']
