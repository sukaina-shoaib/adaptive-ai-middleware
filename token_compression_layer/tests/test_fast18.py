from types import SimpleNamespace
import numpy as np
from askly_layer.prompt_ast import reduce_subtrees
from askly_layer.ocr_quality import OCRReading, read_image
from PIL import Image

class Mini:
    def encode(self,texts,**kwargs): return np.array([[1.,0.] for _ in texts])
class NLI:
    config=SimpleNamespace(id2label={0:'neutral',1:'contradiction',2:'entailment'})
    def __init__(self,accept): self.accept=accept
    def predict(self,pairs,**kwargs): return np.array([[0,0,12] if self.accept(a,b) else [0,12,0] for a,b in pairs])

def test_subtree_candidate_and_rollback():
    text='Explain the topic in a very very clear manner.'
    result=reduce_subtrees(text,model_pair=(Mini(),NLI(lambda a,b:True)))
    assert result.tokens_after<result.tokens_before and result.groups==1
    denied=reduce_subtrees(text,model_pair=(Mini(),NLI(lambda a,b:False)))
    assert denied.text==text and denied.pairs_checked>0

def test_subtree_preserves_numeric_and_identifier_facts():
    text='Explain the topic with exactly 5 Kubernetes API examples.'
    result=reduce_subtrees(text,model_pair=(Mini(),NLI(lambda a,b:True)))
    assert '5' in result.text and 'API' in result.text

def test_sparse_ocr_retry(monkeypatch):
    from askly_layer import ocr_quality
    calls=[]
    def fake(image,*,fast,psm=3):
        calls.append(psm)
        return OCRReading('Readable text',95,True,False,2) if psm==11 else OCRReading('',0,False,False,0)
    monkeypatch.setattr(ocr_quality,'_read_image',fake)
    assert read_image(Image.new('RGB',(100,100)),fast=True).accepted
    assert calls==[3,11]

def test_medium_confidence_ocr_retry(monkeypatch):
    from askly_layer import ocr_quality
    def fake(image,*,fast,psm=3):
        return OCRReading('better text',94,True,False,10) if psm==11 else OCRReading('noisy text',82,True,False,10)
    monkeypatch.setattr(ocr_quality,'_read_image',fake)
    assert read_image(Image.new('RGB',(100,100)),fast=True).confidence==94

def test_retry_does_not_drop_coverage(monkeypatch):
    from askly_layer import ocr_quality
    def fake(image,*,fast,psm=3):
        return OCRReading('short text',99,True,False,2) if psm==11 else OCRReading('original text',82,True,False,10)
    monkeypatch.setattr(ocr_quality,'_read_image',fake)
    assert read_image(Image.new('RGB',(100,100)),fast=True).word_count==10


def test_comparison_unique_entities_survive_even_if_models_accept():
    for text in ('Compare Docker containers and virtual machines.',
                 'Explain encryption and authentication in network security.',
                 'Describe the advantages and disadvantages of cloud computing.',
                 'Explain why users should not share private passwords.'):
        result=reduce_subtrees(text,model_pair=(Mini(),NLI(lambda a,b:True)))
        assert result.text==text
        assert result.rejection_counts.get('unique_leaf_protected',0)>0
