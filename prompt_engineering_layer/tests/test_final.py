import unittest
from business.domain import EngineerRequest
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from model_infrastructure.configuration import CheckpointVerifier
class SequenceBackend:
    def __init__(self,*items): self.items=iter(items); self.calls=0
    def generate(self,messages):
        self.calls+=1; item=next(self.items)
        if isinstance(item,Exception): raise item
        return item

def plan(style='',deps=None):
    return {'action':'ready','constraints':['No recursion'],'engineered_prompts':[{'job_id':'T1','output_type':'code','prompt':'Write factorial code without recursion. '+style,'style':style,'depends_on':deps or []}]}
class FinalTests(unittest.TestCase):
    def test_adapter(self): CheckpointVerifier().verify(ReleaseConfig(adapter='models/final43_candidate'))
    def test_single_call_and_packet(self):
        b=SequenceBackend(plan('beginner-friendly, step-by-step')); req=EngineerRequest(prompt='Write factorial code without recursion.',styles=['beginner-friendly','step-by-step'],selected_output_types=['code'],source_content='Original source')
        r=PromptEngineeringEngine(b,ReleaseConfig()).engineer(req)
        self.assertEqual(b.calls,1); self.assertEqual(r.compression_input['original_request'],req.model_dump()); self.assertEqual(r.compression_input['protected_metadata']['styles'],req.styles)
    def test_repair(self):
        b=SequenceBackend(plan(deps=['T1']),plan('formal')); r=PromptEngineeringEngine(b,ReleaseConfig()).engineer(EngineerRequest(prompt='Write factorial code',styles=['formal'])); self.assertEqual(r.action,'ready'); self.assertEqual(b.calls,2)
    def test_failure(self):
        b=SequenceBackend(plan(deps=['T1']),plan(deps=['T1'])); r=PromptEngineeringEngine(b,ReleaseConfig()).engineer(EngineerRequest(prompt='Write factorial code')); self.assertFalse(r.compression_input); self.assertIn('failure',r.metrics); self.assertEqual(b.calls,2)
    def test_clarify(self):
        b=SequenceBackend({'action':'clarify','question':'Please supply the paragraph.'}); r=PromptEngineeringEngine(b,ReleaseConfig()).engineer(EngineerRequest(prompt='Rewrite the paragraph')); self.assertFalse(r.compression_input); self.assertEqual(b.calls,1)

    def test_style_metadata_no_retry(self):
        b=SequenceBackend(plan('code')); r=PromptEngineeringEngine(b,ReleaseConfig()).engineer(EngineerRequest(prompt='Write factorial code',styles=['formal','step-by-step'])); self.assertEqual(b.calls,1); self.assertIn('formal',r.engineered_prompts[0].style)
    def test_repair_original_payload(self):
        from business.engine import PromptGuidance
        g=PromptGuidance(); m=g.build_system_prompt({'prompt':'Original request'}); self.assertEqual(g.repair(m,ValueError('cycle'),{})[-1],m[-1])
