import unittest
from tests.test_final import SequenceBackend
from model_infrastructure.configuration import ReleaseConfig
from business.engine import PromptEngineeringEngine
from business.domain import EngineerRequest

def group(prompt, tasks, refs=None):
    return dict(prompt=prompt,tasks=[dict(id=i,type=t,deps=d) for i,t,d in tasks],refs=refs or [])
def plan(*groups, constraints=None):
    return dict(decision='split' if len(groups)>1 else 'optimize',groups=list(groups),constraints=constraints or [])
class FinalPolicyTests(unittest.TestCase):
    def run_review(self, first, second, req):
        b=SequenceBackend(first,second)
        e=PromptEngineeringEngine(b,ReleaseConfig(single_pass=True,compact_plan=True,group_first=True,atomic_handoff=True,final_review=True))
        r=e.engineer(req); self.assertEqual(b.calls,2); return r
    def test_split_correction(self):
        a=group('Draw a tree',[('T1','image',[])])
        b=group('Write SQL',[('T2','code',[])])
        r=self.run_review(plan(a),plan(a,b),EngineerRequest(prompt='Draw a tree and separately write SQL'))
        self.assertEqual(len(r.routing_groups),2)
    def test_dependency_and_constraints(self):
        g=group('Implement a stack without recursion and draw its flowchart',[('T1','code',[]),('T2','diagram',['T1'])])
        r=self.run_review({},plan(g,constraints=['No recursion']),EngineerRequest(prompt=g['prompt']))
        self.assertEqual(r.routing_groups[0]['output_types'],['code','diagram']);self.assertEqual(r.routing_groups[0]['prompt'],g['prompt']);self.assertEqual(r.constraints,['No recursion']);self.assertEqual(r.relationships,['T2 depends on T1'])
    def test_clarify_correction(self):
        g=group('Summarize attached file',[('T1','text',[])])
        r=self.run_review(plan(g),dict(decision='clarify',question='Please attach the file.'),EngineerRequest(prompt=g['prompt']))
        self.assertEqual(r.action,'clarify');self.assertFalse(r.compression_input)
    def test_invalid_review_fails_closed(self):
        g=group('Explain DNS',[('T1','text',[])])
        r=self.run_review(plan(g),{},EngineerRequest(prompt=g['prompt']))
        self.assertEqual(r.action,'error');self.assertFalse(r.compression_input)
    def test_context(self):
        g=group('Explain event-driven architecture',[('T1','text',[])],['second'])
        r=self.run_review({},plan(g),EngineerRequest(prompt='Explain the second design',context={'second':'event-driven architecture'}))
        self.assertEqual(r.routing_groups[0]['context'],{'second':'event-driven architecture'})
