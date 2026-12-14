import unittest
from business.domain import EngineerRequest, PlanBuilder
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from tests.test_final import SequenceBackend
class ReleaseTests(unittest.TestCase):
    def test_context(self):
        req=EngineerRequest(prompt='Revise it',context={'draft':'Original text'})
        raw={'action':'ready','engineered_prompts':[{'job_id':'T1','output_type':'text','prompt':'Revise draft','context_used':'draft'}]}
        result=PromptEngineeringEngine(SequenceBackend(raw),ReleaseConfig()).engineer(req)
        self.assertEqual(result.compression_input['protected_metadata']['context_references'],{'T1':'draft'})
        raw['engineered_prompts'][0]['context_used']='invented'
        with self.assertRaises(ValueError): PlanBuilder().build_plan(raw,req)
    def test_chain(self):
        raw={'action':'ready','engineered_prompts':[{'job_id':f'T{i}','output_type':t,'prompt':t,'depends_on':[f'T{i-1}'] if i>1 else []} for i,t in enumerate(['text','code','diagram'],1)]}
        result=PlanBuilder().build_plan(raw,EngineerRequest(prompt='Plan then implement then diagram'))
        self.assertEqual(result.engineered_prompts[2].depends_on,['T2'])
