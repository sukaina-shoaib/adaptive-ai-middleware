import unittest
from business.engine import PromptEngineeringEngine
from business.domain import EngineerRequest
from model_infrastructure.configuration import ReleaseConfig
from tests.test_graphrepair44 import RecordingBackend

class Final49Tests(unittest.TestCase):
    def test_required_types_in_initial_guidance(self):
        candidate = dict(decision='optimize', groups=[dict(prompt='Explain the algorithm and provide its implementation.', tasks=[dict(id='T1', type='text'), dict(id='T2', type='code', deps=['T1'])])])
        backend = RecordingBackend(candidate)
        config = ReleaseConfig(single_pass=True, compact_plan=True, group_first=True, bounded_repair=True)
        request = EngineerRequest(prompt='Explain the algorithm and implement it.', selected_output_types=['text','code'])
        result = PromptEngineeringEngine(backend, config).engineer(request)
        self.assertEqual(result.action, 'ready')
        self.assertIn('Required task types for this request: ["text", "code"]', backend.messages[0]['content'])
        self.assertEqual(backend.calls, 1)

    def test_repair_focuses_on_missing_type(self):
        from business.semantic_policy import FinalSemanticPolicy
        import json
        messages = [{'role':'system','content':'initial'}, {'role':'user','content':json.dumps({'selected_output_types':['text','code']})}]
        candidate = {'groups':[{'tasks':[{'type':'text'}]}]}
        repair = FinalSemanticPolicy().review_messages(messages,candidate,ValueError('Selected output type missing'))
        self.assertEqual(json.loads(repair[1]['content'])['missing_required_output_types'], ['code'])
        self.assertIn('Return ALL required types', repair[0]['content'])
