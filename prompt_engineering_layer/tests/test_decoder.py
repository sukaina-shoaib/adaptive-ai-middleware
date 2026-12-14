import unittest
from model_infrastructure.inference import AcceleratedDecoder
from business.engine import PromptEngineeringEngine
from business.domain import EngineerRequest
from model_infrastructure.configuration import ReleaseConfig
from tests.test_final import SequenceBackend
class DecoderTests(unittest.TestCase):
    def test_fenced(self):
        self.assertEqual(AcceleratedDecoder().decode('```json\n{"action":"ready"}\n```'),{'action':'ready'})
    def test_end_marker(self):
        self.assertEqual(AcceleratedDecoder().decode('{"action":"ready"}<|im_end|>'),{'action':'ready'})
    def test_ambiguous(self):
        for raw in ['{} {}','{} prose','[]','{"action":']:
            with self.assertRaises(ValueError): AcceleratedDecoder().decode(raw)
    def test_context_payload(self):
        raw={'action':'ready','engineered_prompts':[{'job_id':'T1','output_type':'text','prompt':'Revise draft','context_used':'draft'}]}
        result=PromptEngineeringEngine(SequenceBackend(raw),ReleaseConfig()).engineer(EngineerRequest(prompt='Revise it',context={'draft':'Original'}))
        self.assertEqual(result.compression_input['protected_metadata']['job_context'],{'T1':{'draft':'Original'}})
