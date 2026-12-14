import unittest
from business.domain import EngineerRequest
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from tests.test_final import SequenceBackend

def plan(prompt, typ='text', refs=''):
    return {'action':'ready','engineered_prompts':[{'job_id':'T1','output_type':typ,'prompt':prompt,'context_used':refs}]}

class Semantic22Tests(unittest.TestCase):
    def run_case(self, req, *responses):
        backend=SequenceBackend(*responses)
        return PromptEngineeringEngine(backend,ReleaseConfig(semantic_audit=True)).engineer(req)
    def test_audit_correction(self):
        r=self.run_case(EngineerRequest(prompt='sont give code',styles=['quick','detailed']),plan('Give code'),plan('Explain without code, directly but comprehensively.'))
        self.assertIn('without code',r.routing_groups[0]['prompt']); self.assertEqual(r.metrics['attempts'],2)
    def test_missing_source(self):
        r=self.run_case(EngineerRequest(prompt='Summarize attached PDF'),plan('Summarize PDF'),{'action':'clarify','question':'Please provide the PDF.'})
        self.assertEqual(r.action,'clarify'); self.assertFalse(r.compression_input)
    def test_audit_failure_closed(self):
        r=self.run_case(EngineerRequest(prompt='Explain'),plan('Explain'),ValueError('invalid audit'))
        self.assertEqual(r.action,'error'); self.assertFalse(r.compression_input)
    def test_chart(self):
        p=plan('Plot the supplied values','chart','data'); r=self.run_case(EngineerRequest(prompt='Plot it',context={'data':[1,2]},selected_output_types=['chart']),p,p)
        self.assertEqual(r.routing_groups[0]['output_types'],['chart']); self.assertEqual(r.routing_groups[0]['context'],{'data':[1,2]})
    def test_old_context(self):
        p=plan('Explain the earlier design',refs='session_records'); r=self.run_case(EngineerRequest(prompt='Explain the first design',context={'session_records':[{'prompt':'First design'},{'prompt':'Second design'}]}),p,p)
        self.assertEqual(len(r.routing_groups[0]['context']['session_records']),2)
    def test_invented_reference(self):
        p=plan('Explain',refs='invented'); r=self.run_case(EngineerRequest(prompt='Explain'),plan('Explain'),p)
        self.assertEqual(r.action,'error')
