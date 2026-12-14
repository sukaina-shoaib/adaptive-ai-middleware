import unittest
from business.engine import PromptEngineeringEngine
from business.domain import EngineerRequest
from model_infrastructure.configuration import ReleaseConfig
from tests.test_final import SequenceBackend

class AtomicHandoffTests(unittest.TestCase):
    def run_plan(self, jobs, **request):
        backend = SequenceBackend({'action':'ready','engineered_prompts':jobs})
        engine = PromptEngineeringEngine(backend, ReleaseConfig(single_pass=True, atomic_handoff=True))
        response = engine.engineer(EngineerRequest(prompt='User request', **request))
        self.assertEqual(backend.calls, 1)
        return response

    def job(self, id, type, prompt, deps=()):
        return dict(job_id=id, output_type=type, prompt=prompt, depends_on=list(deps))

    def test_dependent_and_independent(self):
        r = self.run_plan([self.job('T1','code','Implement binary search.'), self.job('T2','diagram','Draw its flowchart.', ['T1']), self.job('T3','image','Draw a mountain.')])
        units = r.compression_input['compression_units']
        self.assertEqual(len(units),2)
        self.assertEqual(units[0]['output_types'],['code','diagram'])
        self.assertIn('Implement binary search.',units[0]['prompt'])
        self.assertIn('Draw its flowchart.',units[0]['prompt'])
        self.assertNotIn('jobs',units[0])
        self.assertTrue(units[0]['atomic'])
        self.assertEqual(units[0]['dependencies']['T2'],['T1'])
        self.assertEqual(r.routing_groups,units)

    def test_same_type(self):
        r=self.run_plan([self.job('T1','text','Explain rain.'),self.job('T2','text','Explain snow.')])
        self.assertEqual(len(r.routing_groups),2)

    def test_transitive(self):
        r=self.run_plan([self.job('T3','chart','Chart the results.', ['T2']),self.job('T2','text','Explain the results.', ['T1']),self.job('T1','code','Calculate results.')])
        self.assertEqual(len(r.routing_groups),1)
        self.assertEqual(r.routing_groups[0]['job_ids'],['T1','T2','T3'])

    def test_invalid_graph(self):
        r=self.run_plan([self.job('T1','code','Write code.', ['T1'])])
        self.assertEqual(r.action,'error')
        self.assertFalse(r.compression_input)
