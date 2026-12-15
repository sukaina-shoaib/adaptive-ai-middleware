import unittest
from business.engine import PromptEngineeringEngine
from business.domain import EngineerRequest
from model_infrastructure.configuration import ReleaseConfig
from tests.test_final import SequenceBackend


class Final48Tests(unittest.TestCase):
    def run_plan(self, *plans, context=None):
        backend = SequenceBackend(*plans)
        config = ReleaseConfig(single_pass=True, compact_plan=True,
                               group_first=True, atomic_handoff=True,
                               bounded_repair=True)
        request = EngineerRequest(prompt='Explain DNS and illustrate it.',
                                  selected_output_types=['text', 'diagram'],
                                  styles=['beginner', 'detailed'],
                                  context=context or {})
        return PromptEngineeringEngine(backend, config).engineer(request)

    def candidate(self, refs=None):
        return dict(decision='optimize', groups=[
            dict(prompt='Explain DNS.', tasks=[dict(id='T1', type='text')]),
            dict(prompt='Illustrate the explanation.', refs=refs or [],
                 tasks=[dict(id='T2', type='diagram', deps=['T1'])])])

    def test_dependency_reference_and_grouping(self):
        result = self.run_plan(self.candidate(['T1']))
        self.assertEqual(result.action, 'ready')
        self.assertEqual(result.metrics['attempts'], 1)
        self.assertEqual(len(result.routing_groups), 1)
        group = result.routing_groups[0]
        self.assertEqual(group['output_types'], ['text', 'diagram'])
        self.assertEqual(group['dependencies']['T2'], ['T1'])
        self.assertEqual(group['context'], {})
        self.assertEqual(group['styles'], ['beginner', 'detailed'])
        self.assertIn('Explain DNS.', group['prompt'])
        self.assertIn('Illustrate the explanation.', group['prompt'])

    def test_real_source_is_preserved(self):
        result = self.run_plan(self.candidate(['T1']), context={'T1': 'source'})
        self.assertEqual(result.routing_groups[0]['context'], {'T1': 'source'})

    def test_unknown_source_still_rejected(self):
        bad = self.candidate(['missing'])
        result = self.run_plan(bad, bad)
        self.assertEqual(result.action, 'error')
        self.assertFalse(result.compression_input)

    def test_missing_output_repair(self):
        incomplete = self.candidate()
        incomplete['groups'].pop()
        result = self.run_plan(incomplete, self.candidate())
        self.assertEqual(result.action, 'ready')
        self.assertEqual(result.metrics['attempts'], 2)

    def test_missing_output_still_rejected(self):
        incomplete = self.candidate()
        incomplete['groups'].pop()
        result = self.run_plan(incomplete, incomplete)
        self.assertEqual(result.action, 'error')
        self.assertFalse(result.compression_input)
