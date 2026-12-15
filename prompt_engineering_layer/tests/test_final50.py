import unittest
from business.engine import PromptEngineeringEngine
from business.domain import EngineerRequest
from model_infrastructure.configuration import ReleaseConfig
from tests.test_graphrepair44 import RecordingBackend

class Final50Tests(unittest.TestCase):
    def run_plan(self, tasks, types, action='ready', question='', **kwargs):
        candidate = dict(action=action, question=question, techniques=['instruction refinement'], constraints=[], tasks=tasks)
        backend = RecordingBackend(candidate)
        config = ReleaseConfig(single_pass=True, task_first=True, group_first=True, atomic_handoff=True)
        request = EngineerRequest(prompt='Example request', selected_output_types=types, **kwargs)
        result = PromptEngineeringEngine(backend, config).engineer(request)
        self.assertEqual(backend.calls, 1)
        return result

    def task(self, id, type, prompt, deps=None, refs=None):
        return dict(id=id, type=type, prompt=prompt, deps=deps or [], refs=refs or [])

    def test_dependent(self):
        result = self.run_plan([self.task('T1','code','Implement a queue.'), self.task('T2','diagram','Illustrate its operations.', ['T1'])], ['code','diagram'])
        self.assertEqual(result.action, 'ready')
        self.assertEqual(len(result.routing_groups), 1)
        self.assertIn('Illustrate', result.routing_groups[0]['prompt'])
        self.assertEqual(result.compression_input['contract_version'], '3.0')

    def test_independent_same_type(self):
        result = self.run_plan([self.task('T1','text','Explain clouds.'), self.task('T2','text','Write a poem.')], ['text'])
        self.assertEqual(len(result.routing_groups), 2)

    def test_clarification(self):
        result = self.run_plan([], ['chart'], 'clarify', 'What data should be charted?')
        self.assertEqual(result.action, 'clarify')
        self.assertFalse(result.compression_input)

    def test_missing_output(self):
        result = self.run_plan([self.task('T1','text','Explain search.')], ['text','code'])
        self.assertEqual(result.action, 'error')

    def test_context_and_styles(self):
        result = self.run_plan([self.task('T1','text','Explain the data in accessible language.')], ['text'], styles=['beginner','detailed'], source_content='A: 12')
        self.assertEqual(result.routing_groups[0]['context']['source_content'], 'A: 12')
        self.assertEqual(result.engineered_prompts[0].style, 'beginner, detailed')
