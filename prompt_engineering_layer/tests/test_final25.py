import unittest,tempfile
from pathlib import Path
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from data.sqlite_storage import SQLiteStorage
from persistence.repositories import ExactResultRepository
from business.domain import EngineerRequest
from tests.test_final import SequenceBackend
from tests.test_semantic22 import plan
class Final25Tests(unittest.TestCase):
    def test_cache_exact_context(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'sha256.txt').write_text('test')
            b=SequenceBackend(plan('Explain ML.'),plan('Explain ML again.'))
            e=PromptEngineeringEngine(b,ReleaseConfig(adapter=d,single_pass=True,exact_cache=True),results=ExactResultRepository(SQLiteStorage(str(Path(d,'db')))))
            q=EngineerRequest(prompt='Explain ML')
            self.assertEqual(e.engineer(q).metrics['attempts'],1)
            self.assertEqual(e.engineer(q).metrics['attempts'],0)
            self.assertEqual(e.engineer(q.model_copy(update={'context':{'turn_1':'different'}})).metrics['attempts'],1)
    def test_missing_type(self):
        e=PromptEngineeringEngine(SequenceBackend(plan('Explain ML.')),ReleaseConfig(single_pass=True))
        r=e.engineer(EngineerRequest(prompt='Explain ML and draw diagram',selected_output_types=['text','diagram']))
        self.assertEqual(r.action,'error'); self.assertFalse(r.compression_input); self.assertIn('omitted',r.question)
