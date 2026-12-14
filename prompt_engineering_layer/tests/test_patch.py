import unittest
from model_infrastructure.inference import generation_schema
from model_infrastructure.configuration import ReleaseConfig
from business.structured_plan import Compact
class PatchTests(unittest.TestCase):
    def test_compact_schema(self):
        schema=generation_schema(ReleaseConfig(compact_plan=True))
        self.assertEqual(set(schema['required']), {'decision','question','constraints','groups'})
        self.assertEqual(set(schema['$defs']['Task']['required']), {'id','type','deps'})
        self.assertFalse(schema['additionalProperties'])
    def test_legacy_schema(self):
        self.assertIn('engineered_prompts',generation_schema(ReleaseConfig())['properties'])
