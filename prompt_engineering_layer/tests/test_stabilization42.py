import unittest
from tests import test_compact35 as helpers
from business.domain import EngineerRequest
class StabilizationTests(unittest.TestCase):
    def test_decision_normalization(self):
        t=helpers.CompactTests(); a=t.group(('code',)); b=dict(prompt='Draw a flower',tasks=[dict(id='T2',type='image')]); r=t.run_plan(dict(decision='optimize',groups=[a,b])); self.assertEqual(r.action,'ready'); self.assertEqual(r.techniques,['split']); self.assertEqual(len(r.routing_groups),2)
    def test_single_group_label(self):
        t=helpers.CompactTests(); r=t.run_plan(dict(decision='split',groups=[t.group()])); self.assertEqual(r.action,'ready'); self.assertEqual(r.techniques,['optimize'])
    def test_source_retention(self):
        t=helpers.CompactTests(); r=t.run_plan(dict(decision='optimize',groups=[t.group(('chart',))]),EngineerRequest(prompt='Draw a chart',source_content='Monday 12, Tuesday 18')); self.assertEqual(r.routing_groups[0]['context']['source_content'],'Monday 12, Tuesday 18')
    def test_context_retention(self):
        t=helpers.CompactTests(); r=t.run_plan(dict(decision='optimize',groups=[t.group(('text',))]),EngineerRequest(prompt='Explain second design',context={'second':'event driven architecture'})); self.assertEqual(r.routing_groups[0]['context']['second'],'event driven architecture')
