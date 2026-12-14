import unittest
from business.structured_plan import CompactPlan
from business.domain import EngineerRequest, PlanBuilder
from business.engine import PromptEngineeringEngine
from model_infrastructure.configuration import ReleaseConfig
from tests.test_final import SequenceBackend
class CompactTests(unittest.TestCase):
    def run_plan(self,p,req=None):
        b=SequenceBackend(p)
        e=PromptEngineeringEngine(b,ReleaseConfig(single_pass=True,atomic_handoff=True,group_first=True,compact_plan=True,bounded_repair=False))
        return e.engineer(req or EngineerRequest(prompt='Write code and its flowchart'))
    def group(self,types=('code','diagram'),deps=True):
        return dict(prompt='Implement the algorithm and draw its matching flowchart.',tasks=[dict(id=f'T{i}',type=t,deps=[f'T{i-1}'] if i>1 and deps else []) for i,t in enumerate(types,1)])
    def test_unified(self):
        g=self.group();r=self.run_plan(dict(decision='optimize',groups=[g]));self.assertEqual(r.routing_groups[0]['prompt'],g['prompt']);self.assertEqual(r.metrics['attempts'],1)
    def test_invalid_group(self):
        r=self.run_plan(dict(decision='optimize',groups=[self.group(deps=False)]));self.assertEqual(r.action,'error');self.assertFalse(r.compression_input)
    def test_source(self):
        g=self.group();g['refs']=['missing'];self.assertEqual(self.run_plan(dict(decision='optimize',groups=[g])).action,'error')
    def test_clarify(self):
        self.assertEqual(self.run_plan(dict(decision='clarify',question='Please attach the file.')).action,'clarify')
    def test_preserve(self):
        g=self.group(('text',));r=self.run_plan(dict(decision='preserve',groups=[g]),EngineerRequest(prompt='I am tired'));self.assertEqual(r.routing_groups[0]['prompt'],'I am tired')
    def test_split(self):
        a=self.group(('code',));b=dict(prompt='Draw a flower',tasks=[dict(id='T2',type='image')]);r=self.run_plan(dict(decision='split',groups=[a,b]));self.assertEqual(len(r.routing_groups),2)
