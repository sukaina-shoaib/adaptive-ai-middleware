import unittest
from business.domain import EngineerRequest,PlanBuilder
from business.grouping import RoutingGroupBuilder
class GroupTests(unittest.TestCase):
    def groups(self, types, deps):
        req=EngineerRequest(prompt='Test')
        plan=PlanBuilder().build_plan({'action':'ready','engineered_prompts':[dict(job_id=str(i),output_type=t,prompt='Task '+str(i),depends_on=[str(d) for d in deps[i]]) for i,t in enumerate(types)]},req)
        return RoutingGroupBuilder().build(plan,req)
    def test_independent(self): self.assertEqual(len(self.groups(['code','diagram'],[[],[]])),2)
    def test_dependent(self): self.assertEqual(len(self.groups(['code','diagram'],[[],[0]])),1)
    def test_same_type(self): self.assertEqual(len(self.groups(['text','text'],[[],[]])),2)
    def test_mixed(self): self.assertEqual(len(self.groups(['code','diagram','text'],[[],[0],[]])),2)
    def test_transitive(self): self.assertEqual(len(self.groups(['code','diagram','text'],[[],[0],[1]])),1)
    def test_order(self): self.assertEqual(self.groups(['diagram','code'],[[1],[]])[0]['job_ids'],['1','0'])
