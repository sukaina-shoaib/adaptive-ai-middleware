from business.trained_plan import TrainedPlan
from business.domain import EngineerRequest, PlanBuilder
from business.grouping import RoutingGroupBuilder

def test_missing_confirmed_type_single_component():
    req=EngineerRequest(prompt='Write code and explain it with a diagram.', selected_output_types=['code','text','diagram'])
    raw=dict(decision='split',groups=[dict(prompt='Write code.',tasks=[dict(id='A',type='code')]),dict(prompt='Explain the code with a diagram.',tasks=[dict(id='B',type='diagram',deps=['A'])])])
    plan=TrainedPlan().build(raw,req,PlanBuilder(strict=True),recover_types=True)
    groups=RoutingGroupBuilder().build(plan,req)
    assert len(groups)==1
    assert set(groups[0]['output_types'])==set(req.selected_output_types)
    assert 'Explain the code' in groups[0]['prompt']
