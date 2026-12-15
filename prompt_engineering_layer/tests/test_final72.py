import pytest
from business.trained_plan import TrainedPlan
from business.domain import EngineerRequest, PlanBuilder
from business.grouping import RoutingGroupBuilder

def test_missing_deliverable_preserves_original():
    req=EngineerRequest(prompt='Design a database and draw its ER diagram.', selected_output_types=['text','diagram'])
    raw=dict(decision='optimize',groups=[dict(prompt='Design a database.',tasks=[dict(id='T1',type='text')])])
    plan=TrainedPlan().build(raw,req,PlanBuilder(strict=True),safeguard=True,preserve_missing=True)
    groups=RoutingGroupBuilder().build(plan,req)
    assert len(groups)==1 and groups[0]['prompt']==req.prompt
    assert set(groups[0]['output_types'])=={'text','diagram'}
    assert 'original fallback' in plan.techniques

def test_missing_type_multiple_groups_rejected():
    req=EngineerRequest(prompt='Explain DNS, explain tides and draw a tree.',selected_output_types=['text','diagram'])
    raw=dict(decision='split',groups=[dict(prompt=p,tasks=[dict(id=str(i),type='text')]) for i,p in enumerate(['Explain DNS.','Explain tides.'])])
    with pytest.raises(ValueError):
        TrainedPlan().build(raw,req,PlanBuilder(strict=True),safeguard=True,preserve_missing=True)
