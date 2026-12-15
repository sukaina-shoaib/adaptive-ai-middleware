from business.trained_plan import TrainedPlan
from business.domain import EngineerRequest, PlanBuilder
from business.grouping import RoutingGroupBuilder

def build(prompt, groups):
    req=EngineerRequest(prompt=prompt,selected_output_types=['text'])
    raw=dict(decision='optimize',groups=[dict(prompt=p,tasks=[dict(id=str(i),type='text')]) for i,p in enumerate(groups)])
    plan=TrainedPlan().build(raw,req,PlanBuilder(strict=True),safeguard=True)
    return RoutingGroupBuilder().build(plan,req)

def test_duplicate_groups():
    assert len(build('Explain DNS.', ['Explain DNS.','Explain DNS.'])) == 1

def test_missing_number():
    original='Explain DNS in under 150 words.'
    assert build(original,['Explain DNS.'])[0]['prompt']==original

def test_independent_groups():
    assert len(build('Explain DNS and describe photosynthesis.', ['Explain DNS.','Describe photosynthesis.']))==2

def test_exact_duplicate_task_ids():
    req=EngineerRequest(prompt='Design a database and diagram.',selected_output_types=['text','diagram'])
    group=dict(prompt=req.prompt,tasks=[dict(id='1',type='text'),dict(id='2',type='diagram',deps=['1'])])
    raw=dict(decision='optimize',groups=[group,group])
    plan=TrainedPlan().build(raw,req,PlanBuilder(strict=True),safeguard=True)
    assert len(RoutingGroupBuilder().build(plan,req))==1
    assert len(plan.engineered_prompts)==2
