from business.trained_plan import TrainedPlan
from business.domain import EngineerRequest, PlanBuilder
from business.grouping import RoutingGroupBuilder

def test_dependency_merge_and_independent_task():
    req=EngineerRequest(prompt='Implement a stack, explain it, and draw a forest.',selected_output_types=['code','text','image'],styles=['beginner'])
    raw=dict(decision='split',question='irrelevant',groups=[dict(prompt='Implement a stack.',tasks=[dict(id='A',type='code')]),dict(prompt='Explain the implementation.',tasks=[dict(id='B',type='text',deps=['A'])]),dict(prompt='Draw a forest.',tasks=[dict(id='C',type='image')])])
    plan=TrainedPlan().build(raw,req,PlanBuilder(strict=True))
    groups=RoutingGroupBuilder().build(plan,req)
    assert len(groups)==2
    assert groups[0]['prompt']=='Implement a stack.\n\nExplain the implementation.'
    assert groups[1]['prompt']=='Draw a forest.'
    assert not plan.question

def test_group_membership_without_edges():
    req=EngineerRequest(prompt='Explain with diagram',selected_output_types=['text','diagram'])
    raw=dict(decision='optimize',groups=[dict(prompt='Explain and illustrate.',tasks=[dict(id='A',type='text'),dict(id='B',type='diagram')])])
    plan=TrainedPlan().build(raw,req,PlanBuilder(strict=True))
    assert len(RoutingGroupBuilder().build(plan,req))==1

def test_engine_contract():
    from business.engine import PromptEngineeringEngine
    from model_infrastructure.configuration import ReleaseConfig
    from tests.test_final53 import Backend
    raw=dict(decision='optimize',question='',constraints=[],groups=[dict(prompt='Implement and explain the same program.',tasks=[dict(id='A',type='code',deps=[]),dict(id='B',type='text',deps=['A'])],refs=[],styles=['beginner'])])
    backend=Backend(raw)
    config=ReleaseConfig(version='final-6.1',single_pass=True,compact_plan=True,group_first=True,atomic_handoff=True)
    result=PromptEngineeringEngine(backend,config).engineer(EngineerRequest(prompt='Write code and explain it.',selected_output_types=['code','text'],styles=['beginner']))
    assert result.action=='ready'
    assert len(backend.calls)==1
    assert len(result.compression_input['compression_units'])==1
    assert result.routing_groups[0]['prompt']==raw['groups'][0]['prompt']
