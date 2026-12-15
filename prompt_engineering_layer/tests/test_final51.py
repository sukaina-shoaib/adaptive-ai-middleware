from business.adaptive_plan import AdaptivePlan
from business.domain import EngineerRequest, PlanBuilder
import pytest


def candidate(tasks, question=''):
    return dict(action='ready', question=question, techniques=['instruction refinement'], constraints=[], tasks=tasks)


def task(id, type, deps=(), refs=()):
    return dict(id=id, type=type, prompt='Complete the requested deliverable.', deps=list(deps), refs=list(refs))


def test_duplicate_dependency_reference():
    req = EngineerRequest(prompt='Analyze data and chart results.', selected_output_types=['code','chart','text'], source_content='A: 12')
    raw = candidate([task('T1','code',refs=['source_content']), task('T2','chart',['T1'],['T1']), task('T3','text',['T2'],['T2'])])
    plan = AdaptivePlan().build(raw, req, PlanBuilder(strict=True))
    assert plan.engineered_prompts[1].context_used == ''
    assert plan.engineered_prompts[2].depends_on == ['T2']
    assert len(plan.relationships) == 2


def test_real_source_collision_preserved():
    req = EngineerRequest(prompt='Use source.', context={'T1':'actual source'})
    plan = AdaptivePlan().build(candidate([task('T1','code'),task('T2','chart',['T1'],['T1'])]), req, PlanBuilder(strict=True))
    assert plan.engineered_prompts[1].context_used == 'T1'


def test_unknown_reference_rejected():
    with pytest.raises(ValueError, match='Invalid source reference'):
        AdaptivePlan().build(candidate([task('T1','chart',refs=['missing'])]), EngineerRequest(prompt='Chart data.'), PlanBuilder(strict=True))


def test_unresolved_question_rejected():
    with pytest.raises(ValueError, match='unresolved question'):
        AdaptivePlan().build(candidate([task('T1','chart')], 'What data?'), EngineerRequest(prompt='Chart data.'), PlanBuilder(strict=True))
