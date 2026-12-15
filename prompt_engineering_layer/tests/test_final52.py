from business.adaptive_plan import AdaptivePlan
from business.domain import EngineerRequest, PlanBuilder
from tests.test_final51 import candidate, task


def test_metadata_deduplication():
    raw = candidate([task('T1', 'text')])
    raw['constraints'] = ['No code', ' No code ', 'Under 150 words']
    raw['techniques'] = ['refine', 'refine', '']
    plan = AdaptivePlan().build(raw, EngineerRequest(prompt='Explain without code.'), PlanBuilder(strict=True))
    assert plan.constraints == ['No code', 'Under 150 words']
    assert plan.techniques == ['refine']
