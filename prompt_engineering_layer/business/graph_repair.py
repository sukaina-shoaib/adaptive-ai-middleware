"""Use the validated semantic graph as the authority for repair targets."""
from business.group_planning import GroupFirstPlan
from business.grouping import RoutingGroupBuilder

class GroupMismatch(ValueError):
    def __init__(self, groups):
        super().__init__('Unified groups must match dependency components')
        self.targets=[{'job_ids':g['job_ids'],'output_types':g['output_types']} for g in groups]

def regenerate_groups(backend, messages, candidate, error):
    """Generate only one graph component at a time; never accept changed task IDs or edges."""
    import json
    from business.structured_plan import Compact, GUIDANCE
    original = Compact.model_validate(candidate)
    tasks = {t.id:t for g in original.groups for t in g.tasks}
    groups = []
    for target in error.targets:
        ids = target['job_ids']
        expected = {i:tasks[i].model_dump() for i in ids}
        payload = json.loads(messages[1]['content'])
        payload['target_tasks'] = list(expected.values())
        payload['other_tasks'] = [t.model_dump() for i,t in tasks.items() if i not in expected]
        payload['previous_plan'] = candidate
        result = Compact.model_validate(backend.generate([
            {'role':'system','content':GUIDANCE+'\nGenerate exactly ONE group for target_tasks only. Read the original request to identify their subject and constraints. Exclude other tasks. Keep target IDs, types and dependencies exactly. Return one coherent engineered prompt, not an answer.'},
            {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]))
        if result.decision=='clarify':
            raise ValueError('Target generation unexpectedly requested clarification')
        if len(result.groups)>1:
            actual = [t for group in result.groups for t in group.tasks]
            expected_sets = {frozenset(t['job_ids']) for t in error.targets}
            actual_sets = {frozenset(t.id for t in group.tasks) for group in result.groups}
            if (len(actual)==len(tasks) and {t.id:t.model_dump() for t in actual}=={i:t.model_dump() for i,t in tasks.items()} and len(result.groups)==len(expected_sets) and actual_sets==expected_sets):
                result.constraints=list(dict.fromkeys(original.constraints+result.constraints))
                result.decision='split'
                return result.model_dump()
            raise ValueError('Target generation returned inconsistent groups')
        if len(result.groups)!=1:
            raise ValueError('Target generation did not return one group')
        g=result.groups[0]
        if len(g.tasks)!=len(expected) or {t.id:t.model_dump() for t in g.tasks}!=expected:
            raise ValueError('Target generation changed semantic graph')
        groups.append(g)
    original.groups=groups
    original.decision='split' if len(groups)>1 else 'optimize'
    return original.model_dump()
