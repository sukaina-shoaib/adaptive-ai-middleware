"""Validate model-generated unified groups; retain the existing domain/API contract."""
from copy import deepcopy
from business.grouping import RoutingGroupBuilder

GUIDANCE = '''Optimize the user request, never answer it. Return JSON only. Preserve speaker, intent, facts, quantities, restrictions, context and requested formats. Preserve clear conversation verbatim. Improve actionable clarity only when useful. Apply selected styles naturally; explicit restrictions override styles. Do not compress. Identify all deliverables and their true dependencies. Group dependent deliverables together, including transitive dependencies. Separate independent deliverables even when their types match. Write ONE coherent executable prompt per group, not a list of separately optimized jobs. Jobs are internal metadata: their prompt is a short description of the deliverable. Record explicit restrictions in constraints. Use only exact supplied context keys; inline facts require no reference. If essential material is missing, return clarify with a question and no jobs or groups. Never invent sources or intensify harmful intent.
Schema: {"action":"ready","question":"","techniques":[],"constraints":[],"relationships":[],"engineered_prompts":[{"job_id":"T1","output_type":"text","prompt":"deliverable description","depends_on":[],"context_used":"","style":""}],"unified_groups":[{"job_ids":["T1"],"prompt":"complete engineered instruction"}]}. Types: text, code, diagram, chart, image. For clarify use action clarify and empty arrays for jobs and groups. For preserve use techniques ["preserve"] and original wording. Never include optimizer instructions in the executable prompt.'''

class GroupFirstPlan:
    def build(self, raw, req, builder):
        if not isinstance(raw, dict):
            raise ValueError('Expected JSON object')
        plan = builder.build_plan(raw, req)
        if plan.action == 'clarify':
            if raw.get('unified_groups'):
                raise ValueError('Clarification cannot contain groups')
            return plan
        groups = RoutingGroupBuilder().build(plan, req)
        supplied = raw.get('unified_groups')
        if not isinstance(supplied, list):
            raise ValueError('Missing unified_groups')
        mapping = {}
        for g in supplied:
            if not isinstance(g, dict) or not isinstance(g.get('job_ids'), list) or not all(isinstance(x,str) for x in g['job_ids']):
                raise ValueError('Invalid unified group')
            ids = frozenset(g['job_ids']); prompt = g.get('prompt')
            if len(ids)!=len(g['job_ids']) or ids in mapping or not isinstance(prompt,str) or not prompt.strip():
                raise ValueError('Invalid unified group prompt')
            mapping[ids] = prompt
        expected = {frozenset(g['job_ids']) for g in groups}
        if set(mapping) != expected:
            # Merge only complete, non-overlapping groups inside a validated
            # dependency component. Never invent or delete a task or edge.
            merged = self.merge_connected_groups(mapping, groups)
            if merged is not None:
                mapping = merged
        if set(mapping) != expected:
            from business.graph_repair import GroupMismatch
            raise GroupMismatch(groups)
        for g in groups:
            prompt = mapping[frozenset(g['job_ids'])]
            for j in plan.engineered_prompts:
                if j.job_id in g['job_ids']:
                    j.plan['unified_prompt'] = prompt
        return plan

    def merge_connected_groups(self, mapping, groups):
        all_ids = [job_id for ids in mapping for job_id in ids]
        expected_ids = {job_id for group in groups for job_id in group['job_ids']}
        if len(all_ids) != len(set(all_ids)) or set(all_ids) != expected_ids:
            return None
        merged = {}
        for group in groups:
            component = frozenset(group['job_ids'])
            parts = [ids for ids in mapping if ids <= component and ids]
            if not parts or set().union(*parts) != component:
                return None  # Splitting a shared prompt requires model repair.
            parts.sort(key=lambda ids: min(group['job_ids'].index(i) for i in ids))
            merged[component] = '\n\n'.join(mapping[ids] for ids in parts)
        return merged
