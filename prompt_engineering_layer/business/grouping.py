"""Convert model-inferred semantic dependencies into indivisible routing units."""
class RoutingGroupBuilder:
    def build(self, plan, req):
        jobs = plan.engineered_prompts
        parent = {j.job_id:j.job_id for j in jobs}
        def root(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k
        def union(a,b):
            parent[root(b)] = root(a)
        for j in jobs:
            for dep in j.depends_on:
                union(j.job_id,dep)
        semantic_groups = {}
        for j in jobs:
            key = j.plan.get("semantic_group")
            if key:
                if key in semantic_groups:
                    union(j.job_id, semantic_groups[key])
                else:
                    semantic_groups[key] = j.job_id
        components = {}
        for j in jobs:
            components.setdefault(root(j.job_id),[]).append(j)
        groups = []
        for i, members in enumerate(components.values(),1):
            ordered=[]; done=set()
            while len(ordered)<len(members):
                for j in members:
                    if j.job_id not in done and set(j.depends_on)<=done:
                        ordered.append(j); done.add(j.job_id)
            refs=list(dict.fromkeys(k for j in ordered for k in j.context_used.split(', ') if k))
            prompt='\n\n'.join(f'{j.job_id} [{j.output_type}]'+(f' (requires {", ".join(j.depends_on)})' if j.depends_on else '')+f': {j.prompt}' for j in ordered) if len(ordered)>1 else ordered[0].prompt
            if ordered[0].plan.get("semantic_group"):
                prompt = ordered[0].plan["unified_prompt"]
            groups.append(dict(group_id=f'G{i}',output_types=list(dict.fromkeys(j.output_type for j in ordered)),prompt=prompt,job_ids=[j.job_id for j in ordered],jobs=[j.model_dump() for j in ordered],depends_on=[],context={k:req.source_content if k=='source_content' else req.context[k] for k in refs},styles=req.styles,constraints=plan.constraints,relationships=plan.relationships))
        return groups
