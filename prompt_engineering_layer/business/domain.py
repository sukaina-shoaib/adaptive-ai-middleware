from copy import deepcopy
from pydantic import BaseModel, Field
from typing import Literal

class EngineerRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=24000)
    selected_output_types: list[str] = Field(default_factory=list)
    styles: list[str] = Field(default_factory=list)
    context: dict = Field(default_factory=dict)
    source_content: str = ''
    ml_output_types: list[str] = Field(default_factory=list)

class EngineeredJob(BaseModel):
    job_id: str
    output_type: str
    prompt: str
    style: str = ''
    context_used: str = ''
    plan: dict = Field(default_factory=dict)
    status: str = 'ready'
    depends_on: list[str] = Field(default_factory=list)

class TaskPlan(BaseModel):
    action: Literal['ready', 'clarify']
    question: str = ''
    techniques: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    relationships: list[str] = Field(default_factory=list)
    engineered_prompts: list[EngineeredJob] = Field(default_factory=list)

class EngineerResponse(TaskPlan):
    action: Literal['ready', 'clarify', 'error']
    routing_groups: list[dict] = Field(default_factory=list)
    compression_input: dict = Field(default_factory=dict)
    metrics: dict = Field(default_factory=dict)

class InputValidator:
    def validate(self, req):
        if not req.prompt.strip():
            raise ValueError('Prompt cannot be blank')

class PlanBuilder:
    def __init__(self, strict=False):
        self.strict = strict
    # The model decides tasks; this class checks graph correctness only.
    def build_plan(self, raw, req):
        raw = deepcopy(raw)
        for job in raw.get('engineered_prompts', []) if isinstance(raw, dict) else []:
            if isinstance(job, dict) and job.get('context_used') in ({}, [], None):
                job['context_used'] = ''
        plan = TaskPlan.model_validate(raw)
        jobs = plan.engineered_prompts
        if plan.action == 'clarify':
            if jobs or not plan.question.strip():
                raise ValueError('Invalid clarification')
            return plan
        plan.question = ""
        ids = {job.job_id for job in jobs}
        if not jobs or len(ids) != len(jobs):
            raise ValueError('Missing or duplicate task IDs')
        for job in jobs:
            if not job.job_id.strip() or not job.output_type.strip() or not job.prompt.strip() or not set(job.depends_on) <= ids:
                raise ValueError('Invalid task or dependency')
        remaining = {j.job_id: set(j.depends_on) for j in jobs}
        while remaining:
            ready = {key for key, deps in remaining.items() if not deps}
            if not ready:
                raise ValueError('Circular dependency')
            remaining = {k: v-ready for k,v in remaining.items() if k not in ready}
        for job in jobs:
            refs = [x.strip() for x in job.context_used.split(',') if x.strip()]
            allowed = set(req.context) | ({'source_content'} if req.source_content else set())
            # Reject invented sources, but discard irrelevant
            # metadata when no source was supplied.
            invalid = [ref for ref in refs if ref not in allowed]

            if invalid and (allowed or self.strict):
                raise ValueError(
                    'Invalid source reference. If required source '
                    'material is missing, return clarify.'
                )

            job.context_used = ', '.join(
                dict.fromkeys(ref for ref in refs if ref in allowed)
            )
            job.output_type = job.output_type.strip().casefold()

            aliases = {
                'sql': 'code',
                'python': 'code',
                'java': 'code',
                'erd': 'diagram',
                'flowchart': 'diagram',
                'uml': 'diagram',
                'table': 'text',
                'markdown': 'text'
            }

            job.output_type = aliases.get(
                job.output_type, job.output_type
            )
            if self.strict and job.output_type not in {'text','code','diagram','chart','image'}:
                raise ValueError('Unsupported output type')
            if job.style.strip().casefold() in {'text','code','diagram','image','audio','video'}:
                job.style = ''
        if not {s.strip().casefold() for s in req.selected_output_types} <= {j.output_type for j in jobs}:
            raise ValueError('Selected output type missing')
        # Global selections are explicit user data, not inferred semantic rules.
        for job in jobs:
            missing = [s for s in req.styles if s.casefold() not in job.style.casefold()]
            if missing:
                job.style = ', '.join(filter(None,[job.style,*missing]))
            missing_text = [s for s in req.styles if s.casefold() not in job.prompt.casefold()]
            if missing_text and not self.strict:
                job.prompt += '\nSelected presentation styles: ' + ', '.join(missing_text) + '.'
        return plan
