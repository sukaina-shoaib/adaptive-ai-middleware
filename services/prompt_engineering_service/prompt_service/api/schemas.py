"""HTTP request types. Text only; upstream extraction is not part of this service."""
from typing import Literal, Annotated, Any
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, AfterValidator

OutputType = Literal['text','code','diagram','chart','image']
Style = Literal['default','beginner','academic','quick','detailed','step_by_step','examples','structured']
def validate_unicode(value):
    # Reject invalid Unicode before JSON is stored in SQLite or sent to Qwen.
    try:
        value.encode('utf-8')
    except UnicodeEncodeError:
        raise ValueError('Invalid Unicode text') from None
    return value


Text = Annotated[str, StringConstraints(min_length=1, max_length=64000),
                 AfterValidator(validate_unicode)]
SessionID = Annotated[str, StringConstraints(min_length=1, max_length=64)]
RequestID = Annotated[str, StringConstraints(min_length=1, max_length=64,
                                             pattern=r'^[A-Za-z0-9_.:-]+$')]

class StrictRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

class OptimizeRequest(StrictRequest):
    @field_validator('prompt')
    @classmethod
    def nonblank_prompt(cls, value):
        if not value.strip():
            raise ValueError('Prompt cannot be blank')
        return value

    @field_validator('output_types', 'detected_output_types', 'styles', 'history_ids')
    @classmethod
    def unique_selections(cls, value):
        if value is not None and len(value) != len(set(value)):
            raise ValueError('Duplicate selections')
        return value

    session_id: SessionID
    prompt: Text
    output_types: list[OutputType] | None = Field(default=None, min_length=1, max_length=5)
    detected_output_types: list[OutputType] | None = Field(default=None, min_length=1, max_length=5)
    styles: list[Style] | None = Field(default=None, min_length=1, max_length=8)
    source_content: list[Text] | None = Field(default=None, max_length=8)
    new_topic: bool = Field(default=False, strict=True)
    history_ids: list[Annotated[int, Field(strict=True, gt=0)]] | None = Field(default=None, max_length=50)
    # Optional client-generated ID; reuse it only when retrying the same request.
    request_id: RequestID | None = None

class ClarifyRequest(StrictRequest):
    @field_validator('reply')
    @classmethod
    def nonblank_reply(cls, value):
        if not value.strip():
            raise ValueError('Reply cannot be blank')
        return value

    session_id: SessionID
    reply: Text
    source_content: list[Text] | None = Field(default=None, max_length=8)
    request_id: RequestID | None = None

class AnswerRequest(StrictRequest):
    @field_validator('answer')
    @classmethod
    def nonblank_answer(cls, value):
        if not value.strip():
            raise ValueError('Answer cannot be blank')
        return value

    session_id: SessionID
    exchange_id: int = Field(gt=0, strict=True)
    answer: Text


# Response contracts are separate from the HTTP request schemas.
class OriginalRequest(StrictRequest):
    raw: str
    context: list[str]
    source_content: list[str]
    output_types: list[OutputType]
    styles: list[Style]


class OptimizedTask(StrictRequest):
    task_id: int = Field(gt=0)
    output_types: list[OutputType]
    optimized_prompt: str


class OptimizationPayload(StrictRequest):
    schema_version: Literal['1.0']
    status: Literal['valid', 'original_fallback']
    original: OriginalRequest
    tasks: list[OptimizedTask]
    routing_mode: Literal['grouped', 'unsplit']
    routing_instruction: str
    authority: Literal['original']
    task_plan_is_advisory: Literal[True]


class OptimizationResponse(StrictRequest):
    action: Literal['continue', 'ask_user', 'resubmit']
    message: str | None
    exchange_id: int | None
    payload: OptimizationPayload | None
    mode: Literal['mock', 'cpu', 'cuda']
    metrics: dict[str, Any]
    replayed: bool = False


class SessionResponse(StrictRequest):
    session_id: str
