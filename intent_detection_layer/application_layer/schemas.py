from pydantic import BaseModel

class PromptRequest(BaseModel):

    prompt: str

class IntentResponse(BaseModel):

    request_id: str

    prompt: str

    model: str

    intents: list[str]

    target_vector: list[int]

    status: str

class StateProbabilities(BaseModel):

    neutral: float

    requested: float

    prohibited: float

class DetailedIntentResponse(BaseModel):

    request_id: str

    prompt: str

    model: str

    fusion_candidate: str

    intents: list[str]

    target_vector: list[int]

    confidence: float

    intent_probabilities: dict[str, float]

    detected_prohibitions: list[str]

    state_probabilities: dict[
        str,
        StateProbabilities
    ]

    status: str

