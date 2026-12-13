from .schemas import PromptRequest, IntentResponse, DetailedIntentResponse, StateProbabilities

import logging

from uuid import uuid4
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from intelligence_layer.config import LABELS

from .intent_service import intent_service

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("askly.intent")

@asynccontextmanager
async def lifespan(app: FastAPI):

    intent_service.load_model()

    yield

app = FastAPI(
    title="Askly Intent Detection Microservice",
    description=(
        "Multi-label intent detection using "
        "the V41 ML pipeline with optional hybrid linguistic reasoning."
    ),
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
def home():

    return {
        "service": "askly-intent-detection",
        "version": "1.0.0",
        "model": intent_service.model_version,
        "status": "running" if intent_service.is_ready() else "starting"
    }

@app.get("/health")
def health():

    return {
        "service": "askly-intent-detection",
        "status": "healthy"
    }

@app.get("/ready")
def readiness():

    if not intent_service.is_ready():

        raise HTTPException(
            status_code=503,
            detail="Intent model is not ready."
        )

    return {
        "status": "ready",
        "model": intent_service.model_version
    }

@app.get("/api/v1/labels")
def labels():

    return {
        "labels": list(LABELS),
        "vector_size": len(LABELS),
        "classification_type": "multi_label"
    }

def perform_prediction(prompt):

    request_id = str(uuid4())

    try:

        result = intent_service.predict(prompt)

        result["request_id"] = request_id

        logger.info(
            "Request %s completed with status %s",
            request_id,
            result["status"]
        )

        return result

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.exception(
            "Prediction failed for request %s",
            request_id
        )

        raise HTTPException(
            status_code=500,
            detail="Intent prediction failed."
        ) from error

@app.post(
    "/api/v1/intents",
    response_model=IntentResponse
)
def detect_intents(request: PromptRequest):

    return perform_prediction(request.prompt)

@app.post(
    "/predict",
    response_model=DetailedIntentResponse
)
def detailed_prediction(request: PromptRequest):

    return perform_prediction(request.prompt)
