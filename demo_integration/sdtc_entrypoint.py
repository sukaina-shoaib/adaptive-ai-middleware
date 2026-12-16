"""Private gateway entry point. The Fast18 implementation is unchanged."""
import os
import secrets
from starlette.responses import JSONResponse
from askly_layer.api import app

key = os.environ["SDTC_SERVICE_KEY"]
if not key.strip():
    raise RuntimeError("SDTC service key is required")

@app.middleware("http")
async def internal_auth(request, call_next):
    if request.url.path != "/v1/health" and not secrets.compare_digest(
        request.headers.get("x-service-key","").encode(), key.encode()):
        return JSONResponse({"detail":"Invalid service key"},status_code=401)
    return await call_next(request)


# Context search uses the same MiniLM checkpoint already loaded by SDTC.
# This route only ranks passages; it never changes the trained models or source.
from pydantic import BaseModel, Field
from fastapi import HTTPException
from math import isfinite

class ContextRankRequest(BaseModel):
    query: str = Field(min_length=1, max_length=3000)
    texts: list[str] = Field(min_length=1, max_length=128)

@app.post("/v1/context/rank")
def context_rank(req: ContextRankRequest):
    if any(len(t) > 4000 for t in req.texts):
        raise HTTPException(400, "Context passage too long")
    from askly_layer.neural_factoring import _models
    import numpy as np
    try:
        mini, _ = _models()
        vectors = np.asarray(mini.encode([req.query, *req.texts], batch_size=32,
                            normalize_embeddings=True, show_progress_bar=False))
        scores = (vectors[1:] @ vectors[0]).tolist()
        if len(scores) != len(req.texts) or not all(isfinite(v) for v in scores):
            raise ValueError("Invalid embeddings")
        return {"scores": scores, "method": "minilm"}
    except Exception:
        raise HTTPException(503, "Context ranking unavailable")
