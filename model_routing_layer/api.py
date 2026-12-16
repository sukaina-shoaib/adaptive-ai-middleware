from fastapi import FastAPI, HTTPException
from .router import ModelRouter
app = FastAPI(title='Askly Model Routing')
@app.get('/health')
def health():
    return {'status':'ok'}
@app.post('/v1/route')
def route(packet: dict):
    try:
        return ModelRouter().route(packet)
    except (ValueError, KeyError, TypeError) as error:
        raise HTTPException(400, str(error))
