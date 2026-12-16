from fastapi import FastAPI, HTTPException
from .dispatcher import ParallelDispatcher
app = FastAPI(title='Askly Parallel Dispatch')
@app.get('/health')
def health():
    return {'status':'ok'}
@app.post('/v1/dispatch')
async def dispatch(packet: dict):
    try:
        return await ParallelDispatcher().dispatch(packet)
    except (ValueError, KeyError, TypeError) as error:
        raise HTTPException(400,str(error))
