import os, secrets
import requests
from fastapi import FastAPI, Header, HTTPException, Depends
from business.domain import EngineerRequest, EngineerResponse

class PEClient:
    def __init__(self, base_url, api_key, timeout=120):
        self.baseUrl, self.apiKey, self.timeoutMs = base_url.rstrip('/'), api_key, timeout*1000
    def engineer(self, req):
        response = requests.post(self.baseUrl+'/v1/engineer',json=req.model_dump(),headers={'X-API-Key':self.apiKey},timeout=self.timeoutMs/1000)
        response.raise_for_status()
        return EngineerResponse.model_validate(response.json())

def create_app(engine, key):
    if not isinstance(key, str) or not key.strip():
        raise ValueError('A non-empty service API key is required')
    app = FastAPI(title='Askly Layer 4')
    def authorize(x_api_key: str = Header(default='')):
        if not secrets.compare_digest(x_api_key.encode('utf-8'), key.encode('utf-8')):
            raise HTTPException(401,'Invalid API key')
    @app.get('/health')
    def health():
        return {'status':'ready'}
    @app.post('/v1/engineer',response_model=EngineerResponse,dependencies=[Depends(authorize)])
    def engineer(req: EngineerRequest):
        try:
            return engine.engineer(req)
        except ValueError as e:
            raise HTTPException(422,str(e))
    @app.post('/v1/sessions',dependencies=[Depends(authorize)])
    def create_session():
        return {'session_id':engine.sessions.create_session()}
    @app.post('/v1/sessions/{sid}/records',dependencies=[Depends(authorize)])
    def add_record(sid:str,record:dict):
        try:
            engine.sessions.get_records(sid)
        except KeyError:
            raise HTTPException(404,'Unknown session')
        engine.sessions.add_record(sid,record)
        return {'status':'saved'}
    @app.post('/v1/sessions/{sid}/engineer',dependencies=[Depends(authorize)])
    def session_engineer(sid:str,req:EngineerRequest):
        try:
            return engine.engineer_session(sid,req)
        except KeyError:
            raise HTTPException(404,'Unknown session')
    @app.delete('/v1/sessions/{sid}',dependencies=[Depends(authorize)])
    def delete_session(sid:str):
        engine.sessions.delete_session(sid)
        return {'status':'deleted'}
    return app
