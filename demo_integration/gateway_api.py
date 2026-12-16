import os, hmac
import asyncio
import logging
from time import monotonic
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4
import re
import httpx
from fastapi import FastAPI, Request, Response, Form, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from business_layer.service_client import ServiceClient, ServiceError
from business_layer.orchestrator import Orchestrator
from persistence_layer.session_manager import SessionManager
from config import GatewayConfig as C
from data_layer.sqlite_storage import ChatStorage
from pydantic import Field

class ChatSnapshot(BaseModel):
    title: str = Field(max_length=120)
    messages: list[dict] = Field(max_length=200)

class Selection(BaseModel):
    selected_output_types: list[str]
    styles: list[str]
    prompt_choice: str = 'corrected'

class APIGateway:
    def __init__(self, services=None):
        self.sessions = SessionManager()
        self.history = ChatStorage()
        @asynccontextmanager
        async def lifespan(app):
            async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(180,connect=5), limits=httpx.Limits(max_connections=12)) as http:
                self.orchestrator = Orchestrator(services or ServiceClient(http),self.sessions)
                yield
        self.app = FastAPI(title='Askly Gateway',lifespan=lifespan)
        self.routes()

    def owner(self, request, response):
        # Anonymous browser identity for local POC, not account authentication.
        owner = request.cookies.get('askly_owner','')
        if not re.fullmatch('[a-f0-9]{32}',owner):
            owner = uuid4().hex
            response.set_cookie('askly_owner',owner,httponly=True,samesite='strict',max_age=30*86400)
        return owner

    def context(self,request,response,id):
        try:
            return self.sessions.get(self.owner(request,response),id)
        except KeyError:
            raise HTTPException(404,'Request not found or expired')

    async def execute(self,operation):
        try:
            return await operation
        except ValueError as e:
            raise HTTPException(400,str(e)) from e
        except ServiceError as e:
            raise HTTPException(502,str(e)) from e

    def validate(self,prompt,files):
        if len(prompt)>24000 or len(files)>5 or sum(f.size or 0 for f in files)>C.MAX_BYTES:
            raise HTTPException(413,'Request exceeds prompt or attachment limits')
        if not prompt.strip() and not files:
            raise HTTPException(400,'Enter a prompt or attach files')

    def routes(self):
        app = self.app
        def demo_authorized(request):
            token = os.environ.get('ASKLY_DEMO_LINK_TOKEN','')
            supplied = request.cookies.get('askly_demo_access','') or request.headers.get('X-Askly-Demo-Access','')
            return bool(token) and hmac.compare_digest(token.encode(), supplied.encode())

        @app.get('/api/demo/access')
        async def demo_access_status(request:Request):
            if not demo_authorized(request):
                raise HTTPException(401,'Private demo link required')
            return {'ok':True}

        @app.post('/api/demo/access')
        async def demo_access(payload:dict,response:Response):
            expected = os.environ.get('ASKLY_DEMO_LINK_TOKEN','')
            supplied = payload.get('token','')
            if not expected or not isinstance(supplied,str) or not hmac.compare_digest(expected.encode(),supplied.encode()):
                raise HTTPException(401,'Invalid private link')
            response.set_cookie('askly_demo_access',expected,httponly=True,secure=True,samesite='strict',max_age=43200)
            response.headers['Cache-Control']='no-store'
            return {'ok':True}

        @app.middleware('http')
        async def limit(request,call_next):
            from fastapi.responses import JSONResponse
            if request.method in {'POST','PUT','DELETE'}:
                length = request.headers.get('content-length','')
                if request.method!='DELETE' and not length.isdigit():
                    return JSONResponse({'detail':'Content-Length required'},411)
                if int(length or 0)>C.MAX_BYTES+1024**2:
                    return JSONResponse({'detail':'Request too large'},413)
                origin = request.headers.get('origin')
                if origin and origin not in {str(request.base_url).rstrip('/'), C.PUBLIC_ORIGIN}:
                    return JSONResponse({'detail':'Cross-origin request denied'},403)
            if request.url.path.startswith('/api/') and request.url.path != '/api/demo/access' and not demo_authorized(request):
                return JSONResponse({'detail':'Private demo link required'},401)
            return await call_next(request)

        @app.get('/health')
        async def health():
            return {'status':'ok','scope':'gateway only'}

        @app.post('/api/requests')
        async def start(request:Request,response:Response,prompt:str=Form(''),session_id:str=Form(''),chat_id:str=Form(''),spelling_correction:bool=Form(True),input_type:str=Form('text'),files:list[UploadFile | str]=File(default=[])):
            if any(isinstance(f,str) and f for f in files):
                raise HTTPException(422,"Expected uploaded files")
            files=[f for f in files if not isinstance(f,str)]
            self.validate(prompt,files)
            if chat_id and not re.fullmatch(r"[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}",chat_id):
                raise HTTPException(400,"Invalid conversation ID")
            return await self.execute(self.orchestrator.start(self.owner(request,response),session_id,prompt,files,True,input_type,chat_id))

        @app.post('/api/requests/{id}/confirm')
        async def confirm(id:str,selection:Selection,request:Request,response:Response):
            c=self.context(request,response,id)
            # Return quickly; the browser polls the existing status endpoint.
            if getattr(c, 'demo_started', False):
                return self.orchestrator.view(c)
            if c.state != 'awaiting_selection':
                raise HTTPException(400,'Request is not awaiting selection')
            active = getattr(self,'demo_task',None)
            if active is not None and not active.done():
                raise HTTPException(429,'Another demonstration request is running. Please wait.')
            c.demo_started = True
            async def run():
                try:
                    await self.orchestrator.confirm(c,selection.selected_output_types,selection.styles,selection.prompt_choice)
                except Exception as exc:
                    # Avoid returning tracebacks or secret values to the browser.
                    logging.getLogger('askly.demo').error('Pipeline failed: %s', type(exc).__name__)
                    c.state = 'failed'
                    c.result['compression_message'] = (
                        str(exc) if isinstance(exc,(ValueError,ServiceError))
                        else 'Pipeline failed. Check the private Kaggle gateway log.')
                finally:
                    c.updated = monotonic()
            self.demo_task = asyncio.create_task(run())
            view = self.orchestrator.view(c)
            view['status'] = 'processing'
            return view

        @app.post('/api/requests/{id}/clarify')
        async def clarify(id:str,request:Request,response:Response,prompt:str=Form(''),files:list[UploadFile | str]=File(default=[])):
            if any(isinstance(f,str) and f for f in files):
                raise HTTPException(422,"Expected uploaded files")
            files=[f for f in files if not isinstance(f,str)]
            self.validate(prompt,files)
            c = self.context(request,response,id)
            view = await self.execute(self.orchestrator.clarify(c,prompt,files))
            if c.state == 'awaiting_selection':
                c.demo_started = False
            return view

        @app.get('/api/requests/{id}')
        async def status(id:str,request:Request,response:Response):
            c = self.context(request,response,id)
            view = self.orchestrator.view(c)
            if getattr(c,'demo_started',False) and c.state=='awaiting_selection':
                view['status']='processing'
            return view

        @app.get('/api/chats')
        def chats(request:Request,response:Response):
            return self.history.list(self.owner(request,response))

        @app.get('/api/chats/{id}')
        def chat(id:str,request:Request,response:Response):
            try: return self.history.get(self.owner(request,response),id)
            except KeyError: raise HTTPException(404,'Chat not found')

        @app.put('/api/chats/{id}')
        def save_chat(id:str, snapshot:ChatSnapshot,request:Request,response:Response):
            import json
            if not re.fullmatch('[a-f0-9-]{36}',id) or len(json.dumps(snapshot.messages))>1000000:
                raise HTTPException(400,'Invalid chat or history too large')
            try: return self.history.save(self.owner(request,response),id,snapshot.title,snapshot.messages)
            except KeyError: raise HTTPException(404,'Chat not found')

        @app.delete('/api/chats/{id}')
        def delete_chat(id:str,request:Request,response:Response):
            owner = self.owner(request,response)
            if any(c.owner == owner and getattr(c,"chat_id",None) == id
                   and (c.state in {"processing","optimizing","compressing","generating"} or
                        (c.state=="awaiting_selection" and getattr(c,"demo_started",False)))
                   for c in self.sessions.requests.values()):
                raise HTTPException(409,"Wait for the active generation to finish before deleting this chat")
            self.orchestrator.memory.delete(owner,id)
            self.history.delete(owner,id)
            self.sessions.requests = {key:c for key,c in self.sessions.requests.items()
                if not (c.owner==owner and getattr(c,"chat_id",None)==id)}
            return {'status':'deleted'}

        frontend=Path(__file__).resolve().parents[2]/'frontend'
        if frontend.is_dir():
            app.mount('/',StaticFiles(directory=frontend,html=True),name='frontend')

