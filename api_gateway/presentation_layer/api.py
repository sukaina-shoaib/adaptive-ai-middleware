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

class Selection(BaseModel):
    selected_output_types: list[str]
    styles: list[str]
    prompt_choice: str = 'original'

class APIGateway:
    def __init__(self, services=None):
        self.sessions = SessionManager()
        @asynccontextmanager
        async def lifespan(app):
            async with httpx.AsyncClient(timeout=httpx.Timeout(180,connect=5), limits=httpx.Limits(max_connections=12)) as http:
                self.orchestrator = Orchestrator(services or ServiceClient(http),self.sessions)
                yield
        self.app = FastAPI(title='Askly Gateway',lifespan=lifespan)
        self.routes()

    def owner(self, request, response):
        # Anonymous browser identity for local POC, not account authentication.
        owner = request.cookies.get('askly_owner','')
        if not re.fullmatch('[a-f0-9]{32}',owner):
            owner = uuid4().hex
            response.set_cookie('askly_owner',owner,httponly=True,samesite='strict')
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
        @app.middleware('http')
        async def limit(request,call_next):
            from fastapi.responses import JSONResponse
            if request.method=='POST':
                length = request.headers.get('content-length','')
                if not length.isdigit():
                    return JSONResponse({'detail':'Content-Length required'},411)
                if int(length)>C.MAX_BYTES+1024**2:
                    return JSONResponse({'detail':'Request too large'},413)
                origin = request.headers.get('origin')
                if origin and origin != str(request.base_url).rstrip('/'):
                    return JSONResponse({'detail':'Cross-origin request denied'},403)
            return await call_next(request)

        @app.get('/health')
        async def health():
            return {'status':'ok','scope':'gateway only'}

        @app.post('/api/requests')
        async def start(request:Request,response:Response,prompt:str=Form(''),session_id:str=Form(''),spelling_correction:bool=Form(False),input_type:str=Form('text'),files:list[UploadFile]=File(default=[])):
            self.validate(prompt,files)
            return await self.execute(self.orchestrator.start(self.owner(request,response),session_id,prompt,files,spelling_correction,input_type))

        @app.post('/api/requests/{id}/confirm')
        async def confirm(id:str,selection:Selection,request:Request,response:Response):
            c=self.context(request,response,id)
            return await self.execute(self.orchestrator.confirm(c,selection.selected_output_types,selection.styles,selection.prompt_choice))

        @app.post('/api/requests/{id}/clarify')
        async def clarify(id:str,request:Request,response:Response,prompt:str=Form(''),files:list[UploadFile]=File(default=[])):
            self.validate(prompt,files)
            return await self.execute(self.orchestrator.clarify(self.context(request,response,id),prompt,files))

        @app.get('/api/requests/{id}')
        async def status(id:str,request:Request,response:Response):
            return self.orchestrator.view(self.context(request,response,id))

        frontend=Path(__file__).resolve().parents[2]/'frontend'
        if frontend.is_dir():
            app.mount('/',StaticFiles(directory=frontend,html=True),name='frontend')
