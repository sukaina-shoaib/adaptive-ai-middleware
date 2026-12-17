
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import re
import os
import asyncio
import httpx

from fastapi import (
    FastAPI,
    Request,
    Response,
    Form,
    File,
    UploadFile,
    HTTPException
)

from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from business_layer.service_client import (
    ServiceClient,
    ServiceError
)

from business_layer.orchestrator import Orchestrator
from persistence_layer.session_manager import SessionManager
from config import GatewayConfig as C
from data_layer.sqlite_storage import ChatStorage
from pydantic import Field


# ==========================================
# 1. Chat History Request Model
# ==========================================

class ChatSnapshot(BaseModel):

    # Maximum conversation title length is 120 characters.
    title: str = Field(max_length=120)

    # Maximum number of stored messages is 200.
    messages: list[dict] = Field(max_length=200)


# ==========================================
# 2. User Selection Request Model
# ==========================================

class Selection(BaseModel):

    # Output types selected by the user.
    selected_output_types: list[str]

    # Response styles selected by the user.
    styles: list[str]

    # Selected version of the user prompt.
    prompt_choice: str = 'corrected'


# ==========================================
# 3. API Gateway
# ==========================================

class APIGateway:

    def __init__(self, services=None, context_v8=None):

        # Initialize request session management.
        self.sessions = SessionManager()

        # Initialize persistent chat history storage.
        self.history = ChatStorage()

        # Store the optional Context Manager.
        self.context_v8 = context_v8


        # ==========================================
        # Application Startup and Shutdown
        # ==========================================

        @asynccontextmanager
        async def lifespan(app):

            # Create a shared asynchronous HTTP client.
            # Request timeout: 180 seconds.
            # Connection timeout: 5 seconds.
            # Maximum connections: 12.
            async with httpx.AsyncClient(

                timeout=httpx.Timeout(
                    180,
                    connect=5
                ),

                limits=httpx.Limits(
                    max_connections=12
                )

            ) as http:

                # Initialize Context Manager V8 when enabled
                # through the environment configuration.
                if (
                    self.context_v8 is None
                    and os.getenv('ASKLY_CONTEXT_V8') == '1'
                ):

                    from context_manager_v8.gateway_context import (
                        ContextCoordinator
                    )

                    # Initialize the Context Manager in a thread
                    # to avoid blocking the asynchronous event loop.
                    self.context_v8 = await asyncio.to_thread(
                        ContextCoordinator.from_environment
                    )

                # Initialize the Orchestrator with the required
                # service client, sessions and Context Manager.
                self.orchestrator = Orchestrator(

                    services or ServiceClient(http),

                    self.sessions,

                    self.context_v8
                )

                # Keep application resources available
                # while the gateway is running.
                yield


        # Create the FastAPI application.
        self.app = FastAPI(
            title='Askly Gateway',
            lifespan=lifespan
        )

        # Register middleware and API endpoints.
        self.routes()


    # ==========================================
    # 4. Browser Identity Management
    # ==========================================

    def owner(self, request, response):

        # Retrieve the existing anonymous browser identity.
        owner = request.cookies.get(
            'askly_owner',
            ''
        )

        # Validate the identity format.
        if not re.fullmatch('[a-f0-9]{32}', owner):

            # Generate a new unique browser identifier.
            owner = uuid4().hex

            # Store the identifier in a browser cookie.
            response.set_cookie(

                'askly_owner',

                owner,

                httponly=True,

                samesite='strict',

                max_age=30 * 86400
            )

        # This is anonymous browser identification,
        # not full user account authentication.
        return owner


    # ==========================================
    # 5. Retrieve Request Context
    # ==========================================

    def context(self, request, response, id):

        try:

            # Retrieve the request belonging
            # to the current browser identity.
            return self.sessions.get(

                self.owner(request, response),

                id
            )

        except KeyError:

            # Return HTTP 404 when the request
            # does not exist or has expired.
            raise HTTPException(
                404,
                'Request not found or expired'
            )


    # ==========================================
    # 6. Execute Operations and Handle Errors
    # ==========================================

    async def execute(self, operation):

        try:

            # Execute the asynchronous operation.
            return await operation

        except ValueError as e:

            # Invalid input or operation.
            raise HTTPException(
                400,
                str(e)
            ) from e

        except ServiceError as e:

            # Microservice communication failure.
            raise HTTPException(
                502,
                str(e)
            ) from e


    # ==========================================
    # 7. Validate User Input
    # ==========================================

    def validate(self, prompt, files):

        # Validate prompt length, attachment count
        # and combined attachment size.
        if (
            len(prompt) > 24000
            or len(files) > 5
            or sum(f.size or 0 for f in files) > C.MAX_BYTES
        ):

            raise HTTPException(
                413,
                'Request exceeds prompt or attachment limits'
            )

        # Reject requests without a prompt or attachment.
        if not prompt.strip() and not files:

            raise HTTPException(
                400,
                'Enter a prompt or attach files'
            )


    # ==========================================
    # 8. Register API Routes
    # ==========================================

    def routes(self):

        app = self.app


        # ==========================================
        # 8.1 Request Validation Middleware
        # ==========================================

        @app.middleware('http')
        async def limit(request, call_next):

            from fastapi.responses import JSONResponse

            # Apply additional validation to requests
            # that can modify application data.
            if request.method in {
                'POST',
                'PUT',
                'DELETE'
            }:

                # Retrieve the HTTP Content-Length header.
                length = request.headers.get(
                    'content-length',
                    ''
                )

                # Require a valid Content-Length
                # for POST and PUT requests.
                if (
                    request.method != 'DELETE'
                    and not length.isdigit()
                ):

                    return JSONResponse(
                        {'detail': 'Content-Length required'},
                        411
                    )

                # Reject oversized HTTP requests.
                # Allow an additional 1 MiB for request overhead.
                if int(length or 0) > C.MAX_BYTES + 1024**2:

                    return JSONResponse(
                        {'detail': 'Request too large'},
                        413
                    )

                # Retrieve the request origin.
                origin = request.headers.get('origin')

                # Reject requests from a different origin
                # when the Origin header is present.
                if (
                    origin
                    and origin != str(request.base_url).rstrip('/')
                ):

                    return JSONResponse(
                        {'detail': 'Cross-origin request denied'},
                        403
                    )

            # Forward the validated request.
            return await call_next(request)


        # ==========================================
        # 8.2 Gateway Health Check
        # ==========================================

        @app.get('/health')
        async def health():

            # Report that the gateway is available.
            # This does not check downstream microservices.
            return {
                'status': 'ok',
                'scope': 'gateway only'
            }


        # ==========================================
        # 8.3 Start a New User Request
        # ==========================================

        @app.post('/api/requests')
        async def start(

            request: Request,

            response: Response,

            prompt: str = Form(''),

            session_id: str = Form(''),

            chat_id: str = Form(''),

            spelling_correction: bool = Form(True),

            input_type: str = Form('text'),

            files: list[UploadFile | str] = File(default=[])

        ):

            # Reject nonempty strings supplied
            # instead of uploaded files.
            if any(
                isinstance(f, str) and f
                for f in files
            ):

                raise HTTPException(
                    422,
                    "Expected uploaded files"
                )

            # Remove string placeholders from the file list.
            files = [
                f
                for f in files
                if not isinstance(f, str)
            ]

            # Validate the prompt and attachments.
            self.validate(prompt, files)

            # Validate the conversation ID format.
            if chat_id and not re.fullmatch(

                r'[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}',

                chat_id

            ):

                raise HTTPException(
                    400,
                    'Invalid chat ID'
                )

            # Forward the validated request to the Orchestrator.
            # The original implementation passes True
            # for spelling correction.
            return await self.execute(

                self.orchestrator.start(

                    self.owner(request, response),

                    session_id,

                    prompt,

                    files,

                    True,

                    input_type,

                    chat_id
                )
            )


        # ==========================================
        # 8.4 Confirm Output Types and Styles
        # ==========================================

        @app.post('/api/requests/{id}/confirm')
        async def confirm(

            id: str,

            selection: Selection,

            request: Request,

            response: Response

        ):

            # Retrieve the current request context.
            c = self.context(
                request,
                response,
                id
            )

            # Forward the user's confirmed selections
            # to the Orchestrator.
            return await self.execute(

                self.orchestrator.confirm(

                    c,

                    selection.selected_output_types,

                    selection.styles,

                    selection.prompt_choice
                )
            )


        # ==========================================
        # 8.5 Handle User Clarification
        # ==========================================

        @app.post('/api/requests/{id}/clarify')
        async def clarify(

            id: str,

            request: Request,

            response: Response,

            prompt: str = Form(''),

            files: list[UploadFile | str] = File(default=[])

        ):

            # Validate uploaded file objects.
            if any(
                isinstance(f, str) and f
                for f in files
            ):

                raise HTTPException(
                    422,
                    "Expected uploaded files"
                )

            # Remove string placeholders.
            files = [
                f
                for f in files
                if not isinstance(f, str)
            ]

            # Validate the clarification input.
            self.validate(prompt, files)

            # Forward clarification to the Orchestrator.
            return await self.execute(

                self.orchestrator.clarify(

                    self.context(
                        request,
                        response,
                        id
                    ),

                    prompt,

                    files
                )
            )


        # ==========================================
        # 8.6 Retrieve Request Status
        # ==========================================

        @app.get('/api/requests/{id}')
        async def status(

            id: str,

            request: Request,

            response: Response

        ):

            # Retrieve the request context
            # and return its current processing status.
            return self.orchestrator.view(

                self.context(
                    request,
                    response,
                    id
                )
            )


        # ==========================================
        # 8.7 Retrieve Conversation History
        # ==========================================

        @app.get('/api/chats')
        def chats(request: Request, response: Response):

            # Return conversations belonging
            # to the current browser identity.
            return self.history.list(

                self.owner(request, response)
            )


        # ==========================================
        # 8.8 Retrieve a Specific Conversation
        # ==========================================

        @app.get('/api/chats/{id}')
        def chat(

            id: str,

            request: Request,

            response: Response

        ):

            try:

                # Retrieve the selected conversation.
                return self.history.get(

                    self.owner(request, response),

                    id
                )

            except KeyError:

                # Conversation was not found.
                raise HTTPException(
                    404,
                    'Chat not found'
                )


        # ==========================================
        # 8.9 Save Conversation History
        # ==========================================

        @app.put('/api/chats/{id}')
        def save_chat(

            id: str,

            snapshot: ChatSnapshot,

            request: Request,

            response: Response

        ):

            import json

            # Validate the conversation ID and
            # serialized message history length.
            if (
                not re.fullmatch('[a-f0-9-]{36}', id)
                or len(json.dumps(snapshot.messages)) > 1000000
            ):

                raise HTTPException(
                    400,
                    'Invalid chat or history too large'
                )

            try:

                # Save the conversation title and messages.
                return self.history.save(

                    self.owner(request, response),

                    id,

                    snapshot.title,

                    snapshot.messages
                )

            except KeyError:

                raise HTTPException(
                    404,
                    'Chat not found'
                )


        # ==========================================
        # 8.10 Delete a Conversation
        # ==========================================

        @app.delete('/api/chats/{id}')
        def delete_chat(

            id: str,

            request: Request,

            response: Response

        ):

            # Identify the conversation owner.
            owner = self.owner(
                request,
                response
            )

            # Delete the stored conversation.
            self.history.delete(
                owner,
                id
            )

            # Delete the associated context records
            # when Context Manager V8 is enabled.
            if self.context_v8 is not None:

                self.context_v8.delete(
                    owner,
                    id
                )

            return {
                'status': 'deleted'
            }


        # ==========================================
        # 9. Serve the Frontend
        # ==========================================

        # Locate the frontend directory.
        frontend = (
            Path(__file__).resolve().parents[2]
            / 'frontend'
        )

        # Serve HTML, CSS and JavaScript files
        # when the frontend directory exists.
        if frontend.is_dir():

            app.mount(

                '/',

                StaticFiles(
                    directory=frontend,
                    html=True
                ),

                name='frontend'
            )
