"""Local FastAPI interface for the existing prompt engineering layer."""
from contextlib import asynccontextmanager
import asyncio
import logging

from starlette.concurrency import run_in_threadpool
from prompt_service.api.admission import AdmissionQueue
from fastapi import FastAPI, HTTPException, Depends, Request, Query
from fastapi.security import APIKeyHeader
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.responses import JSONResponse
from prompt_service.config import Settings
from prompt_service.infrastructure.model_backend import create_model_backend
from prompt_service.api.errors import handle_service_errors
from prompt_service.api.security import RateLimiter, RequestGuard, identify, load_keys
from prompt_service.infrastructure.scheduler import BatchScheduler
from prompt_service.infrastructure.database import ConversationStore
from prompt_service.core.conversation import ConversationEngine
from prompt_service.api.schemas import (OptimizeRequest, ClarifyRequest, AnswerRequest,
                                        OptimizationResponse, SessionResponse)

logger = logging.getLogger(__name__)


async def clean_recycle_bin(store, stop, interval_seconds=60):
    """Check expiry every minute while the server runs; never log conversation data."""
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
        except asyncio.TimeoutError:
            try:
                await run_in_threadpool(store.purge_expired_conversations)
            except Exception as exc:
                logger.error("Recycle bin cleanup failed: %s", type(exc).__name__)


key_header = APIKeyHeader(name='X-API-Key', auto_error=False)



def create_app(settings=None, backend_factory=create_model_backend):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        app.state.keys = load_keys(settings.key_path)
        backend = backend_factory(settings)
        scheduler = BatchScheduler(max_batch=settings.batch_cap, max_queue=settings.queue_cap,
                    runner=backend.run_batch, prepare=backend.prepare, on_oom=backend.clear_memory,
                    oom_type=backend.oom_type, timeout=settings.timeout)
        stop_cleanup = asyncio.Event()
        cleanup_task = None
        try:
            store = ConversationStore(settings.db_path, settings.recycle_retention_days,
                                      settings.sessions_per_user, settings.exchanges_per_session)
            app.state.rate_limiter = RateLimiter(settings.requests_per_minute)
            app.state.engine = ConversationEngine(store, scheduler.generator, backend.count, settings.mode)
            cleanup_task = asyncio.create_task(clean_recycle_bin(store, stop_cleanup))
            app.state.scheduler = scheduler
            app.state.admission = AdmissionQueue(settings.admission_cap, settings.waiting_cap,
                                                  settings.user_cap, settings.queue_wait_seconds)
            yield
        finally:
            stop_cleanup.set()
            if cleanup_task is not None:
                await cleanup_task
            stopped = await run_in_threadpool(scheduler.close, settings.shutdown_seconds)
            if not stopped:
                logger.warning('Model worker did not stop within shutdown limit')

    app = FastAPI(title='FYP Prompt Engineering', version='1.0', lifespan=lifespan)
    app.add_middleware(RequestGuard, max_body_bytes=settings.max_body_bytes,
                       body_read_seconds=settings.body_read_seconds)

    async def authenticated_user(request: Request, key: str | None = Depends(key_header)):
        owner = identify(request.app.state.keys, key)
        if owner is None:
            raise HTTPException(401, 'Valid X-API-Key required')
        request.app.state.rate_limiter.check(owner)
        return owner

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Avoid echoing private prompts in validation errors.
        return JSONResponse(status_code=422, content={'detail': 'Invalid request fields. See /docs.'})

    @app.exception_handler(ResponseValidationError)
    async def invalid_response(request, exc):
        # A backend bug must not echo private response content.
        return JSONResponse(status_code=500, content={'detail': 'Internal response validation failed'})

    def build_api_response(result):
        if result['action'] == 'error':
            raise HTTPException(503, 'Unable to process request. Retry or cancel if necessary.')
        # Internal handoff for trusted integration; raw model attempts never returned.
        return {'action':result['action'], 'message':result['message'],
                'exchange_id':result['exchange_id'], 'payload':result['payload'],
                'mode':settings.mode, 'metrics':result['memory_metrics'],
                'replayed':result.get('replayed', False)}

    async def queued_inference(request, owner, **kwargs):
        # Wait asynchronously; execute blocking database/model work in a thread.
        # Check ownership before waiting; check again under the conversation lock.
        def verify():
            with handle_service_errors(request) as engine:
                engine.store.verify_session(owner, kwargs['session_id'])
        await run_in_threadpool(verify)
        async with request.app.state.admission.enter(owner, kwargs['session_id']) as wait_ms:
            def process():
                with handle_service_errors(request) as engine:
                    return build_api_response(engine.handle(owner, **kwargs))
            result = await run_in_threadpool(process)
            result['metrics']['api_queue_wait_ms'] = wait_ms
            return result

    @app.get('/health')
    async def health(request: Request):
        if not request.app.state.scheduler.is_healthy():
            raise HTTPException(503, 'Model worker is unavailable')
        return {'status':'ready', 'mode':settings.mode, 'schema_version':'1.0',
                'batch_cap':request.app.state.scheduler.max_batch,
                'admission':request.app.state.admission.metrics()}

    @app.post('/sessions', status_code=201, response_model=SessionResponse)
    def create_session(request: Request, owner: str = Depends(authenticated_user)):
        with handle_service_errors(request) as engine:
            return {'session_id':engine.create_session(owner)}

    @app.post('/optimize', response_model=OptimizationResponse)
    async def optimize(data: OptimizeRequest, request: Request, owner: str = Depends(authenticated_user)):
        return await queued_inference(request, owner, **data.model_dump())

    @app.post('/clarify', response_model=OptimizationResponse)
    async def clarify(data: ClarifyRequest, request: Request, owner: str = Depends(authenticated_user)):
        # Check and resume under the same session lock via the engine.
        return await queued_inference(request, owner, session_id=data.session_id,
                                      prompt=data.reply, source_content=data.source_content,
                                      require_pending=True, request_id=data.request_id)

    async def session_mutation(request, owner, session_id, operation, include_deleted=False):
        # Do not claim cancellation/deletion completed while inference is queued.
        def verify():
            with handle_service_errors(request) as engine:
                engine.store.verify_session(owner, session_id, include_deleted)
        await run_in_threadpool(verify)
        pending = request.app.state.admission.pending_sessions
        if session_id in pending:
            raise HTTPException(409, 'A request in this conversation is already processing.',
                                headers={'Retry-After': '2'})
        pending.add(session_id)
        try:
            def process():
                with handle_service_errors(request) as engine:
                    return operation(engine)
            return await run_in_threadpool(process)
        finally:
            pending.discard(session_id)

    @app.post('/messages')
    async def record_answer(data: AnswerRequest, request: Request, owner: str = Depends(authenticated_user)):
        def save(engine):
            engine.record_answer(owner, data.session_id, data.exchange_id, data.answer)
            return {'status':'saved'}
        return await session_mutation(request, owner, data.session_id, save)

    @app.get('/history/{session_id}')
    def history(session_id: str, request: Request, limit: int = Query(20, ge=1, le=50), before: int | None = Query(None, gt=0), owner: str = Depends(authenticated_user)):
        with handle_service_errors(request) as engine:
            rows = engine.store.history(owner, session_id, limit, before)
            return {'exchanges':rows, 'next_before':rows[-1]['id'] if len(rows) == limit else None}

    @app.post('/sessions/{session_id}/cancel')
    async def cancel(session_id: str, request: Request, owner: str = Depends(authenticated_user)):
        def operation(engine):
            engine.cancel_active(owner, session_id)
            return {'status':'cancelled_or_idle'}
        return await session_mutation(request, owner, session_id, operation)

    @app.delete('/sessions/{session_id}')
    async def delete_session(session_id: str, request: Request, owner: str = Depends(authenticated_user)):
        def operation(engine):
            dates = engine.delete_session(owner, session_id)
            return {'status': 'deleted', **dates}
        return await session_mutation(request, owner, session_id, operation, include_deleted=True)

    @app.get('/sessions/deleted')
    def deleted_sessions(request: Request, limit: int = Query(20, ge=1, le=50),
                         offset: int = Query(0, ge=0), owner: str = Depends(authenticated_user)):
        with handle_service_errors(request) as engine:
            rows = engine.store.list_deleted_conversations(owner, limit, offset)
            return {'conversations': rows, 'next_offset': offset + limit if len(rows) == limit else None}

    @app.post('/sessions/{session_id}/restore')
    async def restore_session(session_id: str, request: Request, owner: str = Depends(authenticated_user)):
        def operation(engine):
            engine.restore_session(owner, session_id)
            return {'status': 'restored'}
        return await session_mutation(request, owner, session_id, operation, include_deleted=True)

    @app.delete('/sessions/{session_id}/permanent')
    async def permanently_delete_session(session_id: str, request: Request, owner: str = Depends(authenticated_user)):
        def operation(engine):
            engine.permanently_delete_session(owner, session_id)
            return {'status': 'permanently_deleted'}
        return await session_mutation(request, owner, session_id, operation, include_deleted=True)
    return app


