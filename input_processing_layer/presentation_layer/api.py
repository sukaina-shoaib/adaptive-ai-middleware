import os
import logging
import secrets
import asyncio
from contextlib import asynccontextmanager
from time import perf_counter
from starlette.concurrency import run_in_threadpool
from pathlib import Path
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Header, Depends
from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask
from persistence_layer.temporary_file_store import StorageLimitError
from business_layer.input_validator import InputValidator
from config import InputConfig
from persistence_layer.temporary_file_store import TemporaryFileStore
from business_layer.input_processor import InputProcessor


def create_app(store=None, config=InputConfig):

    validator = InputValidator(config)
    store = store or TemporaryFileStore(os.getenv('ASKLY_STORAGE', 'temporary_files'), ttl=config.FILE_EXPIRY_HOURS * 3600)
    processor = InputProcessor(validator, store, os.getenv('ASKLY_INPUT_URL', 'http://localhost:8000'))
    key = os.getenv('ASKLY_SERVICE_KEY', 'local-demo-key')
    if os.getenv('ASKLY_ENV') == 'cloud' and (not key or key == 'local-demo-key'):
        raise RuntimeError('Set a private ASKLY_SERVICE_KEY for cloud deployment.')
    @asynccontextmanager
    async def lifespan(app):
        async def cleanup_loop():
            while True:
                await run_in_threadpool(store.cleanup)
                await asyncio.sleep(300)
        task = asyncio.create_task(cleanup_loop())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    app = FastAPI(title='Askly Input Processing', lifespan=lifespan)
    admitted = 0
    @app.middleware('http')
    async def guard(request, call_next):
        nonlocal admitted
        from starlette.responses import JSONResponse
        if request.url.path == '/process':
            if not secrets.compare_digest(request.headers.get('x-service-key', '').encode(), key.encode()):
                return JSONResponse({'detail': 'Invalid service key'}, status_code=401)
            length = request.headers.get('content-length')
            if length is None:
                return JSONResponse({'detail': 'Content-Length required'}, status_code=411)
            try:
                if int(length) < 0:
                    raise ValueError()
                if int(length) > config.MAX_TOTAL_SIZE_MB * config.MB + 1024 * 1024:
                    return JSONResponse({'detail': 'Request too large'}, status_code=413)
            except ValueError:
                return JSONResponse({'detail': 'Invalid Content-Length'}, status_code=400)
            if admitted >= 8:
                return JSONResponse({'detail': 'Server busy; retry later'}, status_code=503, headers={'Retry-After':'2'})
            admitted += 1
            try:
                return await call_next(request)
            finally:
                admitted -= 1
        return await call_next(request)
    slots = asyncio.Semaphore(2)
    secure = key != 'local-demo-key'

    def owner(x_user_id: str = Header(default='')):
        if not x_user_id and not secure:
            return 'local-demo'
        if not x_user_id or len(x_user_id) > 128 or not all(c.isascii() and (c.isalnum() or c in '-_') for c in x_user_id):
            raise HTTPException(400, 'Valid trusted user ID required')
        return x_user_id

    def authorize(x_service_key: str = Header(default='')):
        if not secrets.compare_digest(x_service_key.encode(), key.encode()):
            raise HTTPException(401, 'Invalid service key')

    @app.get('/health')
    def health():
        return {'status': 'ok', 'spelling_mode': 'contextual' if processor.corrector.scorer else 'dictionary'}

    @app.post('/process', dependencies=[Depends(authorize)])
    async def process(text: str = Form(default=''), session_id: str = Form(default=''),
                      input_type: str = Form(default='text'), auto_correct: bool = Form(default=True), files: list[UploadFile] = File(default=[]), user_id: str = Depends(owner)):
        try:
            if len(files) > config.MAX_ATTACHMENTS:
                raise ValueError('Too many attachments.')
            items = []
            total = 0
            for file in files:
                name = file.filename or "unnamed"
                limit = validator.size_limit(name)
                remaining = config.MAX_TOTAL_SIZE_MB * config.MB - total
                size = file.size
                if size is None:
                    raise ValueError('Attachment size unavailable.')
                if size > limit:
                    raise ValueError('Attachment exceeds size limit: ' + name)
                if size > remaining:
                    raise ValueError('Combined attachment size exceeds limit.')
                total += size
                items.append((name, file.file, size))
            start = perf_counter()
            async with slots:
                result = await run_in_threadpool(processor.process, text, items, session_id, input_type, auto_correct, user_id)
            result['processing_ms'] = round((perf_counter() - start) * 1000, 2)
            logging.getLogger(__name__).info("Accepted request %s with %d attachments", result["request_id"], len(items))
            return result
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except StorageLimitError as exc:
            raise HTTPException(507, str(exc)) from exc
        except OSError as exc:
            logging.getLogger(__name__).exception("Storage operation failed")
            raise HTTPException(503, "Temporary storage unavailable") from exc
        finally:
            for file in files:
                await file.close()

    @app.get('/attachments/{file_id}', dependencies=[Depends(authorize)])
    def attachment(file_id: str, user_id: str = Depends(owner), x_session_id: str = Header(default="")):
        try:
            if (secure or user_id != 'local-demo') and not x_session_id:
                raise HTTPException(400, 'Session ID required')
            lease = store.lease(file_id, user_id, x_session_id or None)
            path, metadata = lease.__enter__()
            try:
                return FileResponse(path, media_type=metadata['content_type'], filename=metadata['filename'], background=BackgroundTask(lease.__exit__, None, None, None))
            except Exception:
                lease.__exit__(None, None, None)
                raise
        except FileNotFoundError:
            raise HTTPException(404, 'Attachment missing or expired')

    @app.get('/')
    def demo():
        if key != 'local-demo-key':
            raise HTTPException(404, 'Demo disabled')
        return FileResponse(Path(__file__).resolve().parents[1] / 'demo.html')

    return app


