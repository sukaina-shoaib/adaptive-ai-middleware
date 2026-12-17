"""Presentation/API layer for the independent Askly token compression service."""
from __future__ import annotations
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Query
from fastapi.responses import HTMLResponse, Response, JSONResponse
from starlette.concurrency import run_in_threadpool
from time import perf_counter
from .bounded_jobs import BoundedJobs
from pydantic import BaseModel
from pathlib import Path
import mimetypes
from .codec import ADTCodec
from .transport import decode_transport
from .service import CompressionService

app=FastAPI(title='Askly AST/ADT Markdown Compression Layer',version='1.1.0')
from .repository import CompressionRepository
from .integration import PacketCompressionService, PacketBusy
import os
repository=CompressionRepository(os.environ.get("ASKLY_DB_PATH", "data/compression.sqlite3"))
service=CompressionService(repository=repository)
fast_service=CompressionService(profile='fast',repository=repository)
fast_service.jobs=service.jobs
bounded_jobs=BoundedJobs()


class TextRequest(BaseModel):
    text:str
    filename:str='input.md'
    prompt:bool=True

class DecodeRequest(BaseModel):
    payload:str

@app.get('/v1/health')
def health():
    from .ocr_health import ocr_status
    from .neural_factoring import neural_status
    return {'status':'ok','service':'askly_token_compression','model_calls':0,
            'generative_model_calls':0,'neural_assistance':neural_status(),
            'rag':False,'context_selection':False,'ocr':ocr_status()}

@app.get('/',response_class=HTMLResponse)
def home():
    return (Path(__file__).parent/'web'/'index.html').read_text('utf-8')

@app.post('/v1/compress/file')
async def compress_file(file:UploadFile=File(...),ocr:bool=Form(True),code_compact:bool=Form(False),prompt:bool=Form(False)):
    try:
        data=await file.read(50*1024*1024+1)
        job=await run_in_threadpool(service.compress_file,file.filename or 'upload.txt',data,ocr=ocr,code_compact=code_compact,prompt=prompt)
        zip_bytes=await run_in_threadpool(lambda:len(job.slim_zip()))
        return {**job.summary(),'lightweight_zip_bytes':zip_bytes,'package_is_smaller_than_source':zip_bytes<len(data),'recommended_transfer':'lightweight_zip' if zip_bytes<len(data) else 'original_file_or_direct_asset','compressed_payload':job.compressed.compact,'readable_markdown':job.markdown.markdown,'model_ready_markdown':job.model_ready(),'optimized_readable_markdown':job.optimized_readable(),'experimental_reference_markdown':job.experimental_reference_text()}
    except ValueError as ex:raise HTTPException(status_code=400,detail=str(ex)) from ex

@app.post('/v1/compress/text')
def compress_text(req:TextRequest):
    try:
        job=service.compress_file(req.filename,req.text.encode('utf-8'),prompt=req.prompt)
        zip_bytes=len(job.slim_zip())
        return {**job.summary(),'lightweight_zip_bytes':zip_bytes,'package_is_smaller_than_source':zip_bytes<len(req.text.encode('utf-8')),'recommended_transfer':'lightweight_zip' if zip_bytes<len(req.text.encode('utf-8')) else 'original_text','compressed_payload':job.compressed.compact,'readable_markdown':job.markdown.markdown,'model_ready_markdown':job.model_ready(),'optimized_readable_markdown':job.optimized_readable(),'experimental_reference_markdown':job.experimental_reference_text()}
    except ValueError as ex:raise HTTPException(status_code=400,detail=str(ex)) from ex

def _fast_result(filename,data,ocr=False,code_compact=False,prompt=False):
    job=fast_service.compress_file(filename,data,ocr=ocr,code_compact=code_compact,prompt=prompt)
    summary=job.summary()
    zip_bytes=len(job.slim_zip())
    return {**summary,'lightweight_zip_bytes':zip_bytes,
            'package_is_smaller_than_source':zip_bytes<len(data),
            'recommended_transfer':'lightweight_zip' if zip_bytes<len(data) else 'original_file_or_direct_asset',
            'compressed_payload':job.compressed.compact,'readable_markdown':job.markdown.markdown,
            'model_ready_markdown':job.model_ready(),'optimized_readable_markdown':job.optimized_readable(),
            'experimental_reference_markdown':job.experimental_reference_text()}

async def _submit_fast(filename,data,ocr=False,code_compact=False,prompt=False):
    if not data or len(data)>50*1024*1024:
        raise HTTPException(status_code=400,detail='File empty or larger than 50 MB')
    try:
        key=bounded_jobs.submit(_fast_result,filename,data,ocr,code_compact,prompt)
    except RuntimeError as exc:
        raise HTTPException(status_code=503,detail=str(exc)) from exc
    result=await bounded_jobs.wait(key,seconds=8.0)
    if result['status']=='processing':
        return JSONResponse(result,status_code=202)
    if result['status']=='failed':
        raise HTTPException(status_code=400,detail=result['detail'])
    return result

@app.post('/v1/compress/fast/file')
async def compress_fast_file(file:UploadFile=File(...),ocr:bool=Form(True),code_compact:bool=Form(False),prompt:bool=Form(False)):
    data=await file.read(50*1024*1024+1)
    return await _submit_fast(file.filename or 'upload.txt',data,ocr,code_compact,prompt)

@app.post('/v1/compress/fast/text')
async def compress_fast_text(req:TextRequest):
    return await _submit_fast(req.filename,req.text.encode('utf-8'),prompt=req.prompt)

@app.get('/v1/requests/{request_id}')
def request_status(request_id:str):
    try:
        result=bounded_jobs.status(request_id)
    except KeyError:
        raise HTTPException(status_code=404,detail='Unknown or expired request')
    return JSONResponse(result,status_code=202 if result['status']=='processing' else 200)

@app.post('/v1/decode')
def decode(req:DecodeRequest):
    try:return {'readable_markdown':ADTCodec.decode(req.payload)}
    except (ValueError,IndexError,TypeError) as ex:raise HTTPException(status_code=400,detail=str(ex)) from ex

@app.get('/v1/jobs/{job_id}')
def get_job(job_id:str):
    try:return service.get(job_id).summary()
    except KeyError:raise HTTPException(status_code=404,detail='Unknown job')

@app.get('/v1/jobs/{job_id}/model-ready')
def get_model_ready(job_id:str):
    try:job=service.get(job_id)
    except KeyError:raise HTTPException(status_code=404,detail='Unknown job')
    return Response(job.model_ready(),media_type='text/markdown; charset=utf-8',headers={'Content-Disposition':'attachment; filename="model_ready.md"'})

@app.get('/v1/jobs/{job_id}/model-optimized')
def get_optimized_model_ready(job_id: str):
    try:job=service.get(job_id)
    except KeyError:raise HTTPException(status_code=404,detail='Unknown job')
    return Response(job.optimized_readable(),media_type='text/markdown; charset=utf-8',
                    headers={'Content-Disposition':'attachment; filename="model_optimized.md"'})

@app.get('/v1/jobs/{job_id}/model-references')
def get_model_references(job_id: str):
    """Experimental reference glossary; safe model-ready stays the default."""
    try: job=service.get(job_id)
    except KeyError: raise HTTPException(status_code=404,detail='Unknown job')
    return Response(job.experimental_reference_text(),media_type='text/markdown; charset=utf-8',
                    headers={'Content-Disposition':'attachment; filename="experimental_model_references.md"'})

@app.get('/v1/jobs/{job_id}/compact')
def get_compact(job_id:str):
    try:job=service.get(job_id)
    except KeyError:raise HTTPException(status_code=404,detail='Unknown job')
    return Response(job.compressed.compact,media_type='text/markdown; charset=utf-8',headers={'Content-Disposition':'attachment; filename="compact.md"'})

@app.get('/v1/jobs/{job_id}/readable')
def get_readable(job_id:str):
    try:job=service.get(job_id)
    except KeyError:raise HTTPException(status_code=404,detail='Unknown job')
    return Response(job.markdown.markdown,media_type='text/markdown; charset=utf-8',headers={'Content-Disposition':'attachment; filename="readable.md"'})

@app.get('/v1/jobs/{job_id}/export')
def export(job_id:str):
    try:job=service.get(job_id)
    except KeyError:raise HTTPException(status_code=404,detail='Unknown job')
    return Response(job.output_zip(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="askly_compressed_result.zip"'})

@app.get('/v1/jobs/{job_id}/slim-export')
def slim_export(job_id:str):
    try:job=service.get(job_id)
    except KeyError:raise HTTPException(status_code=404,detail='Unknown job')
    return Response(job.slim_zip(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="askly_lightweight_with_images.zip"'})

@app.get('/v1/jobs/{job_id}/dispatch')
def get_dispatch_payload(job_id: str, mode: str = Query('safe'), include_image_data: bool = Query(False)):
    """Return decoded Markdown and independent image URLs for model routing."""
    try: job=service.get(job_id)
    except KeyError: raise HTTPException(status_code=404,detail='Unknown job')
    try: return job.dispatch_payload(mode=mode, include_image_data=include_image_data)
    except ValueError as ex: raise HTTPException(status_code=400,detail=str(ex)) from ex

@app.get('/v1/jobs/{job_id}/assets/{asset_path:path}')
def get_asset(job_id: str, asset_path: str):
    """Serve only images belonging to this specific job; no disk paths are used."""
    try: job=service.get(job_id)
    except KeyError: raise HTTPException(status_code=404,detail='Unknown job')
    if asset_path not in set(job.asset_aliases.values()):
        raise HTTPException(status_code=404,detail='Unknown asset')
    for asset in job.media_assets:
        if job.asset_aliases[asset.path] == asset_path:
            mime=mimetypes.guess_type(asset_path)[0] or 'application/octet-stream'
            # SVG is executable XML in browser contexts. Force a download and
            # apply a restrictive policy instead of serving active markup inline.
            headers={'X-Content-Type-Options':'nosniff'}
            if asset_path.lower().endswith('.svg'):
                headers['Content-Disposition']='attachment; filename="image.svg"'
                headers['Content-Security-Policy']='sandbox'
            return Response(asset.optimized, media_type=mime, headers=headers)
    raise HTTPException(status_code=404, detail='Unknown asset')

@app.get('/v1/jobs/{job_id}/structural-transport')
def get_structural_transport(job_id: str):
    try: job = service.get(job_id)
    except KeyError: raise HTTPException(status_code=404, detail='Unknown job')
    return Response(job.transport().data, media_type='application/octet-stream', headers={'Content-Disposition':'attachment; filename="document.askly"'})

@app.get('/v1/jobs/{job_id}/content-audit')
def get_content_audit(job_id: str):
    try: job=service.get(job_id)
    except KeyError: raise HTTPException(status_code=404,detail='Unknown job')
    return job.content_integrity_audit()


@app.get('/v1/jobs/{job_id}/audio')
def get_audio(job_id: str):
    from .audio_delta import DeltaEncoder
    try: job = service.get(job_id)
    except KeyError: raise HTTPException(status_code=404,detail='Unknown job')
    if not job.audio_result:
        raise HTTPException(status_code=404,detail='No audio attachment')
    return Response(DeltaEncoder.decode(job.audio_result.packet), media_type='audio/wav',
                    headers={'Content-Disposition':'attachment; filename="audio.wav"','X-Content-Type-Options':'nosniff'})

@app.get('/v1/jobs/{job_id}/audio-packet')
def get_audio_packet(job_id: str):
    try: job = service.get(job_id)
    except KeyError: raise HTTPException(status_code=404,detail='Unknown job')
    if not job.audio_result:
        raise HTTPException(status_code=404,detail='No audio attachment')
    audio = job.audio_result
    return Response(audio.packet, media_type='audio/wav' if audio.method=='original_wav' else 'application/octet-stream',
                    headers={'Content-Disposition':f'attachment; filename="{audio.filename}"','X-Content-Type-Options':'nosniff'})


class OptimizedPromptRequest(BaseModel):
    original_prompt:str
    optimized_prompt:str

@app.post('/v1/validate-optimized-prompt')
def validate_upstream_prompt(req:OptimizedPromptRequest):
    from .prompt_ast import validate_optimized_prompt
    if not req.original_prompt.strip():
        raise HTTPException(status_code=400,detail='Original prompt is required')
    if max(len(req.original_prompt.encode('utf-8')),len(req.optimized_prompt.encode('utf-8'))) > 50*1024*1024:
        raise HTTPException(status_code=400,detail='Prompt exceeds size limit')
    selected,audit=validate_optimized_prompt(req.original_prompt,req.optimized_prompt)
    return {'selected_prompt':selected,'validation':audit}

@app.post('/v1/compress/packet')
def compress_packet(packet:dict):
    try:
        return PacketCompressionService(fast_service,repository).compress(packet)
    except ValueError as exc:
        raise HTTPException(status_code=400,detail=str(exc)) from exc
    except PacketBusy as exc:
        raise HTTPException(status_code=503,detail=str(exc),headers={'Retry-After':'2'}) from exc

@app.post('/v1/compress/batch')
async def compress_batch(request_id: str = Form(...), files: list[UploadFile] = File(default=[]), compression_input: str = Form(''), parallel: bool = Form(True), ocr: bool = Form(True)):
    import json
    from .integration import BatchCompressionService
    if not request_id.strip() or len(files)>20 or (not files and not compression_input):
        raise HTTPException(400, 'Request ID and 1-20 files or a prompt packet required')
    try:
        packet = json.loads(compression_input) if compression_input else None
        if packet is not None and (not isinstance(packet,dict) or packet.get('request_id',request_id)!=request_id):
            raise ValueError('Packet request ID mismatch')
        if packet is not None:
            packet.setdefault('request_id',request_id)
        items=[]
        total=0
        for index, file in enumerate(files,1):
            data=await file.read(50*1024*1024+1)
            total+=len(data)
            if not data or len(data)>50*1024*1024 or total>100*1024*1024:
                raise ValueError('Empty file or size limit exceeded (50 MiB/file, 100 MiB total)')
            items.append((f'S{index}',file.filename or 'upload.txt',data))
        return await run_in_threadpool(BatchCompressionService(fast_service,repository).compress,request_id,items,packet,parallel,ocr)
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
    except PacketBusy as exc:
        raise HTTPException(503,str(exc)) from exc
    finally:
        for file in files:
            await file.close()


# ASKLY_V100_EXTRACT
@app.post("/v1/extract/context")
async def extract_context(file:UploadFile=File(...)):
    from .service import DocumentToMarkdown
    from .extractors import MAX_FILE_SIZE
    try:
        data=await file.read(MAX_FILE_SIZE+1)
        if not data or len(data)>MAX_FILE_SIZE:
            raise ValueError("Empty file or file exceeds 50 MiB")
        converter=DocumentToMarkdown(ocr=True,ocr_workers=fast_service.ocr_workers)
        name=Path(file.filename or "upload.txt").name
        if Path(name).suffix.lower() in {".pptx",".docx",".xlsx"}:
            from zipfile import ZipFile
            from io import BytesIO
            with ZipFile(BytesIO(data)) as archive:
                if sum(item.file_size for item in archive.infolist())>200*1024**2:
                    raise ValueError("Expanded office document exceeds 200 MiB")
        try:
            result=await run_in_threadpool(converter.convert,name,data)
        except Exception:
            if Path(name).suffix.lower()!=".pptx":
                raise
            native=DocumentToMarkdown(ocr=False)
            result=await run_in_threadpool(native.convert,name,data)
            result.warnings.append("PPTX OCR failed; native slide text, tables and notes recovered. Visual text may be missing.")
        return {"text":result.markdown,"warnings":result.warnings}
    except ValueError as exc:
        raise HTTPException(400,detail=str(exc)) from exc
    finally:
        await file.close()


@app.post("/v1/internal/semantic-similarity")
def semantic_similarity(payload: dict):

    import numpy as np
    from fastapi import HTTPException
    from .neural_factoring import _models

    query = payload.get("query")
    candidates = payload.get("candidates")

    if (
        not isinstance(query, str)
        or not query.strip()
        or len(query) > 2000
        or not isinstance(candidates, list)
        or not 1 <= len(candidates) <= 32
        or any(
            not isinstance(item, str)
            or not item.strip()
            or len(item) > 2000
            for item in candidates
        )
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid semantic comparison request"
        )

    try:

        mini, _ = _models()

        vectors = np.asarray(
            mini.encode(
                [query] + candidates,
                normalize_embeddings=True
            )
        )

        if (
            vectors.ndim != 2
            or len(vectors) != len(candidates) + 1
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Invalid embeddings")

        scores = np.clip(
            vectors[1:] @ vectors[0],
            -1.0,
            1.0
        )

        return {
            "model": "all-MiniLM-L6-v2",
            "scores": scores.tolist()
        }

    except Exception:

        raise HTTPException(
            status_code=503,
            detail="Semantic model unavailable"
        )
