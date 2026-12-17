"""Askly gateway: selected context, SDTC, routing, dispatch and image output."""
import os
import sys
import json
import base64
import secrets
from copy import deepcopy
from pathlib import Path
from contextlib import asynccontextmanager
from io import BytesIO

import httpx
from fastapi import Request, Response, HTTPException
from fastapi.responses import PlainTextResponse
from starlette.routing import Route
from PIL import Image

ROOT = Path(os.getenv('ASKLY_REPO_ROOT', str(Path(__file__).resolve().parents[1]))).resolve()
sys.path.insert(0, str(ROOT/'api_gateway'))
from presentation_layer.api import APIGateway
from business_layer.orchestrator import Orchestrator

class BoundaryError(ValueError):
    pass

def prepare_dispatch(packet, context_decision):
    """Translate only the *boundary*: internal job dependencies -> group IDs.

    Add selected source text to the executable prompts using the existing PE
    per-group context references. Do not leak unrelated or unreferenced history.
    """
    if packet.get('contract_version') != '3.0':
        raise BoundaryError('Expected PE/SDTC packet contract 3.0')
    result = deepcopy(packet)
    units = result['compression_units']
    group_ids = {u['unit_id'] for u in units}
    if not units or len(group_ids) != len(units):
        raise BoundaryError('Empty or duplicate compression units')
    job_group = {}
    for u in units:
        for job in u.get('job_ids', []):
            if job in job_group:
                raise BoundaryError('Duplicate job membership')
            job_group[job] = u['unit_id']
    selected = {p['item_id']:p for p in context_decision.get('payload', [])}
    if set(selected) != set(context_decision.get('selected', [])):
        raise BoundaryError('Context selection payload mismatch')
    used = set()
    for u in units:
        uid = u['unit_id']
        dependencies = u.get('dependencies', [])
        group_deps = list(u.get('depends_on', []))
        if isinstance(dependencies, dict):
            # PE defines job-to-job edges inside atomic groups.
            u['job_dependencies'] = deepcopy(dependencies)
            for job, parents in dependencies.items():
                if job_group.get(job) != uid or not isinstance(parents, list):
                    raise BoundaryError('Invalid PE dependency metadata')
                for parent in parents:
                    if parent not in job_group:
                        raise BoundaryError('Unknown PE dependency')
                    other = job_group[parent]
                    if other != uid and other not in group_deps:
                        group_deps.append(other)
        elif isinstance(dependencies, list):
            group_deps.extend(dependencies)
        else:
            raise BoundaryError('Invalid group dependencies')
        if uid in group_deps or not set(group_deps) <= group_ids:
            raise BoundaryError('Invalid group-level dependencies')
        u['dependencies'] = list(dict.fromkeys(group_deps))
        refs = u.get('context', {})
        if not isinstance(refs, dict) or not set(refs) <= set(selected):
            raise BoundaryError('PE referenced a source outside V8 selection')
        used.update(refs)
        if refs:
            # Original selected source values, not PE-generated content.
            data = {key:selected[key] for key in refs}
            u['context'] = data
            u['source_material'] = data
    if used != set(selected):
        raise BoundaryError('PE did not preserve all required selected sources; specify the source again')
    return result

async def post_json(path, body):
    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=5), trust_env=False) as client:
        response = await client.post(path, json=body)
        if not response.is_success:
            raise ValueError(f'Downstream API returned HTTP {response.status_code}')
        return response.json()

async def extract_document_v97(filename, raw):
    """Native extraction first; existing SDTC OCR document conversion fallback."""
    import asyncio, re
    from pathlib import Path
    from context_manager_v8.extract import extract_text, MAX_BYTES, MAX_CHARS
    if not raw or len(raw)>MAX_BYTES:
        raise ValueError("File empty or exceeds context extraction limit")
    try:
        return await asyncio.to_thread(extract_text,filename,raw)
    except Exception:
        if Path(filename).suffix.lower() not in {".pdf",".pptx",".docx",".png",".jpg",".jpeg",".webp",".tif",".tiff"}:
            raise
    # Reuse approved existing DocumentToMarkdown + Tesseract, not new models.
    async with httpx.AsyncClient(timeout=httpx.Timeout(60,connect=5),trust_env=False) as client:
        endpoint="http://127.0.0.1:8002"
        response=await client.post(endpoint+"/v1/compress/fast/file",
            files={"file":(Path(filename).name,raw,"application/octet-stream")},data={"ocr":"true"})
        response.raise_for_status()
        result=response.json()
        deadline=asyncio.get_running_loop().time()+600
        while result.get("status")=="processing":
            if asyncio.get_running_loop().time()>deadline:
                raise TimeoutError("Document conversion still processing")
            key=result.get("request_id","")
            if not re.fullmatch(r"[0-9a-f]{32}",key):
                raise ValueError("Invalid SDTC job ID")
            await asyncio.sleep(2)
            response=await client.get(endpoint+"/v1/requests/"+key)
            response.raise_for_status()
            result=response.json()
        if result.get("status")!="complete":
            raise ValueError("SDTC extraction failed")
    value=result.get("readable_markdown","")
    if not isinstance(value,str) or not value.strip() or len(value)>MAX_CHARS:
        raise ValueError("No usable extracted text")
    # Do not treat an image link, headings or extraction notice as document text.
    body=re.sub(r"!\[[^\]]*\]\([^\n]*?\)", "",value)
    body=re.sub(r"(?m)^#{1,6}[^\n]*$","",body)
    if len(re.findall(r"[^\W\d_]+",body))<5:
        raise ValueError("No substantive text extracted")
    note="[Extraction note: text from SDTC document conversion; OCR is unverified and visual content may be incomplete.]\n\n"
    if result.get("warnings"):
        note="[Extraction note: SDTC conversion reported warnings; OCR is unverified and some content may be incomplete.]\n\n"
    if len(note+value)>MAX_CHARS:raise ValueError("Extracted document exceeds context limit")
    return note+value


def install_current_attachment_selection(coordinator):
    """Current request uploads take priority; retry failed extraction, never reuse an old failed upload."""
    import asyncio
    from context_manager_v8 import ConversationMemory
    from context_manager_v8.v6_core import RESET_FULL, EXCLUDE_DOC
    original_select = coordinator.select
    async def ingest(c,services):
        records={r[0]:r for r in await asyncio.to_thread(coordinator.rows,c)}
        for a in c.processed.get("attachments",[]):
            id=a["attachment_id"];filename=a["filename"]
            previous=records.get(id)
            if previous and not previous[6] and previous[4].strip():continue
            try:
                raw=await services.fetch_attachment(c,id)
                extracted=await extract_document_v97(filename,raw)
                error=""
            except Exception as exc:
                extracted="";error="Unable to extract document text ("+type(exc).__name__+")."
            if previous:
                # Existing insert-or-ignore cannot repair earlier failed extraction rows.
                def update():
                    with coordinator.lock,coordinator.connect() as db:
                        db.execute("UPDATE sources SET text=?,error=? WHERE owner=? AND chat=? AND id=?",
                                   (extracted,error,*coordinator.scope(c),id))
                        db.commit()
                await asyncio.to_thread(update)
            else:
                await asyncio.to_thread(coordinator.save,c,id,"document",filename,"",extracted,(),error)
    def select(c):
        prompt=c.processed.get("text","")
        current=list(dict.fromkeys(a["attachment_id"] for a in c.processed.get("attachments",[])))
        if not current or RESET_FULL.search(prompt) or EXCLUDE_DOC.search(prompt):
            return original_select(c)
        with coordinator.lock:
            rows=coordinator.rows(c)
            by_id={r[0]:r for r in rows}
            bad=[i for i in current if i not in by_id or by_id[i][6] or not by_id[i][4].strip()]
            if bad:
                names=[by_id[i][2] if i in by_id else "current attachment" for i in bad]
                return dict(status="clarify",selected=[],payload=[],context_tokens=0,
                         reason="Extraction failed for "+", ".join(names)+". Try another file or paste its text.")
            # Keep all distinct current uploads, not older same-extension files.
            chosen=[]; seen=set()
            for i in reversed(current):
                row=by_id[i]; signature=(row[2],row[4])
                if signature not in seen:seen.add(signature);chosen.append(i)
            chosen.reverse()
            memory=ConversationMemory(coordinator.models,c.chat_id or c.session_id)
            for id,kind,filename,question,text,parents,error in rows:
                if kind=="document":memory.add_document(id,filename,text)
                else:memory.add_turn(id,question,text,json.loads(parents))
            decision=coordinator.selector.select(memory,prompt,chosen)
            if decision.get("status")!="selected" or set(decision.get("selected",[]))!=set(chosen):
                return dict(status="clarify",selected=[],payload=[],context_tokens=0,
                         reason="Current attachments exceed or cannot resolve the context budget.")
            return decision
    coordinator.ingest=ingest
    coordinator.select=select




class FullPipelineOrchestrator(Orchestrator):
    async def clarify(self,c,prompt,files):
        # A fresh upload during clarification is a replacement request, not an
        # instruction to retry the previous failed file.
        if not files:
            return await super().clarify(c,prompt,files)
        if c.state != "clarify":
            raise ValueError("Request is not awaiting clarification")
        previous=c.processed.copy()
        c.state="processing"
        try:
            fresh_prompt=prompt.strip() or previous.get("original_text") or previous.get("text") or ""
            c.processed=await self.timed(c,"clarification_input",self.services.process(c,fresh_prompt,files,True))
            c.context_decision={}
            await self.detect(c)
            return self.view(c)
        except BaseException:
            c.processed=previous
            c.state="clarify"
            raise


    def view(self,c):
        out = super().view(c)
        if c.state in ('completed','partial'):
            out.update(final_response=c.result.get('final_response',''),
                       images=c.result.get('images',[]),
                       compression_metrics=c.result.get('compression_metrics',[]),
                       unit_results=c.result.get('unit_results',[]),
                       message='', askly_pipeline_display=c.result.get('askly_pipeline_display', {}))
        return out

    async def optimize(self,c):
        initial = await super().optimize(c)
        if c.state != 'ready_for_compression':
            return initial
        stage = 'PE handoff'
        try:
            # Original PE contract, no mock or retraining.
            packet = c.result['compression_input']
            # Validate the source and group mapping before paying for dispatch.
            packet = prepare_dispatch(packet,c.context_decision)
            # Source text is now inside the executable prompt. Keep only source IDs
            # in metadata so raw text cannot bypass compression.
            for unit in packet['compression_units']:
                unit['context'] = {key: {} for key in unit.get('context', {})}
            stage = 'SDTC'
            c.state = 'compressing'
            compressed = await self.timed(c,'sdtc',
                post_json('http://127.0.0.1:8002/v1/compress/packet',packet))
            c.result['compression_metrics'] = compressed['metrics']
            c.result['askly_pipeline_display'] = {
                'optimized': [{'id': u.get('unit_id'), 'prompt': u.get('prompt','')} for u in packet['compression_units']],
                'compressed': [{'id': u.get('unit_id'), 'prompt': u.get('prompt','')} for u in compressed['compression_input']['compression_units']]
            }
            stage = 'Model Routing'
            c.state = 'routing'
            dispatch_packet = compressed['compression_input']
            # Do not restore original source text after SDTC.
            expected_ids = [u['unit_id'] for u in packet['compression_units']]
            if [u['unit_id'] for u in dispatch_packet['compression_units']] != expected_ids:
                raise BoundaryError('SDTC changed unit identities')
            for unit in dispatch_packet['compression_units']:
                if not unit.get('prompt', '').strip():
                    raise BoundaryError('SDTC returned an empty prompt')
            routed = await self.timed(c,'routing',
                post_json('http://127.0.0.1:8003/v1/route',dispatch_packet))
            required = {'groq':('GROQ_API_KEY',),'gemini':('GEMINI_API_KEY',),
                        'cloudflare':('CLOUDFLARE_ACCOUNT_ID','CLOUDFLARE_API_TOKEN')}
            missing = sorted({key for unit in routed['compression_units']
                              for key in required[unit['route']['provider']] if not os.getenv(key)})
            if missing:
                c.state = 'failed'
                c.result['question'] = 'Missing provider secrets: ' + ', '.join(missing)
                return self.view(c)
            stage = 'Parallel Dispatch'
            c.state = 'dispatching'
            dispatched = await self.timed(c,'dispatch',
                post_json('http://127.0.0.1:8004/v1/dispatch',routed))
            results = dispatched['results']
            # No invented LLM synthesis. Preserve answers in routing order.
            sections, text_sections, images, unit_results = [], [], [], []
            image_data = {}
            all_completed = bool(results)
            for unit in results:
                uid, status = unit['unit_id'],unit['status']
                provider = unit.get('route',{}).get('provider','')
                unit_results.append({'unit_id':uid,'status':status,'provider':provider})
                if status != 'completed':
                    all_completed = False
                    sections.append(f'{uid}: {status} ({unit.get("error","dependency not completed")})')
                    continue
                output = unit.get('output',{})
                content = output.get('text')
                if isinstance(content,str) and content.strip():
                    section = content if len(results)==1 else f'{uid}\n{content}'
                    sections.append(section)
                    text_sections.append(section)
                elif 'image_base64' not in output:
                    all_completed = False
                    sections.append(f'{uid}: provider returned no usable response')
                if 'image_base64' in output:
                    raw = base64.b64decode(output['image_base64'],validate=True)
                    if len(raw)>20*1024**2:
                        raise ValueError('Generated image too large')
                    with Image.open(BytesIO(raw)) as im:
                        mime = {'PNG':'image/png','JPEG':'image/jpeg','WEBP':'image/webp'}.get(im.format)
                        im.verify()
                    if mime is None:
                        raise ValueError('Unsupported generated image format')
                    image_data[uid]=(raw,mime)
                    images.append({'unit_id':uid,'url':f'/api/runtime/images/{c.request_id}/{uid}'})
            c.result.update(final_response='\n\n'.join(sections),images=images,
                            unit_results=unit_results,image_data=image_data)
            c.state = 'completed' if all_completed else 'partial'
            # Never memorize optimized prompts, errors, or fake image descriptions.
            if all_completed and text_sections:
                try:
                    self.record_final_response(c,'\n\n'.join(text_sections))
                except Exception:
                    # Preserve the actual generated answer even if persistence failed.
                    c.result['final_response'] += '\n\n[Context history could not be saved.]'
            return self.view(c)
        except BoundaryError as exc:
            c.state = 'clarify'
            c.result['question'] = str(exc) + '. No generation request was sent.'
            return self.view(c)
        except Exception as exc:
            c.state = 'failed'
            # Do not expose logs, full provider errors, prompts, or credentials.
            c.result['question'] = f'{stage} failed ({type(exc).__name__}). Check the service log in Kaggle.'
            return self.view(c)

gateway = APIGateway()
app = gateway.app
previous = app.router.lifespan_context
@asynccontextmanager
async def lifespan(application):
    async with previous(application):
        old = gateway.orchestrator
        if old.context_v8 is None:
            raise RuntimeError('Context Manager V8 must be enabled')
        from context_guard import install_topic_guard
        install_topic_guard(old.context_v8)
        install_current_attachment_selection(old.context_v8)
        gateway.orchestrator = FullPipelineOrchestrator(old.services,old.sessions,old.context_v8)
        yield
app.router.lifespan_context = lifespan

async def image(request):
    response=Response()
    c=gateway.context(request,response,request.path_params['request_id'])
    data=c.result.get('image_data',{}).get(request.path_params['unit_id'])
    if data is None:
        raise HTTPException(404,'Image unavailable or expired')
    return Response(data[0],media_type=data[1],headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'})
app.router.routes.insert(0,Route('/api/runtime/images/{request_id}/{unit_id}',image,methods=['GET']))

# An actual browser credential is required on ALL paths before exposing the
# local POC through any tunnel. Service ports remain loopback-only.
demo_no_auth = os.getenv('ASKLY_DEMO_NO_AUTH', '0') == '1'
password = os.getenv('ASKLY_UI_PASSWORD', '')
if not demo_no_auth and len(password) < 12:
    raise RuntimeError('Set ASKLY_UI_PASSWORD (at least 12 characters), or ASKLY_DEMO_NO_AUTH=1 for local testing only')
expected=base64.b64encode(('askly:'+password).encode()).decode()
class ProtectedApp:
    def __init__(self,inner):
        self.inner=inner
    async def __call__(self,scope,receive,send):
        if scope['type']=='http':
            headers=dict(scope.get('headers',[]))
            value=headers.get(b'authorization',b'').decode('latin-1')
            parts=value.split(' ',1)
            if len(parts)!=2 or parts[0].lower()!='basic' or not secrets.compare_digest(parts[1],expected):
                await PlainTextResponse('Askly demo: sign in',401,headers={
                    'WWW-Authenticate':'Basic realm="Askly private demo", charset="UTF-8"',
                    'Cache-Control':'no-store'})(scope,receive,send)
                return
            async def no_cache(event):
                if event['type']=='http.response.start':
                    event.setdefault('headers',[]).extend([(b'cache-control',b'no-store'),(b'x-content-type-options',b'nosniff')])
                await send(event)
            await self.inner(scope,receive,no_cache)
        else:
            await self.inner(scope,receive,send)
if not demo_no_auth:
    app = ProtectedApp(app)
