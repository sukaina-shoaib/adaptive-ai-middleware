import httpx
import json
import re
import os
from hashlib import sha256
from copy import deepcopy
from config import GatewayConfig as C

class ServiceError(Exception):
    pass

class ServiceClient:
    def __init__(self, http):
        self.http = http

    async def post(self, url, **kwargs):
        try:
            response = await self.http.post(url, **kwargs)
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict):
                raise ValueError('Invalid service response')
            return result
        except (httpx.HTTPError, ValueError) as exc:
            raise ServiceError('Microservice request failed: ' + url.rsplit('/',1)[-1]) from exc

    async def process(self, context, prompt, files, spell=False, input_type='text'):
        # HTTPX multipart requires a length-known file; UploadFile uses a spooled file.
        parts = [('text',(None,prompt)), ('session_id',(None,context.session_id)),
                 ('auto_correct',(None,str(spell).lower())), ('input_type',(None,input_type))]
        for f in files:
            await f.seek(0)
            parts.append(('files',(f.filename,f.file,f.content_type or 'application/octet-stream')))
        return await self.post(C.INPUT_URL+'/process', files=parts,
            headers={'x-service-key':C.INPUT_KEY,'x-user-id':context.owner})

    async def predict(self, prompt):
        return await self.post(C.INTENT_URL+'/predict', json={'prompt':prompt})

    async def optimize(self, payload):
        return await self.post(C.PE_URL+'/v1/engineer', json=payload, headers={'X-API-Key':C.PE_KEY}, timeout=650)

    def sdtc_headers(self):
        if not C.SDTC_URL or not C.SDTC_KEY:
            raise ServiceError("SDTC is not configured")
        return {"x-service-key": C.SDTC_KEY}

    async def validate_optimized(self, original, optimized):
        return await self.post(C.SDTC_URL + "/v1/validate-optimized-prompt",
            json={"original_prompt": original, "optimized_prompt": optimized},
            headers=self.sdtc_headers(), timeout=650)

    async def rank_context(self, query, texts):
        """Use existing MiniLM; lexical fallback is explicitly reported by memory."""
        import math
        try:
            data = await self.post(C.SDTC_URL + "/v1/context/rank",
                json={"query": query[:3000] or "Previous conversation", "texts": texts},
                headers=self.sdtc_headers(), timeout=120)
            scores = data.get("scores")
            if data.get("method") == "minilm" and isinstance(scores,list) and len(scores)==len(texts) and all(
                    type(v) in (float,int) and math.isfinite(v) for v in scores):
                return scores
        except (ServiceError, TypeError, ValueError):
            pass
        return None

    async def compress_context(self, text):
        """Compress the selected original excerpt, not a different passage."""
        try:
            result = await self.post(C.SDTC_URL + "/v1/compress/text",
                json={"text":text,"filename":"context.txt","prompt":False},
                headers=self.sdtc_headers(), timeout=120)
            candidate = result.get("model_ready_markdown")
            if isinstance(candidate,str) and candidate.strip():
                return candidate
        except ServiceError:
            pass
        return None

    async def readable_document(self, job_id):
        # The SDTC service creates job_<16 lowercase hex digits>; no arbitrary URLs.
        if not isinstance(job_id, str) or not re.fullmatch(r"job_[0-9a-f]{16}", job_id):
            raise ServiceError("Invalid SDTC document job ID")
        url = C.SDTC_URL + "/v1/jobs/" + job_id + "/readable"
        try:
            async with self.http.stream("GET", url, headers=self.sdtc_headers(), timeout=120) as response:
                response.raise_for_status()
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    if len(raw) > 4 * int(os.getenv("ASKLY_DOCUMENT_CHAR_LIMIT", "60000")):
                        raise ServiceError("Extracted document exceeds the demo input limit")
            return raw.decode("utf-8")
        except (httpx.HTTPError, UnicodeError) as exc:
            raise ServiceError("Original extracted document could not be retrieved") from exc

    async def lightweight_package_size(self, job_id):
        """Measure the existing SDTC compressed ZIP, not estimated text bytes."""
        if not isinstance(job_id, str) or not re.fullmatch(r"job_[0-9a-f]{16}", job_id):
            return None
        url = C.SDTC_URL + "/v1/jobs/" + job_id + "/slim-export"
        try:
            # SDTC generates the existing ZIP and normally reports its exact byte length.
            async with self.http.stream("GET", url, headers=self.sdtc_headers(), timeout=180) as response:
                response.raise_for_status()
                if response.headers.get("content-type", "").split(";")[0] != "application/zip":
                    return None
                size = response.headers.get("content-length", "")
                if size.isdigit() and response.headers.get("content-encoding", "identity") == "identity":
                    return int(size) if int(size) > 0 else None
                # When Content-Length is unavailable, count the actual ZIP bytes.
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > 128 * 1024**2:
                        return None
                return total or None
        except (httpx.HTTPError, ValueError, ServiceError):
            # Missing package metrics must not fail the already completed compression.
            return None

    async def compress(self, context, packet):
        packet = deepcopy(packet)
        packet["request_id"] = context.request_id
        attachments = context.processed.get("attachments", [])
        if not attachments:
            result = await self.post(C.SDTC_URL + "/v1/compress/packet",
                                     json=packet, headers=self.sdtc_headers(), timeout=650)
            return {"packet": result, "files": []}

        # Existing SDTC batch endpoint limits; keep all originals on rejection.
        sizes = [a.get("size_bytes", 0) for a in attachments]
        if len(attachments) > 5 or any(not isinstance(n,int) or n <= 0 or n > 50*1024**2 for n in sizes) or sum(sizes) > 100*1024**2:
            raise ServiceError("SDTC supports 50 MiB per file and 100 MiB per batch. Original files were retained.")
        files = []
        for a in attachments:
            file_id = a.get("attachment_id", "")
            if not re.fullmatch("[a-f0-9]{32}", file_id):
                raise ServiceError("Invalid stored attachment ID")
            # Fetch only from the trusted internal input endpoint, never an arbitrary file URL.
            headers = {"x-service-key": C.INPUT_KEY, "x-user-id": context.owner,
                       "x-session-id": context.session_id}
            try:
                async with self.http.stream("GET", C.INPUT_URL + "/attachments/" + file_id,
                                            headers=headers) as response:
                    response.raise_for_status()
                    raw = bytearray()
                    async for chunk in response.aiter_bytes():
                        raw.extend(chunk)
                        if len(raw) > a["size_bytes"]:
                            raise ServiceError("Attachment size mismatch")
            except httpx.HTTPError as exc:
                raise ServiceError("Stored attachment could not be retrieved") from exc
            if len(raw) != a["size_bytes"] or sha256(raw).hexdigest() != a.get("sha256"):
                raise ServiceError("Attachment integrity check failed")
            files.append(("files", (a["filename"], bytes(raw), a["content_type"])))
        out = await self.post(C.SDTC_URL + "/v1/compress/batch", files=files,
            data={"request_id": context.request_id, "compression_input": json.dumps(packet, ensure_ascii=False),
                  "parallel": "true", "ocr": "true"}, headers=self.sdtc_headers(), timeout=650)
        if out.get("request_id") != context.request_id:
            raise ServiceError("SDTC batch request mismatch")
        # Only measure completed, identity-matched files. No compression algorithm is changed.
        results = out.get("files", [])
        if len(results) == len(attachments):
            for i, (item, attachment) in enumerate(zip(results, attachments), 1):
                if (item.get("status") != "completed" or item.get("source_id") != f"S{i}"
                        or item.get("filename") != attachment["filename"]):
                    continue
                metrics = item.get("metrics")
                if not isinstance(metrics, dict):
                    continue
                size = metrics.get("lightweight_zip_bytes")
                if type(size) is not int or size <= 0:
                    size = await self.lightweight_package_size(item.get("job_id"))
                metrics["lightweight_zip_bytes"] = size
        return out
