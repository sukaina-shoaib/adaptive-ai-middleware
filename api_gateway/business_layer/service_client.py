import httpx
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
        return await self.post(C.PE_URL+'/v1/engineer', json=payload, headers={'X-API-Key':C.PE_KEY})
