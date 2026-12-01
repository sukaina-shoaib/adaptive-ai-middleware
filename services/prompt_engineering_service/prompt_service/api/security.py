"""API protection: authentication, request bounds and per-user rate limits.

These checks are deterministic and never call the AI model.
"""
import asyncio
import hashlib
import hmac
import json
import re
from math import ceil
from time import monotonic
from uuid import uuid4

from fastapi import HTTPException
from fastapi.responses import JSONResponse


# Authentication
def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()

def load_keys(path):
    if not path.is_file():
        raise FileNotFoundError('Run python -m scripts.setup_keys first.')
    keys = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(keys, dict) or not keys
            or any(not isinstance(k, str) or not k.strip()
                   or not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v)
                   for k, v in keys.items())
            or len(set(keys.values())) != len(keys)):
        raise ValueError('Invalid local key file')
    return keys

def identify(keys, supplied):
    if not supplied or len(supplied) > 256 or not supplied.isascii():
        return None
    hashed = digest(supplied)
    for user, stored in keys.items():
        if hmac.compare_digest(hashed, stored):
            return user
    return None


# HTTP request protection
class RequestGuard:
    """Bound incoming bodies; prevent cached conversation responses."""

    def __init__(self, app, max_body_bytes, body_read_seconds=15):
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.body_read_seconds = body_read_seconds

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return

        trace_id = uuid4().hex
        scope.setdefault('state', {})['trace_id'] = trace_id

        async def guarded_send(message):
            if message['type'] == 'http.response.start':
                headers = [(k, v) for k, v in message.get('headers', [])
                           if k.lower() not in {b'cache-control', b'x-request-id', b'x-content-type-options'}]
                message['headers'] = headers + [
                    (b'cache-control', b'no-store'),
                    (b'x-request-id', trace_id.encode('ascii')),
                    (b'x-content-type-options', b'nosniff')]
            await send(message)

        if scope['method'] in {'POST', 'PUT', 'PATCH', 'DELETE'}:
            # Do not trust Content-Length alone: count actual streamed bytes too.
            declared = dict(scope.get('headers', [])).get(b'content-length')
            if declared is not None:
                try:
                    size = int(declared)
                except ValueError:
                    await JSONResponse({'detail': 'Invalid Content-Length'}, 400)(scope, receive, guarded_send)
                    return
                if size < 0:
                    await JSONResponse({'detail': 'Invalid Content-Length'}, 400)(scope, receive, guarded_send)
                    return
                if size > self.max_body_bytes:
                    await JSONResponse({'detail': 'Request body too large'}, 413)(scope, receive, guarded_send)
                    return
            body = bytearray()
            try:
                async with asyncio.timeout(self.body_read_seconds):
                    while True:
                        message = await receive()
                        if message['type'] == 'http.disconnect':
                            return
                        chunk = message.get('body', b'')
                        if len(body) + len(chunk) > self.max_body_bytes:
                            await JSONResponse({'detail': 'Request body too large'}, 413)(scope, receive, guarded_send)
                            return
                        body.extend(chunk)
                        if not message.get('more_body', False):
                            break
            except TimeoutError:
                await JSONResponse({"detail": "Request body read timed out"}, 408)(scope, receive, guarded_send)
                return
            delivered = False

            async def bounded_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
                return await receive()

            await self.app(scope, bounded_receive, guarded_send)
        else:
            await self.app(scope, receive, guarded_send)


# Per-user request rate limit
class RateLimiter:
    def __init__(self, limit=120, window=60, clock=monotonic):
        self.limit = limit
        self.window = window
        self.clock = clock
        self.users = {}

    def check(self, user_id):
        # Called on the API event loop, after authentication. Only known users
        # can create entries, so memory is bounded by the key registry.
        now = self.clock()
        started, count = self.users.get(user_id, (now, 0))
        if now - started >= self.window:
            started, count = now, 0
        if count >= self.limit:
            retry = max(1, ceil(self.window - (now - started)))
            raise HTTPException(429, 'Request rate limit reached.',
                                headers={'Retry-After': str(retry)})
        self.users[user_id] = (started, count + 1)
