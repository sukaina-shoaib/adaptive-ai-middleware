from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4

@dataclass
class RequestContext:
    owner: str
    session_id: str
    request_id: str = field(default_factory=lambda: uuid4().hex)
    state: str = 'received'
    processed: dict = field(default_factory=dict)
    prediction: dict = field(default_factory=dict)
    selection: dict = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    updated: float = field(default_factory=monotonic)
    chat_id: str = ''
    context_decision: dict = field(default_factory=dict)

class SessionManager:
    def __init__(self):
        self.requests = {}

    def create(self, owner, session_id, chat_id=''):
        now = monotonic()
        self.requests = {k:v for k,v in self.requests.items() if now-v.updated < 3600 or v.state in {'processing','optimizing'}}
        if len(self.requests) >= 500:
            raise ValueError('Gateway capacity reached; try later.')
        if session_id and not any(c.owner == owner and c.session_id == session_id and c.chat_id == chat_id for c in self.requests.values()):
            raise ValueError('Unknown session; start a new chat.')
        context = RequestContext(owner, session_id or uuid4().hex, chat_id=chat_id)
        self.requests[context.request_id] = context
        return context

    def get(self, owner, request_id):
        context = self.requests.get(request_id)
        if not context or context.owner != owner or monotonic()-context.updated >= 3600:
            raise KeyError('Request not found or expired')
        return context

