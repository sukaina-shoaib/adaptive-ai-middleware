"""Small asynchronous waiting room for AI requests."""
import asyncio
from contextlib import asynccontextmanager
from time import perf_counter
from fastapi import HTTPException


class AdmissionQueue:
    def __init__(self, active_limit=8, waiting_limit=64,
                 user_limit=32, wait_seconds=120):
        if min(active_limit, user_limit, wait_seconds) <= 0 or waiting_limit < 0:
            raise ValueError('Invalid API queue settings')
        self.slots = asyncio.Semaphore(active_limit)
        self.active_limit = active_limit
        self.waiting_limit = waiting_limit
        self.user_limit = user_limit
        self.wait_seconds = wait_seconds
        self.active = 0
        self.waiting = 0
        self.by_user = {}
        # Only queued/active sessions are held here, so the set is bounded.
        self.pending_sessions = set()

    @asynccontextmanager
    async def enter(self, user_id, session_id=None):
        # All counters are changed on the same async event loop.
        # No blocking thread is used while a request is waiting.
        if session_id is not None and session_id in self.pending_sessions:
            raise HTTPException(409, 'A request in this conversation is already processing.',
                                headers={'Retry-After': '2'})
        if self.active + self.waiting >= self.active_limit + self.waiting_limit:
            raise HTTPException(503, 'Waiting queue is full. Please retry shortly.',
                                headers={'Retry-After': '5'})
        if self.by_user.get(user_id, 0) >= self.user_limit:
            raise HTTPException(429, 'Too many pending requests for this user.',
                                headers={'Retry-After': '5'})

        if session_id is not None:
            self.pending_sessions.add(session_id)
        self.by_user[user_id] = self.by_user.get(user_id, 0) + 1
        self.waiting += 1
        started = perf_counter()
        try:
            try:
                # Wait for a free processing slot rather than reject immediately.
                async with asyncio.timeout(self.wait_seconds):
                    await self.slots.acquire()
            except asyncio.TimeoutError:
                raise HTTPException(503, 'Waiting time exceeded. Please retry shortly.',
                                    headers={'Retry-After': '5'}) from None
            finally:
                self.waiting -= 1

            self.active += 1
            try:
                yield (perf_counter() - started) * 1000
            finally:
                # Return the slot even when processing raises an exception.
                self.active -= 1
                self.slots.release()
        finally:
            if session_id is not None:
                self.pending_sessions.discard(session_id)
            self.by_user[user_id] -= 1
            if self.by_user[user_id] == 0:
                del self.by_user[user_id]

    def metrics(self):
        return {'active': self.active, 'waiting': self.waiting,
                'active_limit': self.active_limit,
                'waiting_limit': self.waiting_limit,
                'user_limit': self.user_limit,
                'wait_seconds': self.wait_seconds}
