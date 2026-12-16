"""Bounded wait, not bounded processing: no incomplete documents are routed."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter
from uuid import uuid4
import asyncio
from collections import OrderedDict

class BoundedJobs:
    def __init__(self,workers=1,capacity=6,retained=30):
        self.pool=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='askly-job')
        self.capacity=capacity
        self.retained=retained
        self.lock=Lock()
        self.jobs=OrderedDict()

    def submit(self,fn,*args,**kwargs):
        with self.lock:
            if sum(not fut.done() for _,fut in self.jobs.values())>=self.capacity:
                raise RuntimeError('Compression queue full; retry later')
            if len(self.jobs)>=self.retained:
                for key,(started,fut) in list(self.jobs.items()):
                    if fut.done():
                        del self.jobs[key]
                        break
            key=uuid4().hex
            started=perf_counter()
            def run():
                value=fn(*args,**kwargs)
                return {**value,'elapsed_seconds':round(perf_counter()-started,3),
                        'within_10_seconds':perf_counter()-started<=10}
            self.jobs[key]=(started,self.pool.submit(run))
            return key

    def status(self,key):
        with self.lock:
            started,fut=self.jobs[key]
        if not fut.done():
            return {'status':'processing','request_id':key,'elapsed_seconds':round(perf_counter()-started,3)}
        try:
            return {'status':'complete','request_id':key,**fut.result()}
        except Exception as exc:
            return {'status':'failed','request_id':key,'detail':f'{type(exc).__name__}: {exc}'}

    async def wait(self,key,seconds=8.0):
        with self.lock:
            _,fut=self.jobs[key]
        try:
            await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(fut)),timeout=max(0.0,seconds))
        except Exception:
            pass
        return self.status(key)
