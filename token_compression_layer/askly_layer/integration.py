"""Business layer adapter for Prompt Engineering contract 3.0."""
from copy import deepcopy
import json
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from time import perf_counter
import os

WORKERS=max(1,min(8,int(os.environ.get("ASKLY_PACKET_WORKERS","4"))))
POOL=ThreadPoolExecutor(max_workers=WORKERS,thread_name_prefix="sdtc-unit")
ADMISSION=BoundedSemaphore(8)

class PacketBusy(RuntimeError):
    pass
from .tokenizer import TokenCounter
from .prompt_ast import PromptAST

class PacketCompressionService:
    def __init__(self, compressor, repository):
        self.compressor=compressor
        self.repository=repository
    @staticmethod
    def exact_duplicate_only(original, candidate):
        tree=PromptAST(original)
        deleted=set()
        for paragraph in tree.paragraphs:
            seen=set()
            for node in paragraph.children:
                if node.text in seen: deleted.add(node.start)
                seen.add(node.text)
        return bool(deleted) and tree.render(deleted)==candidate

    def compress(self, packet):
        if not ADMISSION.acquire(blocking=False):
            raise PacketBusy("Packet queue full; retry later")
        try:
            return self._compress(packet)
        finally:
            ADMISSION.release()

    def _compress(self, packet):
        started=perf_counter()
        if not isinstance(packet,dict) or packet.get('contract_version')!='3.0':
            raise ValueError('Expected compression_input contract_version 3.0')
        units=packet.get('compression_units')
        if not isinstance(units,list) or not units or len(units)>100:
            raise ValueError('Expected 1 to 100 compression units')
        ids=set()
        for unit in units:
            if not isinstance(unit,dict) or not isinstance(unit.get('unit_id'),str) or not unit['unit_id'] or unit['unit_id'] in ids or not isinstance(unit.get('prompt'),str) or not unit['prompt'].strip():
                raise ValueError('Invalid unit or duplicate unit_id')
            ids.add(unit['unit_id'])
        output=deepcopy(packet)
        def compress_unit(original):
            started_unit=perf_counter()
            counter=TokenCounter()
            text=original['prompt']
            candidate=text
            status='unchanged'
            try:
                job=self.compressor.compress_prompt(text)
                proposed=job.model_ready()
                if (original.get('atomic') is False or self.exact_duplicate_only(text,proposed)) and proposed.strip() and counter.count(proposed)<counter.count(text):
                    candidate=proposed
                    status='compressed'
            except Exception:
                # Fail closed: a failed unit retains its original instruction.
                status='fallback_original'
            return candidate, {'unit_id':original['unit_id'],'before':counter.count(text),'after':counter.count(candidate),'atomic_preserved':original.get('atomic') is not False,'status':status,'elapsed_seconds':round(perf_counter()-started_unit,6)}
        # Shared bounded worker pool across all packets; map preserves input order.
        # Dependencies describe downstream execution, not independent compression.
        results=list(POOL.map(compress_unit,units))
        metrics=[]
        for target,(candidate,metric) in zip(output['compression_units'],results):
            target['prompt']=candidate
            metrics.append(metric)
        identifier='packet_'+uuid4().hex
        self.repository.save(identifier,'packet','compression_input.json',json.dumps(packet,ensure_ascii=False).encode(),json.dumps(output,ensure_ascii=False).encode(),metrics)
        return {'record_id':identifier,'compression_input':output,'metrics':metrics,'elapsed_seconds':round(perf_counter()-started,6),'parallel_workers':WORKERS}

class BatchCompressionService:
    """Reuse packet and file services; never nest work inside the shared pool."""
    def __init__(self, compressor, repository):
        self.compressor = compressor
        self.repository = repository

    def compress(self, request_id, files, packet=None, parallel=True, ocr=True):
        if not ADMISSION.acquire(blocking=False):
            raise PacketBusy('Compression queue full; retry later')
        try:
            started = perf_counter()
            batch_id = 'batch_' + uuid4().hex
            # Packet processing occurs outside the worker pool to avoid deadlock.
            packet_result = None
            if packet is not None:
                packet_result = PacketCompressionService(self.compressor, self.repository)._compress(packet)
            def process(item):
                source_id, filename, data = item
                t = perf_counter()
                result = {'source_id': source_id, 'filename': filename}
                try:
                    job = self.compressor.compress_file(filename, data, ocr=ocr)
                    result.update(status='completed', job_id=job.id, metrics=job.summary(), model_ready_markdown=job.model_ready())
                except Exception:
                    identifier = 'fallback_' + uuid4().hex
                    self.repository.save(identifier, 'batch_fallback', filename, data, data, {'status':'fallback_original'})
                    result.update(status='fallback_original', record_id=identifier)
                result['elapsed_seconds'] = round(perf_counter()-t, 6)
                return result
            results = list(POOL.map(process, files)) if parallel else [process(f) for f in files]
            output = {'batch_id':batch_id, 'request_id':request_id, 'files':results, 'packet':packet_result, 'parallel':parallel, 'elapsed_seconds':round(perf_counter()-started,6)}
            manifest = {'request_id':request_id, 'files':[{'source_id':s,'filename':n} for s,n,_ in files], 'compression_input':packet}
            self.repository.save(batch_id,'batch','batch.json',json.dumps(manifest,ensure_ascii=False).encode(),json.dumps(output,ensure_ascii=False).encode(),{'file_count':len(files)})
            return output
        finally:
            ADMISSION.release()
